"""
Serwis wyszukiwania lokalizacji użytkownika, geokodowania i przypisywania punktu (lat, lon)
do powiatu oraz okolicy w regionie pilotażowym (woj. dolnośląskie, TERYT 02).

Obsługuje:
1. Błyskawiczny słownik offline (~90 miejscowości, miast powiatowych, kurortów górskich
   i bram leśnych Dolnego Śląska + głównych miast Polski) — działa w 0 ms również offline.
2. Bezpośrednie wpisywanie współrzędnych geograficznych (np. "51.1079, 17.0385").
3. Geokodowanie dowolnej miejscowości / wsi / kodu w Polsce przez darmowe API
   Open-Meteo Geocoding (`https://geocoding-api.open-meteo.com/v1/search`) z cache'em dyskowym.
4. Dokładne sprawdzenie zawierania punktu w poligonie powiatu (`shapely.geometry.shape`)
   na podstawie `data/processed/areas.geojson` oraz fallback do najbliższego powiatu, gdy
   użytkownik poda lokalizację spoza województwa dolnośląskiego.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import re
import ssl
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from shapely.geometry import Point, shape

from src.config import PROCESSED_DIR, RAW_DIR
from src.geo_utils import haversine_km

GEOCODING_API_URL = "https://geocoding-api.open-meteo.com/v1/search"
GEOCODING_CACHE_PATH = RAW_DIR / "geocoding_cache.json"

_POLISH_TRANSLIT = str.maketrans(
    {
        "ą": "a",
        "ć": "c",
        "ę": "e",
        "ł": "l",
        "ń": "n",
        "ó": "o",
        "ś": "s",
        "ź": "z",
        "ż": "z",
        "Ą": "a",
        "Ć": "c",
        "Ę": "e",
        "Ł": "l",
        "Ń": "n",
        "Ó": "o",
        "Ś": "s",
        "Ź": "z",
        "Ż": "z",
    }
)

# Bogaty słownik offline miejscowości Dolnego Śląska + miast referencyjnych w Polsce
# Format: klucz -> (nazwa wyświetlana, lat, lon, województwo/opis)
OFFLINE_PLACES_GAZETTEER: list[dict[str, Any]] = [
    # Miasta na prawach powiatu i główne ośrodki Dolnego Śląska
    {"name": "Wrocław", "lat": 51.1079, "lon": 17.0385, "admin": "dolnośląskie", "hint": "Centrum regionu"},
    {"name": "Jelenia Góra", "lat": 50.9044, "lon": 15.7194, "admin": "dolnośląskie", "hint": "Karkonosze / Kotlina Jeleniogórska"},
    {"name": "Wałbrzych", "lat": 50.7714, "lon": 16.2843, "admin": "dolnośląskie", "hint": "Góry Wałbrzyskie / Sudety Środkowe"},
    {"name": "Legnica", "lat": 51.2070, "lon": 16.1553, "admin": "dolnośląskie", "hint": "Równina Legnicka"},
    # Stolice powiatów i bramy leśne Dolnego Śląska
    {"name": "Bolesławiec", "lat": 51.2630, "lon": 15.5651, "admin": "dolnośląskie", "hint": "Bory Dolnośląskie"},
    {"name": "Dzierżoniów", "lat": 50.7281, "lon": 16.6511, "admin": "dolnośląskie", "hint": "Przedgórze Gór Sowich"},
    {"name": "Głogów", "lat": 51.6636, "lon": 16.0845, "admin": "dolnośląskie", "hint": "Wzgórza Dalkowskie / Pradolina"},
    {"name": "Góra", "lat": 51.6669, "lon": 16.5350, "admin": "dolnośląskie", "hint": "Dolina Baryczy (zachód)"},
    {"name": "Jawor", "lat": 51.0508, "lon": 16.1942, "admin": "dolnośląskie", "hint": "Pogórze Kaczawskie / Park Krajobrazowy Chełmy"},
    {"name": "Kamienna Góra", "lat": 50.7836, "lon": 16.0306, "admin": "dolnośląskie", "hint": "Rudawy Janowickie / Góry Krucze"},
    {"name": "Kłodzko", "lat": 50.4347, "lon": 16.6548, "admin": "dolnośląskie", "hint": "Kotlina Kłodzka"},
    {"name": "Lubań", "lat": 51.1197, "lon": 15.2878, "admin": "dolnośląskie", "hint": "Pogórze Izerskie"},
    {"name": "Lubin", "lat": 51.3969, "lon": 16.2014, "admin": "dolnośląskie", "hint": "Bory Dolnośląskie (wschód)"},
    {"name": "Lwówek Śląski", "lat": 51.1106, "lon": 15.5858, "admin": "dolnośląskie", "hint": "Bory i Pogórze Kaczawskie"},
    {"name": "Milicz", "lat": 51.5297, "lon": 17.2714, "admin": "dolnośląskie", "hint": "Lasy Milickie / Dolina Baryczy"},
    {"name": "Oleśnica", "lat": 51.2089, "lon": 17.3828, "admin": "dolnośląskie", "hint": "Bory Namysłowsko-Oleśnickie"},
    {"name": "Oława", "lat": 50.9458, "lon": 17.2925, "admin": "dolnośląskie", "hint": "Lasy Oławskie / Dolina Odry"},
    {"name": "Polkowice", "lat": 51.5036, "lon": 16.0686, "admin": "dolnośląskie", "hint": "Wrzosowiska Przemkowskie / Bory"},
    {"name": "Strzelin", "lat": 50.7819, "lon": 17.0650, "admin": "dolnośląskie", "hint": "Wzgórza Strzelińskie"},
    {"name": "Środa Śląska", "lat": 51.1636, "lon": 16.5950, "admin": "dolnośląskie", "hint": "Lasy Miękińskie / Dolina Odry"},
    {"name": "Świdnica", "lat": 50.8439, "lon": 16.4886, "admin": "dolnośląskie", "hint": "Przedgórze Sudeckie"},
    {"name": "Trzebnica", "lat": 51.3094, "lon": 17.0633, "admin": "dolnośląskie", "hint": "Wzgórza Trzebnickie (Kocie Góry)"},
    {"name": "Wołów", "lat": 51.3369, "lon": 16.6444, "admin": "dolnośląskie", "hint": "Park Krajobrazowy Dolina Jezierzycy"},
    {"name": "Ząbkowice Śląskie", "lat": 50.5894, "lon": 16.8122, "admin": "dolnośląskie", "hint": "Góry Bardzkie i Złote"},
    {"name": "Zgorzelec", "lat": 51.1494, "lon": 15.0083, "admin": "dolnośląskie", "hint": "Puszcza Zgorzelecka (Bory Dolnośląskie)"},
    {"name": "Złotoryja", "lat": 51.1264, "lon": 15.9197, "admin": "dolnośląskie", "hint": "Kraina Wygasłych Wulkanów"},
    # Popularne miejscowości leśne i górskie na Dolnym Śląsku
    {"name": "Karpacz", "lat": 50.7748, "lon": 15.7569, "admin": "dolnośląskie", "hint": "Karkonosze"},
    {"name": "Szklarska Poręba", "lat": 50.8269, "lon": 15.5244, "admin": "dolnośląskie", "hint": "Karkonosze / Góry Izerskie"},
    {"name": "Świeradów-Zdrój", "lat": 50.9064, "lon": 15.3333, "admin": "dolnośląskie", "hint": "Góry Izerskie"},
    {"name": "Jakuszyce", "lat": 50.8150, "lon": 15.4300, "admin": "dolnośląskie", "hint": "Góry Izerskie"},
    {"name": "Kowary", "lat": 50.7931, "lon": 15.8358, "admin": "dolnośląskie", "hint": "Karkonosze / Rudawy Janowickie"},
    {"name": "Sobótka", "lat": 50.8986, "lon": 16.7444, "admin": "dolnośląskie", "hint": "Masyw Ślęży"},
    {"name": "Bielawa", "lat": 50.6908, "lon": 16.6231, "admin": "dolnośląskie", "hint": "Góry Sowie"},
    {"name": "Pieszyce", "lat": 50.7136, "lon": 16.5919, "admin": "dolnośląskie", "hint": "Góry Sowie"},
    {"name": "Walim", "lat": 50.6969, "lon": 16.4408, "admin": "dolnośląskie", "hint": "Góry Sowie"},
    {"name": "Jedlina-Zdrój", "lat": 50.7208, "lon": 16.3375, "admin": "dolnośląskie", "hint": "Góry Wałbrzyskie / Sowie"},
    {"name": "Głuszyca", "lat": 50.6881, "lon": 16.3719, "admin": "dolnośląskie", "hint": "Góry Suche"},
    {"name": "Mieroszów", "lat": 50.6669, "lon": 16.1897, "admin": "dolnośląskie", "hint": "Góry Suche / Kamienne"},
    {"name": "Szczawno-Zdrój", "lat": 50.7989, "lon": 16.2564, "admin": "dolnośląskie", "hint": "Masyw Trójgarbu i Chełmca"},
    {"name": "Boguszów-Gorce", "lat": 50.7575, "lon": 16.2028, "admin": "dolnośląskie", "hint": "Góry Wałbrzyskie"},
    {"name": "Polanica-Zdrój", "lat": 50.4056, "lon": 16.5125, "admin": "dolnośląskie", "hint": "Góry Stołowe / Bystrzyckie"},
    {"name": "Duszniki-Zdrój", "lat": 50.4028, "lon": 16.3908, "admin": "dolnośląskie", "hint": "Góry Orlickie / Bystrzyckie"},
    {"name": "Kudowa-Zdrój", "lat": 50.4436, "lon": 16.2419, "admin": "dolnośląskie", "hint": "Góry Stołowe"},
    {"name": "Radków", "lat": 50.5036, "lon": 16.4011, "admin": "dolnośląskie", "hint": "Góry Stołowe / Szczeliniec"},
    {"name": "Karłów", "lat": 50.4761, "lon": 16.3408, "admin": "dolnośląskie", "hint": "Góry Stołowe"},
    {"name": "Zieleniec", "lat": 50.3333, "lon": 16.3917, "admin": "dolnośląskie", "hint": "Góry Orlickie"},
    {"name": "Bystrzyca Kłodzka", "lat": 50.2975, "lon": 16.6514, "admin": "dolnośląskie", "hint": "Masyw Śnieżnika / Góry Bystrzyckie"},
    {"name": "Międzygórze", "lat": 50.2286, "lon": 16.7664, "admin": "dolnośląskie", "hint": "Masyw Śnieżnika"},
    {"name": "Stronie Śląskie", "lat": 50.2953, "lon": 16.8744, "admin": "dolnośląskie", "hint": "Góry Bialskie / Masyw Śnieżnika"},
    {"name": "Lądek-Zdrój", "lat": 50.3447, "lon": 16.8789, "admin": "dolnośląskie", "hint": "Góry Złote"},
    {"name": "Nowa Ruda", "lat": 50.5806, "lon": 16.5017, "admin": "dolnośląskie", "hint": "Wzgórza Włodzickie / Góry Sowie"},
    {"name": "Bardo", "lat": 50.5061, "lon": 16.7397, "admin": "dolnośląskie", "hint": "Góry Bardzkie"},
    {"name": "Srebrna Góra", "lat": 50.5742, "lon": 16.6500, "admin": "dolnośląskie", "hint": "Przełęcz Srebrna / Góry Sowie"},
    {"name": "Złoty Stok", "lat": 50.4453, "lon": 16.8758, "admin": "dolnośląskie", "hint": "Góry Złote"},
    {"name": "Ziębice", "lat": 50.6019, "lon": 17.0442, "admin": "dolnośląskie", "hint": "Wzgórza Niemczańsko-Strzelińskie"},
    {"name": "Niemcza", "lat": 50.7178, "lon": 16.8350, "admin": "dolnośląskie", "hint": "Wzgórza Niemczańskie"},
    {"name": "Świętoszów", "lat": 51.4719, "lon": 15.3989, "admin": "dolnośląskie", "hint": "Centrum Borów Dolnośląskich"},
    {"name": "Osiecznica", "lat": 51.3311, "lon": 15.4242, "admin": "dolnośląskie", "hint": "Bory Dolnośląskie"},
    {"name": "Węgliniec", "lat": 51.2906, "lon": 15.2261, "admin": "dolnośląskie", "hint": "Puszcza Zgorzelecka"},
    {"name": "Ruszów", "lat": 51.3992, "lon": 15.1744, "admin": "dolnośląskie", "hint": "Bory Dolnośląskie"},
    {"name": "Przemków", "lat": 51.5311, "lon": 15.7928, "admin": "dolnośląskie", "hint": "Przemkowski Park Krajobrazowy"},
    {"name": "Chocianów", "lat": 51.4142, "lon": 15.9056, "admin": "dolnośląskie", "hint": "Bory Dolnośląskie"},
    {"name": "Chojnów", "lat": 51.2736, "lon": 15.9369, "admin": "dolnośląskie", "hint": "Równina Chojnowska"},
    {"name": "Bogatynia", "lat": 50.9081, "lon": 14.9564, "admin": "dolnośląskie", "hint": "Worek Turoszowski"},
    {"name": "Pieńsk", "lat": 51.2464, "lon": 15.0469, "admin": "dolnośląskie", "hint": "Puszcza Zgorzelecka"},
    {"name": "Gryfów Śląski", "lat": 51.0308, "lon": 15.4203, "admin": "dolnośląskie", "hint": "Pogórze Izerskie"},
    {"name": "Mirsk", "lat": 50.9708, "lon": 15.3856, "admin": "dolnośląskie", "hint": "Przedgórze Izerskie"},
    {"name": "Wleń", "lat": 51.0169, "lon": 15.6694, "admin": "dolnośląskie", "hint": "Dolina Bobru"},
    {"name": "Bolków", "lat": 50.9219, "lon": 16.1003, "admin": "dolnośląskie", "hint": "Pogórze Wałbrzyskie / Kaczawskie"},
    {"name": "Świerzawa", "lat": 51.0119, "lon": 15.8975, "admin": "dolnośląskie", "hint": "Góry Kaczawskie"},
    {"name": "Wojcieszów", "lat": 50.9553, "lon": 15.9222, "admin": "dolnośląskie", "hint": "Góry Kaczawskie"},
    {"name": "Lubawka", "lat": 50.7042, "lon": 16.0006, "admin": "dolnośląskie", "hint": "Brama Lubawska / Góry Krucze"},
    {"name": "Krzeszów", "lat": 50.7336, "lon": 16.0669, "admin": "dolnośląskie", "hint": "Kotlina Kamiennogórska"},
    {"name": "Świebodzice", "lat": 50.8603, "lon": 16.3272, "admin": "dolnośląskie", "hint": "Książański Park Krajobrazowy"},
    {"name": "Strzegom", "lat": 50.9606, "lon": 16.3458, "admin": "dolnośląskie", "hint": "Wzgórza Strzegomskie"},
    {"name": "Żarów", "lat": 50.9397, "lon": 16.4914, "admin": "dolnośląskie", "hint": "Równina Świdnicka"},
    {"name": "Kąty Wrocławskie", "lat": 51.0311, "lon": 16.7675, "admin": "dolnośląskie", "hint": "Dolina Bystrzycy"},
    {"name": "Jelcz-Laskowice", "lat": 51.0389, "lon": 17.3406, "admin": "dolnośląskie", "hint": "Lasy Jelczańskie"},
    {"name": "Siechnice", "lat": 51.0339, "lon": 17.1456, "admin": "dolnośląskie", "hint": "Lasy Grądowe Doliny Odry"},
    {"name": "Długołęka", "lat": 51.1806, "lon": 17.1914, "admin": "dolnośląskie", "hint": "Lasy na wschód od Wrocławia"},
    {"name": "Oborniki Śląskie", "lat": 51.2981, "lon": 16.9136, "admin": "dolnośląskie", "hint": "Lasy Obornickie / Wzgórza Trzebnickie"},
    {"name": "Żmigród", "lat": 51.4717, "lon": 16.9061, "admin": "dolnośląskie", "hint": "Dolina Baryczy (zachód)"},
    {"name": "Sułów", "lat": 51.4981, "lon": 17.1636, "admin": "dolnośląskie", "hint": "Lasy Sułowskie / Stawy Milickie"},
    {"name": "Krośnice", "lat": 51.4767, "lon": 17.3611, "admin": "dolnośląskie", "hint": "Lasy Krośnickie / Dolina Baryczy"},
    {"name": "Twardogóra", "lat": 51.3653, "lon": 17.4692, "admin": "dolnośląskie", "hint": "Wzgórza Twardogórskie"},
    {"name": "Syców", "lat": 51.3094, "lon": 17.7233, "admin": "dolnośląskie", "hint": "Lasy Sycowskie"},
    {"name": "Bierutów", "lat": 51.1244, "lon": 17.5453, "admin": "dolnośląskie", "hint": "Lasy Bierutowskie"},
    {"name": "Brzeg Dolny", "lat": 51.2683, "lon": 16.7161, "admin": "dolnośląskie", "hint": "Lasy Wołowskie / Dolina Odry"},
    {"name": "Ścinawa", "lat": 51.4128, "lon": 16.4258, "admin": "dolnośląskie", "hint": "Łęgi Odrzańskie"},
    # Główne miasta spoza Dolnego Śląska (do czytelnej obsługi zapytań spoza regionu pilotażowego)
    {"name": "Opole", "lat": 50.6751, "lon": 17.9213, "admin": "opolskie", "hint": "Poza regionem pilotażowym"},
    {"name": "Nysa", "lat": 50.4738, "lon": 17.3344, "admin": "opolskie", "hint": "Przy granicy z Dolnym Śląskiem"},
    {"name": "Brzeg", "lat": 50.8608, "lon": 17.4669, "admin": "opolskie", "hint": "Przy granicy z Dolnym Śląskiem"},
    {"name": "Namysłów", "lat": 51.0758, "lon": 17.7228, "admin": "opolskie", "hint": "Przy granicy z Dolnym Śląskiem"},
    {"name": "Zielona Góra", "lat": 51.9356, "lon": 15.5062, "admin": "lubuskie", "hint": "Poza regionem pilotażowym"},
    {"name": "Żary", "lat": 51.6421, "lon": 15.1373, "admin": "lubuskie", "hint": "Bory Dolnośląskie (część lubuska)"},
    {"name": "Żagań", "lat": 51.6176, "lon": 15.3149, "admin": "lubuskie", "hint": "Bory Dolnośląskie (część lubuska)"},
    {"name": "Leszno", "lat": 51.8403, "lon": 16.5749, "admin": "wielkopolskie", "hint": "Poza regionem pilotażowym"},
    {"name": "Krotoszyn", "lat": 51.6938, "lon": 17.4366, "admin": "wielkopolskie", "hint": "Przy Dolinie Baryczy"},
    {"name": "Kępno", "lat": 51.2784, "lon": 17.9891, "admin": "wielkopolskie", "hint": "Przy granicy z pow. oleśnickim"},
    {"name": "Poznań", "lat": 52.4064, "lon": 16.9252, "admin": "wielkopolskie", "hint": "Poza regionem pilotażowym"},
    {"name": "Warszawa", "lat": 52.2297, "lon": 21.0122, "admin": "mazowieckie", "hint": "Poza regionem pilotażowym"},
    {"name": "Kraków", "lat": 50.0647, "lon": 19.9450, "admin": "małopolskie", "hint": "Poza regionem pilotażowym"},
    {"name": "Katowice", "lat": 50.2649, "lon": 19.0238, "admin": "śląskie", "hint": "Poza regionem pilotażowym"},
    {"name": "Łódź", "lat": 51.7592, "lon": 19.4560, "admin": "łódzkie", "hint": "Poza regionem pilotażowym"},
    {"name": "Gdańsk", "lat": 54.3520, "lon": 18.6466, "admin": "pomorskie", "hint": "Poza regionem pilotażowym"},
]

QUICK_LOCATION_PRESETS: list[str] = [
    "Wrocław",
    "Jelenia Góra",
    "Bolesławiec",
    "Kłodzko",
    "Milicz",
    "Wałbrzych",
    "Karpacz",
    "Zgorzelec",
]


@dataclass(frozen=True)
class ResolvedLocation:
    """Ustrukturyzowany wynik rozwiązania wpisanej lokalizacji użytkownika."""

    query: str
    found: bool
    display_name: str
    lat: float
    lon: float
    resolution_source: str  # "COORDINATES" | "OFFLINE_GAZETTEER" | "OPEN_METEO_GEOCODING" | "COUNTY_NAME" | "FALLBACK_DEFAULT"
    in_pilot_region: bool
    matched_area_id: str
    matched_area_name: str
    distance_to_matched_centroid_km: float
    admin_label: str
    status_message: str


def normalize_place_query(text: str) -> str:
    """Normalizuje nazwę miejscowości do porównań (małe litery, bez polskich znaków i zbędnych znaków)."""
    cleaned = (text or "").strip().translate(_POLISH_TRANSLIT).lower()
    cleaned = re.sub(r"\b\d{2}-\d{3}\b", " ", cleaned)
    for prefix in ("powiat ", "pow. ", "gmina ", "gm. ", "miasto ", "m. "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


_COORD_RE = re.compile(
    r"^\s*([+-]?\d{1,2}(?:[.,]\d+)?)\s*[,;\s]\s*([+-]?\d{1,3}(?:[.,]\d+)?)\s*$"
)


def _try_parse_coordinates(query: str) -> tuple[float, float] | None:
    m = _COORD_RE.match(query or "")
    if not m:
        return None
    try:
        lat = float(m.group(1).replace(",", "."))
        lon = float(m.group(2).replace(",", "."))
    except ValueError:
        return None
    if 48.5 <= lat <= 55.5 and 13.5 <= lon <= 24.5:
        return round(lat, 5), round(lon, 5)
    return None


@lru_cache(maxsize=2)
def _load_county_polygons_cached(areas_geojson_path_str: str) -> list[dict[str, Any]]:
    path = Path(areas_geojson_path_str)
    data = json.loads(path.read_text(encoding="utf-8"))
    counties: list[dict[str, Any]] = []
    for feat in data.get("features", []):
        props = feat.get("properties", {})
        geom = shape(feat["geometry"])
        aid = str(props.get("area_id") or props.get("region_id") or "").strip().zfill(4)
        counties.append(
            {
                "area_id": aid,
                "area_name": str(props.get("area_name") or aid),
                "centroid_lat": float(props["centroid_lat"]),
                "centroid_lon": float(props["centroid_lon"]),
                "polygon": geom,
            }
        )
    return counties


def match_point_to_pilot_county(
    lat: float,
    lon: float,
    areas_geojson_path: Path | None = None,
) -> dict[str, Any]:
    """
    Sprawdza, w którym powiecie woj. dolnośląskiego leży punkt `(lat, lon)`.
    Jeśli punkt leży poza granicami województwa dolnośląskiego, zwraca `in_pilot_region=False`
    oraz najbliższy powiat dolnośląski.
    """
    geo_path = areas_geojson_path or (PROCESSED_DIR / "areas.geojson")
    counties = _load_county_polygons_cached(str(geo_path.resolve()))
    pt = Point(float(lon), float(lat))

    containing: dict[str, Any] | None = None
    for c in counties:
        if c["polygon"].covers(pt):
            containing = c
            break

    distances = [
        (
            haversine_km(lat, lon, c["centroid_lat"], c["centroid_lon"]),
            c,
        )
        for c in counties
    ]
    distances.sort(key=lambda item: item[0])

    if containing is not None:
        dist_c = haversine_km(lat, lon, containing["centroid_lat"], containing["centroid_lon"])
        return {
            "in_pilot_region": True,
            "matched_area_id": containing["area_id"],
            "matched_area_name": containing["area_name"],
            "distance_to_matched_centroid_km": dist_c,
        }

    nearest_dist, nearest_c = distances[0]
    return {
        "in_pilot_region": False,
        "matched_area_id": nearest_c["area_id"],
        "matched_area_name": nearest_c["area_name"],
        "distance_to_matched_centroid_km": nearest_dist,
    }


def _load_geocoding_cache(cache_path: Path = GEOCODING_CACHE_PATH) -> dict[str, Any]:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_geocoding_cache(cache_data: dict[str, Any], cache_path: Path = GEOCODING_CACHE_PATH) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache_data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def geocode_place_open_meteo(
    query: str,
    timeout_s: float = 4.0,
    cache_path: Path = GEOCODING_CACHE_PATH,
) -> dict[str, Any] | None:
    """
    Odpytuje darmowe Open-Meteo Geocoding API dla nazwy miejscowości w Polsce.
    Zwraca słownik `{name, lat, lon, admin1, admin2}` lub `None` przy braku wyniku/sieci.
    """
    norm_key = normalize_place_query(query)
    if not norm_key:
        return None

    cache = _load_geocoding_cache(cache_path)
    if norm_key in cache:
        return cache[norm_key]

    params = {
        "name": query.strip(),
        "count": "8",
        "language": "pl",
        "format": "json",
        "countryCode": "PL",
    }
    url = f"{GEOCODING_API_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (GdzieNaGrzyby-v2; Academic/Forecast App)"},
    )
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None

    results = payload.get("results") or []
    if not results:
        return None

    # Jeśli istnieje miejscowość o tej nazwie na Dolnym Śląsku, preferuj ją względem odległych jednoimiennych wsi
    def _rank_candidate(cand: dict[str, Any]) -> tuple[int, int]:
        adm1 = normalize_place_query(str(cand.get("admin1") or ""))
        is_ds = 1 if ("dolnoslask" in adm1 or "lower silesia" in adm1) else 0
        pop = int(cand.get("population") or 0)
        return (is_ds, pop)

    best = sorted(results, key=_rank_candidate, reverse=True)[0]
    out = {
        "name": str(best.get("name") or query.strip()),
        "lat": round(float(best["latitude"]), 5),
        "lon": round(float(best["longitude"]), 5),
        "admin1": str(best.get("admin1") or "Polska"),
        "admin2": str(best.get("admin2") or ""),
    }
    cache[norm_key] = out
    _save_geocoding_cache(cache, cache_path)
    return out


def suggest_places(partial_query: str, limit: int = 6) -> list[str]:
    """Zwraca listę podpowiedzi nazw miejscowości ze słownika offline dla wpisanego fragmentu."""
    norm = normalize_place_query(partial_query)
    if not norm:
        return list(QUICK_LOCATION_PRESETS[:limit])
    starts = [
        p["name"]
        for p in OFFLINE_PLACES_GAZETTEER
        if normalize_place_query(p["name"]).startswith(norm)
    ]
    contains = [
        p["name"]
        for p in OFFLINE_PLACES_GAZETTEER
        if norm in normalize_place_query(p["name"]) and p["name"] not in starts
    ]
    return (starts + contains)[:limit]


def resolve_user_location(
    query: str,
    areas_geojson_path: Path | None = None,
    allow_network: bool = True,
) -> ResolvedLocation:
    """
    Rozwiązuje tekstową lokalizację wpisaną przez użytkownika na punkt `(lat, lon)` oraz powiat.

    Kolejność dopasowania:
    1. Współrzędne `lat, lon` (np. `"51.11, 17.04"`),
    2. Dokładne dopasowanie w słowniku offline (`OFFLINE_PLACES_GAZETTEER`),
    3. Dopasowanie po nazwie powiatu z `areas.geojson` (np. `"powiat kłodzki"`, `"bolesławiecki"`),
    4. Częściowe/prefiksowe dopasowanie jednoznaczne w słowniku offline,
    5. Geokodowanie online w Open-Meteo Geocoding API (gdy `allow_network=True`),
    6. Bezpieczny fallback do Wrocławia z czytelnym komunikatem `found=False`.
    """
    raw_q = (query or "").strip()
    geo_path = areas_geojson_path or (PROCESSED_DIR / "areas.geojson")
    counties = _load_county_polygons_cached(str(geo_path.resolve()))

    if not raw_q:
        raw_q = "Wrocław"

    # 1. Współrzędne geograficzne
    coords = _try_parse_coordinates(raw_q)
    if coords is not None:
        lat, lon = coords
        m = match_point_to_pilot_county(lat, lon, areas_geojson_path=geo_path)
        in_reg = bool(m["in_pilot_region"])
        msg = (
            f"Współrzędne ({lat:.4f}, {lon:.4f}) leżą w: {m['matched_area_name']}."
            if in_reg
            else (
                f"Współrzędne ({lat:.4f}, {lon:.4f}) leżą poza woj. dolnośląskim — "
                f"najbliższy objęty powiat to {m['matched_area_name']} ({m['distance_to_matched_centroid_km']} km)."
            )
        )
        return ResolvedLocation(
            query=raw_q,
            found=True,
            display_name=f"Punkt ({lat:.4f}, {lon:.4f})",
            lat=lat,
            lon=lon,
            resolution_source="COORDINATES",
            in_pilot_region=in_reg,
            matched_area_id=m["matched_area_id"],
            matched_area_name=m["matched_area_name"],
            distance_to_matched_centroid_km=m["distance_to_matched_centroid_km"],
            admin_label="woj. dolnośląskie" if in_reg else "poza woj. dolnośląskim",
            status_message=msg,
        )

    norm_q = normalize_place_query(raw_q)

    # 2. Dokładne dopasowanie w słowniku offline
    for p in OFFLINE_PLACES_GAZETTEER:
        if normalize_place_query(p["name"]) == norm_q:
            lat, lon = float(p["lat"]), float(p["lon"])
            m = match_point_to_pilot_county(lat, lon, areas_geojson_path=geo_path)
            in_reg = bool(m["in_pilot_region"])
            hint_sfx = f" — {p['hint']}" if p.get("hint") else ""
            msg = (
                f"Lokalizacja: {p['name']}{hint_sfx} ({m['matched_area_name']})."
                if in_reg
                else (
                    f"Miejscowość {p['name']} ({p['admin']}) leży poza regionem pilotażowym (Dolny Śląsk). "
                    f"Pokazujemy statystyki dla najbliższego powiatu dolnośląskiego: {m['matched_area_name']} "
                    f"({m['distance_to_matched_centroid_km']} km)."
                )
            )
            return ResolvedLocation(
                query=raw_q,
                found=True,
                display_name=p["name"],
                lat=lat,
                lon=lon,
                resolution_source="OFFLINE_GAZETTEER",
                in_pilot_region=in_reg,
                matched_area_id=m["matched_area_id"],
                matched_area_name=m["matched_area_name"],
                distance_to_matched_centroid_km=m["distance_to_matched_centroid_km"],
                admin_label=f"woj. {p['admin']}",
                status_message=msg,
            )

    # 3. Dopasowanie po nazwie powiatu (np. "kłodzki", "powiat milicki", "0201")
    for c in counties:
        norm_cname = normalize_place_query(c["area_name"])
        if norm_q == c["area_id"].lower() or norm_q == norm_cname or (len(norm_q) >= 4 and norm_q in norm_cname):
            lat, lon = c["centroid_lat"], c["centroid_lon"]
            return ResolvedLocation(
                query=raw_q,
                found=True,
                display_name=c["area_name"],
                lat=lat,
                lon=lon,
                resolution_source="COUNTY_NAME",
                in_pilot_region=True,
                matched_area_id=c["area_id"],
                matched_area_name=c["area_name"],
                distance_to_matched_centroid_km=0.0,
                admin_label="woj. dolnośląskie",
                status_message=f"Wybrano bezpośrednio jednostkę: {c['area_name']} (TERYT {c['area_id']}).",
            )

    # 4. Geokodowanie online Open-Meteo (dla mniejszych wsi / miejscowości spoza słownika offline)
    if allow_network:
        geo_hit = geocode_place_open_meteo(raw_q)
        if geo_hit is not None:
            lat, lon = float(geo_hit["lat"]), float(geo_hit["lon"])
            m = match_point_to_pilot_county(lat, lon, areas_geojson_path=geo_path)
            in_reg = bool(m["in_pilot_region"])
            adm_txt = geo_hit.get("admin1") or "Polska"
            disp = geo_hit["name"]
            msg = (
                f"Rozpoznano miejscowość: {disp} ({m['matched_area_name']}, {adm_txt})."
                if in_reg
                else (
                    f"Rozpoznano miejscowość: {disp} ({adm_txt}) — poza granicami Dolnego Śląska. "
                    f"Najbliższy objęty powiat to {m['matched_area_name']} ({m['distance_to_matched_centroid_km']} km)."
                )
            )
            return ResolvedLocation(
                query=raw_q,
                found=True,
                display_name=disp,
                lat=lat,
                lon=lon,
                resolution_source="OPEN_METEO_GEOCODING",
                in_pilot_region=in_reg,
                matched_area_id=m["matched_area_id"],
                matched_area_name=m["matched_area_name"],
                distance_to_matched_centroid_km=m["distance_to_matched_centroid_km"],
                admin_label=adm_txt,
                status_message=msg,
            )

    # 5. Częściowe dopasowanie prefiksowe w słowniku offline (np. gdy brak internetu i wpisano "Boleslaw")
    if len(norm_q) >= 3:
        pref_matches = [
            p for p in OFFLINE_PLACES_GAZETTEER if normalize_place_query(p["name"]).startswith(norm_q)
        ]
        if pref_matches:
            p = pref_matches[0]
            lat, lon = float(p["lat"]), float(p["lon"])
            m = match_point_to_pilot_county(lat, lon, areas_geojson_path=geo_path)
            in_reg = bool(m["in_pilot_region"])
            return ResolvedLocation(
                query=raw_q,
                found=True,
                display_name=p["name"],
                lat=lat,
                lon=lon,
                resolution_source="OFFLINE_GAZETTEER",
                in_pilot_region=in_reg,
                matched_area_id=m["matched_area_id"],
                matched_area_name=m["matched_area_name"],
                distance_to_matched_centroid_km=m["distance_to_matched_centroid_km"],
                admin_label=f"woj. {p['admin']}",
                status_message=f"Dopasowano miejscowość: {p['name']} ({m['matched_area_name']}).",
            )

    # 6. Fallback do Wrocławia przy nierozpoznanej frazie
    wroc = OFFLINE_PLACES_GAZETTEER[0]
    m_def = match_point_to_pilot_county(wroc["lat"], wroc["lon"], areas_geojson_path=geo_path)
    suggestions = suggest_places(raw_q[:2], limit=4) or QUICK_LOCATION_PRESETS[:4]
    return ResolvedLocation(
        query=raw_q,
        found=False,
        display_name="Wrocław (domyślnie)",
        lat=float(wroc["lat"]),
        lon=float(wroc["lon"]),
        resolution_source="FALLBACK_DEFAULT",
        in_pilot_region=True,
        matched_area_id=m_def["matched_area_id"],
        matched_area_name=m_def["matched_area_name"],
        distance_to_matched_centroid_km=m_def["distance_to_matched_centroid_km"],
        admin_label="woj. dolnośląskie",
        status_message=(
            f"Nie udało się rozpoznać lokalizacji „{raw_q}”. Pokazujemy domyślnie Wrocław — "
            f"spróbuj wpisać nazwę miasta/wsi (np. {', '.join(suggestions)}) lub współrzędne."
        ),
    )
