#!/usr/bin/env python3
"""
Potok pobierania i parsowania wieloletnich raportów historycznych z portalu grzyby.pl
(np. sezony 2022–2025, kwiecień–grudzień) wraz z ekstrakcją pełnego wektora gatunków.

Jak działa:
1. Generuje tygodniowe zakresy archiwum `wystepowanie-YYYYMMDD-YYYYMMDD-{VOIV}.htm`
   (zgodnie z kalendarzem poniedziałek–niedziela stosowanym przez grzyby.pl).
2. Korzysta z lokalnego cache'u HTML w `data/raw/grzyby_html/{VOIV}/{year}/` (wznawialne pobieranie
   z grzecznym opóźnieniem `--delay-seconds 2.5`) oraz opcjonalnego ciasteczka sesyjnego
   `GRZYBY_SESSION_COOKIE` z pliku `.env` (wymaganego przez grzyby.pl do odsłonięcia dokładnych
   współrzędnych miejscowości `maps/place/lat+lon`). Nigdy nie omija kontroli dostępu portalu.
3. Parsuje wszystkie dostępne pliki HTML (zarówno nowo pobrane z `data/raw/grzyby_html/`,
   jak i istniejące zrzuty w `data/raw/` oraz snapshot `data/sample/reports_raw_518_ds.json`),
   wyciągając:
   - `harvest_date`, `lat`, `lon`, `place_id`, `location_raw`,
   - `yield_pcs_per_h`, `total_pieces`, `harvest_duration_h`, `pickers_count`, `worminess_pct`,
   - pełny wektor 8 grup gatunków (`has_borowik`, `has_podgrzybek`, `has_kurka`, `has_maslak`,
     `has_kania`, `has_kozlarz`, `has_opienka`, `has_rydz`) oraz jawne raporty zerowe (`0.0 szt./h`).
4. Zapisuje zunifikowany zbiór `data/processed/reports_multiseason.parquet` gotowy do złączenia
   z siatką pogodową ERA5-Land skryptem `scripts/align_multiseason_weather.py`.

Przykłady użycia:
    # Przetworzenie wszystkich posiadanych lokalnie zrzutów HTML / snapshotów do formatu v2:
    python scripts/fetch_grzyby_multiseason.py --parse-only

    # Pobranie brakujących tygodni z lat 2022-2025 (IV-XII) po ustawieniu GRZYBY_SESSION_COOKIE w .env:
    python scripts/fetch_grzyby_multiseason.py --years 2022 2023 2024 2025 --months 4 12 --voiv DS
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
import os
from pathlib import Path
import re
import ssl
import sys
import time
from typing import Any
import urllib.request

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.build_reports_dataset import (
    MONTHS_PL,
    _extract_duration_pieces_pickers_worminess,
    _normalize_species,
)
from src.config import PROCESSED_DIR, RAW_DIR, SAMPLE_DIR, get_app_setting

HTML_CACHE_ROOT = RAW_DIR / "grzyby_html"
DEFAULT_OUT_PARQUET = PROCESSED_DIR / "reports_multiseason.parquet"


def _load_dotenv_if_present(env_path: Path = ROOT_DIR / ".env") -> None:
    """Wczytuje zmienne z lokalnego pliku `.env` do `os.environ` (jeśli istnieje)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip("'").strip('"')
        if k and k not in os.environ:
            os.environ[k] = v


def generate_archive_weeks(
    years: list[int],
    month_start: int = 4,
    month_end: int = 12,
) -> list[tuple[date, date, str]]:
    """
    Generuje krotki `(monday_date, sunday_date, week_code)` w konwencji archiwum `grzyby.pl`
    (`YYYYMMDD-YYYYMMDD`, pełne tygodnie poniedziałek–niedziela).
    """
    weeks: list[tuple[date, date, str]] = []
    seen: set[str] = set()
    today = date.today()

    for yr in sorted(set(years)):
        d_first = date(yr, month_start, 1)
        # Cofnij do poniedziałku rozpoczynającego tydzień
        cur_mon = d_first - timedelta(days=d_first.weekday())
        d_limit = min(date(yr, month_end, 28) + timedelta(days=3), today - timedelta(days=1))

        while cur_mon <= d_limit:
            cur_sun = cur_mon + timedelta(days=6)
            if cur_sun.year == yr or cur_mon.year == yr:
                if cur_sun.month >= month_start and cur_mon.month <= month_end:
                    code = f"{cur_mon.strftime('%Y%m%d')}-{cur_sun.strftime('%Y%m%d')}"
                    if code not in seen and cur_sun < today:
                        seen.add(code)
                        weeks.append((cur_mon, cur_sun, code))
            cur_mon += timedelta(days=7)
    return weeks


def extract_multi_species_flags(latin_tags: list[str], desc_text: str) -> dict[str, bool]:
    """Wyciąga binarne flagi obecności 8 głównych grup gatunkowych z tagów łacińskich i opisu."""
    tags_low = " ".join(t.lower() for t in latin_tags)
    txt_low = (desc_text or "").lower()

    return {
        "has_borowik": any(k in tags_low for k in ("boletus_edulis", "boletus_pinophilus", "boletus_reticulatus"))
        or any(w in txt_low for w in ("borowik", "prawdziwk", "prawdziwek")),
        "has_podgrzybek": any(k in tags_low for k in ("imleria", "xerocomus", "xerocomellus"))
        or "podgrzyb" in txt_low,
        "has_kurka": "cantharellus" in tags_low or any(w in txt_low for w in ("kurk", "kurek", "pieprznik")),
        "has_maslak": "suillus" in tags_low or "maślak" in txt_low or "maslak" in txt_low,
        "has_kania": "macrolepiota" in tags_low or "kani" in txt_low,
        "has_kozlarz": "leccinum" in tags_low or any(w in txt_low for w in ("koźlarz", "kozlarz", "kozaki", "kozak")),
        "has_opienka": "armillaria" in tags_low or "opieńk" in txt_low or "opienk" in txt_low,
        "has_rydz": "lactarius_deliciosus" in tags_low or "lactarius_deterrimus" in tags_low or "rydz" in txt_low,
    }


def parse_single_grzyby_html(content: str, week_code: str, voiv: str = "DS") -> list[dict[str, Any]]:
    """Parsuje pojedynczą stronę tygodniową archiwum `grzyby.pl` do rozszerzonego schematu v2."""
    canonical_base_url = f"https://www.grzyby.pl/wystepowanie/wystepowanie-{week_code}-{voiv}.htm"
    blocks = re.findall(
        r'id="(DG\d+)"(.*?)(?=<div class="w3-row-padding[^>]*doniesienie-blok"|<footer|$)',
        content,
        re.S,
    )
    records: list[dict[str, Any]] = []
    for report_id, block in blocks:
        gmap = re.search(r"maps/place/([0-9.-]+)\+([0-9.-]+)/[^>]*>(.*?)</a>", block, re.S)
        lat = float(gmap.group(1)) if gmap else None
        lon = float(gmap.group(2)) if gmap else None
        locality_label = re.sub(r"&nbsp;|\s+", " ", gmap.group(3)).strip() if gmap else ""

        place_m = re.search(r"historyczne_z_miejsca/(\d+)/", block)
        place_id = place_m.group(1) if place_m else ""

        hdate_m = re.search(r'w3-text-align-right">(\d+)\.([a-ząćęłńóśźż]+)\s+(\d{4})</div>', block)
        if hdate_m:
            day_s, mon_s, year_s = hdate_m.groups()
            harvest_date = f"{year_s}-{MONTHS_PL.get(mon_s, '01')}-{int(day_s):02d}"
        else:
            harvest_date = ""

        pdate_m = re.search(r"(?:&middot;\s*|>)\s*(\d{4})\.(\d+)\.(\d+)\s+(\d{2}:\d{2})", block)
        publication_date = f"{pdate_m.group(1)}-{int(pdate_m.group(2)):02d}-{int(pdate_m.group(3)):02d}" if pdate_m else ""

        desc_m = re.search(r'<span class="doniesienie-stanOpis">\(([0-9.]+)/h\)\s*(.*?)</span>', block, re.S)
        portal_rate = float(desc_m.group(1)) if desc_m else None
        desc_html = desc_m.group(2) if desc_m else ""
        latin_tags = re.findall(r"grzyby\.pl/gatunki/([A-Za-z0-9_-]+)\.htm", desc_html)
        desc_text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", desc_html)).strip()

        duration_h, total_pieces, pickers_count, worminess_pct = _extract_duration_pieces_pickers_worminess(
            report_id=report_id,
            desc_text=desc_text,
            portal_rate=portal_rate or 0.0,
        )
        dom_sp = _normalize_species(latin_tags=latin_tags, desc_text=desc_text, yield_rate=portal_rate or 0.0)
        sp_flags = extract_multi_species_flags(latin_tags, desc_text)

        records.append(
            {
                "report_id": report_id,
                "voivodeship_code": voiv,
                "source_url": f"{canonical_base_url}#{report_id}",
                "source_archive_week": week_code,
                "harvest_date": harvest_date,
                "publication_date": publication_date,
                "place_id": place_id,
                "location_raw": locality_label,
                "lat": lat,
                "lon": lon,
                "yield_pcs_per_h": portal_rate,
                "is_zero_harvest": bool(portal_rate == 0.0),
                "total_pieces": total_pieces,
                "harvest_duration_h": duration_h,
                "pickers_count": pickers_count,
                "worminess_pct": worminess_pct,
                "dominant_species": dom_sp,
                "species_latin_tags": ";".join(latin_tags),
                **sp_flags,
            }
        )
    return records


def download_missing_weeks(
    weeks: list[tuple[date, date, str]],
    voiv: str,
    session_cookie: str,
    delay_s: float = 2.5,
    max_weeks: int | None = None,
) -> dict[str, int]:
    """Pobiera z wyczuciem (rate-limit + cache) brakujące strony tygodniowe z `grzyby.pl`."""
    ctx = ssl.create_default_context()
    headers = {
        "User-Agent": "Mozilla/5.0 (Academic Mushroom Phenology Research; Polite Cache Fetcher)",
    }
    if session_cookie:
        headers["Cookie"] = (
            session_cookie if "=" in session_cookie else f"PHPSESSID={session_cookie}"
        )

    fetched = 0
    cached = 0
    skipped_404 = 0

    target_weeks = weeks[:max_weeks] if max_weeks else weeks
    for mon_d, _, week_code in target_weeks:
        out_file = HTML_CACHE_ROOT / voiv / str(mon_d.year) / f"wystepowanie-{week_code}-{voiv}.html"
        if out_file.exists() and out_file.stat().st_size > 500:
            cached += 1
            continue

        url = f"https://www.grzyby.pl/wystepowanie/wystepowanie-{week_code}-{voiv}.htm"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=20.0, context=ctx) as resp:
                html_bytes = resp.read()
                text = html_bytes.decode("utf-8", errors="replace")
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(text, encoding="utf-8")
                fetched += 1
                has_coords = "maps/place/" in text
                print(
                    f"  [POBRANO] {week_code} ({len(text)//1024} KB, współrzędne zalogowanego: {'TAK' if has_coords else 'NIE'})"
                )
        except urllib.error.HTTPError as http_err:
            if http_err.code == 404:
                skipped_404 += 1
                print(f"  [BRAK TYGODNIA 404] {week_code}")
            else:
                print(f"  [BŁĄD HTTP {http_err.code}] {week_code}: {http_err}")
                break
        except Exception as err:
            print(f"  [BŁĄD SIECI] {week_code}: {err}")
            break

        time.sleep(max(1.0, float(delay_s)))

    return {"fetched": fetched, "cached": cached, "skipped_404": skipped_404}


def build_multiseason_reports_parquet(
    out_parquet: Path = DEFAULT_OUT_PARQUET,
    areas_geojson_path: Path = PROCESSED_DIR / "areas.geojson",
) -> pd.DataFrame:
    """
    Zbiera wszystkie dostępne lokalnie zrzuty HTML (z `data/raw/grzyby_html/**` oraz `data/raw/grzybobrania od *.html`)
    oraz snapshot `data/sample/reports_raw_518_ds.json`, deduplikuje po `report_id` i zapisuje `reports_multiseason.parquet`.
    """
    all_records: list[dict[str, Any]] = []

    # 1. Istniejący zwalidowany snapshot z sezonu 2025 (518 rekordów)
    snap_path = SAMPLE_DIR / "reports_raw_518_ds.json"
    if snap_path.exists():
        snap_rows = json.loads(snap_path.read_text(encoding="utf-8"))
        for r in snap_rows:
            tags = [t for t in str(r.get("species_latin_tags") or "").split(";") if t]
            sp_flags = extract_multi_species_flags(tags, str(r.get("dominant_species") or ""))
            rate = r.get("portal_yield_pcs_per_h")
            all_records.append(
                {
                    "report_id": str(r["report_id"]),
                    "voivodeship_code": "DS",
                    "source_url": str(r.get("source_url") or ""),
                    "source_archive_week": str(r.get("source_archive_week") or ""),
                    "harvest_date": str(r.get("harvest_date") or ""),
                    "publication_date": str(r.get("publication_date") or ""),
                    "place_id": str(r.get("place_id") or ""),
                    "location_raw": str(r.get("location_raw") or ""),
                    "lat": r.get("lat"),
                    "lon": r.get("lon"),
                    "yield_pcs_per_h": float(rate) if rate is not None else None,
                    "is_zero_harvest": bool(rate == 0.0),
                    "total_pieces": r.get("total_pieces"),
                    "harvest_duration_h": r.get("harvest_duration_h"),
                    "pickers_count": r.get("pickers_count"),
                    "worminess_pct": r.get("worminess_pct"),
                    "dominant_species": r.get("dominant_species"),
                    "species_latin_tags": str(r.get("species_latin_tags") or ""),
                    **sp_flags,
                }
            )

    # 2. Nowe pobrane pliki HTML z data/raw/grzyby_html/ oraz data/raw/
    html_paths = sorted(HTML_CACHE_ROOT.rglob("*.html")) + sorted(RAW_DIR.glob("grzybobrania od *.html"))
    for hp in html_paths:
        m = re.search(r"(\d{8}-\d{8})(?:-([A-Z]{2}))?", hp.name)
        w_code = m.group(1) if m else "unknown"
        v_code = m.group(2) if (m and m.group(2)) else "DS"
        txt = hp.read_text(encoding="utf-8", errors="replace")
        all_records.extend(parse_single_grzyby_html(txt, week_code=w_code, voiv=v_code))

    # Deduplikacja po report_id (preferując rekordy posiadające współrzędne lat/lon)
    by_id: dict[str, dict[str, Any]] = {}
    for rec in all_records:
        rid = rec["report_id"]
        if rid not in by_id or (by_id[rid].get("lat") is None and rec.get("lat") is not None):
            by_id[rid] = rec

    df = pd.DataFrame(list(by_id.values()))
    if df.empty:
        return df

    df = df[df["harvest_date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")].copy()
    df = df[df["yield_pcs_per_h"].notna() & (df["yield_pcs_per_h"] >= 0.0)].copy()

    # Przypisanie przestrzenne do powiatu dla rekordów posiadających współrzędne
    has_coords = df["lat"].notna() & df["lon"].notna()
    df["area_id"] = None
    df["region_name"] = None
    if has_coords.any() and areas_geojson_path.exists():
        areas_gdf = gpd.read_file(areas_geojson_path).to_crs("EPSG:2180")
        sub = df[has_coords].drop(columns=["area_id", "region_name"], errors="ignore").copy()
        pts_gdf = gpd.GeoDataFrame(
            sub,
            geometry=[Point(float(lo), float(la)) for la, lo in zip(sub["lat"], sub["lon"])],
            crs="EPSG:4326",
        ).to_crs("EPSG:2180")
        joined = gpd.sjoin(pts_gdf, areas_gdf[["area_id", "area_name", "geometry"]], how="left", predicate="within")
        joined = joined[~joined.index.duplicated(keep="first")]
        df.loc[joined.index, "area_id"] = joined["area_id"].values
        df.loc[joined.index, "region_name"] = joined["area_name"].values

    df.sort_values(["harvest_date", "report_id"], inplace=True)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    return df


def main() -> int:
    _load_dotenv_if_present()
    parser = argparse.ArgumentParser(description="Wieloletni pobieracz i parser raportów grzyby.pl")
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    parser.add_argument("--months", nargs=2, type=int, default=[4, 12], metavar=("START_M", "END_M"))
    parser.add_argument("--voiv", type=str, default="DS", help="Kod województwa na grzyby.pl (np. DS)")
    parser.add_argument("--delay-seconds", type=float, default=2.5)
    parser.add_argument("--max-weeks", type=int, default=None)
    parser.add_argument("--parse-only", action="store_true", help="Tylko sparsuj już posiadane pliki lokalne")
    args = parser.parse_args()

    if not args.parse_only:
        cookie = get_app_setting("GRZYBY_SESSION_COOKIE", "")
        if not cookie:
            print(
                "[UWAGA] Brak zmiennej GRZYBY_SESSION_COOKIE w pliku .env!\n"
                "Portal grzyby.pl wyświetla dokładne współrzędne miejscowości (maps/place/lat+lon) wyłącznie\n"
                "zalogowanym użytkownikom. Wklej swoje ciasteczko sesji po zalogowaniu w przeglądarce do pliku `.env`:\n"
                "    GRZYBY_SESSION_COOKIE=PHPSESSID=twoj_identyfikator_sesji\n"
                "a następnie uruchom ten skrypt ponownie. Przechodzę do parsowania już posiadanych lokalnie danych..."
            )
        else:
            weeks = generate_archive_weeks(args.years, args.months[0], args.months[1])
            print(f"Zaplanowano sprawdzenie {len(weeks)} tygodni archiwum dla woj. {args.voiv} ({args.years})...")
            stats = download_missing_weeks(
                weeks=weeks,
                voiv=args.voiv,
                session_cookie=cookie,
                delay_s=args.delay_seconds,
                max_weeks=args.max_weeks,
            )
            print(f"Podsumowanie pobierania: {stats}")

    df = build_multiseason_reports_parquet()
    print(
        f"Zapisano zbiór wieloletni: {DEFAULT_OUT_PARQUET} "
        f"(rekordy: {len(df)}, z przypisanym powiatem: {int(df['area_id'].notna().sum())}, "
        f"zakres dat: {df['harvest_date'].min()} .. {df['harvest_date'].max()})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
