"""
Moduł pobierania bieżącej pogody i 7-dniowej prognozy z Open-Meteo Forecast API
oraz symulacji wysypu grzybów na dziś i do +7 dni w przód dla wszystkich 30 powiatów
regionu pilotażowego (woj. dolnośląskie, TERYT 02).

Kluczowe elementy:
1. Batchowe pobranie 1 zapytaniem HTTP z `https://api.open-meteo.com/v1/forecast`
   historii z ostatnich 35 dni (`past_days=35`) + 8 dni prognozy (`forecast_days=8`: dziś .. +7d)
   dla wszystkich 30 centroidów powiatów wraz z cache'em dyskowym (TTL = 1h) i bezpiecznym
   fallbackiem offline.
2. Adapter warstw glebowych 0–7 cm (ważona agregacja `0cm/6cm` dla temperatury oraz
   `0-1cm / 1-3cm / 3-9cm` dla wilgotności objętościowej gleby + ciągłość fizyczna na końcu
   horyzontu NWP), zapewniający 100% zgodność ze słownikiem `weather_lookup` z `src/features.py`.
3. Korekta sezonowo-termiczna (`compute_seasonal_thermal_guardrail`), zabezpieczająca model
   wytrenowany wyłącznie na jesieni przed fałszywym prognozowaniem wysypu grzybów zimą/w mrozie,
   z pełną transparentnością (zwraca zarówno wynik skorygowany, jak i surowy wynik ML).
4. Generator symulacji na wybrany dzień (`Dziś .. +7 dni` lub dowolny dzień z kalendarza),
   8-dniowej osi trendu dla powiatu użytkownika oraz zestawienia „jakie grzyby i gdzie w okolicy”.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import ssl
import time
from typing import Any
import urllib.parse
import urllib.request

import pandas as pd

from src.config import (
    PROCESSED_DIR,
    RAW_DIR,
    SPECIES_HABITAT_HINTS,
    SPECIES_LABELS,
)
from src.evaluation import classify_abundance
from src.features import index_weather_by_region_and_date
from src.geo_utils import haversine_km
from src.prediction_service import (
    generate_predictions_for_date,
    load_cached_inference_reference,
    load_precomputed_predictions_df,
)

FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "Europe/Warsaw"
LIVE_WEATHER_CACHE_PATH = RAW_DIR / "live_weather_cache" / "dolnyslask_live_forecast.json"
DEFAULT_CACHE_TTL_SECONDS = 3600  # 1 godzina

LIVE_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "wind_speed_10m_max",
]

LIVE_HOURLY_SOIL_VARS = [
    "soil_temperature_0cm",
    "soil_temperature_6cm",
    "soil_moisture_0_to_1cm",
    "soil_moisture_1_to_3cm",
    "soil_moisture_3_to_9cm",
]

MODELED_SPECIFIC_SPECIES: tuple[str, ...] = (
    "podgrzybek_brunatny",
    "borowik_szlachetny",
    "kurka",
    "maslak_zwyczajny",
    "kania",
)


def _load_areas_centroids(areas_geojson_path: Path | None = None) -> list[dict[str, Any]]:
    geo_path = areas_geojson_path or (PROCESSED_DIR / "areas.geojson")
    data = json.loads(geo_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for feat in data.get("features", []):
        props = feat.get("properties", {})
        aid = str(props.get("area_id") or props.get("region_id") or "").strip().zfill(4)
        items.append(
            {
                "area_id": aid,
                "area_name": str(props.get("area_name") or aid),
                "centroid_lat": float(props["centroid_lat"]),
                "centroid_lon": float(props["centroid_lon"]),
            }
        )
    items.sort(key=lambda x: x["area_id"])
    return items


def _parse_single_location_open_meteo(
    area_meta: dict[str, Any],
    loc_payload: dict[str, Any],
    today_iso: str,
) -> list[dict[str, Any]]:
    """
    Przetwarza odpowiedź Open-Meteo Forecast API dla pojedynczego powiatu na dobowe rekordy
    zgodne z `index_weather_by_region_and_date` w `src/features.py`.
    """
    daily = loc_payload.get("daily") or {}
    hourly = loc_payload.get("hourly") or {}

    dates: list[str] = daily.get("time") or []
    t_max_list = daily.get("temperature_2m_max") or []
    t_min_list = daily.get("temperature_2m_min") or []
    t_mean_list = daily.get("temperature_2m_mean") or []
    precip_list = daily.get("precipitation_sum") or []
    precip_h_list = daily.get("precipitation_hours") or []
    wind_list = daily.get("wind_speed_10m_max") or []

    h_times: list[str] = hourly.get("time") or []
    st_0 = hourly.get("soil_temperature_0cm") or []
    st_6 = hourly.get("soil_temperature_6cm") or []
    sm_0_1 = hourly.get("soil_moisture_0_to_1cm") or []
    sm_1_3 = hourly.get("soil_moisture_1_to_3cm") or []
    sm_3_9 = hourly.get("soil_moisture_3_to_9cm") or []

    soil_temp_by_day: dict[str, list[float]] = {}
    soil_moist_by_day: dict[str, list[float]] = {}

    for idx, ts in enumerate(h_times):
        d_iso = ts.split("T")[0]
        v_t0 = st_0[idx] if idx < len(st_0) else None
        v_t6 = st_6[idx] if idx < len(st_6) else None
        if v_t0 is not None and v_t6 is not None:
            t_soil = 0.35 * float(v_t0) + 0.65 * float(v_t6)
        elif v_t6 is not None:
            t_soil = float(v_t6)
        elif v_t0 is not None:
            t_soil = float(v_t0)
        else:
            t_soil = None
        if t_soil is not None:
            soil_temp_by_day.setdefault(d_iso, []).append(t_soil)

        m_parts: list[tuple[float, float]] = []
        v_m01 = sm_0_1[idx] if idx < len(sm_0_1) else None
        v_m13 = sm_1_3[idx] if idx < len(sm_1_3) else None
        v_m39 = sm_3_9[idx] if idx < len(sm_3_9) else None
        if v_m01 is not None:
            m_parts.append((1.0, float(v_m01)))
        if v_m13 is not None:
            m_parts.append((2.0, float(v_m13)))
        if v_m39 is not None:
            m_parts.append((4.0, float(v_m39)))
        if m_parts:
            w_sum = sum(w for w, _ in m_parts)
            m_val = sum(w * val for w, val in m_parts) / w_sum
            soil_moist_by_day.setdefault(d_iso, []).append(m_val)

    elevation = loc_payload.get("elevation")
    elev_f = float(elevation) if elevation is not None else 200.0

    rows: list[dict[str, Any]] = []
    prev_soil_t: float | None = None
    prev_soil_m: float | None = None

    for i, d_iso in enumerate(dates):
        t_max = float(t_max_list[i]) if i < len(t_max_list) and t_max_list[i] is not None else None
        t_min = float(t_min_list[i]) if i < len(t_min_list) and t_min_list[i] is not None else None
        t_mean_raw = t_mean_list[i] if i < len(t_mean_list) else None
        if t_mean_raw is not None:
            t_mean = float(t_mean_raw)
        elif t_max is not None and t_min is not None:
            t_mean = round(0.5 * (t_max + t_min), 1)
        else:
            t_mean = None

        p_mm = float(precip_list[i]) if i < len(precip_list) and precip_list[i] is not None else 0.0
        p_hrs_raw = precip_h_list[i] if i < len(precip_h_list) else None
        p_hrs = float(p_hrs_raw) if p_hrs_raw is not None else (round(min(24.0, p_mm * 1.5), 1) if p_mm > 0 else 0.0)
        w_max_raw = wind_list[i] if i < len(wind_list) else None
        w_max = float(w_max_raw) if w_max_raw is not None else 15.0

        st_vals = soil_temp_by_day.get(d_iso)
        if st_vals:
            s_temp = round(sum(st_vals) / len(st_vals), 2)
        elif prev_soil_t is not None and t_mean is not None:
            # Bezwładność cieplna płytkiej warstwy gleby na dalekim horyzoncie NWP (+6/+7d)
            s_temp = round(prev_soil_t + 0.35 * (t_mean - prev_soil_t), 2)
        elif t_mean is not None:
            s_temp = round(t_mean + 0.5, 2)
        else:
            s_temp = None

        sm_vals = soil_moist_by_day.get(d_iso)
        if sm_vals:
            s_moist = round(sum(sm_vals) / len(sm_vals), 4)
        elif prev_soil_m is not None:
            evap = 0.005 * max(0.0, (t_mean or 10.0) / 12.0)
            s_moist = round(min(0.48, max(0.06, prev_soil_m + 0.0045 * p_mm - evap)), 4)
        else:
            s_moist = 0.25

        if s_temp is not None:
            prev_soil_t = s_temp
        if s_moist is not None:
            prev_soil_m = s_moist

        rows.append(
            {
                "date": d_iso,
                "region_id": area_meta["area_id"],
                "area_id": area_meta["area_id"],
                "region_name": area_meta["area_name"],
                "precip_mm_1d": round(p_mm, 1),
                "precipitation_hours": round(p_hrs, 1),
                "temp_min_night_c": round(t_min, 1) if t_min is not None else None,
                "temp_mean_day_c": round(t_mean, 1) if t_mean is not None else None,
                "temp_max_day_c": round(t_max, 1) if t_max is not None else None,
                "wind_speed_max_kmh": round(w_max, 1),
                "soil_moisture_0_7cm_m3m3": s_moist,
                "soil_temperature_0_7cm_c": s_temp,
                "grid_elevation_m": round(elev_f, 1),
                "is_forecast": bool(d_iso >= today_iso),
            }
        )
    return rows


def fetch_live_and_forecast_weather(
    past_days: int = 35,
    forecast_days: int = 8,
    cache_path: Path = LIVE_WEATHER_CACHE_PATH,
    cache_ttl_s: int = DEFAULT_CACHE_TTL_SECONDS,
    force_refresh: bool = False,
    timeout_s: float = 5.0,
    areas_geojson_path: Path | None = None,
) -> dict[str, Any]:
    """
    Pobiera (lub odczytuje ze świeżego cache'u) bieżącą historię pogodową oraz 7-dniową prognozę
    dla wszystkich 30 powiatów Dolnego Śląska z Open-Meteo Forecast API.

    Zwraca słownik z kluczami:
    - `status`: `"LIVE_API"` | `"LIVE_CACHE"` | `"OFFLINE_STALE_CACHE"` | `"OFFLINE_ARCHIVE_FALLBACK"`
    - `fetched_at_utc`: znacznik czasu pobrania,
    - `today_date`: dzisiejsza data w strefie `Europe/Warsaw`,
    - `min_date`, `max_date`: zakres dat dostępny w pobranym szeregu,
    - `rows`: lista rekordów dziennych,
    - `weather_lookup`: słownik `(region_id, date) -> dict` zmergowany z archiwum 2025,
    - `forecast_dates_set`: zbiór dat będących prognozą meteorologiczną (`>= today_date`),
    - `error`: komunikat błędu sieci (jeśli wystąpił fallback).
    """
    today_iso = date.today().isoformat()
    areas = _load_areas_centroids(areas_geojson_path)
    _, archive_weather_lookup = load_cached_inference_reference()

    # 1. Sprawdź świeży cache dyskowy (jeśli ma mniej niż cache_ttl_s i obejmuje dzisiejszą datę)
    cached_payload: dict[str, Any] | None = None
    if cache_path.exists():
        try:
            cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached_payload = None

    if cached_payload and not force_refresh:
        fetched_ts = float(cached_payload.get("fetched_epoch") or 0.0)
        cached_today = str(cached_payload.get("today_date") or "")
        age_s = time.time() - fetched_ts
        if cached_today == today_iso and 0 <= age_s <= cache_ttl_s and cached_payload.get("rows"):
            rows = cached_payload["rows"]
            live_df = pd.DataFrame(rows)
            live_lookup = index_weather_by_region_and_date(live_df)
            merged_lookup = {**archive_weather_lookup, **live_lookup}
            f_dates = {r["date"] for r in rows if r.get("is_forecast")}
            return {
                "status": "LIVE_CACHE",
                "is_live": True,
                "fetched_at_utc": cached_payload.get("fetched_at_utc"),
                "today_date": today_iso,
                "min_date": str(live_df["date"].min()),
                "max_date": str(live_df["date"].max()),
                "rows": rows,
                "weather_lookup": merged_lookup,
                "forecast_dates_set": f_dates,
                "error": None,
            }

    # 2. Wykonaj jedno zapytanie batchowe dla 30 powiatów do Open-Meteo Forecast API
    lats_csv = ",".join(f"{a['centroid_lat']:.4f}" for a in areas)
    lons_csv = ",".join(f"{a['centroid_lon']:.4f}" for a in areas)
    params = {
        "latitude": lats_csv,
        "longitude": lons_csv,
        "past_days": str(int(past_days)),
        "forecast_days": str(int(forecast_days)),
        "daily": ",".join(LIVE_DAILY_VARS),
        "hourly": ",".join(LIVE_HOURLY_SOIL_VARS),
        "timezone": TIMEZONE,
    }
    url = f"{FORECAST_API_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (GdzieNaGrzyby-v2; Academic Forecast App)"},
    )
    ctx = ssl.create_default_context()

    try:
        with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
            api_data = json.loads(resp.read().decode("utf-8"))

        loc_list = api_data if isinstance(api_data, list) else [api_data]
        if len(loc_list) != len(areas):
            raise RuntimeError(
                f"Niezgodna liczba lokalizacji w odpowiedzi Open-Meteo ({len(loc_list)} != {len(areas)})."
            )

        all_rows: list[dict[str, Any]] = []
        for a_meta, loc_obj in zip(areas, loc_list):
            all_rows.extend(_parse_single_location_open_meteo(a_meta, loc_obj, today_iso=today_iso))

        fetched_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        save_obj = {
            "fetched_at_utc": fetched_utc,
            "fetched_epoch": time.time(),
            "today_date": today_iso,
            "rows": all_rows,
        }
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(save_obj, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

        live_df = pd.DataFrame(all_rows)
        live_lookup = index_weather_by_region_and_date(live_df)
        merged_lookup = {**archive_weather_lookup, **live_lookup}
        f_dates = {r["date"] for r in all_rows if r.get("is_forecast")}
        return {
            "status": "LIVE_API",
            "is_live": True,
            "fetched_at_utc": fetched_utc,
            "today_date": today_iso,
            "min_date": str(live_df["date"].min()),
            "max_date": str(live_df["date"].max()),
            "rows": all_rows,
            "weather_lookup": merged_lookup,
            "forecast_dates_set": f_dates,
            "error": None,
        }
    except Exception as err:
        # 3. Fallback do starszego cache'u live (jeśli istnieje) lub do archiwum 2025
        if cached_payload and cached_payload.get("rows"):
            rows = cached_payload["rows"]
            live_df = pd.DataFrame(rows)
            live_lookup = index_weather_by_region_and_date(live_df)
            merged_lookup = {**archive_weather_lookup, **live_lookup}
            f_dates = {r["date"] for r in rows if r.get("is_forecast")}
            return {
                "status": "OFFLINE_STALE_CACHE",
                "is_live": False,
                "fetched_at_utc": cached_payload.get("fetched_at_utc"),
                "today_date": str(cached_payload.get("today_date") or today_iso),
                "min_date": str(live_df["date"].min()),
                "max_date": str(live_df["date"].max()),
                "rows": rows,
                "weather_lookup": merged_lookup,
                "forecast_dates_set": f_dates,
                "error": str(err),
            }

        # Całkowity brak internetu i brak cache'u live -> użyj archiwum jesień 2025 (domyślnie 2025-10-19)
        arch_dates = sorted({d for (_, d) in archive_weather_lookup.keys()})
        return {
            "status": "OFFLINE_ARCHIVE_FALLBACK",
            "is_live": False,
            "fetched_at_utc": None,
            "today_date": "2025-10-19",
            "min_date": arch_dates[0] if arch_dates else "2025-08-01",
            "max_date": arch_dates[-1] if arch_dates else "2025-11-05",
            "rows": [],
            "weather_lookup": dict(archive_weather_lookup),
            "forecast_dates_set": set(),
            "error": str(err),
        }


def compute_seasonal_thermal_guardrail(
    target_date_str: str,
    soil_temp_c: float | None,
    temp_min_night_c: float | None,
    temp_min_lag_3d_c: float | None = None,
    frost_nights_7d: float | int | None = None,
) -> dict[str, Any]:
    """
    Oblicza biologiczno-sezonowy mnożnik bezpieczeństwa (`factor` w `[0.0, 1.0]`).

    Uzasadnienie:
    Model `rf_pipeline_v1.0` był trenowany wyłącznie na szczycie jesieni (`01.09–12.10.2025`)
    bez cech miesiąca i z wysoką wagą średniej historycznej powiatu (`~17 szt./h`).
    Zimą (XII–III) lub przy wyziębionej glebie (`< 5°C`) i serii przymrozków grzybnia gatunków
    mikoryzowych (borowik, podgrzybek, kurka, maślak) oraz kani wstrzymuje owocnikowanie.
    W sezonie letnio-jesiennym (VI–X) przy ciepłej glebie (`>= 8°C`) mnożnik wynosi `1.0`
    (czysty wynik modelu ML bez ingerencji).
    """
    dt = date.fromisoformat(target_date_str)
    month = dt.month

    if 6 <= month <= 10:
        cal_factor = 1.00
        season_label = "Główny sezon grzybowy (VI–X)"
    elif month in (5, 11):
        cal_factor = 0.68
        season_label = "Okres przejściowy sezonu (maj / listopad)"
    elif month == 4:
        cal_factor = 0.15
        season_label = "Wczesna wiosna (poza sezonem grzybów rurkowych)"
    else:
        cal_factor = 0.03
        season_label = "Spoczynek zimowy grzybni (XII–III)"

    frost_cnt = int(frost_nights_7d) if frost_nights_7d is not None and not pd.isna(frost_nights_7d) else 0
    st_val = float(soil_temp_c) if soil_temp_c is not None and not pd.isna(soil_temp_c) else 10.0
    tmin_3d = (
        float(temp_min_lag_3d_c)
        if temp_min_lag_3d_c is not None and not pd.isna(temp_min_lag_3d_c)
        else (float(temp_min_night_c) if temp_min_night_c is not None and not pd.isna(temp_min_night_c) else 8.0)
    )

    if st_val < 2.0 or tmin_3d <= -4.0 or frost_cnt >= 5:
        therm_factor = 0.08
        therm_note = f"zimna gleba ({st_val:.1f}°C) / silne przymrozki ({frost_cnt} nocy ≤ 0°C w 7d)"
    elif st_val < 5.0 or frost_cnt >= 3:
        therm_factor = 0.30
        therm_note = f"wychłodzona gleba ({st_val:.1f}°C) / przymrozki ({frost_cnt} dni)"
    elif st_val < 8.0 or frost_cnt >= 1:
        therm_factor = 0.72
        therm_note = f"umiarkowanie chłodna gleba ({st_val:.1f}°C)"
    else:
        therm_factor = 1.00
        therm_note = f"korzystna termika gleby ({st_val:.1f}°C, brak mrozu)"

    combined = round(cal_factor * therm_factor, 4)
    is_damped = combined < 0.99

    if combined <= 0.10:
        badge = "Poza sezonem / warunki zimowe"
    elif combined <= 0.55:
        badge = "Ograniczenie chłodem / porą roku"
    elif combined < 0.99:
        badge = "Lekkie schłodzenie"
    else:
        badge = "Pełna aktywność sezonu"

    return {
        "factor": combined,
        "calendar_factor": cal_factor,
        "thermal_factor": therm_factor,
        "is_damped": is_damped,
        "season_label": season_label,
        "thermal_note": therm_note,
        "status_badge": badge,
    }


def run_live_or_custom_forecast(
    target_date: str,
    origin_lat: float,
    origin_lon: float,
    radius_km: float,
    species_filter: str = "all",
    prediction_engine: str = "ML_MODEL",
    apply_seasonal_guardrail: bool = True,
    areas_by_id: dict[str, dict[str, Any]] | None = None,
    weather_bundle: dict[str, Any] | None = None,
    forest_lookup: dict[str, dict[str, Any]] | None = None,
    precomputed_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Wykonuje predykcję dla wszystkich 30 powiatów na wybrany dzień `target_date`
    (np. `Dziś`, `+1..+7 dni` na bazie aktualnej prognozy pogody lub dowolny dzień z archiwum),
    wzbogacając wynik o:
    - korektę sezonowo-termiczną (z zachowaniem surowego wyniku ML w `raw_model_yield_pcs_per_h`),
    - informację, ile dni z 21-dniowego okna pochodzi z prognozy pogody NWP (`forecast_days_in_window`),
    - bezpośrednie prognozy dla wszystkich 5 gatunków grzybów w każdym powiecie (`species_yields`).
    """
    w_bundle = weather_bundle or fetch_live_and_forecast_weather()
    w_lookup = w_bundle["weather_lookup"]
    forecast_dates_set: set[str] = w_bundle.get("forecast_dates_set") or set()

    if forest_lookup is None:
        forest_lookup, _ = load_cached_inference_reference()
    if precomputed_df is None:
        precomputed_df = load_precomputed_predictions_df()

    # Sprawdź, czy dzień odcięcia t-1 korzysta z prognozy pogody (wtedy liczymy zawsze na żywo)
    t_target = date.fromisoformat(target_date)
    t_cutoff = t_target - timedelta(days=1)
    window_21d_dates = [(t_cutoff - timedelta(days=20 - i)).isoformat() for i in range(21)]
    forecast_days_used = sum(1 for d in window_21d_dates if d in forecast_dates_set)
    uses_weather_forecast = forecast_days_used > 0 or (target_date in forecast_dates_set)

    is_v2_engine = prediction_engine == "ML_MODEL_V2"
    base_engine = "ML_MODEL" if is_v2_engine else prediction_engine

    pred_res = generate_predictions_for_date(
        target_date=target_date,
        horizon_days=1,
        species_filter=species_filter,
        prediction_engine=base_engine,
        areas_by_id=areas_by_id,
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        radius_km=radius_km,
        region_filter="ALL",
        precomputed_df=precomputed_df,
        force_live=(uses_weather_forecast or is_v2_engine),
        forest_lookup=forest_lookup,
        weather_lookup=w_lookup,
    )

    from src.model_pipeline import compute_species_habitat_multiplier
    from src.model_v2 import (
        MODEL_V2_REG_PATH,
        MODEL_V2_VERSION,
        compute_v2_species_multiplier,
        score_dataframe_with_v2,
    )

    v2_by_area: dict[str, dict[str, Any]] = {}
    in_feats_by_area: dict[str, dict[str, Any]] = {}
    if is_v2_engine and MODEL_V2_REG_PATH.exists():
        from src.inference_features import build_prediction_inputs_batch
        from src.prediction_service import SUFFICIENT_HISTORY_STATUSES

        in_batch = build_prediction_inputs_batch(
            issued_at=t_cutoff.isoformat(),
            horizons=(1,),
            region_ids=None,
            forest_lookup=forest_lookup,
            weather_lookup=w_lookup,
        )
        suff_df = in_batch[in_batch["history_completeness"].isin(SUFFICIENT_HISTORY_STATUSES)].copy()
        if not suff_df.empty:
            v2_scores = score_dataframe_with_v2(suff_df, species_filter=species_filter)
            for (_, s_row), sc_item in zip(suff_df.iterrows(), v2_scores):
                s_aid = str(s_row["area_id"]).strip().zfill(4)
                v2_by_area[s_aid] = sc_item
                in_feats_by_area[s_aid] = s_row.to_dict()

    records: list[dict[str, Any]] = []
    records_by_area: dict[str, dict[str, Any]] = {}

    for rec in pred_res["records"]:
        r = dict(rec)
        aid = r["area_id"]
        if aid in in_feats_by_area:
            f_in = in_feats_by_area[aid]
            for extra_k in (
                "soil_moisture_mean_14d_m3m3",
                "soil_temp_mean_7d_c",
                "temp_mean_14d_c",
                "rainy_days_lag_14d_count",
            ):
                if f_in.get(extra_k) is not None and not pd.isna(f_in.get(extra_k)):
                    r[extra_k] = float(f_in[extra_k])
        if is_v2_engine and aid in v2_by_area:
            v2_sc = v2_by_area[aid]
            r["predicted_yield_pcs_per_h"] = v2_sc["predicted_yield_pcs_per_h"]
            r["base_predicted_yield_pcs_per_h"] = v2_sc["base_predicted_yield_pcs_per_h"]
            r["species_habitat_multiplier"] = v2_sc["species_habitat_multiplier"]
            r["species_ml_probabilities"] = v2_sc.get("species_ml_probabilities", {})
            r["abundance_class"] = v2_sc["abundance_class"]
            r["abundance_class_classifier"] = v2_sc["abundance_class_classifier"]
            r["habitat_match_note"] = v2_sc["habitat_match_note"]
            r["model_version"] = MODEL_V2_VERSION
            r["ml_yield_pcs_per_h"] = v2_sc["predicted_yield_pcs_per_h"]

        raw_yield = r.get("predicted_yield_pcs_per_h")
        base_all_yield = r.get("base_predicted_yield_pcs_per_h")
        r["raw_model_yield_pcs_per_h"] = raw_yield
        r["raw_abundance_class"] = r.get("abundance_class")
        r["forecast_weather_days_in_21d"] = forecast_days_used

        # Pobierz także prognozowany opad i temp. z samego dnia docelowego oraz przymrozki 3d/7d
        day_w = w_lookup.get((aid, target_date), {})
        r["target_day_precip_mm"] = day_w.get("precip_mm_1d")
        r["target_day_temp_min_c"] = day_w.get("temp_min_night_c")
        r["target_day_temp_max_c"] = day_w.get("temp_max_day_c")

        tmins_7d = [
            w_lookup[(aid, (t_cutoff - timedelta(days=k)).isoformat())]["temp_min_night_c"]
            for k in range(7)
            if (aid, (t_cutoff - timedelta(days=k)).isoformat()) in w_lookup
            and w_lookup[(aid, (t_cutoff - timedelta(days=k)).isoformat())].get("temp_min_night_c") is not None
        ]
        tmins_3d = [
            w_lookup[(aid, (t_cutoff - timedelta(days=k)).isoformat())]["temp_min_night_c"]
            for k in range(3)
            if (aid, (t_cutoff - timedelta(days=k)).isoformat()) in w_lookup
            and w_lookup[(aid, (t_cutoff - timedelta(days=k)).isoformat())].get("temp_min_night_c") is not None
        ]
        frost_7d_cnt = sum(1 for v in tmins_7d if float(v) <= 0.0) if tmins_7d else 0
        tmin_3d_val = min(float(v) for v in tmins_3d) if tmins_3d else None
        r["frost_nights_lag_7d_count"] = frost_7d_cnt
        r["temp_min_lag_3d_c"] = round(tmin_3d_val, 1) if tmin_3d_val is not None else None

        if r.get("is_available") and raw_yield is not None and base_all_yield is not None:
            guard = compute_seasonal_thermal_guardrail(
                target_date_str=target_date,
                soil_temp_c=r.get("soil_temperature_0_7cm_c"),
                temp_min_night_c=r.get("temp_min_night_c"),
                temp_min_lag_3d_c=tmin_3d_val,
                frost_nights_7d=frost_7d_cnt,
            )
            eff_factor = guard["factor"] if apply_seasonal_guardrail else 1.0
            adj_yield = round(max(0.0, float(raw_yield) * eff_factor), 2)
            adj_cls = str(classify_abundance(adj_yield))

            r["seasonal_guardrail_factor"] = eff_factor
            r["seasonal_guardrail_badge"] = guard["status_badge"]
            r["seasonal_guardrail_note"] = f"{guard['season_label']} — {guard['thermal_note']}"
            r["predicted_yield_pcs_per_h"] = adj_yield
            r["abundance_class"] = adj_cls
            if r.get("ml_yield_pcs_per_h") is not None:
                r["ml_yield_pcs_per_h"] = round(float(r["ml_yield_pcs_per_h"]) * eff_factor, 2)
            if r.get("rule_based_yield_pcs_per_h") is not None:
                r["rule_based_yield_pcs_per_h"] = round(
                    float(r["rule_based_yield_pcs_per_h"]) * eff_factor, 2
                )

            # Oblicz wydajność dla wszystkich 5 gatunków w tym powiecie
            sp_probs_area = r.get("species_ml_probabilities") or {}
            sp_map: dict[str, dict[str, Any]] = {}
            for sp_key in MODELED_SPECIFIC_SPECIES:
                if is_v2_engine:
                    mult_sp, note_sp = compute_v2_species_multiplier(
                        species_filter=sp_key,
                        target_date_str=target_date,
                        forest_cover_pct=r.get("forest_cover_pct"),
                        pine_share_pct=r.get("pine_share_pct"),
                        oak_beech_share_pct=r.get("oak_beech_share_pct"),
                        spruce_share_pct=r.get("spruce_share_pct"),
                        mean_stand_age_years=r.get("mean_stand_age_years"),
                        dominant_moisture_type=r.get("dominant_moisture_type"),
                        elevation_m=r.get("grid_elevation_m"),
                        soil_temp_c=r.get("soil_temperature_0_7cm_c"),
                        precip_7d_mm=r.get("precip_lag_7d_mm"),
                        ml_species_prob=sp_probs_area.get(sp_key),
                    )
                else:
                    mult_sp, note_sp = compute_species_habitat_multiplier(
                        species_filter=sp_key,
                        forest_cover_pct=r.get("forest_cover_pct"),
                        pine_share_pct=r.get("pine_share_pct"),
                        oak_beech_share_pct=r.get("oak_beech_share_pct"),
                        spruce_share_pct=r.get("spruce_share_pct"),
                        mean_stand_age_years=r.get("mean_stand_age_years"),
                    )
                sp_raw = round(max(0.0, float(base_all_yield) * mult_sp), 2)
                # Dla v2 mnożnik gatunkowy ma już własną fenologię miesięczną, więc stosujemy tylko bezpiecznik termiczny
                sp_guard = guard["thermal_factor"] if (is_v2_engine and apply_seasonal_guardrail) else eff_factor
                sp_adj = round(max(0.0, sp_raw * sp_guard), 2)
                sp_map[sp_key] = {
                    "species_key": sp_key,
                    "species_label": SPECIES_LABELS.get(sp_key, sp_key),
                    "yield_pcs_per_h": sp_adj,
                    "raw_yield_pcs_per_h": sp_raw,
                    "habitat_multiplier": mult_sp,
                    "abundance_class": str(classify_abundance(sp_adj)),
                    "habitat_hint": SPECIES_HABITAT_HINTS.get(sp_key, ""),
                    "habitat_note": note_sp,
                }
            r["species_breakdown"] = sp_map
        else:
            r["seasonal_guardrail_factor"] = None
            r["seasonal_guardrail_badge"] = "Brak danych"
            r["seasonal_guardrail_note"] = r.get("unavailable_reason") or "Brak 21d historii pogody"
            r["species_breakdown"] = {}

        records.append(r)
        records_by_area[aid] = r

    records.sort(
        key=lambda item: (
            item["in_radius"],
            item["is_available"],
            item["predicted_yield_pcs_per_h"] if item["predicted_yield_pcs_per_h"] is not None else -1.0,
            -item["distance_km"],
        ),
        reverse=True,
    )

    out = dict(pred_res)
    out["records"] = records
    out["records_by_area"] = records_by_area
    out["uses_weather_forecast"] = uses_weather_forecast
    out["forecast_weather_days_in_21d"] = forecast_days_used
    out["weather_source_status"] = w_bundle["status"]
    out["weather_fetched_at_utc"] = w_bundle.get("fetched_at_utc")
    out["apply_seasonal_guardrail"] = apply_seasonal_guardrail
    return out


def build_species_opportunities_in_radius(
    forecast_result: dict[str, Any],
    home_area_id: str,
) -> list[dict[str, Any]]:
    """
    Dla wybranego dnia prognozy podsumowuje, **jakie grzyby i gdzie w okolicy** mają najlepsze
    warunki: pokazuje szacunek dla powiatu użytkownika oraz najlepszy powiat w zadanym promieniu
    dla każdego z 5 modelowanych gatunków.
    """
    records = forecast_result.get("records") or []
    records_by_area = forecast_result.get("records_by_area") or {}
    home_rec = records_by_area.get(home_area_id, {})
    home_sp = home_rec.get("species_breakdown") or {}

    in_radius_avail = [
        r for r in records if r.get("in_radius") and r.get("is_available") and r.get("species_breakdown")
    ]

    summary: list[dict[str, Any]] = []
    for sp_key in MODELED_SPECIFIC_SPECIES:
        h_info = home_sp.get(sp_key, {})
        best_area_rec: dict[str, Any] | None = None
        best_sp_yield = -1.0
        for r in in_radius_avail:
            cand = r["species_breakdown"].get(sp_key)
            if cand and cand["yield_pcs_per_h"] > best_sp_yield:
                best_sp_yield = float(cand["yield_pcs_per_h"])
                best_area_rec = r

        summary.append(
            {
                "species_key": sp_key,
                "species_label": SPECIES_LABELS.get(sp_key, sp_key),
                "habitat_hint": SPECIES_HABITAT_HINTS.get(sp_key, ""),
                "home_yield_pcs_per_h": h_info.get("yield_pcs_per_h"),
                "home_raw_yield_pcs_per_h": h_info.get("raw_yield_pcs_per_h"),
                "home_multiplier": h_info.get("habitat_multiplier"),
                "home_class": h_info.get("abundance_class", "NIEDOSTEPNY"),
                "best_area_id": best_area_rec["area_id"] if best_area_rec else None,
                "best_area_name": best_area_rec["area_name"] if best_area_rec else "Brak w zasięgu",
                "best_area_distance_km": best_area_rec["distance_km"] if best_area_rec else None,
                "best_yield_pcs_per_h": round(best_sp_yield, 2) if best_area_rec else None,
                "best_class": (
                    best_area_rec["species_breakdown"][sp_key]["abundance_class"]
                    if best_area_rec
                    else "NIEDOSTEPNY"
                ),
            }
        )

    summary.sort(
        key=lambda s: (
            s["best_yield_pcs_per_h"] if s["best_yield_pcs_per_h"] is not None else -1.0,
            s["home_yield_pcs_per_h"] if s["home_yield_pcs_per_h"] is not None else -1.0,
        ),
        reverse=True,
    )
    return summary


def build_7day_area_simulation_timeline(
    area_id: str,
    start_date_str: str,
    days_ahead: int = 7,
    species_filter: str = "all",
    prediction_engine: str = "ML_MODEL",
    apply_seasonal_guardrail: bool = True,
    areas_by_id: dict[str, dict[str, Any]] | None = None,
    weather_bundle: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Generuje 8-dniową oś symulacji (`Dziś` + `1..7 dni w przód`) dla wybranego powiatu
    na bazie aktualnej prognozy pogody z Open-Meteo w jednym szybkim wywołaniu wektorowym.
    """
    import numpy as np

    from src.inference_features import _cast_prediction_dataframe_types, build_prediction_input_row
    from src.model_pipeline import compute_species_habitat_multiplier
    from src.model_v2 import MODEL_V2_REG_PATH, compute_v2_species_multiplier, load_v2_pipelines
    from src.prediction_service import (
        SUFFICIENT_HISTORY_STATUSES,
        compute_rule_based_suitability_yield,
        load_saved_model_pipelines,
    )

    _ = areas_by_id
    w_bundle = weather_bundle or fetch_live_and_forecast_weather()
    w_lookup = w_bundle["weather_lookup"]
    forecast_dates_set: set[str] = w_bundle.get("forecast_dates_set") or set()
    forest_lookup, _ = load_cached_inference_reference()
    is_v2 = prediction_engine == "ML_MODEL_V2" and MODEL_V2_REG_PATH.exists()
    reg_pipe, _ = load_v2_pipelines() if is_v2 else load_saved_model_pipelines()

    d0 = date.fromisoformat(start_date_str)
    aid = str(area_id).strip().zfill(4)
    weekday_pl = ["Pon", "Wt", "Śr", "Czw", "Pt", "Sob", "Ndz"]

    raw_rows: list[dict[str, Any]] = []
    for offset in range(int(days_ahead) + 1):
        d_cur = d0 + timedelta(days=offset)
        issued_iso = (d_cur - timedelta(days=1)).isoformat()
        raw_rows.append(
            build_prediction_input_row(
                region_id=aid,
                issued_at=issued_iso,
                horizon_days=1,
                forest_lookup=forest_lookup,
                weather_lookup=w_lookup,
            )
        )

    df_in = _cast_prediction_dataframe_types(pd.DataFrame(raw_rows))
    suff_mask = df_in["history_completeness"].isin(SUFFICIENT_HISTORY_STATUSES)
    ml_preds_by_idx: dict[int, float] = {}
    sp_prob_by_idx: dict[int, float] = {}
    if suff_mask.any():
        suff_df = df_in[suff_mask].copy()
        preds_arr = np.clip(reg_pipe.predict(suff_df), a_min=0.0, a_max=None)
        if is_v2:
            from src.model_v2 import predict_v2_species_probabilities_batch

            sp_batch = predict_v2_species_probabilities_batch(suff_df)
            sp_arr = sp_batch.get((species_filter or "all").strip().lower())
        else:
            sp_arr = None
        for pos, row_idx in enumerate(suff_df.index):
            ml_preds_by_idx[int(row_idx)] = float(preds_arr[pos])
            if sp_arr is not None:
                sp_prob_by_idx[int(row_idx)] = float(sp_arr[pos])

    timeline: list[dict[str, Any]] = []
    for idx, row in df_in.iterrows():
        offset = int(idx)
        d_cur = d0 + timedelta(days=offset)
        d_iso = d_cur.isoformat()
        t_cutoff = d_cur - timedelta(days=1)
        win_dates = [(t_cutoff - timedelta(days=20 - k)).isoformat() for k in range(21)]
        f_days = sum(1 for d in win_dates if d in forecast_dates_set)
        day_w = w_lookup.get((aid, d_iso), {})

        is_avail = int(idx) in ml_preds_by_idx
        raw_y: float | None = None
        adj_y: float | None = None
        ab_cls = "NIEDOSTEPNY"

        if is_avail:
            if prediction_engine in {"ML_MODEL", "ML_MODEL_V2"}:
                base_y = ml_preds_by_idx[int(idx)]
                if is_v2:
                    mult, _ = compute_v2_species_multiplier(
                        species_filter=species_filter,
                        target_date_str=d_iso,
                        forest_cover_pct=row.get("forest_cover_pct"),
                        pine_share_pct=row.get("pine_share_pct"),
                        oak_beech_share_pct=row.get("oak_beech_share_pct"),
                        spruce_share_pct=row.get("spruce_share_pct"),
                        mean_stand_age_years=row.get("mean_stand_age_years"),
                        dominant_moisture_type=row.get("dominant_moisture_type"),
                        elevation_m=row.get("grid_elevation_m"),
                        soil_temp_c=row.get("soil_temperature_0_7cm_c"),
                        precip_7d_mm=row.get("precip_lag_7d_mm"),
                        ml_species_prob=sp_prob_by_idx.get(int(idx)),
                    )
                else:
                    mult, _ = compute_species_habitat_multiplier(
                        species_filter=species_filter,
                        forest_cover_pct=row.get("forest_cover_pct"),
                        pine_share_pct=row.get("pine_share_pct"),
                        oak_beech_share_pct=row.get("oak_beech_share_pct"),
                        spruce_share_pct=row.get("spruce_share_pct"),
                        mean_stand_age_years=row.get("mean_stand_age_years"),
                    )
                raw_y = round(max(0.0, base_y * mult), 2)
            else:
                rule_r = compute_rule_based_suitability_yield(row, species_filter=species_filter)
                raw_y = rule_r.get("predicted_yield_pcs_per_h")

            if raw_y is not None:
                guard = compute_seasonal_thermal_guardrail(
                    target_date_str=d_iso,
                    soil_temp_c=row.get("soil_temperature_0_7cm_c"),
                    temp_min_night_c=row.get("temp_min_night_c"),
                    temp_min_lag_3d_c=row.get("temp_min_lag_3d_c"),
                    frost_nights_7d=row.get("frost_nights_lag_7d_count"),
                )
                eff = guard["factor"] if apply_seasonal_guardrail else 1.0
                adj_y = round(max(0.0, float(raw_y) * eff), 2)
                ab_cls = str(classify_abundance(adj_y))

        if offset == 0:
            rel_lbl = "Dziś"
        elif offset == 1:
            rel_lbl = "Jutro"
        else:
            rel_lbl = f"+{offset} dni"

        def _fval(v: Any) -> float | None:
            return None if v is None or pd.isna(v) else float(v)

        timeline.append(
            {
                "offset_days": offset,
                "date": d_iso,
                "short_date": d_cur.strftime("%d.%m"),
                "weekday": weekday_pl[d_cur.weekday()],
                "rel_label": rel_lbl,
                "label": f"{rel_lbl} ({weekday_pl[d_cur.weekday()]} {d_cur.strftime('%d.%m')})",
                "predicted_yield_pcs_per_h": adj_y,
                "raw_model_yield_pcs_per_h": raw_y,
                "abundance_class": ab_cls,
                "precip_21d_mm": _fval(row.get("precip_lag_21d_mm")),
                "day_precip_mm": _fval(day_w.get("precip_mm_1d")),
                "day_temp_min_c": _fval(day_w.get("temp_min_night_c")),
                "day_temp_max_c": _fval(day_w.get("temp_max_day_c")),
                "soil_temp_c": _fval(row.get("soil_temperature_0_7cm_c")),
                "soil_moisture_m3m3": _fval(row.get("soil_moisture_0_7cm_m3m3")),
                "forecast_days_in_window": f_days,
                "is_available": is_avail,
            }
        )
    return timeline


def build_weekly_regional_matrix_and_recommendations(
    start_date_str: str,
    origin_lat: float,
    origin_lon: float,
    radius_km: float,
    species_filter: str = "all",
    prediction_engine: str = "ML_MODEL",
    apply_seasonal_guardrail: bool = True,
    areas_by_id: dict[str, dict[str, Any]] | None = None,
    weather_bundle: dict[str, Any] | None = None,
    days_ahead: int = 7,
) -> dict[str, Any]:
    """
    Oblicza w jednym przebiegu wektorowym pełną macierz symulacji `(powiaty w zasięgu × 8 dni: Dziś..+7d)`
    i wyznacza:
    - `best_overall_trip`: najlepsze okienko wyjazdowe (dzień + powiat) w nadchodzącym tygodniu,
    - `best_weekend_trip`: najlepszą opcję na najbliższy weekend (Sobota / Niedziela),
    - `matrix_rows`: zestawienie dzień-po-dniu dla najlepszych powiatów w okolicy.
    """
    import numpy as np

    from src.inference_features import _cast_prediction_dataframe_types, build_prediction_input_row
    from src.model_pipeline import compute_species_habitat_multiplier
    from src.model_v2 import MODEL_V2_REG_PATH, compute_v2_species_multiplier, load_v2_pipelines
    from src.prediction_service import (
        SUFFICIENT_HISTORY_STATUSES,
        compute_rule_based_suitability_yield,
        load_saved_model_pipelines,
    )

    w_bundle = weather_bundle or fetch_live_and_forecast_weather()
    w_lookup = w_bundle["weather_lookup"]
    forest_lookup, _ = load_cached_inference_reference()
    is_v2_mat = prediction_engine == "ML_MODEL_V2" and MODEL_V2_REG_PATH.exists()
    reg_pipe, _ = load_v2_pipelines() if is_v2_mat else load_saved_model_pipelines()

    areas_list = _load_areas_centroids()
    in_radius_areas: list[dict[str, Any]] = []
    for a in areas_list:
        aid = a["area_id"]
        meta = (areas_by_id or {}).get(aid, a)
        c_lat = float(meta.get("centroid_lat", a["centroid_lat"]))
        c_lon = float(meta.get("centroid_lon", a["centroid_lon"]))
        dist = haversine_km(origin_lat, origin_lon, c_lat, c_lon)
        if dist <= float(radius_km):
            in_radius_areas.append(
                {
                    "area_id": aid,
                    "area_name": str(meta.get("area_name") or a["area_name"]),
                    "distance_km": dist,
                }
            )

    if not in_radius_areas:
        return {
            "in_radius_counties_count": 0,
            "best_overall_trip": None,
            "best_weekend_trip": None,
            "matrix_rows": [],
            "day_columns": [],
        }

    d0 = date.fromisoformat(start_date_str)
    weekday_pl = ["Pon", "Wt", "Śr", "Czw", "Pt", "Sob", "Ndz"]
    day_defs: list[dict[str, Any]] = []
    for off in range(int(days_ahead) + 1):
        d_cur = d0 + timedelta(days=off)
        rel = "Dziś" if off == 0 else ("Jutro" if off == 1 else f"+{off}d")
        col_lbl = f"{weekday_pl[d_cur.weekday()]} {d_cur.strftime('%d.%m')} ({rel})"
        day_defs.append(
            {
                "offset": off,
                "date": d_cur.isoformat(),
                "weekday": weekday_pl[d_cur.weekday()],
                "is_weekend": d_cur.weekday() in (5, 6),
                "col_label": col_lbl,
                "rel_label": rel,
            }
        )

    batch_inputs: list[dict[str, Any]] = []
    batch_meta: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for a_info in in_radius_areas:
        aid = a_info["area_id"]
        for d_info in day_defs:
            issued_iso = (date.fromisoformat(d_info["date"]) - timedelta(days=1)).isoformat()
            batch_inputs.append(
                build_prediction_input_row(
                    region_id=aid,
                    issued_at=issued_iso,
                    horizon_days=1,
                    forest_lookup=forest_lookup,
                    weather_lookup=w_lookup,
                )
            )
            batch_meta.append((a_info, d_info))

    df_all = _cast_prediction_dataframe_types(pd.DataFrame(batch_inputs))
    suff_mask = df_all["history_completeness"].isin(SUFFICIENT_HISTORY_STATUSES)
    ml_base_by_idx: dict[int, float] = {}
    mat_sp_prob_by_idx: dict[int, float] = {}
    if suff_mask.any():
        suff_df = df_all[suff_mask].copy()
        preds_arr = np.clip(reg_pipe.predict(suff_df), a_min=0.0, a_max=None)
        if is_v2_mat:
            from src.model_v2 import predict_v2_species_probabilities_batch

            sp_mat_batch = predict_v2_species_probabilities_batch(suff_df)
            sp_mat_arr = sp_mat_batch.get((species_filter or "all").strip().lower())
        else:
            sp_mat_arr = None
        for pos, r_idx in enumerate(suff_df.index):
            ml_base_by_idx[int(r_idx)] = float(preds_arr[pos])
            if sp_mat_arr is not None:
                mat_sp_prob_by_idx[int(r_idx)] = float(sp_mat_arr[pos])

    candidates: list[dict[str, Any]] = []
    matrix_by_area: dict[str, dict[str, Any]] = {
        a["area_id"]: {
            "Powiat": a["area_name"],
            "Odległość [km]": a["distance_km"],
            "_mean_yield": 0.0,
            "_valid_cnt": 0,
        }
        for a in in_radius_areas
    }

    for idx, row in df_all.iterrows():
        a_info, d_info = batch_meta[int(idx)]
        aid = a_info["area_id"]
        d_iso = d_info["date"]
        is_avail = int(idx) in ml_base_by_idx
        if not is_avail:
            matrix_by_area[aid][d_info["col_label"]] = None
            continue

        base_ml = ml_base_by_idx[int(idx)]
        if prediction_engine in {"ML_MODEL", "ML_MODEL_V2"}:
            if is_v2_mat:
                mult, _ = compute_v2_species_multiplier(
                    species_filter=species_filter,
                    target_date_str=d_iso,
                    forest_cover_pct=row.get("forest_cover_pct"),
                    pine_share_pct=row.get("pine_share_pct"),
                    oak_beech_share_pct=row.get("oak_beech_share_pct"),
                    spruce_share_pct=row.get("spruce_share_pct"),
                    mean_stand_age_years=row.get("mean_stand_age_years"),
                    dominant_moisture_type=row.get("dominant_moisture_type"),
                    elevation_m=row.get("grid_elevation_m"),
                    soil_temp_c=row.get("soil_temperature_0_7cm_c"),
                    precip_7d_mm=row.get("precip_lag_7d_mm"),
                    ml_species_prob=mat_sp_prob_by_idx.get(int(idx)),
                )
            else:
                mult, _ = compute_species_habitat_multiplier(
                    species_filter=species_filter,
                    forest_cover_pct=row.get("forest_cover_pct"),
                    pine_share_pct=row.get("pine_share_pct"),
                    oak_beech_share_pct=row.get("oak_beech_share_pct"),
                    spruce_share_pct=row.get("spruce_share_pct"),
                    mean_stand_age_years=row.get("mean_stand_age_years"),
                )
            raw_y = round(max(0.0, base_ml * mult), 2)
        else:
            rule_r = compute_rule_based_suitability_yield(row, species_filter=species_filter)
            raw_y = rule_r.get("predicted_yield_pcs_per_h") or 0.0

        guard = compute_seasonal_thermal_guardrail(
            target_date_str=d_iso,
            soil_temp_c=row.get("soil_temperature_0_7cm_c"),
            temp_min_night_c=row.get("temp_min_night_c"),
            temp_min_lag_3d_c=row.get("temp_min_lag_3d_c"),
            frost_nights_7d=row.get("frost_nights_lag_7d_count"),
        )
        eff = guard["factor"] if apply_seasonal_guardrail else 1.0
        adj_y = round(max(0.0, float(raw_y) * eff), 2)

        day_w = w_lookup.get((aid, d_iso), {})
        day_rain = float(day_w.get("precip_mm_1d") or 0.0)
        day_tmax = day_w.get("temp_max_day_c")
        day_tmin = day_w.get("temp_min_night_c")

        # Lekka kara za ulewę w sam dzień spaceru (>8 mm) i niewielki bonus za bliższy dojazd
        rain_comfort_penalty = min(3.0, max(0.0, (day_rain - 6.0) * 0.25))
        dist_penalty = float(a_info["distance_km"]) * 0.015
        trip_score = round(adj_y - rain_comfort_penalty - dist_penalty, 3)

        # Wyznacz top 2 gatunki dla tego powiatu i dnia
        sp_scores: list[tuple[float, str]] = []
        for sp_k in MODELED_SPECIFIC_SPECIES:
            m_sp, _ = compute_species_habitat_multiplier(
                species_filter=sp_k,
                forest_cover_pct=row.get("forest_cover_pct"),
                pine_share_pct=row.get("pine_share_pct"),
                oak_beech_share_pct=row.get("oak_beech_share_pct"),
                spruce_share_pct=row.get("spruce_share_pct"),
                mean_stand_age_years=row.get("mean_stand_age_years"),
            )
            sp_scores.append((round(base_ml * m_sp * eff, 2), SPECIES_LABELS.get(sp_k, sp_k)))
        sp_scores.sort(key=lambda x: x[0], reverse=True)
        top_species_names = [name for _, name in sp_scores[:2]]

        matrix_by_area[aid][d_info["col_label"]] = adj_y
        matrix_by_area[aid]["_mean_yield"] += adj_y
        matrix_by_area[aid]["_valid_cnt"] += 1

        candidates.append(
            {
                "area_id": aid,
                "area_name": a_info["area_name"],
                "distance_km": a_info["distance_km"],
                "date": d_iso,
                "offset_days": d_info["offset"],
                "weekday": d_info["weekday"],
                "rel_label": d_info["rel_label"],
                "col_label": d_info["col_label"],
                "is_weekend": d_info["is_weekend"],
                "predicted_yield_pcs_per_h": adj_y,
                "raw_model_yield_pcs_per_h": raw_y,
                "abundance_class": str(classify_abundance(adj_y)),
                "day_precip_mm": round(day_rain, 1),
                "day_temp_min_c": float(day_tmin) if day_tmin is not None else None,
                "day_temp_max_c": float(day_tmax) if day_tmax is not None else None,
                "top_species": top_species_names,
                "trip_score": trip_score,
            }
        )

    candidates.sort(key=lambda c: (c["trip_score"], c["predicted_yield_pcs_per_h"], -c["distance_km"]), reverse=True)
    weekend_candidates = [c for c in candidates if c["is_weekend"]]

    matrix_list: list[dict[str, Any]] = []
    for m_row in matrix_by_area.values():
        cnt = m_row.pop("_valid_cnt")
        tot = m_row.pop("_mean_yield")
        m_row["Średnia 8d [szt./h]"] = round(tot / cnt, 2) if cnt > 0 else None
        matrix_list.append(m_row)
    matrix_list.sort(
        key=lambda r: (r["Średnia 8d [szt./h]"] if r["Średnia 8d [szt./h]"] is not None else -1.0, -r["Odległość [km]"]),
        reverse=True,
    )

    return {
        "in_radius_counties_count": len(in_radius_areas),
        "best_overall_trip": candidates[0] if candidates else None,
        "best_weekend_trip": weekend_candidates[0] if weekend_candidates else None,
        "matrix_rows": matrix_list[:10],
        "day_columns": [d["col_label"] for d in day_defs],
    }
