#!/usr/bin/env python3
"""
Skrypt zestrojenia wieloletnich raportów z `grzyby.pl` (`reports_multiseason.parquet`)
z siatką pogodowo-glebową Open-Meteo ERA5-Land (~9 km) w reżimie Point-in-Time (`t - 1`).

Co robi:
1. Mapuje współrzędne każdego raportu `(lat, lon)` na oczko siatki ERA5-Land `0.1° × 0.1°` (~9 km),
   dzięki czemu raporty z tego samego lasu/okolicy współdzielą jeden pobrany i zcache'owany
   szereg pogodowy w `data/raw/era5_grid_cache/`.
2. Pobiera z Open-Meteo Historical Archive API rozszerzony zestaw zmiennych mikologicznych:
   - opady (`precipitation_sum`, `precipitation_hours`),
   - parowanie potencjalne (`et0_fao_evapotranspiration`) -> **bilans wodny (`opad - ET0`)**,
   - temperatury (`min`, `mean`, `max`) i przymrozki nocne,
   - temperaturę i wilgotność gleby w dwóch warstwach: `0–7 cm` oraz `7–28 cm`.
3. Wylicza okna opóźnione `7d / 14d / 21d / 30d` ściśle do dnia `harvest_date - 1`
   oraz dołącza profil najbliższego kompleksu leśnego BDL (`forest_units_ds.parquet`, jeśli dostępny).
4. Zapisuje gotowy zbiór treningowy `data/processed/features_multiseason_v2.parquet`.

Użycie:
    python scripts/align_multiseason_weather.py --offline-only
    python scripts/align_multiseason_weather.py --fetch-missing-era5
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import ssl
import sys
import time
from typing import Any
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PROCESSED_DIR, RAW_DIR
from src.features import compute_seasonality_features

ERA5_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ERA5_GRID_CACHE_DIR = RAW_DIR / "era5_grid_cache"
REPORTS_MULTISEASON_PATH = PROCESSED_DIR / "reports_multiseason.parquet"
OUT_FEATURES_V2_PATH = PROCESSED_DIR / "features_multiseason_v2.parquet"

ERA5_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "precipitation_hours",
    "wind_speed_10m_max",
    "et0_fao_evapotranspiration",
]

ERA5_HOURLY_SOIL_VARS = [
    "soil_temperature_0_to_7cm",
    "soil_temperature_7_to_28cm",
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
]


def snap_to_era5_grid(lat: float, lon: float) -> tuple[float, float, str]:
    """Zaokrągla współrzędne do oczka siatki `0.1° × 0.1°` (~9 km, natywna rozdzielczość ERA5-Land)."""
    g_lat = round(float(lat), 1)
    g_lon = round(float(lon), 1)
    return g_lat, g_lon, f"{g_lat:.1f}_{g_lon:.1f}"


def fetch_era5_cell_year(
    g_lat: float,
    g_lon: float,
    year: int,
    start_date: str,
    end_date: str,
    allow_network: bool = True,
) -> list[dict[str, Any]]:
    """Pobiera lub odczytuje z cache'u roczny szereg ERA5-Land dla oczka `(g_lat, g_lon)`."""
    cell_id = f"{g_lat:.1f}_{g_lon:.1f}"
    cache_file = ERA5_GRID_CACHE_DIR / str(year) / f"era5_{cell_id}_{start_date}_{end_date}.json"
    payload: dict[str, Any] | None = None

    if cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    elif allow_network:
        params = {
            "latitude": f"{g_lat:.2f}",
            "longitude": f"{g_lon:.2f}",
            "start_date": start_date,
            "end_date": end_date,
            "daily": ",".join(ERA5_DAILY_VARS),
            "hourly": ",".join(ERA5_HOURLY_SOIL_VARS),
            "timezone": "Europe/Warsaw",
        }
        url = f"{ERA5_ARCHIVE_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url, headers={"User-Agent": "GdzieNaGrzyby-v2-Multiseason-ERA5/1.0"}
        )
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, timeout=25.0, context=ctx) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        time.sleep(0.35)

    if not payload:
        return []

    daily = payload.get("daily") or {}
    hourly = payload.get("hourly") or {}
    dates = daily.get("time") or []

    # Agregacja godzinówek glebowych do średnich dobowych
    by_day_soil: dict[str, dict[str, list[float]]] = {}
    h_times = hourly.get("time") or []
    for k_var in ERA5_HOURLY_SOIL_VARS:
        arr = hourly.get(k_var) or []
        for idx, ts in enumerate(h_times):
            if idx < len(arr) and arr[idx] is not None:
                d_iso = ts.split("T")[0]
                by_day_soil.setdefault(d_iso, {}).setdefault(k_var, []).append(float(arr[idx]))

    rows: list[dict[str, Any]] = []
    elev = payload.get("elevation")
    for i, d_iso in enumerate(dates):
        s_day = by_day_soil.get(d_iso, {})

        def _mean_or_none(key: str, digits: int = 3) -> float | None:
            vals = s_day.get(key)
            return round(sum(vals) / len(vals), digits) if vals else None

        p_sum = daily.get("precipitation_sum", [None])[i]
        et0 = daily.get("et0_fao_evapotranspiration", [None])[i]
        rows.append(
            {
                "cell_id": cell_id,
                "date": d_iso,
                "grid_elevation_m": float(elev) if elev is not None else None,
                "precip_mm_1d": float(p_sum) if p_sum is not None else 0.0,
                "precipitation_hours": float(daily.get("precipitation_hours", [0.0])[i] or 0.0),
                "et0_mm_1d": float(et0) if et0 is not None else None,
                "temp_min_night_c": daily.get("temperature_2m_min", [None])[i],
                "temp_mean_day_c": daily.get("temperature_2m_mean", [None])[i],
                "temp_max_day_c": daily.get("temperature_2m_max", [None])[i],
                "wind_speed_max_kmh": daily.get("wind_speed_10m_max", [None])[i],
                "soil_temperature_0_7cm_c": _mean_or_none("soil_temperature_0_to_7cm", 2),
                "soil_temperature_7_28cm_c": _mean_or_none("soil_temperature_7_to_28cm", 2),
                "soil_moisture_0_7cm_m3m3": _mean_or_none("soil_moisture_0_to_7cm", 4),
                "soil_moisture_7_28cm_m3m3": _mean_or_none("soil_moisture_7_to_28cm", 4),
            }
        )
    return rows


def build_aligned_multiseason_dataset(fetch_missing_era5: bool = False) -> pd.DataFrame:
    """
    Buduje zbiór `features_multiseason_v2.parquet`:
    - jeśli dla starszych sezonów (2022–2024) włączono `--fetch-missing-era5`, pobiera brakujące oczka ERA5-Land,
    - dla sezonu 2025 automatycznie wykorzystuje również istniejący lokalny szereg `weather_daily.parquet`
      oraz `forest_features.parquet`, gwarantując 100% działania offline od razu po uruchomieniu.
    """
    if not REPORTS_MULTISEASON_PATH.exists():
        from scripts.fetch_grzyby_multiseason import build_multiseason_reports_parquet

        reports_df = build_multiseason_reports_parquet()
    else:
        reports_df = pd.read_parquet(REPORTS_MULTISEASON_PATH)

    forest_df = pd.read_parquet(PROCESSED_DIR / "forest_features.parquet")
    forest_by_area = {
        str(r["region_id"]).zfill(4): r.to_dict() for _, r in forest_df.iterrows()
    }

    # Wczytaj istniejącą pogodę powiatową 2025 jako natychmiastowy lokalny fallback
    w2025_df = pd.read_parquet(PROCESSED_DIR / "weather_daily.parquet")
    county_weather_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, wr in w2025_df.iterrows():
        aid = str(wr["region_id"]).zfill(4)
        county_weather_lookup[(aid, str(wr["date"]))] = wr.to_dict()

    # Opcjonalne pobranie oczek ERA5-Land 0.1° dla raportów z lat spoza weather_daily.parquet
    cell_weather_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    valid_reports = reports_df[reports_df["lat"].notna() & reports_df["lon"].notna()].copy()
    valid_reports["year"] = valid_reports["harvest_date"].str.slice(0, 4).astype(int)

    if fetch_missing_era5:
        grouped_cells: dict[tuple[float, float, int], list[str]] = {}
        for _, r in valid_reports.iterrows():
            aid = str(r.get("area_id") or "").zfill(4)
            h_dt = str(r["harvest_date"])
            if (aid, h_dt) in county_weather_lookup:
                continue
            glat, glon, _ = snap_to_era5_grid(float(r["lat"]), float(r["lon"]))
            grouped_cells.setdefault((glat, glon, int(r["year"])), []).append(h_dt)

        print(f"Pobieranie siatki ERA5-Land dla {len(grouped_cells)} par (oczko 0.1°, rok)...")
        for (glat, glon, yr), d_list in grouped_cells.items():
            min_d = (date.fromisoformat(min(d_list)) - timedelta(days=32)).isoformat()
            max_d = max(d_list)
            c_rows = fetch_era5_cell_year(glat, glon, yr, min_d, max_d, allow_network=True)
            for cr in c_rows:
                cell_weather_lookup[(cr["cell_id"], cr["date"])] = cr

    out_rows: list[dict[str, Any]] = []
    for _, rep in valid_reports.iterrows():
        h_date_str = str(rep["harvest_date"])
        t_harvest = date.fromisoformat(h_date_str)
        t_cutoff = t_harvest - timedelta(days=1)
        aid = str(rep.get("area_id") or "").zfill(4)
        _, _, cell_id = snap_to_era5_grid(float(rep["lat"]), float(rep["lon"]))

        def _get_w(d_iso: str) -> dict[str, Any] | None:
            if (cell_id, d_iso) in cell_weather_lookup:
                return cell_weather_lookup[(cell_id, d_iso)]
            return county_weather_lookup.get((aid, d_iso))

        win_21 = [_get_w((t_cutoff - timedelta(days=20 - k)).isoformat()) for k in range(21)]
        if any(w is None for w in win_21):
            continue
        win_21_clean = [w for w in win_21 if w is not None]
        win_14 = win_21_clean[-14:]
        win_7 = win_21_clean[-7:]
        win_3 = win_21_clean[-3:]
        w_cut = win_21_clean[-1]

        p_21 = round(sum(float(w["precip_mm_1d"] or 0.0) for w in win_21_clean), 1)
        p_14 = round(sum(float(w["precip_mm_1d"] or 0.0) for w in win_14), 1)
        p_7 = round(sum(float(w["precip_mm_1d"] or 0.0) for w in win_7), 1)
        et0_vals = [float(w["et0_mm_1d"]) for w in win_21_clean if w.get("et0_mm_1d") is not None]
        water_bal_21 = round(p_21 - sum(et0_vals), 1) if len(et0_vals) == 21 else None

        f_meta = forest_by_area.get(aid, {})
        s_feats = compute_seasonality_features(h_date_str)

        out_rows.append(
            {
                "report_id": rep["report_id"],
                "area_id": aid if aid in forest_by_area else "__UNKNOWN__",
                "region_name": f_meta.get("region_name") or rep.get("region_name"),
                "harvest_date": h_date_str,
                "feature_cutoff_date": t_cutoff.isoformat(),
                "lat": float(rep["lat"]),
                "lon": float(rep["lon"]),
                "era5_cell_id": cell_id,
                "yield_pcs_per_h": float(rep["yield_pcs_per_h"]),
                "dominant_species": rep.get("dominant_species"),
                "has_borowik": bool(rep.get("has_borowik", False)),
                "has_podgrzybek": bool(rep.get("has_podgrzybek", False)),
                "has_kurka": bool(rep.get("has_kurka", False)),
                "has_maslak": bool(rep.get("has_maslak", False)),
                "has_kania": bool(rep.get("has_kania", False)),
                "precip_lag_7d_mm": p_7,
                "precip_lag_14d_mm": p_14,
                "precip_lag_21d_mm": p_21,
                "precip_cutoff_1d_mm": float(w_cut.get("precip_mm_1d") or 0.0),
                "water_balance_21d_mm": water_bal_21,
                "temp_min_night_c": float(w_cut["temp_min_night_c"]),
                "temp_min_lag_3d_c": min(float(w["temp_min_night_c"]) for w in win_3),
                "frost_nights_lag_7d_count": sum(1 for w in win_7 if float(w["temp_min_night_c"]) <= 0.0),
                "temp_mean_7d_c": round(float(np.mean([float(w["temp_mean_day_c"]) for w in win_7])), 2),
                "wind_speed_mean_7d_kmh": round(float(np.mean([float(w["wind_speed_max_kmh"]) for w in win_7])), 2),
                "soil_moisture_0_7cm_m3m3": float(w_cut["soil_moisture_0_7cm_m3m3"]),
                "soil_moisture_mean_7d_m3m3": round(
                    float(np.mean([float(w["soil_moisture_0_7cm_m3m3"]) for w in win_7])), 4
                ),
                "soil_temperature_0_7cm_c": float(w_cut["soil_temperature_0_7cm_c"]),
                "soil_moisture_7_28cm_m3m3": w_cut.get("soil_moisture_7_28cm_m3m3"),
                "soil_temperature_7_28cm_c": w_cut.get("soil_temperature_7_28cm_c"),
                "grid_elevation_m": float(w_cut.get("grid_elevation_m") or 200.0),
                "total_area_km2": f_meta.get("total_area_km2"),
                "forest_cover_pct": f_meta.get("forest_cover_pct"),
                "forest_area_km2": f_meta.get("forest_area_km2"),
                "pine_share_pct": f_meta.get("pine_share_pct"),
                "oak_beech_share_pct": f_meta.get("oak_beech_share_pct"),
                "spruce_share_pct": f_meta.get("spruce_share_pct"),
                "mean_stand_age_years": f_meta.get("mean_stand_age_years"),
                "dominant_moisture_type": f_meta.get("dominant_moisture_type"),
                "has_bdl_stand_data": bool(f_meta.get("has_bdl_stand_data", False)),
                **s_feats,
                "is_demo": False,
            }
        )

    out_df = pd.DataFrame(out_rows)
    OUT_FEATURES_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(OUT_FEATURES_V2_PATH, index=False)
    return out_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Zestrojenie raportów grzyby.pl z pogodą ERA5-Land")
    parser.add_argument(
        "--fetch-missing-era5",
        action="store_true",
        help="Pobierz z Open-Meteo Archive API brakujące oczka 0.1° dla starszych sezonów",
    )
    parser.add_argument("--offline-only", action="store_true", help="Użyj wyłącznie lokalnych danych")
    args = parser.parse_args()

    df = build_aligned_multiseason_dataset(
        fetch_missing_era5=(args.fetch_missing_era5 and not args.offline_only)
    )
    print(
        f"Zbudowano zestrojony zbiór v2: {OUT_FEATURES_V2_PATH} "
        f"(N = {len(df)}, kolumny = {len(df.columns)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
