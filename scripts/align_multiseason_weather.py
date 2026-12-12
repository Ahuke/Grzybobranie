#!/usr/bin/env python3
"""
Skrypt zestrojenia wieloletnich raportów z `grzyby.pl` (`reports_multiseason.parquet`)
z siatką pogodowo-glebową Open-Meteo ERA5-Land (`0.1° × 0.1°`, ~9 km) oraz fizycznymi
kompleksami leśnymi BDL (`forest_units_ds.parquet`) w ścisłym reżimie Point-in-Time (`t - 1`).

Co robi:
1. Filtruje zwalidowane raporty z Dolnego Śląska (`is_valid_for_training == True`) posiadające GPS `(lat, lon)`.
2. Mapuje każdy raport na:
   - oczko siatki ERA5-Land `0.1° × 0.1°` (~9 km),
   - najbliższy fizyczny kompleks leśny BDL (`forest_units_ds.parquet`, w promieniu do 8 km), skąd pobiera
     lokalny skład gatunkowy drzewostanu (`pine_share_pct`, `oak_beech_share_pct`, `spruce_share_pct`),
     wiek drzewostanu, typ wilgotnościowy siedliska oraz lokalną wysokość terenu DEM (`elevation_m`).
3. Grupuje potrzebne okna pogodowe `[harvest_date - 22 dni .. harvest_date]` w zwarte klastry czasowe
   (eliminując puste półrocza bez raportów i obniżając koszt zapytań Open-Meteo prawie 9-krotnie),
   pobiera je paczkami (batching wielopunktowy) z adaptacyjnym pacingiem poniżej limitu `600/min`
   i zapisuje w lokalnym cache'u `data/raw/era5_grid_cache/`.
4. Wylicza pełny zestaw 22 cech pogodowo-glebowych Point-in-Time (`compute_point_in_time_weather_features`
   do dnia `harvest_date - 1`, 100% zgodny z `features.parquet` i `src/inference_features.py`) + bilans wodny
   `opad - ET0` + cechy sezonowe + flagi 8 grup gatunków grzybów.
5. Zapisuje czysty zbiór rzeczywistych obserwacji `data/processed/features_multiseason_v2.parquet`.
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
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PROCESSED_DIR, RAW_DIR
from src.evaluation import classify_abundance
from src.features import compute_point_in_time_weather_features, compute_seasonality_features

ERA5_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ERA5_GRID_CACHE_DIR = RAW_DIR / "era5_grid_cache"
REPORTS_MULTISEASON_PATH = PROCESSED_DIR / "reports_multiseason.parquet"
FOREST_UNITS_PATH = PROCESSED_DIR / "forest_units_ds.parquet"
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
    "soil_moisture_0_to_7cm",
]


def snap_to_era5_grid(lat: float, lon: float) -> tuple[float, float, str]:
    """Zaokrągla współrzędne do oczka siatki `0.1° × 0.1°` (~9 km, natywna rozdzielczość ERA5-Land)."""
    g_lat = round(float(lat), 1)
    g_lon = round(float(lon), 1)
    return g_lat, g_lon, f"{g_lat:.1f}_{g_lon:.1f}"


def _parse_era5_payload_to_daily_rows(cell_id: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Konwertuje pojedynczy obiekt JSON z Open-Meteo Archive API na rekordy dobowe."""
    daily = payload.get("daily") or {}
    hourly = payload.get("hourly") or {}
    dates = daily.get("time") or []
    if not dates:
        return []

    by_day_soil: dict[str, dict[str, list[float]]] = {}
    h_times = hourly.get("time") or []
    for k_var in ERA5_HOURLY_SOIL_VARS:
        arr = hourly.get(k_var) or []
        for idx, ts in enumerate(h_times):
            if idx < len(arr) and arr[idx] is not None:
                d_iso = ts.split("T")[0]
                by_day_soil.setdefault(d_iso, {}).setdefault(k_var, []).append(float(arr[idx]))

    def _safe_idx(lst: list[Any], idx: int) -> float | None:
        if idx < len(lst) and lst[idx] is not None:
            return float(lst[idx])
        return None

    rows: list[dict[str, Any]] = []
    elev = payload.get("elevation")
    elev_val = float(elev) if elev is not None else 220.0

    for i, d_iso in enumerate(dates):
        s_day = by_day_soil.get(d_iso, {})
        st_vals = s_day.get("soil_temperature_0_to_7cm")
        sm_vals = s_day.get("soil_moisture_0_to_7cm")

        p_sum = _safe_idx(daily.get("precipitation_sum") or [], i)
        p_hrs = _safe_idx(daily.get("precipitation_hours") or [], i)
        et0 = _safe_idx(daily.get("et0_fao_evapotranspiration") or [], i)
        t_min = _safe_idx(daily.get("temperature_2m_min") or [], i)
        t_mean = _safe_idx(daily.get("temperature_2m_mean") or [], i)
        t_max = _safe_idx(daily.get("temperature_2m_max") or [], i)
        if t_mean is None and t_min is not None and t_max is not None:
            t_mean = round(0.5 * (t_min + t_max), 2)
        w_max = _safe_idx(daily.get("wind_speed_10m_max") or [], i)

        rows.append(
            {
                "region_id": cell_id,
                "cell_id": cell_id,
                "date": d_iso,
                "grid_elevation_m": elev_val,
                "precip_mm_1d": round(p_sum, 2) if p_sum is not None else None,
                "precipitation_hours": round(p_hrs, 1) if p_hrs is not None else (0.0 if p_sum == 0.0 else None),
                "et0_mm_1d": round(et0, 2) if et0 is not None else None,
                "temp_min_night_c": round(t_min, 2) if t_min is not None else None,
                "temp_mean_day_c": round(t_mean, 2) if t_mean is not None else None,
                "temp_max_day_c": round(t_max, 2) if t_max is not None else None,
                "wind_speed_max_kmh": round(w_max, 2) if w_max is not None else None,
                "soil_temperature_0_7cm_c": round(sum(st_vals) / len(st_vals), 2) if st_vals else None,
                "soil_moisture_0_7cm_m3m3": round(sum(sm_vals) / len(sm_vals), 4) if sm_vals else None,
            }
        )
    return rows


def _request_open_meteo_json(url: str, ctx: ssl.SSLContext, max_retries: int = 4) -> Any:
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "GdzieNaGrzyby-v2-Multiseason-ERA5/2.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=45.0, context=ctx) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code == 429 and attempt + 1 < max_retries:
                wait_s = 15.0 * (attempt + 1)
                print(f"  [RATE LIMIT 429] Open-Meteo Archive API -> czekam {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise
        except Exception:
            if attempt + 1 < max_retries:
                time.sleep(3.5 * (attempt + 1))
                continue
            raise
    return None


def _build_clustered_cell_intervals(
    valid_reports: pd.DataFrame,
    max_archive_date_iso: str,
) -> list[dict[str, Any]]:
    """
    Buduje zwarte przedziały `[start_date, end_date]` dla każdego oczka `0.1°`, łącząc bliskie raporty
    (odstęp <= 32 dni), ale nie pobierając pustych miesięcy zimowo-wiosennych.
    """
    max_arch_dt = date.fromisoformat(max_archive_date_iso)
    intervals: list[dict[str, Any]] = []

    by_cell: dict[str, tuple[float, float, list[date]]] = {}
    for _, r in valid_reports.iterrows():
        glat, glon, cid = snap_to_era5_grid(float(r["lat"]), float(r["lon"]))
        h_dt = date.fromisoformat(str(r["harvest_date"]))
        if h_dt > max_arch_dt:
            continue
        if cid not in by_cell:
            by_cell[cid] = (glat, glon, [])
        by_cell[cid][2].append(h_dt)

    for cid, (glat, glon, dt_list) in sorted(by_cell.items()):
        dts = sorted(set(dt_list))
        if not dts:
            continue
        cur_s = dts[0] - timedelta(days=22)
        cur_e = dts[0]
        for d in dts[1:]:
            req_s = d - timedelta(days=22)
            if req_s <= cur_e + timedelta(days=10):
                cur_e = max(cur_e, d)
            else:
                intervals.append(
                    {
                        "cell_id": cid,
                        "glat": glat,
                        "glon": glon,
                        "start_dt": cur_s,
                        "end_dt": cur_e,
                    }
                )
                cur_s = req_s
                cur_e = d
        intervals.append(
            {
                "cell_id": cid,
                "glat": glat,
                "glon": glon,
                "start_dt": cur_s,
                "end_dt": cur_e,
            }
        )
    return intervals


def load_and_fetch_clustered_era5(
    intervals: list[dict[str, Any]],
    allow_network: bool = True,
    max_batch_size: int = 6,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], float]]:
    """
    Wczytuje wszystkie posiadane pliki z `data/raw/era5_grid_cache/`, a dla brakujących przedziałów
    grupuje podobne czasowo klastry w paczki wielopunktowe i pobiera je z Open-Meteo Archive API
    z kontrolą tempa poniżej `600` ważonych wywołań na minutę.
    """
    ERA5_GRID_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cell_weather_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    et0_lookup: dict[tuple[str, str], float] = {}

    # 1. Wczytaj istniejący cache dyskowy
    cached_files = sorted(ERA5_GRID_CACHE_DIR.rglob("era5_*.json"))
    for cf in cached_files:
        # Format nazwy: era5_{lat}_{lon}_{start}_{end}.json lub era5_{lat}_{lon}_{yr}_{start}_{end}.json
        m_cid = cf.stem.split("_")
        if len(m_cid) < 4:
            continue
        cid = f"{m_cid[1]}_{m_cid[2]}"
        try:
            payload = json.loads(cf.read_text(encoding="utf-8"))
            for cr in _parse_era5_payload_to_daily_rows(cid, payload):
                key = (cr["cell_id"], cr["date"])
                cell_weather_lookup[key] = cr
                if cr.get("et0_mm_1d") is not None:
                    et0_lookup[key] = float(cr["et0_mm_1d"])
        except Exception:
            continue

    # 2. Sprawdź które przedziały mają jeszcze brakujące dni
    missing_intervals: list[dict[str, Any]] = []
    for iv in intervals:
        cid = iv["cell_id"]
        n_days = (iv["end_dt"] - iv["start_dt"]).days + 1
        all_present = all(
            (cid, (iv["start_dt"] + timedelta(days=k)).isoformat()) in cell_weather_lookup
            for k in range(n_days)
        )
        if not all_present:
            missing_intervals.append(iv)

    if not missing_intervals or not allow_network:
        return cell_weather_lookup, et0_lookup

    # 3. Pogrupuj brakujące przedziały o zbliżonych datach [start_dt, end_dt] w paczki po max_batch_size
    missing_intervals.sort(key=lambda x: (x["start_dt"].toordinal(), x["end_dt"].toordinal(), x["cell_id"]))
    batches: list[tuple[date, date, list[dict[str, Any]]]] = []
    for iv in missing_intervals:
        placed = False
        if batches:
            b_s, b_e, b_items = batches[-1]
            used_cids = {it["cell_id"] for it in b_items}
            new_s = min(b_s, iv["start_dt"])
            new_e = max(b_e, iv["end_dt"])
            extra_pad = (new_e - new_s).days - max((b_e - b_s).days, (iv["end_dt"] - iv["start_dt"]).days)
            if len(b_items) < max_batch_size and iv["cell_id"] not in used_cids and extra_pad <= 18:
                batches[-1] = (new_s, new_e, b_items + [iv])
                placed = True
        if not placed:
            batches.append((iv["start_dt"], iv["end_dt"], [iv]))

    tot_weight = sum(len(items) * max(1.0, ((b_e - b_s).days + 1) / 14.0) for b_s, b_e, items in batches)
    print(
        f"Pobieranie ERA5-Land 0.1° dla {len(missing_intervals)} przedziałów w {len(batches)} paczkach HTTP "
        f"(łączna waga API ~{tot_weight:.0f} << 10000 limitu dziennego)...",
        flush=True,
    )

    ctx = ssl.create_default_context()
    for idx_b, (b_s, b_e, b_items) in enumerate(batches, start=1):
        s_iso = b_s.isoformat()
        e_iso = b_e.isoformat()
        yr_folder = ERA5_GRID_CACHE_DIR / str(b_e.year)
        yr_folder.mkdir(parents=True, exist_ok=True)

        params = {
            "latitude": ",".join(f"{it['glat']:.2f}" for it in b_items),
            "longitude": ",".join(f"{it['glon']:.2f}" for it in b_items),
            "start_date": s_iso,
            "end_date": e_iso,
            "daily": ",".join(ERA5_DAILY_VARS),
            "hourly": ",".join(ERA5_HOURLY_SOIL_VARS),
            "timezone": "Europe/Warsaw",
        }
        url = f"{ERA5_ARCHIVE_URL}?{urllib.parse.urlencode(params)}"
        t0 = time.time()
        resp_json = _request_open_meteo_json(url, ctx=ctx)
        if resp_json is None:
            continue
        payload_list = resp_json if isinstance(resp_json, list) else [resp_json]
        for it, single_payload in zip(b_items, payload_list):
            cid = it["cell_id"]
            cf = yr_folder / f"era5_{cid}_{s_iso}_{e_iso}.json"
            cf.write_text(json.dumps(single_payload, ensure_ascii=False), encoding="utf-8")
            for cr in _parse_era5_payload_to_daily_rows(cid, single_payload):
                key = (cr["cell_id"], cr["date"])
                cell_weather_lookup[key] = cr
                if cr.get("et0_mm_1d") is not None:
                    et0_lookup[key] = float(cr["et0_mm_1d"])

        if idx_b % 15 == 0 or idx_b == len(batches):
            print(f"  [ERA5 POSTĘP] Paczka {idx_b}/{len(batches)} ({s_iso}..{e_iso}, oczka: {len(b_items)})", flush=True)

        # Adaptacyjny pacing poniżej limitu 600 ważonych zapytań/min (~520/min = ~8.6/s)
        batch_weight = len(b_items) * max(1.0, ((b_e - b_s).days + 1) / 14.0)
        elapsed = time.time() - t0
        target_slot_s = batch_weight / 8.6
        sleep_s = max(0.35, target_slot_s - elapsed)
        time.sleep(sleep_s)

    return cell_weather_lookup, et0_lookup


def _match_nearest_bdl_forest_units(
    reports_df: pd.DataFrame,
    forest_units_df: pd.DataFrame,
    max_dist_km: float = 8.0,
) -> dict[int, dict[str, Any]]:
    """
    Dla każdego raportu `(lat, lon)` znajduje najbliższy fizyczny kompleks leśny BDL
    (`forest_units_ds.parquet`) w promieniu `max_dist_km`.
    """
    if forest_units_df.empty or reports_df.empty:
        return {}

    fu_lats = forest_units_df["centroid_lat"].to_numpy(dtype=float)
    fu_lons = forest_units_df["centroid_lon"].to_numpy(dtype=float)
    fu_records = forest_units_df.to_dict(orient="records")
    cos_lat = np.cos(np.radians(51.0))

    matched: dict[int, dict[str, Any]] = {}
    for idx_r, row in reports_df.iterrows():
        rlat = float(row["lat"])
        rlon = float(row["lon"])
        d_km = np.sqrt(((fu_lats - rlat) * 111.1) ** 2 + ((fu_lons - rlon) * 111.1 * cos_lat) ** 2)
        best_i = int(np.argmin(d_km))
        best_d = float(d_km[best_i])
        if best_d <= max_dist_km:
            rec = dict(fu_records[best_i])
            rec["_dist_to_forest_unit_km"] = round(best_d, 2)
            matched[idx_r] = rec
    return matched


def _adjust_weather_for_forest_elevation(
    w_feats: dict[str, Any],
    forest_elev_m: float | None,
) -> dict[str, Any]:
    """
    Koryguje mikroklimat punktu z poziomu oczka siatki ERA5 (~9 km) do lokalnej wysokości DEM
    konkretnego kompleksu leśnego BDL — dokładnie tym samym gradientem fizycznym co `src/forest_grid_service.py`.
    """
    grid_elev = w_feats.get("grid_elevation_m")
    if forest_elev_m is None or pd.isna(forest_elev_m) or grid_elev is None or pd.isna(grid_elev):
        return w_feats

    delta_100m = (float(forest_elev_m) - float(grid_elev)) / 100.0
    if abs(delta_100m) < 0.25:
        out = dict(w_feats)
        out["grid_elevation_m"] = round(float(forest_elev_m), 1)
        return out

    out = dict(w_feats)
    orog_mult = float(np.clip(1.0 + max(0.0, delta_100m) * 0.025, 1.0, 1.18))
    for p_col in ("precip_lag_7d_mm", "precip_lag_14d_mm", "precip_lag_21d_mm", "precip_cutoff_1d_mm"):
        if out.get(p_col) is not None:
            out[p_col] = round(float(out[p_col]) * orog_mult, 1)

    for sm_col in ("soil_moisture_0_7cm_m3m3", "soil_moisture_mean_7d_m3m3", "soil_moisture_mean_14d_m3m3"):
        if out.get(sm_col) is not None:
            out[sm_col] = round(float(np.clip(float(out[sm_col]) + max(0.0, delta_100m) * 0.004, 0.05, 0.48)), 4)

    for st_col in ("soil_temperature_0_7cm_c", "soil_temp_mean_7d_c"):
        if out.get(st_col) is not None:
            out[st_col] = round(float(out[st_col]) - delta_100m * 0.42, 2)

    for t_col in (
        "temp_min_night_c",
        "temp_min_lag_3d_c",
        "temp_min_lag_7d_c",
        "temp_mean_cutoff_1d_c",
        "temp_mean_7d_c",
        "temp_mean_14d_c",
        "temp_max_cutoff_1d_c",
    ):
        if out.get(t_col) is not None:
            out[t_col] = round(float(out[t_col]) - delta_100m * 0.55, 1)

    if out.get("frost_nights_lag_7d_count") is not None and out.get("temp_min_lag_3d_c") is not None:
        extra_f = max(0.0, delta_100m * 0.35) if float(out["temp_min_lag_3d_c"]) <= 0.0 else 0.0
        out["frost_nights_lag_7d_count"] = int(round(min(7.0, max(0.0, float(out["frost_nights_lag_7d_count"]) + extra_f))))

    out["grid_elevation_m"] = round(float(forest_elev_m), 1)
    return out


def build_aligned_multiseason_dataset(fetch_missing_era5: bool = False) -> pd.DataFrame:
    """
    Buduje zbiór `features_multiseason_v2.parquet` z pełnym zestrojeniem:
    `raport grzyby.pl (t)` + `ERA5-Land 0.1° do (t - 1)` + `najbliższy kompleks leśny BDL`.
    """
    if not REPORTS_MULTISEASON_PATH.exists():
        from scripts.fetch_grzyby_multiseason import build_multiseason_reports_parquet

        reports_df = build_multiseason_reports_parquet()
    else:
        reports_df = pd.read_parquet(REPORTS_MULTISEASON_PATH)

    if "is_valid_for_training" in reports_df.columns:
        reports_df = reports_df[reports_df["is_valid_for_training"].fillna(True).astype(bool)].copy()

    forest_county_df = pd.read_parquet(PROCESSED_DIR / "forest_features.parquet")
    forest_by_area = {
        str(r["region_id"]).zfill(4): r.to_dict() for _, r in forest_county_df.iterrows()
    }
    forest_units_df = pd.read_parquet(FOREST_UNITS_PATH) if FOREST_UNITS_PATH.exists() else pd.DataFrame()

    # Lokalny fallback powiatowy (weather_daily.parquet z 2025 + świeży live_weather_cache)
    w2025_df = pd.read_parquet(PROCESSED_DIR / "weather_daily.parquet")
    county_weather_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, wr in w2025_df.iterrows():
        aid = str(wr["region_id"]).zfill(4)
        county_weather_lookup[(aid, str(wr["date"]))] = wr.to_dict()

    live_cache_path = RAW_DIR / "live_weather_cache" / "dolnyslask_live_forecast.json"
    if live_cache_path.exists():
        try:
            live_payload = json.loads(live_cache_path.read_text(encoding="utf-8"))
            for lrow in live_payload.get("rows") or []:
                if not lrow.get("is_forecast", False):
                    aid = str(lrow.get("region_id") or lrow.get("area_id") or "").zfill(4)
                    county_weather_lookup.setdefault((aid, str(lrow["date"])), lrow)
        except Exception:
            pass

    valid_reports = reports_df[
        reports_df["lat"].notna() & reports_df["lon"].notna() & reports_df["area_id"].notna()
    ].copy()

    nearest_bdl_by_idx = _match_nearest_bdl_forest_units(valid_reports, forest_units_df, max_dist_km=8.0)

    max_archive_date_iso = (date.today() - timedelta(days=3)).isoformat()
    intervals = _build_clustered_cell_intervals(valid_reports, max_archive_date_iso=max_archive_date_iso)
    cell_weather_lookup, et0_lookup = load_and_fetch_clustered_era5(
        intervals=intervals,
        allow_network=fetch_missing_era5,
        max_batch_size=6,
    )

    out_rows: list[dict[str, Any]] = []
    skipped_missing_weather = 0

    for idx_r, rep in valid_reports.iterrows():
        h_date_str = str(rep["harvest_date"])
        t_harvest = date.fromisoformat(h_date_str)
        t_cutoff = t_harvest - timedelta(days=1)
        aid = str(rep["area_id"]).zfill(4)
        _, _, cell_id = snap_to_era5_grid(float(rep["lat"]), float(rep["lon"]))

        w_feats = compute_point_in_time_weather_features(
            region_id=cell_id,
            target_date_str=h_date_str,
            weather_lookup=cell_weather_lookup,
            horizon_days=1,
        )
        weather_source = "era5_grid_0.1deg"
        if w_feats.get("precip_lag_21d_mm") is None or w_feats.get("soil_moisture_0_7cm_m3m3") is None:
            w_feats = compute_point_in_time_weather_features(
                region_id=aid,
                target_date_str=h_date_str,
                weather_lookup=county_weather_lookup,
                horizon_days=1,
            )
            weather_source = "county_centroid_fallback"

        if w_feats.get("precip_lag_21d_mm") is None or w_feats.get("soil_temperature_0_7cm_c") is None:
            skipped_missing_weather += 1
            continue

        et0_21 = [
            et0_lookup.get((cell_id, (t_cutoff - timedelta(days=k)).isoformat()))
            for k in range(21)
        ]
        et0_14 = et0_21[:14]
        wb_21 = (
            round(float(w_feats["precip_lag_21d_mm"]) - sum(float(x) for x in et0_21 if x is not None), 1)
            if all(x is not None for x in et0_21)
            else None
        )
        wb_14 = (
            round(float(w_feats["precip_lag_14d_mm"]) - sum(float(x) for x in et0_14 if x is not None), 1)
            if all(x is not None for x in et0_14)
            else None
        )

        f_county = forest_by_area.get(aid, {})
        f_unit = nearest_bdl_by_idx.get(idx_r)

        county_fc = float(f_county.get("forest_cover_pct") or 28.0)
        if f_unit is not None:
            unit_area_km2 = float(f_unit.get("forest_area_km2") or 5.0)
            local_complex_fc = float(np.clip(16.0 + 2.8 * unit_area_km2, 16.0, 62.0))
            eff_forest_cover_pct = round(0.55 * county_fc + 0.45 * local_complex_fc, 1)
            pine_pct = f_unit.get("pine_share_pct")
            oak_beech_pct = f_unit.get("oak_beech_share_pct")
            spruce_pct = f_unit.get("spruce_share_pct")
            stand_age = f_unit.get("mean_stand_age_years")
            dom_moist = f_unit.get("dominant_moisture_type")
            has_bdl = bool(f_unit.get("has_bdl_stand_data", True))
            f_elev = f_unit.get("elevation_m")
            forest_unit_id = str(f_unit.get("forest_unit_id") or "")
            forest_area_km2 = unit_area_km2
        else:
            eff_forest_cover_pct = county_fc
            pine_pct = f_county.get("pine_share_pct")
            oak_beech_pct = f_county.get("oak_beech_share_pct")
            spruce_pct = f_county.get("spruce_share_pct")
            stand_age = f_county.get("mean_stand_age_years")
            dom_moist = f_county.get("dominant_moisture_type")
            has_bdl = bool(f_county.get("has_bdl_stand_data", False))
            f_elev = None
            forest_unit_id = ""
            forest_area_km2 = f_county.get("forest_area_km2")

        w_adj = _adjust_weather_for_forest_elevation(w_feats, f_elev)
        s_feats = compute_seasonality_features(h_date_str)
        y_val = float(rep["yield_pcs_per_h"])

        out_rows.append(
            {
                "observation_id": str(rep["report_id"]),
                "report_id": str(rep["report_id"]),
                "region_id": aid,
                "area_id": aid,
                "region_name": f_county.get("region_name") or rep.get("region_name"),
                "forest_unit_id": forest_unit_id,
                "place_id": str(rep.get("place_id") or ""),
                "observation_date": h_date_str,
                "harvest_date": h_date_str,
                "date": h_date_str,
                "publication_date": str(rep.get("publication_date") or ""),
                "lat": float(rep["lat"]),
                "lon": float(rep["lon"]),
                "era5_cell_id": cell_id,
                "weather_source": weather_source,
                "yield_pcs_per_h": y_val,
                "abundance_class": str(classify_abundance(y_val)),
                "dominant_species": rep.get("dominant_species"),
                "has_borowik": bool(rep.get("has_borowik", False)),
                "has_podgrzybek": bool(rep.get("has_podgrzybek", False)),
                "has_kurka": bool(rep.get("has_kurka", False)),
                "has_maslak": bool(rep.get("has_maslak", False)),
                "has_kania": bool(rep.get("has_kania", False)),
                "has_kozlarz": bool(rep.get("has_kozlarz", False)),
                "has_opienka": bool(rep.get("has_opienka", False)),
                "has_rydz": bool(rep.get("has_rydz", False)),
                **w_adj,
                "water_balance_14d_mm": wb_14,
                "water_balance_21d_mm": wb_21,
                "total_area_km2": f_county.get("total_area_km2"),
                "county_forest_cover_pct": county_fc,
                "forest_cover_pct": eff_forest_cover_pct,
                "forest_area_km2": forest_area_km2,
                "pine_share_pct": pine_pct,
                "oak_beech_share_pct": oak_beech_pct,
                "spruce_share_pct": spruce_pct,
                "mean_stand_age_years": stand_age,
                "dominant_moisture_type": dom_moist,
                "has_bdl_stand_data": has_bdl,
                **s_feats,
                "is_valid_for_training": True,
                "is_demo": False,
            }
        )

    out_df = pd.DataFrame(out_rows)
    if not out_df.empty:
        out_df = out_df.sort_values(["harvest_date", "report_id"]).reset_index(drop=True)
    OUT_FEATURES_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(OUT_FEATURES_V2_PATH, index=False)
    if skipped_missing_weather:
        print(f"  [INFO] Pominięto {skipped_missing_weather} rekordów bez pełnego 21-dniowego okna pogody.", flush=True)
    return out_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Zestrojenie raportów grzyby.pl z pogodą ERA5-Land i leśnictwami BDL")
    parser.add_argument(
        "--fetch-missing-era5",
        action="store_true",
        help="Pobierz z Open-Meteo Archive API brakujące oczka 0.1° dla wszystkich sezonów",
    )
    parser.add_argument("--offline-only", action="store_true", help="Użyj wyłącznie lokalnych danych")
    args = parser.parse_args()

    df = build_aligned_multiseason_dataset(
        fetch_missing_era5=(args.fetch_missing_era5 and not args.offline_only)
    )
    by_yr = df["harvest_date"].str.slice(0, 4).value_counts().sort_index().to_dict() if not df.empty else {}
    bdl_cov = round(100.0 * float(df["has_bdl_stand_data"].mean()), 1) if not df.empty else 0.0
    era5_cov = round(100.0 * float((df["weather_source"] == "era5_grid_0.1deg").mean()), 1) if not df.empty else 0.0
    print(
        f"Zbudowano zestrojony zbiór v2: {OUT_FEATURES_V2_PATH}\n"
        f"  N = {len(df)} | kolumny = {len(df.columns)} | siatka ERA5 0.1° = {era5_cov}% | drzewostan BDL = {bdl_cov}%\n"
        f"  Rozkład roczny: {by_yr}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
