"""
Serwis predykcji na poziomie pojedynczych kompleksów leśnych (Leśnictwa BDL PGL LP),
całkowicie wykluczający miasta, wsie i grunty rolne (`data/processed/forest_units_ds.*`).

Kluczowe mechanizmy:
1. Wczytanie 638 fizycznych jednostek leśnych (`forest_units_ds.parquet` i `.geojson`) przyciętych
   do rzeczywistej maski zalesienia BDL.
2. Przestrzenna interpolacja pogody IDW (Inverse Distance Weighting z 3 najbliższych punktów
   pogodowych) + korekta mikroklimatyczna gradientem wysokościowym (`-0.55°C / 100 m` w powietrzu,
   `-0.42°C / 100 m` w glebie, `+2.5% / 100 m` opadu orograficznego), dzięki czemu lasy dolinowe
   i górskie regle w tym samym powiecie otrzymują zróżnicowane warunki termiczno-wilgotnościowe.
3. Skala zwartości kompleksu leśnego spójna 1:1 z treningiem wielosezonowym `align_multiseason_weather.py`
   (`0.55 * lesistość_krajobrazowa_powiatu + 0.45 * skala_wielkości_kompleksu`), różnicująca wielkie
   puszcze od małych zagajników podmiejskich.
4. Wektorowy scoring wszystkich kompleksów leśnych przestrojonym `Model v2.0` (`hgb_multiseason_v2.1`)
   wraz z empirycznymi klasyfikatorami 5 gatunków (`species_pipeline_v2`).
"""

from __future__ import annotations

import copy
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, SPECIES_LABELS
from src.evaluation import classify_abundance
from src.geo_utils import haversine_km, yield_pcs_per_h_to_rgba
from src.live_weather import MODELED_SPECIFIC_SPECIES, compute_seasonal_thermal_guardrail
from src.model_v2 import (
    MODEL_V2_VERSION,
    compute_v2_species_multiplier,
    load_v2_pipelines,
    score_dataframe_with_v2,
)

FOREST_UNITS_PARQUET_PATH = PROCESSED_DIR / "forest_units_ds.parquet"
FOREST_UNITS_GEOJSON_PATH = PROCESSED_DIR / "forest_units_ds.geojson"


@lru_cache(maxsize=2)
def load_forest_units_table(parquet_path_str: str | None = None) -> pd.DataFrame:
    path = Path(parquet_path_str) if parquet_path_str else FOREST_UNITS_PARQUET_PATH
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@lru_cache(maxsize=2)
def load_forest_units_geojson(geojson_path_str: str | None = None) -> dict[str, Any] | None:
    path = Path(geojson_path_str) if geojson_path_str else FOREST_UNITS_GEOJSON_PATH
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def score_forest_units_for_forecast(
    county_forecast_result: dict[str, Any],
    origin_lat: float,
    origin_lon: float,
    radius_km: float,
    species_filter: str = "all",
    apply_seasonal_guardrail: bool = True,
    areas_by_id: dict[str, dict[str, Any]] | None = None,
    score_all_region_for_map: bool = True,
) -> dict[str, Any]:
    """
    Oblicza prognozę `Model v2.0` dla konkretnych jednostek leśnych BDL (bez miast i pól):
    - interpoluje pełny zestaw cech pogodowo-glebowych z 3 najbliższych punktów siatki pogodowej (IDW),
    - uwzględnia wysokość n.p.m. konkretnego lasu oraz wielkość kompleksu leśnego (`forest_area_km2`),
    - zwraca ranking najlepszych lasów w promieniu `radius_km` oraz słownik pod warstwę leśną PyDeck.
    """
    units_df = load_forest_units_table()
    if units_df.empty:
        return {
            "available": False,
            "total_forest_units": 0,
            "in_radius_forest_units": 0,
            "top_forests": [],
            "all_in_radius_forests": [],
            "scored_by_unit_id": {},
        }

    target_date = str(county_forecast_result["target_date"])
    county_recs_by_id = county_forecast_result.get("records_by_area") or {}

    weather_sources: list[dict[str, Any]] = []
    county_fc_by_id: dict[str, float] = {}
    for aid, crec in county_recs_by_id.items():
        aid_norm = str(aid).strip().zfill(4)
        if crec.get("forest_cover_pct") is not None and not pd.isna(crec.get("forest_cover_pct")):
            county_fc_by_id[aid_norm] = float(crec["forest_cover_pct"])
        if not crec.get("is_available"):
            continue
        ameta = (areas_by_id or {}).get(aid_norm, (areas_by_id or {}).get(aid, {}))
        clat = ameta.get("centroid_lat")
        clon = ameta.get("centroid_lon")
        if clat is None or clon is None:
            continue

        p7_v = float(crec.get("precip_lag_7d_mm") or 0.0)
        p14_v = float(crec.get("precip_lag_14d_mm") or 0.0)
        p21_v = float(crec.get("precip_lag_21d_mm") or 0.0)
        sm_v = float(crec.get("soil_moisture_0_7cm_m3m3") or 0.25)
        sm14_v = float(crec.get("soil_moisture_mean_14d_m3m3") if crec.get("soil_moisture_mean_14d_m3m3") is not None else sm_v)
        st_v = float(crec.get("soil_temperature_0_7cm_c") or 10.0)
        st7_v = float(crec.get("soil_temp_mean_7d_c") if crec.get("soil_temp_mean_7d_c") is not None else st_v)
        tm14_v = float(crec.get("temp_mean_14d_c") if crec.get("temp_mean_14d_c") is not None else st7_v)
        rainy14_v = float(
            crec.get("rainy_days_lag_14d_count")
            if crec.get("rainy_days_lag_14d_count") is not None
            else min(14.0, p14_v / 4.5)
        )
        tmin1_v = float(crec.get("temp_min_night_c") or 8.0)
        tmin3_v = float(crec.get("temp_min_lag_3d_c") if crec.get("temp_min_lag_3d_c") is not None else tmin1_v)

        weather_sources.append(
            {
                "area_id": aid_norm,
                "lat": float(clat),
                "lon": float(clon),
                "elev_m": float(crec.get("grid_elevation_m") or 220.0),
                "precip_7d": p7_v,
                "precip_14d": p14_v,
                "precip_21d": p21_v,
                "rainy_14d": rainy14_v,
                "soil_m": sm_v,
                "soil_m14": sm14_v,
                "soil_t": st_v,
                "soil_t7": st7_v,
                "tmean_14": tm14_v,
                "tmin_1d": tmin1_v,
                "tmin_3d": tmin3_v,
                "frost_7d": float(crec.get("frost_nights_lag_7d_count") or 0.0),
            }
        )

    if not weather_sources:
        return {
            "available": False,
            "total_forest_units": int(len(units_df)),
            "in_radius_forest_units": 0,
            "top_forests": [],
            "all_in_radius_forests": [],
            "scored_by_unit_id": {},
        }

    src_lats = np.array([s["lat"] for s in weather_sources], dtype=float)
    src_lons = np.array([s["lon"] for s in weather_sources], dtype=float)
    src_elev = np.array([s["elev_m"] for s in weather_sources], dtype=float)
    src_p7 = np.array([s["precip_7d"] for s in weather_sources], dtype=float)
    src_p14 = np.array([s["precip_14d"] for s in weather_sources], dtype=float)
    src_p21 = np.array([s["precip_21d"] for s in weather_sources], dtype=float)
    src_rainy14 = np.array([s["rainy_14d"] for s in weather_sources], dtype=float)
    src_sm = np.array([s["soil_m"] for s in weather_sources], dtype=float)
    src_sm14 = np.array([s["soil_m14"] for s in weather_sources], dtype=float)
    src_st = np.array([s["soil_t"] for s in weather_sources], dtype=float)
    src_st7 = np.array([s["soil_t7"] for s in weather_sources], dtype=float)
    src_tm14 = np.array([s["tmean_14"] for s in weather_sources], dtype=float)
    src_tmin1 = np.array([s["tmin_1d"] for s in weather_sources], dtype=float)
    src_tmin3 = np.array([s["tmin_3d"] for s in weather_sources], dtype=float)
    src_frost = np.array([s["frost_7d"] for s in weather_sources], dtype=float)

    is_wknd = int(pd.Timestamp(target_date).day_of_week in (5, 6))

    u_df = units_df.copy()
    dists_user = [
        haversine_km(origin_lat, origin_lon, float(la), float(lo))
        for la, lo in zip(u_df["centroid_lat"], u_df["centroid_lon"])
    ]
    u_df["distance_km"] = dists_user
    u_df["in_radius"] = u_df["distance_km"] <= float(radius_km)

    work_df = u_df if score_all_region_for_map else u_df[u_df["in_radius"]].copy()
    if work_df.empty:
        return {
            "available": True,
            "total_forest_units": int(len(units_df)),
            "in_radius_forest_units": 0,
            "top_forests": [],
            "all_in_radius_forests": [],
            "scored_by_unit_id": {},
        }

    # Szybka wektorowa interpolacja IDW (k=3 najbliższe punkty pogody) + gradient wysokościowy
    f_lats = work_df["centroid_lat"].to_numpy(dtype=float)[:, None]
    f_lons = work_df["centroid_lon"].to_numpy(dtype=float)[:, None]
    cos_lat = np.cos(np.radians(51.0))
    approx_d_km = np.sqrt(
        ((f_lats - src_lats[None, :]) * 111.1) ** 2 + ((f_lons - src_lons[None, :]) * 111.1 * cos_lat) ** 2
    )

    k_nn = min(3, len(weather_sources))
    nn_idx = np.argpartition(approx_d_km, kth=k_nn - 1, axis=1)[:, :k_nn]
    nn_dists = np.take_along_axis(approx_d_km, nn_idx, axis=1)
    weights = 1.0 / ((nn_dists + 6.0) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)

    def _idw(arr_1d: np.ndarray) -> np.ndarray:
        return (np.take_along_axis(arr_1d[None, :].repeat(len(work_df), axis=0), nn_idx, axis=1) * weights).sum(axis=1)

    interp_elev = _idw(src_elev)
    f_elev = work_df["elevation_m"].to_numpy(dtype=float)
    delta_elev_100m = (f_elev - interp_elev) / 100.0

    orog_mult = np.clip(1.0 + np.maximum(0.0, delta_elev_100m) * 0.025, 1.0, 1.18)
    p7_vec = np.round(_idw(src_p7) * orog_mult, 1)
    p14_vec = np.round(_idw(src_p14) * orog_mult, 1)
    p21_vec = np.round(_idw(src_p21) * orog_mult, 1)
    rainy14_vec = np.round(np.clip(_idw(src_rainy14), 0.0, 14.0), 1)
    sm_vec = np.round(np.clip(_idw(src_sm) + np.maximum(0.0, delta_elev_100m) * 0.004, 0.05, 0.48), 4)
    sm14_vec = np.round(np.clip(_idw(src_sm14) + np.maximum(0.0, delta_elev_100m) * 0.004, 0.05, 0.48), 4)
    st_vec = np.round(_idw(src_st) - delta_elev_100m * 0.42, 2)
    st7_vec = np.round(_idw(src_st7) - delta_elev_100m * 0.42, 2)
    tm14_vec = np.round(_idw(src_tm14) - delta_elev_100m * 0.55, 1)
    tmin1_vec = np.round(_idw(src_tmin1) - delta_elev_100m * 0.55, 1)
    tmin3_vec = np.round(_idw(src_tmin3) - delta_elev_100m * 0.55, 1)
    extra_frost = np.where(tmin3_vec <= 0.0, np.maximum(0.0, delta_elev_100m * 0.35), 0.0)
    frost_vec = np.round(np.clip(_idw(src_frost) + extra_frost, 0.0, 7.0), 0)

    # Efektywna zwartość leśna kompleksu [10..62%] zgodna 1:1 z treningiem w align_multiseason_weather.py
    c_fc_vec = work_df["area_id"].astype(str).str.zfill(4).map(county_fc_by_id).fillna(28.0).to_numpy(dtype=float)
    f_area_vec = work_df["forest_area_km2"].fillna(5.0).to_numpy(dtype=float)
    local_complex_fc = np.clip(16.0 + 2.8 * f_area_vec, 16.0, 62.0)
    eff_fc_vec = np.round(0.55 * c_fc_vec + 0.45 * local_complex_fc, 1)

    work_df = work_df.copy()
    work_df["target_date"] = target_date
    work_df["forest_cover_pct"] = eff_fc_vec
    work_df["precip_lag_7d_mm"] = p7_vec
    work_df["precip_lag_14d_mm"] = p14_vec
    work_df["precip_lag_21d_mm"] = p21_vec
    work_df["rainy_days_lag_14d_count"] = rainy14_vec
    work_df["soil_moisture_0_7cm_m3m3"] = sm_vec
    work_df["soil_moisture_mean_14d_m3m3"] = sm14_vec
    work_df["soil_temperature_0_7cm_c"] = st_vec
    work_df["soil_temp_mean_7d_c"] = st7_vec
    work_df["temp_mean_14d_c"] = tm14_vec
    work_df["temp_min_night_c"] = tmin1_vec
    work_df["temp_min_lag_3d_c"] = tmin3_vec
    work_df["frost_nights_lag_7d_count"] = frost_vec
    work_df["grid_elevation_m"] = f_elev
    work_df["is_weekend"] = is_wknd
    work_df["is_demo"] = False

    reg_v2, clf_v2 = load_v2_pipelines()
    scored_list = score_dataframe_with_v2(
        inputs_df=work_df,
        species_filter=species_filter,
        reg_pipe=reg_v2,
        clf_pipe=clf_v2,
    )

    scored_by_unit_id: dict[str, dict[str, Any]] = {}
    in_radius_records: list[dict[str, Any]] = []

    for idx_pos, (_, u_row) in enumerate(work_df.iterrows()):
        sc = scored_list[idx_pos]
        raw_y = float(sc["predicted_yield_pcs_per_h"])
        base_y = float(sc["base_predicted_yield_pcs_per_h"])
        sp_probs_unit = sc.get("species_ml_probabilities") or {}

        guard = compute_seasonal_thermal_guardrail(
            target_date_str=target_date,
            soil_temp_c=float(u_row["soil_temperature_0_7cm_c"]),
            temp_min_night_c=float(u_row["temp_min_night_c"]),
            temp_min_lag_3d_c=float(u_row["temp_min_lag_3d_c"]),
            frost_nights_7d=int(u_row["frost_nights_lag_7d_count"]),
        )
        eff_factor = min(1.0, max(guard["calendar_factor"], guard["factor"])) if apply_seasonal_guardrail else 1.0
        final_y = round(max(0.0, raw_y * eff_factor), 2)
        ab_cls = str(classify_abundance(final_y))

        sp_ranking: list[tuple[float, str]] = []
        for sp_k in MODELED_SPECIFIC_SPECIES:
            m_sp, _ = compute_v2_species_multiplier(
                species_filter=sp_k,
                target_date_str=target_date,
                forest_cover_pct=u_row["forest_cover_pct"],
                pine_share_pct=u_row["pine_share_pct"],
                oak_beech_share_pct=u_row["oak_beech_share_pct"],
                spruce_share_pct=u_row["spruce_share_pct"],
                mean_stand_age_years=u_row["mean_stand_age_years"],
                dominant_moisture_type=u_row["dominant_moisture_type"],
                elevation_m=u_row["elevation_m"],
                soil_temp_c=u_row["soil_temperature_0_7cm_c"],
                precip_7d_mm=u_row["precip_lag_7d_mm"],
                ml_species_prob=sp_probs_unit.get(sp_k),
            )
            sp_ranking.append((round(base_y * m_sp * eff_factor, 2), SPECIES_LABELS.get(sp_k, sp_k)))
        sp_ranking.sort(key=lambda x: x[0], reverse=True)

        lat_f = float(u_row["centroid_lat"])
        lon_f = float(u_row["centroid_lon"])
        uid = str(u_row["forest_unit_id"])

        rec = {
            "forest_unit_id": uid,
            "forest_name": str(u_row["forest_name"]),
            "inspectorate_name": str(u_row["inspectorate_name"]),
            "area_id": str(u_row["area_id"]),
            "county_name": str(u_row["county_name"]),
            "forest_area_km2": float(u_row["forest_area_km2"]),
            "elevation_m": float(u_row["elevation_m"]),
            "dominant_stand_label": str(u_row["dominant_stand_label"]),
            "pine_share_pct": float(u_row["pine_share_pct"]),
            "oak_beech_share_pct": float(u_row["oak_beech_share_pct"]),
            "spruce_share_pct": float(u_row["spruce_share_pct"]),
            "mean_stand_age_years": float(u_row["mean_stand_age_years"]),
            "distance_km": float(u_row["distance_km"]),
            "in_radius": bool(u_row["in_radius"]),
            "centroid_lat": lat_f,
            "centroid_lon": lon_f,
            "predicted_yield_pcs_per_h": final_y,
            "raw_v2_yield_pcs_per_h": raw_y,
            "abundance_class": ab_cls,
            "precip_21d_mm": float(u_row["precip_lag_21d_mm"]),
            "soil_temp_c": float(u_row["soil_temperature_0_7cm_c"]),
            "soil_moisture_m3m3": float(u_row["soil_moisture_0_7cm_m3m3"]),
            "top_species_labels": [lbl for _, lbl in sp_ranking[:2]],
            "google_maps_url": f"https://www.google.com/maps/search/?api=1&query={lat_f:.5f},{lon_f:.5f}",
            "model_version": MODEL_V2_VERSION,
        }
        scored_by_unit_id[uid] = rec
        if rec["in_radius"]:
            in_radius_records.append(rec)

    in_radius_records.sort(
        key=lambda r: (r["predicted_yield_pcs_per_h"], -r["distance_km"]),
        reverse=True,
    )

    return {
        "available": True,
        "model_version": MODEL_V2_VERSION,
        "target_date": target_date,
        "total_forest_units": int(len(units_df)),
        "in_radius_forest_units": len(in_radius_records),
        "top_forests": in_radius_records[:10],
        "all_in_radius_forests": in_radius_records,
        "scored_by_unit_id": scored_by_unit_id,
    }


def build_enriched_forest_heatmap_geojson(
    scored_by_unit_id: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """
    Przygotowuje warstwę GeoJSON fizycznych kompleksów leśnych BDL (bez miast i pól)
    pokolorowaną wg prognozy `Model v2.0` (`szt./h`).
    """
    base_fc = load_forest_units_geojson()
    if not base_fc:
        return None

    fc = copy.deepcopy(base_fc)
    for feat in fc.get("features", []):
        props = feat.setdefault("properties", {})
        uid = str(props.get("forest_unit_id") or "")
        rec = scored_by_unit_id.get(uid)
        if not rec:
            props["fill_color"] = [165, 165, 160, 70]
            props["line_color"] = [120, 125, 120, 90]
            props["tooltip_header"] = f"{props.get('forest_name', 'Las')} ({props.get('inspectorate_name', '')})"
            props["tooltip_sub"] = "Brak prognozy"
            props["tooltip_bdl"] = str(props.get("dominant_stand_label") or "")
            continue

        in_rad = bool(rec["in_radius"])
        y_val = rec["predicted_yield_pcs_per_h"]
        rgba, scale_lbl = yield_pcs_per_h_to_rgba(y_val)
        if not in_rad:
            rgba = [rgba[0], rgba[1], rgba[2], 65]
            line_c = [90, 100, 92, 80]
        else:
            rgba = [rgba[0], rgba[1], rgba[2], min(235, rgba[3] + 30)]
            line_c = [22, 62, 36, 200]

        props["fill_color"] = rgba
        props["line_color"] = line_c
        props["predicted_yield_pcs_per_h"] = y_val
        props["abundance_class"] = rec["abundance_class"]
        props["tooltip_header"] = (
            f"🌲 {rec['forest_name']} • {rec['inspectorate_name']} ({rec['distance_km']} km)"
        )
        props["tooltip_sub"] = (
            f"Prognoza v2: <b>{y_val:.1f} szt./h</b> (<code>{rec['abundance_class']}</code> — {scale_lbl})<br/>"
            f"Najlepsze gatunki tu: <b>{', '.join(rec['top_species_labels'])}</b>"
        )
        props["tooltip_bdl"] = (
            f"{rec['dominant_stand_label']} • wiek ~{rec['mean_stand_age_years']:.0f} lat • "
            f"{rec['elevation_m']:.0f} m n.p.m. • pow. lasu {rec['forest_area_km2']:.1f} km²<br/>"
            f"Opad 21d: <b>{rec['precip_21d_mm']:.1f} mm</b> | Gleba: <b>{rec['soil_temp_c']:.1f}°C</b> ({rec['soil_moisture_m3m3']*100:.0f}% obj.)"
        )

    return fc
