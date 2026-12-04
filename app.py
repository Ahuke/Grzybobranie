"""
Punkt wejścia aplikacji Streamlit: "Gdzie na grzyby?" ([GRZ-02], [GRZ-05], [GRZ-12], [GRZ-16]).

Uruchomienie:
    streamlit run app.py
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pydeck as pdk
import streamlit as st

from src.config import (
    ABUNDANCE_CLASSES,
    ACADEMIC_ATTRIBUTION,
    FORECAST_UI_SPECIES_OPTIONS,
    LOCAL_STATISTICAL_CERTAINTY_DISCLAIMER,
    MODELS_DIR,
    NO_GUARANTEED_HARVEST_DISCLAIMER,
    OBSERVATION_SPECIES_FILTER_LABELS,
    PILOT_REGION,
    PREDICTION_SOURCE_METADATA,
    PROCESSED_DIR,
    REFERENCE_CITIES,
    SPECIES_HABITAT_HINTS,
    SPECIES_LABELS,
    UNIT_AS_REPORT_ESTIMATE_NOTE,
    YIELD_COLOR_SCALE_BINS,
    get_app_setting,
)
from src.data_loader import (
    DatasetBundle,
    RealObservationsBundle,
    filter_real_observations_and_aggregate_by_county,
    load_dataset_bundle,
    load_real_observations_bundle,
    load_sprint1_audit_samples,
    verify_record_against_source_tables,
)
from src.geo_utils import (
    build_precise_report_points_layer_data,
    enrich_bdl_stands_geojson,
    enrich_geojson_with_predictions,
    enrich_geojson_with_real_observations,
    haversine_km,
)
from src.prediction_service import (
    APP_FORECAST_DEFAULT_DATE,
    APP_FORECAST_MAX_DATE,
    APP_FORECAST_MIN_DATE,
    PRECOMPUTED_END_DATE,
    PRECOMPUTED_START_DATE,
    build_area_result_and_quality_info,
    clear_all_runtime_caches,
    generate_predictions_for_date,
    load_precomputed_predictions_df,
    verify_map_predictions_against_direct_model,
)
from src.ranking import DISTANCE_METHODOLOGY_NOTE, build_area_ranking
from src.refresh_pipeline import load_predictions_freshness_status


CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .app-header {
        border-bottom: 2px solid #2C5530;
        padding-bottom: 0.75rem;
        margin-bottom: 1rem;
    }
    .app-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #1F2421;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .app-subtitle {
        font-size: 0.9rem;
        color: #4A524D;
        margin-top: 0.25rem;
    }
    .status-banner {
        padding: 0.65rem 1rem;
        border-left: 4px solid #2C5530;
        background-color: #EFECE6;
        color: #1F2421;
        font-size: 0.86rem;
        border-radius: 0 4px 4px 0;
        margin-bottom: 0.75rem;
    }
    .status-banner-warn {
        border-left-color: #C98E2A;
        background-color: #F7EFE0;
    }
    .source-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 3px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-right: 6px;
        vertical-align: middle;
    }
    .context-strip {
        padding: 0.6rem 1rem;
        background-color: #FFFFFF;
        border: 1px solid #DCD9D0;
        border-radius: 4px;
        font-size: 0.85rem;
        color: #1F2421;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DCD9D0;
        border-radius: 4px;
        padding: 0.75rem 1rem;
    }
    div[data-testid="stMetricLabel"] p {
        white-space: normal;
        line-height: 1.25;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        white-space: normal;
        overflow-wrap: anywhere;
    }
    div[data-testid="stMetricDelta"] > div {
        white-space: normal;
        overflow-wrap: anywhere;
        line-height: 1.3;
    }
    div[data-testid="stMetricDelta"] svg {
        display: none;
    }
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 0.75rem;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 5px 12px;
        background: #FFFFFF;
        border: 1px solid #DCD9D0;
        border-radius: 4px;
        font-size: 0.83rem;
        font-weight: 500;
        color: #1F2421;
    }
    .legend-swatch {
        width: 13px;
        height: 13px;
        border-radius: 2px;
        display: inline-block;
    }
    .footer-note {
        font-size: 0.78rem;
        color: #5A625D;
        border-top: 1px solid #DCD9D0;
        padding-top: 0.85rem;
        margin-top: 2rem;
    }
</style>
"""


def build_ranking_records(
    bundle: DatasetBundle,
    target_date: str,
    species_filter: str,
    origin_lat: float,
    origin_lon: float,
    radius_km: float,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Łączy predykcje dla wybranej daty i gatunku z cechami siedliskowymi powiatów (areas)
    oraz najnowszym dostępnym rekordem pogodowym (weather) i wylicza odległość od punktu startowego.
    Zachowane dla kompatybilności wstecznej z trybem demonstracyjnym ([GRZ-02], [GRZ-05]).
    """
    preds_filtered = [
        p
        for p in bundle.predictions
        if p["target_date"] == target_date and p["species_filter"] == species_filter
    ]
    preds_by_area = {p["area_id"]: p for p in preds_filtered}

    weather_by_area: dict[str, dict[str, Any]] = {}
    for w in sorted(bundle.weather, key=lambda x: x["date"]):
        if w["date"] <= target_date:
            weather_by_area[w["area_id"]] = w

    records: list[dict[str, Any]] = []
    records_by_area: dict[str, dict[str, Any]] = {}

    for area_id, area_props in bundle.areas_by_id.items():
        c_lat = float(area_props["centroid_lat"])
        c_lon = float(area_props["centroid_lon"])
        dist_km = haversine_km(origin_lat, origin_lon, c_lat, c_lon)
        in_radius = dist_km <= radius_km

        pred = preds_by_area.get(area_id, {})
        w_rec = weather_by_area.get(area_id, {})

        record = {
            "area_id": area_id,
            "area_name": area_props.get("area_name", area_id),
            "total_area_km2": area_props.get("total_area_km2"),
            "distance_km": dist_km,
            "in_radius": in_radius,
            "predicted_yield_pcs_per_h": pred.get("predicted_yield_pcs_per_h"),
            "abundance_class": pred.get("abundance_class", "BRAK_DANYCH"),
            "confidence_score": pred.get("confidence_score"),
            "habitat_match_note": pred.get("habitat_match_note"),
            "generated_at": pred.get("generated_at", "—"),
            "model_version": pred.get("model_version", "—"),
            "forest_cover_pct": area_props.get("forest_cover_pct"),
            "pine_share_pct": area_props.get("pine_share_pct"),
            "oak_beech_share_pct": area_props.get("oak_beech_share_pct"),
            "spruce_share_pct": area_props.get("spruce_share_pct"),
            "mean_stand_age_years": area_props.get("mean_stand_age_years"),
            "dominant_moisture_type": area_props.get("dominant_moisture_type"),
            "has_bdl_stand_data": bool(
                area_props.get("has_bdl_stand_data")
                or (
                    area_props.get("pine_share_pct") is not None
                    and area_props.get("mean_stand_age_years") is not None
                )
            ),
            "bdl_sample_stands_count": int(area_props.get("bdl_sample_stands_count") or 0),
            "precip_lag_7d_mm": w_rec.get("precip_lag_7d_mm"),
            "precip_lag_14d_mm": w_rec.get("precip_lag_14d_mm"),
            "temp_min_night_c": w_rec.get("temp_min_night_c"),
            "soil_moisture_0_7cm_m3m3": w_rec.get("soil_moisture_0_7cm_m3m3"),
            "is_demo": bool(pred.get("is_demo", area_props.get("is_demo", True))),
        }
        records.append(record)
        records_by_area[area_id] = record

    records.sort(
        key=lambda r: (
            r["in_radius"],
            r["predicted_yield_pcs_per_h"] if r["predicted_yield_pcs_per_h"] is not None else -1.0,
            r["forest_cover_pct"] if r["forest_cover_pct"] is not None else -1.0,
            -r["distance_km"],
        ),
        reverse=True,
    )
    return records, records_by_area


def render_legend(
    color_mode: str = "observed_yield",
    show_bdl_stands: bool = False,
    show_report_points: bool = False,
) -> None:
    """Wyświetla legendę warstwy powiatów, punktów zgłoszeń oraz wydzieleń BDL."""
    items_html = []
    if color_mode == "region_bdl":
        forest_items = [
            ("#225C34", "Lesistość ≥ 45% (wysoka)"),
            ("#448452", "Lesistość 30 – 45% (umiarkowana)"),
            ("#7AA874", "Lesistość 18 – 30% (średnia)"),
            ("#B2C6A5", "Lesistość < 18% lub brak paczki BDL (NULL)"),
        ]
        for hex_col, label in forest_items:
            items_html.append(
                f"<div class='legend-item'>"
                f"<span class='legend-swatch' style='background:{hex_col};'></span>"
                f"<span>{label}</span>"
                f"</div>"
            )
    elif color_mode == "report_coverage":
        coverage_items = [
            ("#1D4E89", "Wysokie pokrycie (≥ 20 raportów w powiecie)"),
            ("#3A7CA5", "Średnie pokrycie (5 – 19 raportów w powiecie)"),
            ("#81B2CD", "Niskie pokrycie (1 – 4 raporty w powiecie)"),
            ("#B4B4B4", "Brak danych (0 raportów — NULL, nie 0.0 szt./h)"),
        ]
        for hex_col, label in coverage_items:
            items_html.append(
                f"<div class='legend-item'>"
                f"<span class='legend-swatch' style='background:{hex_col};'></span>"
                f"<span>{label}</span>"
                f"</div>"
            )
    elif color_mode == "yield_scale":
        for b in YIELD_COLOR_SCALE_BINS:
            items_html.append(
                f"<div class='legend-item'>"
                f"<span class='legend-swatch' style='background:{b['hex']};'></span>"
                f"<span>{b['label']}</span>"
                f"</div>"
            )
        unavail = ABUNDANCE_CLASSES["NIEDOSTEPNY"]
        items_html.append(
            f"<div class='legend-item'>"
            f"<span class='legend-swatch' style='background:{unavail['hex']};'></span>"
            f"<span>{unavail['label']}</span>"
            f"</div>"
        )
    else:
        keys = ["WYSYP", "SREDNIO", "BRAK", "NIEDOSTEPNY"] if color_mode == "predictions" else ["WYSYP", "SREDNIO", "BRAK", "BRAK_DANYCH"]
        for key in keys:
            info = ABUNDANCE_CLASSES[key]
            items_html.append(
                f"<div class='legend-item'>"
                f"<span class='legend-swatch' style='background:{info['hex']};'></span>"
                f"<span>{info['label']}</span>"
                f"</div>"
            )

    if show_report_points:
        items_html.append(
            "<div class='legend-item'>"
            "<span class='legend-swatch' style='background:#1F2421;border-radius:50%;'></span>"
            "<span>Punkt zgłoszenia z potwierdzoną miejscowością (point_precise)</span>"
            "</div>"
        )

    if show_bdl_stands:
        bdl_items = [
            ("#2E8B57", "BDL: Sosna (SO)"),
            ("#1B4F72", "BDL: Świerk (ŚW)"),
            ("#B76E22", "BDL: Buk / Dąb (BK/DB)"),
            ("#8C8C87", "BDL: Użytek nieleśny"),
        ]
        for hex_col, label in bdl_items:
            items_html.append(
                f"<div class='legend-item'>"
                f"<span class='legend-swatch' style='background:{hex_col};'></span>"
                f"<span>{label}</span>"
                f"</div>"
            )

    st.markdown(
        f"<div class='legend-bar'>{''.join(items_html)}</div>",
        unsafe_allow_html=True,
    )


def render_real_observations_view(
    real_bundle: RealObservationsBundle,
    audit_samples: dict[str, Any],
) -> None:
    """
    Główny widok eksploracji rzeczywistych raportów i pokrycia danych przed modelem ([GRZ-12]).
    """
    min_d = datetime.date.fromisoformat(real_bundle.min_date)
    max_d = datetime.date.fromisoformat(real_bundle.max_date)

    # --- PANEL BOCZNY (FILTRY OBSERWACJI [GRZ-12]) ---
    with st.sidebar:
        st.divider()
        st.subheader("1. Wybór okresu / daty obserwacji")

        date_filter_mode = st.radio(
            "Tryb filtrowania daty",
            options=["range", "single_day"],
            format_func=lambda m: (
                "Zakres dat / podokres sezonu" if m == "range" else "Pojedynczy dzień zbioru"
            ),
            horizontal=False,
        )

        if date_filter_mode == "range":
            preset_options = {
                "all_season": f"Cały okres danych ({real_bundle.min_date} .. {real_bundle.max_date})",
                "sep_2025": "Wrzesień 2025 (2025-09-01 .. 2025-09-30)",
                "oct_early": "Wczesny październik (2025-10-01 .. 2025-10-15)",
                "oct_late": "Późny październik i listopad (2025-10-16 .. 2025-11-02)",
                "custom": "Własny zakres z kalendarza",
            }
            selected_preset = st.selectbox(
                "Predefiniowany podokres",
                options=list(preset_options.keys()),
                format_func=lambda k: preset_options[k],
                index=0,
            )
            preset_bounds = {
                "all_season": (min_d, max_d),
                "sep_2025": (datetime.date(2025, 9, 1), datetime.date(2025, 9, 30)),
                "oct_early": (datetime.date(2025, 10, 1), datetime.date(2025, 10, 15)),
                "oct_late": (datetime.date(2025, 10, 16), max_d),
            }
            if selected_preset in preset_bounds:
                default_start, default_end = preset_bounds[selected_preset]
            else:
                default_start, default_end = (min_d, max_d)

            picked_dates = st.date_input(
                "Zakres dat zbioru (`observation_date`)",
                value=(default_start, default_end),
                min_value=min_d,
                max_value=max_d,
            )
            if isinstance(picked_dates, (tuple, list)) and len(picked_dates) == 2:
                date_from = picked_dates[0].isoformat()
                date_to = picked_dates[1].isoformat()
            elif isinstance(picked_dates, (tuple, list)) and len(picked_dates) == 1:
                date_from = picked_dates[0].isoformat()
                date_to = picked_dates[0].isoformat()
            else:
                date_from = picked_dates.isoformat()  # type: ignore[union-attr]
                date_to = date_from
        else:
            avail_dates = sorted(
                real_bundle.features_df["observation_date"].astype(str).unique().tolist(),
                reverse=True,
            )
            selected_single = st.selectbox(
                "Wybierz dzień z raportami (`observation_date`)",
                options=avail_dates,
                index=0,
                help="Lista dni w sezonie jesiennym 2025 posiadających co najmniej jeden raport.",
            )
            date_from = selected_single
            date_to = selected_single

        st.divider()
        st.subheader("2. Filtr gatunku (obserwacje)")
        selected_species = st.selectbox(
            "Deklarowany gatunek dominujący (`dominant_species`)",
            options=list(OBSERVATION_SPECIES_FILTER_LABELS.keys()),
            format_func=lambda k: OBSERVATION_SPECIES_FILTER_LABELS.get(k, k),
            index=0,
            help=(
                "Na etapie [GRZ-12] filtr gatunku filtruje rzeczywiste raporty terenowe z grzyby.pl "
                "(nie uruchamia osobnego modelu ML dla gatunku)."
            ),
        )
        st.caption(
            f"Kontekst siedliskowy BDL: {SPECIES_HABITAT_HINTS.get(selected_species, '—')}"
        )

        st.divider()
        st.subheader("3. Jednostka przestrzenna i odległość")
        county_options = {"ALL": "Wszystkie powiaty (30 jednostek TERYT 02)"}
        for aid, aprops in sorted(
            real_bundle.areas_by_id.items(), key=lambda kv: kv[1].get("area_name", kv[0])
        ):
            county_options[aid] = f"{aprops.get('area_name', aid)} (TERYT {aid})"

        selected_county = st.selectbox(
            "Filtr jednostki przestrzennej (powiat)",
            options=list(county_options.keys()),
            format_func=lambda k: county_options[k],
            index=0,
        )

        selected_city = st.selectbox(
            "Punkt odniesienia odległości",
            options=list(REFERENCE_CITIES.keys()),
            index=0,
        )
        origin_lat, origin_lon = REFERENCE_CITIES[selected_city]

        radius_km = st.slider(
            "Promień od punktu [km]",
            min_value=20,
            max_value=160,
            value=160,
            step=10,
            help="Odległość w linii prostej (Haversine) do centroidu powiatu.",
        )

        st.divider()
        st.caption(
            f"Konfiguracja regionu:\n"
            f"TERYT: {PILOT_REGION.voivodeship_id} ({PILOT_REGION.voivodeship_name})\n"
            f"Jednostka: {PILOT_REGION.spatial_unit_name} ({PILOT_REGION.spatial_key_name})\n"
            f"Układ mapy: {PILOT_REGION.crs_display} | Metryczny: {PILOT_REGION.crs_metric}\n"
            f"Strefa: {PILOT_REGION.timezone}"
        )

    # --- FILTROWANIE I AGREGACJA RZECZYWISTYCH DANYCH ---
    filter_res = filter_real_observations_and_aggregate_by_county(
        real_bundle=real_bundle,
        date_from=date_from,
        date_to=date_to,
        species_filter=selected_species,
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        radius_km=float(radius_km),
        region_filter=selected_county,
    )
    filtered_df: pd.DataFrame = filter_res["filtered_reports_df"]
    county_records: list[dict[str, Any]] = filter_res["county_records"]
    county_by_id: dict[str, dict[str, Any]] = filter_res["county_by_id"]

    in_filter_counties = [c for c in county_records if c["in_radius"]]
    counties_with_data = [c for c in in_filter_counties if c["has_reports"]]
    counties_no_data = [c for c in in_filter_counties if not c["has_reports"]]

    # --- PASEK STATUSU I WIDOCZNE METADANE (OKRES, JEDNOSTKA PRZESTRZENNA, FILTRY) ---
    st.markdown(
        f"<div class='status-banner'><b>Źródło danych ([GRZ-12]):</b> {real_bundle.status_message}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='context-strip'>"
        f"<b>Pełny okres zbioru danych:</b> <code>{real_bundle.min_date} – {real_bundle.max_date}</code> (63 dni sezonu jesiennego 2025) "
        f"&nbsp;|&nbsp; <b>Aktywny filtr okresu:</b> <code>{date_from} – {date_to}</code> "
        f"&nbsp;|&nbsp; <b>Jednostka przestrzenna:</b> <code>powiat (4-znakowy kod TERYT 0201–0265, N=30)</code> "
        f"&nbsp;|&nbsp; <b>Filtr gatunku (obserwacje):</b> <code>{OBSERVATION_SPECIES_FILTER_LABELS.get(selected_species, selected_species)}</code>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # --- KARTY PODSUMOWANIA (DYNAMICZNE POD WPŁYWEM FILTRÓW) ---
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Dostępne raporty (po filtracji)",
        f"{len(filtered_df)} z {len(real_bundle.features_df)}",
        delta=f"Okres: {date_from} .. {date_to}",
        delta_color="off",
    )
    kpi2.metric(
        "Pokrycie powiatów danymi",
        f"{len(counties_with_data)} z {len(in_filter_counties)} w filtrze",
        delta=f"Brak danych (NULL): {len(counties_no_data)} pow.",
        delta_color="off",
    )
    if not filtered_df.empty and counties_with_data:
        mean_y = float(filtered_df["yield_pcs_per_h"].mean())
        med_y = float(filtered_df["yield_pcs_per_h"].median())
        zero_cnt = int((filtered_df["yield_pcs_per_h"] == 0.0).sum())
        kpi3.metric(
            "Średni zbiór z raportów",
            f"{mean_y:.1f} szt./h",
            delta=f"Mediana: {med_y:.1f} szt./h | Puste koszyki (0/h): {zero_cnt}",
            delta_color="off",
        )
        top_county = max(counties_with_data, key=lambda c: int(c["reports_count"]))
        kpi4.metric(
            "Najwięcej raportów w filtrze",
            f"{top_county['reports_count']} rap.",
            delta=f"{top_county['area_name']} ({top_county['area_id']})",
            delta_color="off",
        )
    else:
        kpi3.metric(
            "Średni zbiór z raportów",
            "BRAK DANYCH (NULL)",
            delta="0 raportów spełnia kryteria filtru",
            delta_color="off",
        )
        kpi4.metric(
            "Najwięcej raportów w filtrze",
            "0 raportów",
            delta="Brak obserwacji w zadanym filtrze",
            delta_color="off",
        )

    # --- ZAKŁADKI GŁÓWNE ([GRZ-12]) ---
    tab_map, tab_records, tab_methodology = st.tabs(
        [
            "Mapa pokrycia danych i obserwowanych zbiorów",
            "Próbka rekordów i weryfikacja zgodności z tabelami źródłowymi",
            "Metodologia, kontrakt danych i wyniki EDA",
        ]
    )

    with tab_map:
        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([4, 2, 2])
        with ctrl_col1:
            color_mode = st.radio(
                "Tryb kolorowania powiatów na mapie",
                options=["observed_yield", "report_coverage", "region_bdl"],
                format_func=lambda m: {
                    "observed_yield": "Obserwowana wydajność zbiorów [szt./h] vs Brak danych",
                    "report_coverage": "Pokrycie danymi — liczba raportów w powiecie",
                    "region_bdl": "Granice regionu i lesistość BDL ([GRZ-05])",
                }[m],
                horizontal=True,
            )
        with ctrl_col2:
            show_report_points = st.checkbox(
                "Pokaż punkty zgłoszeń (`point_precise`)",
                value=True,
                help=(
                    "Wyświetla punkty wyłącznie dla raportów ze zweryfikowaną miejscowością/lasem "
                    "(`point_represents_specific_forest == True`), bez pozornej dokładności dla raportów ogólnopowiatowych."
                ),
            )
        with ctrl_col3:
            bdl_available = bool(audit_samples.get("bdl_stands_geojson"))
            show_bdl_stands = st.checkbox(
                "Nałóż wydzielenia BDL (N=105)",
                value=False,
                help="Warstwa wektorowa 105 wydzieleń leśnych BDL w 7 klastrach na Dolnym Śląsku.",
            )

        st.markdown(
            f"#### Mapa jednostek przestrzennych (`powiat`, TERYT `0201–0265`) — "
            f"okres `{date_from}` do `{date_to}` | "
            f"filtr gatunku: {OBSERVATION_SPECIES_FILTER_LABELS.get(selected_species, selected_species)}"
        )

        render_legend(
            color_mode=color_mode,
            show_bdl_stands=(show_bdl_stands and bdl_available),
            show_report_points=show_report_points,
        )

        enriched_geojson = enrich_geojson_with_real_observations(
            real_bundle.areas_geojson,
            county_by_id,
            color_mode=color_mode,
        )

        polygon_layer = pdk.Layer(
            "GeoJsonLayer",
            data=enriched_geojson,
            opacity=0.72,
            stroked=True,
            filled=True,
            extruded=False,
            wireframe=True,
            get_fill_color="properties.fill_color",
            get_line_color="properties.line_color",
            get_line_width=140,
            line_width_min_pixels=1.5,
            pickable=True,
            auto_highlight=True,
        )
        deck_layers = [polygon_layer]

        if show_bdl_stands and bdl_available:
            enriched_bdl = enrich_bdl_stands_geojson(audit_samples.get("bdl_stands_geojson"))
            if enriched_bdl:
                bdl_layer = pdk.Layer(
                    "GeoJsonLayer",
                    data=enriched_bdl,
                    opacity=0.88,
                    stroked=True,
                    filled=True,
                    extruded=False,
                    get_fill_color="properties.fill_color",
                    get_line_color="properties.line_color",
                    get_line_width=35,
                    line_width_min_pixels=1.2,
                    pickable=True,
                    auto_highlight=True,
                )
                deck_layers.append(bdl_layer)

        precise_points = build_precise_report_points_layer_data(filtered_df)
        if show_report_points and precise_points:
            points_layer = pdk.Layer(
                "ScatterplotLayer",
                data=precise_points,
                get_position="[lon, lat]",
                get_fill_color="fill_color",
                get_line_color=[20, 25, 20, 240],
                line_width_min_pixels=1.5,
                get_radius=2400,
                pickable=True,
                auto_highlight=True,
            )
            deck_layers.append(points_layer)

        origin_layer = pdk.Layer(
            "ScatterplotLayer",
            data=[
                {
                    "tooltip_header": f"Punkt odniesienia odległości: {selected_city}",
                    "tooltip_sub": f"Promień filtra: <b>{radius_km} km</b>",
                    "tooltip_bdl": f"Współrzędne WGS84: <code>{origin_lat:.4f}, {origin_lon:.4f}</code>",
                    "lat": origin_lat,
                    "lon": origin_lon,
                }
            ],
            get_position="[lon, lat]",
            get_fill_color=[35, 78, 112, 235],
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=2,
            get_radius=4000,
            pickable=True,
        )
        deck_layers.append(origin_layer)

        view_state = pdk.ViewState(
            latitude=PILOT_REGION.center_lat,
            longitude=PILOT_REGION.center_lon,
            zoom=PILOT_REGION.default_zoom,
            pitch=0,
        )

        tooltip = {
            "html": (
                "<b>{tooltip_header}</b><br/>"
                "{tooltip_sub}<hr style='margin:4px 0;'/>"
                "{tooltip_bdl}"
            ),
            "style": {
                "backgroundColor": "#1F2421",
                "color": "#F7F6F2",
                "fontSize": "12px",
                "padding": "10px",
                "borderRadius": "4px",
            },
        }

        st.pydeck_chart(
            pdk.Deck(
                layers=deck_layers,
                initial_view_state=view_state,
                tooltip=tooltip,
                map_style="light",
            ),
            use_container_width=True,
        )

        county_agg_cnt = (
            int((filtered_df["point_represents_specific_forest"] == False).sum())  # noqa: E712
            if not filtered_df.empty
            else 0
        )
        st.caption(
            f"Jednostka przestrzenna: powiat (GUGiK PRG, 30 powiatów woj. dolnośląskiego TERYT 02, CRS: EPSG:4326) | "
            f"Okres zbioru danych: {real_bundle.min_date} – {real_bundle.max_date} (aktywny filtr: {date_from} – {date_to}) | "
            f"Raporty punktowe na mapie (`point_precise`): {len(precise_points)} | "
            f"Raporty ogólnopowiatowe przypisane wyłącznie do poligonu powiatu (`county_aggregate`): {county_agg_cnt}."
        )

        st.markdown(
            f"#### Pokrycie danych i statystyki obserwacji w powiatach "
            f"({len(in_filter_counties)} pow. w filtrze: {len(counties_with_data)} z raportami, "
            f"{len(counties_no_data)} ze statusem `BRAK_DANYCH`)"
        )
        st.caption(
            "Zgodnie z kontraktem danych (`[GRZ-06]`, `[GRZ-10]`, `[GRZ-12]`) powiaty bez wpisów w wybranym okresie i filtrze "
            "mają jawny status `BRAK_DANYCH (0 raportów — NULL)` oraz puste pola średniej wydajności (`None`), "
            "co odróżnia brak obserwacji od jawnego zerowego zbioru (`0.0 szt./h`)."
        )

        if not in_filter_counties:
            st.warning(
                "Żaden powiat nie spełnia warunków filtru przestrzennego. Zwiększ promień na pasku bocznym."
            )
        else:
            df_counties = pd.DataFrame(in_filter_counties)
            county_cols = {
                "area_id": "TERYT",
                "area_name": "Powiat",
                "distance_km": "Odległość [km]",
                "reports_count": "Liczba raportów",
                "status_code": "Status pokrycia / obfitości",
                "mean_yield_pcs_per_h": "Śr. zbiór [szt./h] (NULL=brak danych)",
                "median_yield_pcs_per_h": "Mediana [szt./h]",
                "max_yield_pcs_per_h": "Maks. [szt./h]",
                "zero_harvest_reports_count": "Puste koszyki (0/h)",
                "point_precise_count": "Punkty miejsc. (precise)",
                "county_aggregate_count": "Ogólnopowiatowe (agg)",
                "last_report_date": "Ostatni raport",
                "forest_cover_pct": "Lesistość BDL [%]",
                "pine_share_pct": "Sosna [%]",
                "oak_beech_share_pct": "Dąb/Buk [%]",
                "spruce_share_pct": "Świerk [%]",
                "precip_lag_14d_mm": "Opad 14d [mm]",
            }
            df_counties_show = df_counties[list(county_cols.keys())].rename(columns=county_cols)
            st.dataframe(df_counties_show, use_container_width=True, hide_index=True)

    with tab_records:
        st.markdown(
            f"#### 1. Próbka przefiltrowanych rekordów obserwacyjnych (`N = {len(filtered_df)}` z `{len(real_bundle.features_df)}`)"
        )
        st.caption(
            "Tabela prezentuje rzeczywiste zgłoszenia z `grzyby.pl` spełniające aktywne filtry okresu, gatunku, "
            "jednostki przestrzennej i promienia wraz z dołączonymi cechami Point-in-Time (`t - 1`)."
        )

        if filtered_df.empty:
            st.info(
                "Brak raportów spełniających wybrane kryteria filtru (status: BRAK DANYCH). "
                "Poszerz zakres dat lub wybierz 'Wszystkie raporty' w filtrze gatunku."
            )
        else:
            preview_cols = {
                "report_id": "ID raportu",
                "observation_date": "Data zbioru (t)",
                "feature_cutoff_date": "Odcięcie cech (t-1)",
                "region_id": "TERYT",
                "region_name": "Powiat",
                "location_raw": "Miejscowość / las (grzyby.pl)",
                "yield_pcs_per_h": "Wydajność [szt./h]",
                "abundance_class": "Klasa obfitości",
                "dominant_species": "Gatunek dominujący",
                "spatial_precision": "Precyzja geo",
                "precip_lag_7d_mm": "Opad 7d [mm]",
                "precip_lag_14d_mm": "Opad 14d [mm]",
                "precip_lag_21d_mm": "Opad 21d [mm]",
                "temp_mean_7d_c": "Śr. temp. 7d [°C]",
                "soil_moisture_0_7cm_m3m3": "Wilg. gleby 0–7 cm",
                "forest_cover_pct": "Lesistość [%]",
                "source_url": "URL źródłowy",
            }
            available_preview_cols = [c for c in preview_cols if c in filtered_df.columns]
            df_preview = (
                filtered_df[available_preview_cols]
                .sort_values(["observation_date", "report_id"], ascending=[False, True])
                .rename(columns=preview_cols)
            )
            st.dataframe(df_preview, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown(
            "#### 2. Weryfikacja zgodności rekordu z tabelami źródłowymi (`reports.parquet` vs `reports_spatial.parquet` vs `forest_features.parquet` vs `features.parquet`)"
        )
        st.caption(
            "Wybierz dowolny raport z aktywnej próbki (lub z pełnego zbioru `N = 513`), aby sprawdzić zgodność 1:1 "
            "pomiędzy surową tabelą zgłoszeń (`reports.parquet`), złączeniem przestrzennym (`reports_spatial.parquet`), "
            "profilem leśnym BDL (`forest_features.parquet`) oraz tabelą analityczną (`features.parquet`)."
        )

        candidate_df = filtered_df if not filtered_df.empty else real_bundle.features_df
        candidate_df = candidate_df.sort_values(
            ["observation_date", "report_id"], ascending=[False, True]
        )
        candidate_options: dict[str, str] = {}
        for _, r_row in candidate_df.head(200).iterrows():
            rid = str(r_row["report_id"])
            sp_txt = (
                "NULL (brak deklaracji)"
                if r_row["dominant_species"] is None or pd.isna(r_row["dominant_species"])
                else str(r_row["dominant_species"])
            )
            candidate_options[rid] = (
                f"{rid} | {r_row['observation_date']} | {r_row['region_name']} ({r_row['region_id']}) | "
                f"{float(r_row['yield_pcs_per_h']):.1f} szt./h | gatunek: {sp_txt}"
            )

        selected_report_id = st.selectbox(
            "Wybierz rekord do inspekcji zgodności ze źródłem",
            options=list(candidate_options.keys()),
            format_func=lambda k: candidate_options[k],
            index=0,
        )

        verification = verify_record_against_source_tables(selected_report_id, real_bundle)
        v_col1, v_col2 = st.columns([2, 3])
        with v_col1:
            status_txt = (
                "ZGODNY 1:1 WE WSZYSTKICH TABELACH ŹRÓDŁOWYCH"
                if verification["all_fields_match"]
                else "WYKRYTO ROZBIEŻNOŚĆ"
            )
            st.markdown(
                f"**Status audytu rekordu `{selected_report_id}`:** `{status_txt}`\n\n"
                f"- **Data zbioru (`observation_date`):** `{verification['observation_date']}`\n"
                f"- **Odcięcie cech (`feature_cutoff_date`):** `{verification['feature_cutoff_date']}`\n"
                f"- **Powiat (`region_id`):** `{verification['region_name']} (TERYT {verification['region_id']})`\n"
                f"- **Lokalizacja w zgłoszeniu (`location_raw`):** `{verification['location_raw']}`\n"
                f"- **Link do wpisu źródłowego:** [{verification['source_url']}]({verification['source_url']})"
            )
        with v_col2:
            df_checks = pd.DataFrame(verification["comparison_rows"])
            st.dataframe(df_checks, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("#### 3. Podsumowanie spójności tabel w `data/processed/`")
        summary_rows = [
            {
                "Plik w data/processed/": "areas.geojson",
                "Liczba rekordów": len(real_bundle.areas_by_id),
                "Jednostka / Klucz": "powiat (area_id, TERYT 0201–0265)",
                "Opis zawartości": "30 poligonów powiatów woj. dolnośląskiego (GUGiK PRG, EPSG:4326 + BDL)",
            },
            {
                "Plik w data/processed/": "reports.parquet",
                "Liczba rekordów": len(real_bundle.reports_df),
                "Jednostka / Klucz": "report_id (DG...)",
                "Opis zawartości": "518 pobranych zgłoszeń z grzyby.pl (513 walidowanych w oknie 01.09–02.11 + 5 odrzuconych przez walidator temporalny)",
            },
            {
                "Plik w data/processed/": "reports_spatial.parquet",
                "Liczba rekordów": len(real_bundle.reports_spatial_df),
                "Jednostka / Klucz": "report_id -> region_id",
                "Opis zawartości": "Złączenie przestrzenne zgłoszeń z poligonami powiatów (484 point_precise, 34 county_aggregate)",
            },
            {
                "Plik w data/processed/": "forest_features.parquet",
                "Liczba rekordów": len(real_bundle.forest_features_df),
                "Jednostka / Klucz": "region_id (TERYT 0201–0265)",
                "Opis zawartości": "Statyczne cechy siedliskowe i udział gatunków drzewostanowych BDL dla 30 powiatów",
            },
            {
                "Plik w data/processed/": "weather.csv",
                "Liczba rekordów": len(real_bundle.weather_rows),
                "Jednostka / Klucz": "(region_id, date)",
                "Opis zawartości": "2910 rekordów dobowych ERA5-Land (30 powiatów × 97 dni: 2025-08-01 .. 2025-11-05, 0 braków)",
            },
            {
                "Plik w data/processed/": "features.parquet",
                "Liczba rekordów": len(real_bundle.features_df),
                "Jednostka / Klucz": "report_id (1:1 z walidowanymi raportami)",
                "Opis zawartości": "513 rekordów analitycznych Point-in-Time (okna opadów 7/14/21d liczone do t-1 włącznie)",
            },
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    with tab_methodology:
        st.markdown("#### Założenia metodologiczne, kontrakt danych (`[GRZ-06]`) i wnioski z EDA (`[GRZ-11]`)")
        st.markdown(
            """
            1. **Zakres etapu `[GRZ-12]` (Eksploracja rzeczywistych obserwacji przed modelem):**
               - Aplikacja wczytuje rzeczywisty zbiór obserwacyjny z `data/processed/` (`N = 513` zweryfikowanych raportów w okresie `2025-09-01 – 2025-11-02`, obejmujących `28 z 30` powiatów woj. dolnośląskiego).
               - **Filtr gatunku dotyczy na tym etapie rzeczywistych obserwacji (`dominant_species`), a nie osobnego modelu ML dla gatunku.** Ze względu na fakt, że `37,8%` raportów ma etykietę `mieszane`, a `17,3%` nie deklaruje gatunku (`NULL`), osobne modele nadzorowane per gatunek dysponowałyby zbyt małą próbą (`19–79` rekordów).
            2. **Semantyka braków danych (`NULL` vs `0.0 szt./h`):**
               - **Brak raportów w powiecie (`reports_count == 0`) jest prezentowany na mapie, w kartach KPI i w tabeli jako `BRAK DANYCH (0 raportów — NULL)`**, a nie jako zerowy zbiór (`0.0 szt./h`).
               - W całym 63-dniowym sezonie `0` raportów mają 2 powiaty (`0217 powiat strzeliński` oraz `0262 powiat m. Legnica`), a na poziomie pojedynczych powiat-dni brak raportów występuje w `81,2%` komórek siatki (`1534 / 1890`).
               - Jawne raporty zerowego zbioru (`yield_pcs_per_h == 0.0`, tj. potwierdzone „puste koszyki”, `N = 45`) są zachowane jako twarde obserwacje negatywne w klasie `BRAK (< 5 szt./h)`.
            3. **Jednostka przestrzenna i uczciwość wizualizacji (`powiat`, TERYT `0201–0265`):**
               - Główną jednostką przestrzenną na mapie jest **powiat (`area_id`)**.
               - Punkty zgłoszeń (`ScatterplotLayer`) są wyświetlane wyłącznie dla wpisów ze zweryfikowaną miejscowością (`point_represents_specific_forest == True`, `479 / 513` wpisów). Raporty ogólnopowiatowe (`county_aggregate`, `34 / 513`) reprezentują wyłącznie poligon powiatu.
            4. **Odcięcie czasowe cech (`Point-in-Time Cutoff` z `[GRZ-10]`):**
               - Dla każdego raportu z datą zbioru `observation_date = t` okna opadów (`precip_lag_7d_mm`, `precip_lag_14d_mm`, `precip_lag_21d_mm`), temperatury i wilgotności gleby ERA5-Land są wyliczone wyłącznie z pełnych dób poprzedzających zbiór (`[t - k, t - 1]`, gdzie `feature_cutoff_date = t - 1`).
            """
        )


def render_demo_predictions_view(
    bundle: DatasetBundle,
    audit_samples: dict[str, Any],
) -> None:
    """
    Widok próbki demonstracyjnej (`data/demo/`, `is_demo=True`) ze Sprintu 1 ([GRZ-02], [GRZ-05]).
    """
    with st.sidebar:
        st.divider()
        available_dates = sorted({p["target_date"] for p in bundle.predictions}, reverse=True)
        selected_date = st.selectbox(
            "Data prognozy (demo)",
            options=available_dates if available_dates else ["2026-10-31"],
            help="Data docelowa w próbce demonstracyjnej data/demo/.",
        )

        available_species = [
            sp for sp in SPECIES_LABELS if any(p["species_filter"] == sp for p in bundle.predictions)
        ] or list(SPECIES_LABELS.keys())

        selected_species = st.selectbox(
            "Filtr gatunku (demo)",
            options=available_species,
            format_func=lambda sp: SPECIES_LABELS.get(sp, sp),
        )
        st.caption(f"Siedlisko BDL: {SPECIES_HABITAT_HINTS.get(selected_species, '—')}")

        st.divider()
        st.subheader("Filtr odległości")
        selected_city = st.selectbox(
            "Punkt odniesienia",
            options=list(REFERENCE_CITIES.keys()),
            index=0,
        )
        origin_lat, origin_lon = REFERENCE_CITIES[selected_city]

        radius_km = st.slider(
            "Promień od punktu [km]",
            min_value=20,
            max_value=160,
            value=120,
            step=10,
            help="Odległość w linii prostej (Haversine) do centroidu powiatu.",
        )

    st.markdown(
        f"<div class='status-banner status-banner-warn'>"
        f"<span class='source-badge' style='background:{PREDICTION_SOURCE_METADATA['DEMO_MOCK']['bg']};"
        f"color:{PREDICTION_SOURCE_METADATA['DEMO_MOCK']['color']};border:1px solid {PREDICTION_SOURCE_METADATA['DEMO_MOCK']['color']};'>"
        f"{PREDICTION_SOURCE_METADATA['DEMO_MOCK']['badge']}</span>"
        f"<b>Uwaga — dane demonstracyjne (`DEMO_MOCK_v0`, `is_demo = True`):</b> {bundle.status_message}</div>",
        unsafe_allow_html=True,
    )

    records, records_by_area = build_ranking_records(
        bundle=bundle,
        target_date=selected_date,
        species_filter=selected_species,
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        radius_km=float(radius_km),
    )
    in_radius_records = [r for r in records if r["in_radius"]]

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Powiaty w promieniu", f"{len(in_radius_records)} z {len(records)}")
    valid_yields = [r for r in in_radius_records if r["predicted_yield_pcs_per_h"] is not None]
    if valid_yields:
        best_rec = max(valid_yields, key=lambda r: float(r["predicted_yield_pcs_per_h"]))
        kpi2.metric(
            "Maksymalna prognoza (demo)",
            f"{best_rec['predicted_yield_pcs_per_h']:.1f} szt./h",
            delta=best_rec["area_name"],
            delta_color="off",
        )
    else:
        kpi2.metric("Maksymalna prognoza (demo)", "brak danych")

    bdl_covered_count = sum(1 for r in records if r["has_bdl_stand_data"])
    kpi3.metric("Powiaty z profilem BDL", f"{bdl_covered_count} z {len(records)}")
    valid_precip = [
        float(r["precip_lag_14d_mm"])
        for r in in_radius_records
        if r["precip_lag_14d_mm"] is not None
    ]
    kpi4.metric(
        "Średni opad skumulowany (14d)",
        f"{(sum(valid_precip) / len(valid_precip)):.1f} mm" if valid_precip else "brak danych",
    )

    render_legend(color_mode="predictions", show_bdl_stands=False)
    enriched_geojson = enrich_geojson_with_predictions(
        bundle.areas_geojson,
        records_by_area,
        color_mode="predictions",
    )
    polygon_layer = pdk.Layer(
        "GeoJsonLayer",
        data=enriched_geojson,
        opacity=0.72,
        stroked=True,
        filled=True,
        extruded=False,
        wireframe=True,
        get_fill_color="properties.fill_color",
        get_line_color="properties.line_color",
        get_line_width=140,
        line_width_min_pixels=1.5,
        pickable=True,
        auto_highlight=True,
    )
    view_state = pdk.ViewState(
        latitude=PILOT_REGION.center_lat,
        longitude=PILOT_REGION.center_lon,
        zoom=PILOT_REGION.default_zoom,
        pitch=0,
    )
    tooltip = {
        "html": (
            "<b>{tooltip_header}</b><br/>"
            "{tooltip_sub}<hr style='margin:4px 0;'/>"
            "{tooltip_bdl}"
        ),
        "style": {
            "backgroundColor": "#1F2421",
            "color": "#F7F6F2",
            "fontSize": "12px",
            "padding": "10px",
            "borderRadius": "4px",
        },
    }
    st.pydeck_chart(
        pdk.Deck(
            layers=[polygon_layer],
            initial_view_state=view_state,
            tooltip=tooltip,
            map_style="light",
        ),
        use_container_width=True,
    )
    if in_radius_records:
        st.dataframe(pd.DataFrame(in_radius_records), use_container_width=True, hide_index=True)


def render_result_and_data_quality_panel(
    pred_result: dict[str, Any],
    real_bundle: RealObservationsBundle,
    color_mode: str,
    selected_county_filter: str,
) -> None:
    """
    Renderuje **Panel informacji o wyniku i jakości danych (`[GRZ-18] #18`)**:
    - wyjaśnia, co oznacza kolor poligonu na mapie, podaje datę prognozy, datę danych i opisuje
      wartość `szt./h` jako szacunek wyuczony na raportach z `grzyby.pl` (`Warunek #1 i #3`),
    - prezentuje podgląd wybranego powiatu, cech pogodowych (7/14/21d, gleba, przymrozki)
      i siedliskowych BDL (`Zakres`),
    - podaje zakres treningu (`Train N=386`), pokrycie obszaru raportami oraz ograniczenia
      dokładności lokalizacji (`Warunek #2`),
    - wyświetla czytelne komunikaty dla braku danych (pogoda 21d, BDL, brak raportów) oraz
      dla niewspieranego gatunku (`Warunek #4`),
    - uwzględnia wyniki `[GRZ-17]`, nie deklaruje lokalnej pewności statystycznej i nie
      obiecuje gwarantowanych zbiorów (`Warunek #5 i Zakres`).
    """
    st.divider()
    st.markdown(
        "#### Panel informacji o wyniku, wybranym obszarze i jakości danych (`[GRZ-18]`)"
    )
    st.caption(
        "Wybierz powiat poniżej, aby sprawdzić dokładne znaczenie jego koloru na mapie, daty danych wejściowych, "
        "cechy pogodowo-leśne, pokrycie historycznymi raportami oraz ograniczenia modelu i dokładności lokalizacji."
    )

    records = pred_result["records"]
    records_by_area = pred_result["records_by_area"]
    all_area_options: dict[str, str] = {}
    for r in records:
        aid = r["area_id"]
        y_txt = (
            f"{float(r['predicted_yield_pcs_per_h']):.2f} szt./h ({r['abundance_class']})"
            if r["predicted_yield_pcs_per_h"] is not None
            else "NIEDOSTĘPNY (NULL)"
        )
        bdl_tag = "pełny BDL" if r["has_bdl_stand_data"] else "brak taksacji BDL (NULL)"
        all_area_options[aid] = f"{r['area_name']} (TERYT {aid}) — {y_txt} | {bdl_tag}"

    area_keys = list(all_area_options.keys())
    if selected_county_filter != "ALL" and selected_county_filter in area_keys:
        default_inspect_idx = area_keys.index(selected_county_filter)
    else:
        default_inspect_idx = 0

    inspected_area_id = st.selectbox(
        "Wybierz powiat do szczegółowego objaśnienia wyniku i jakości danych",
        options=area_keys,
        index=default_inspect_idx,
        format_func=lambda k: all_area_options[k],
    )

    info = build_area_result_and_quality_info(
        area_id=inspected_area_id,
        pred_result=pred_result,
        features_df=real_bundle.features_df,
        color_mode=color_mode,
    )

    dm = info["dates_and_result_meaning"]
    preview = info["area_weather_and_habitat_preview"]
    cov = info["training_scope_and_report_coverage"]
    alerts = info["missing_data_and_species_alerts"]
    trust = info["grz17_trust_and_no_local_certainty"]

    # 1. Alerty o brakach danych i niewspieranym gatunku (Warunek #4)
    if not alerts["is_species_supported"]:
        st.warning(f"**Komunikat o niewspieranym gatunku:** {alerts['species_status_message']}")
    else:
        st.info(f"**Status wybranego gatunku:** {alerts['species_status_message']}")

    for msg in alerts["missing_data_messages"]:
        st.warning(msg)

    # 2. Dwie kolumny główne: (A) Znaczenie koloru, wyniku i daty + (B) Podgląd cech pogodowych i siedliska BDL
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("##### 1. Znaczenie koloru na mapie, daty i definicja wyniku (`szt./h`)")
        st.markdown(
            f"<div style='padding:10px 14px;border:1px solid #DCD9D0;border-radius:4px;background:#FFFFFF;margin-bottom:8px;'>"
            f"<span style='display:inline-block;width:16px;height:16px;background:{dm['map_color_hex']};"
            f"border-radius:3px;vertical-align:middle;margin-right:8px;border:1px solid #333;'></span>"
            f"<b>Kolor na mapie ({dm['map_color_hex']}):</b> <code>{dm['map_color_scale_label']}</code><br/>"
            f"<span style='font-size:0.88rem;color:#2E3532;'>{dm['map_color_meaning']}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"- **Szacowany wynik dla powiatu `{info['area_name']} ({info['area_id']})`:** **`{dm['predicted_value_label']}`**\n"
            f"- **Data docelowa prognozy (`target_date`):** `{dm['forecast_target_date']}` (horyzont: `+{dm['horizon_days']} dni`)\n"
            f"- **Data odcięcia danych pogodowych (`issued_at`):** `{dm['weather_data_cutoff_date']}` "
            f"(okno 7d: `{dm['weather_window_7d_range']}`, okno 21d: `{dm['weather_window_21d_range']}`)\n"
            f"- **Data i wersja danych leśnych / granic:** `{dm['forest_bdl_data_version']}`\n"
            f"- **Okres źródłowych raportów o zbiorach:** `{dm['reports_dataset_period']}`\n"
            f"- **Co oznacza jednostka `{dm['target_unit']}` (szacunek z raportów):** {dm['unit_explanation']}"
        )

    with col_right:
        st.markdown(
            f"##### 2. Podgląd obszaru `{info['area_name']}` — cechy pogodowe (`{dm['weather_data_cutoff_date']}`) i BDL"
        )

        def _fmt(v: Any, unit: str = "", digits: int = 1, null_txt: str = "NULL (brak danych)") -> str:
            if v is None or pd.isna(v):
                return null_txt
            return f"{float(v):.{digits}f}{(' ' + unit) if unit else ''}"

        preview_rows = [
            {"Cecha / Atrybut": "Jednostka przestrzenna i powierzchnia", "Wartość w powiecie": f"powiat TERYT {preview['area_id']} ({_fmt(preview['total_area_km2'], 'km²')}, odl. {_fmt(preview['distance_km'], 'km')})"},
            {"Cecha / Atrybut": "Status historii pogodowej [GRZ-15]", "Wartość w powiecie": f"{preview['history_completeness']} (brakujące dni z 21d: {preview['missing_weather_days_21d']})"},
            {"Cecha / Atrybut": "Skumulowany opad 7d / 14d / 21d (ERA5-Land)", "Wartość w powiecie": f"{_fmt(preview['precip_lag_7d_mm'], 'mm')} / {_fmt(preview['precip_lag_14d_mm'], 'mm')} / {_fmt(preview['precip_lag_21d_mm'], 'mm')}"},
            {"Cecha / Atrybut": "Temperatura min. nocna (doba odcięcia)", "Wartość w powiecie": _fmt(preview["temp_min_night_c"], "°C")},
            {"Cecha / Atrybut": "Modelowana wilgotność i temp. gleby 0–7 cm", "Wartość w powiecie": f"{_fmt(preview['soil_moisture_0_7cm_m3m3'], 'm³/m³', digits=3)} | {_fmt(preview['soil_temperature_0_7cm_c'], '°C')}"},
            {"Cecha / Atrybut": "Lesistość powiatu ogółem (BDL / GUS)", "Wartość w powiecie": _fmt(preview["forest_cover_pct"], "%")},
            {"Cecha / Atrybut": "Udział sosny / dębu i buka / świerka (BDL D-STAN)", "Wartość w powiecie": f"Sosna: {_fmt(preview['pine_share_pct'], '%', null_txt='NULL (brak BDL)')} | Dąb/Buk: {_fmt(preview['oak_beech_share_pct'], '%', null_txt='NULL (brak BDL)')} | Świerk: {_fmt(preview['spruce_share_pct'], '%', null_txt='NULL (brak BDL)')}"},
            {"Cecha / Atrybut": "Średni wiek drzewostanu i uwilgotnienie BDL", "Wartość w powiecie": f"{_fmt(preview['mean_stand_age_years'], 'lat', null_txt='NULL (brak BDL)')} | {preview['dominant_moisture_type'] or 'NULL (brak BDL)'}"},
            {"Cecha / Atrybut": "Lokalna pewność statystyczna", "Wartość w powiecie": "NIE WYZNACZONO (brak lokalnego przedziału ufności)"},
        ]
        st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

    # 3. Zakres treningu, pokrycie raportami, ograniczenia lokalizacji oraz wyniki [GRZ-17] (Warunek #2 i #5)
    col_cov, col_lim = st.columns(2)

    with col_cov:
        st.markdown("##### 3. Zakres treningu i pokrycie wybranego powiatu raportami (`grzyby.pl`)")
        hist_mean_str = (
            f"{cov['county_historical_mean_yield_pcs_per_h']:.2f} szt./h"
            if cov["county_historical_mean_yield_pcs_per_h"] is not None
            else "NULL (0 raportów w historii)"
        )
        st.markdown(
            f"- **Zakres zbioru treningowego modelu (`Train`):** `{cov['training_period']}` "
            f"(**`N = {cov['training_reports_count']}`** raportów ogółem, pokrycie: `{cov['training_covered_counties']}`)\n"
            f"- **Zakres odłożonego zbioru testowego (`Test Out-of-Time`, `[GRZ-17]`):** `{cov['heldout_test_period']}` "
            f"(**`N = {cov['heldout_test_reports_count']}`** raportów, pokrycie: `{cov['heldout_test_covered_counties']}`)\n"
            f"- **Pokrycie wybranego powiatu (`{info['area_name']}`, TERYT `{info['area_id']}`):**\n"
            f"  - Raporty ogółem w sezonie: **`{cov['county_total_reports']}`** "
            f"(w `Train`: **`{cov['county_train_reports']}`**, w `Test`: **`{cov['county_test_reports']}`**)\n"
            f"  - Dokładność lokalizacji raportów w powiecie: **`{cov['county_point_precise_reports']}`** z miejscowością (`point_precise`) "
            f"oraz **`{cov['county_aggregate_reports']}`** ogólnopowiatowych (`county_aggregate`)\n"
            f"  - Historyczna średnia z raportów w powiecie: **`{hist_mean_str}`** "
            f"(puste koszyki `0/h`: `{cov['county_zero_harvest_reports']}`, ostatni raport: `{cov['county_last_report_date'] or 'brak'}`)\n"
            f"- **Wynik testowy `[GRZ-17]` w tym powiecie:** {trust['county_evaluation_message']}"
        )

    with col_lim:
        st.markdown("##### 4. Ograniczenia dokładności lokalizacji, wnioski `[GRZ-17]` i brak gwarancji zbiorów")
        lim_bullets = "\n".join(f"- {item}" for item in cov["location_accuracy_limitations"])
        st.markdown(
            f"{lim_bullets}\n"
            f"- **Ocena horyzontowa (`[GRZ-17]`):** {trust['horizon_evaluation_message']}\n"
            f"- **Zaniżanie skrajnych wysypów (`[GRZ-17]`):** {trust['extreme_yield_underestimation_note']}\n"
            f"- **Zakaz deklarowania lokalnej pewności statystycznej:** {trust['local_certainty_disclaimer']}\n"
            f"- **Brak gwarancji zbiorów:** **{trust['no_guaranteed_harvest_disclaimer']}**"
        )


def render_forecast_map_view(
    real_bundle: RealObservationsBundle,
    audit_samples: dict[str, Any],
    prediction_engine: str = "ML_MODEL",
) -> None:
    """
    Główny widok mapy prognoz zasilanej wytrenowanym potokiem ML (`RandomForestRegressor` /
    `RandomForestClassifier`, [GRZ-14] + [GRZ-15] + [GRZ-16]) lub jawnym wskaźnikiem regułowym
    (`RULE_SUITABILITY_INDEX_v1.0`), z wyraźnym rozróżnieniem źródeł i obsługą obszarów niedostępnych.
    """
    source_meta = PREDICTION_SOURCE_METADATA[prediction_engine]
    precomputed_df = get_cached_precomputed_predictions(_file_signature(PROCESSED_DIR / "predictions.csv"))

    min_d = datetime.date.fromisoformat(APP_FORECAST_MIN_DATE)
    max_d = datetime.date.fromisoformat(APP_FORECAST_MAX_DATE)
    default_d = datetime.date.fromisoformat(APP_FORECAST_DEFAULT_DATE)

    with st.sidebar:
        st.divider()
        st.subheader("1. Data docelowa i horyzont prognozy")

        scenario_presets = {
            "custom": "Dowolna data z kalendarza",
            "2025-10-19": "Szczyt października (2025-10-19 — pełne dane, prekomputowane CSV)",
            "2025-10-25": "Późny październik (2025-10-25 — pełne dane, wysyp jesienny)",
            "2025-10-05": "Wczesny październik (2025-10-05 — przeliczenie na żywo z potoku)",
            "2025-08-11": "Niepełna historia 21d (2025-08-11 — test obszarów NIEDOSTĘPNYCH)",
            "2025-11-08": "Poza archiwum pogody (2025-11-08, H=1 — test braku danych)",
        }
        selected_preset = st.selectbox(
            "Szybki wybór scenariusza",
            options=list(scenario_presets.keys()),
            format_func=lambda k: scenario_presets[k],
            index=1,
            help="Pozwala szybko przełączyć datę między pełnym zakresem a przypadkami niepełnej historii pogodowej.",
        )

        picker_default = (
            datetime.date.fromisoformat(selected_preset)
            if selected_preset != "custom"
            else default_d
        )
        picked_target_date = st.date_input(
            "Data docelowa prognozy (`target_date`)",
            value=picker_default,
            min_value=min_d,
            max_value=max_d,
            key=f"forecast_date_{prediction_engine}_{selected_preset}",
            help=(
                f"Pełna 21-dniowa historia pogodowa dostępna jest dla dat 2025-08-22 .. 2025-11-06 (dla H=1). "
                f"Dla wcześniejszych lub późniejszych dat obszary bez pełnego okna 21d są oznaczane jako NIEDOSTĘPNE."
            ),
        )
        target_date_str = picked_target_date.isoformat()

        horizon_days = st.radio(
            "Horyzont wyprzedzenia prognozy (`horizon_days`)",
            options=[1, 2, 3],
            format_func=lambda h: f"+{h} {'dzień' if h == 1 else 'dni'} (odcięcie pogody: t - {h})",
            horizontal=True,
        )

        force_live = st.checkbox(
            "Wymuś przeliczenie na żywo z `.joblib`",
            value=False,
            disabled=(prediction_engine != "ML_MODEL"),
            help=(
                f"Domyślnie dla H=1 i zakresu {PRECOMPUTED_START_DATE}..{PRECOMPUTED_END_DATE} "
                f"wybierany jest przygotowany wynik z data/processed/predictions.csv; dla pozostałych dat "
                f"lub horyzontów H=2,3 potok ML uruchamia się automatycznie na żywo."
            ),
        )

        st.divider()
        st.subheader("2. Filtr gatunku (mnożnik siedliskowy BDL)")
        selected_species = st.selectbox(
            "Gatunek grzyba (`species_filter`)",
            options=list(FORECAST_UI_SPECIES_OPTIONS.keys()),
            format_func=lambda k: FORECAST_UI_SPECIES_OPTIONS.get(k, k),
            index=0,
            help=(
                "Główny model przewiduje ogólną wydajność zbioru (`all`, szt./h), a dla 5 wspieranych grup "
                "stosowany jest jawny mnożnik siedliskowy BDL. Wybór 'Inny / niewspierany gatunek' demonstruje "
                "obsługę niewspieranego gatunku ([GRZ-18] Warunek #4)."
            ),
        )
        st.caption(
            f"Preferowane siedlisko BDL: "
            f"{SPECIES_HABITAT_HINTS.get(selected_species, 'Gatunek spoza słownika wspieranych grup siedliskowych BDL (brak dedykowanego mnożnika).')}"
        )

        st.divider()
        st.subheader("3. Obszar i promień odległości")
        county_options = {"ALL": "Wszystkie powiaty (30 jednostek TERYT 02)"}
        for aid, aprops in sorted(
            real_bundle.areas_by_id.items(), key=lambda kv: kv[1].get("area_name", kv[0])
        ):
            county_options[aid] = f"{aprops.get('area_name', aid)} (TERYT {aid})"

        selected_county = st.selectbox(
            "Filtr jednostki przestrzennej (powiat)",
            options=list(county_options.keys()),
            format_func=lambda k: county_options[k],
            index=0,
        )

        selected_city = st.selectbox(
            "Punkt odniesienia odległości",
            options=list(REFERENCE_CITIES.keys()),
            index=0,
        )
        origin_lat, origin_lon = REFERENCE_CITIES[selected_city]

        radius_km = st.slider(
            "Promień od punktu [km]",
            min_value=20,
            max_value=160,
            value=160,
            step=10,
            help="Odległość w linii prostej (Haversine) do centroidu powiatu.",
        )

    # --- URUCHOMIENIE PREDYKCJI / WYBÓR GOTOWEGO WYNIKU ([GRZ-16] Warunek #1) ---
    pred_result = generate_predictions_for_date(
        target_date=target_date_str,
        horizon_days=int(horizon_days),
        species_filter=selected_species,
        prediction_engine=prediction_engine,
        areas_by_id=real_bundle.areas_by_id,
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        radius_km=float(radius_km),
        region_filter=selected_county,
        precomputed_df=precomputed_df,
        force_live=bool(force_live),
    )

    records = pred_result["records"]
    records_by_area = pred_result["records_by_area"]
    in_filter_records = [r for r in records if r["in_radius"]]
    available_records = [r for r in in_filter_records if r["is_available"]]
    unavailable_records = [r for r in in_filter_records if not r["is_available"]]

    # Dołącz historyczne raporty z wybranego dnia (wyłącznie kontrolnie w tabeli)
    day_obs_df = real_bundle.features_df[
        real_bundle.features_df["observation_date"].astype(str) == target_date_str
    ]
    obs_mean_by_area: dict[str, tuple[float, int]] = {}
    if not day_obs_df.empty:
        for aid, grp in day_obs_df.groupby("region_id"):
            obs_mean_by_area[str(aid).zfill(4)] = (
                round(float(grp["yield_pcs_per_h"].mean()), 1),
                int(len(grp)),
            )

    # --- BANER ŹRÓDŁA (WYRAŹNE ROZDZIELENIE ML vs REGUŁOWY vs DEMO — Warunek #4) ---
    st.markdown(
        f"<div class='status-banner' style='border-left-color:{source_meta['color']};background-color:{source_meta['bg']};'>"
        f"<span class='source-badge' style='background:{source_meta['color']};color:#FFFFFF;'>{source_meta['badge']}</span>"
        f"<b>{source_meta['label']}</b> &nbsp;|&nbsp; "
        f"Tryb wykonania: <code>{pred_result['execution_summary']}</code> &nbsp;|&nbsp; "
        f"<code>is_demo = False</code>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # --- PASEK KONTEKSTOWY (DATA DOCELOWA, ODCIĘCIE, JEDNOSTKA, OBSZAR — Warunek #2) ---
    st.markdown(
        f"<div class='context-strip'>"
        f"<b>Data docelowa prognozy (<code>target_date</code>):</b> <code>{pred_result['target_date']}</code> "
        f"&nbsp;|&nbsp; <b>Odcięcie pogody (<code>issued_at = t - {pred_result['horizon_days']}d</code>):</b> <code>{pred_result['issued_at']}</code> "
        f"&nbsp;|&nbsp; <b>Jednostka wyniku:</b> <code>{pred_result['target_unit']} (szacunek z raportów grzyby.pl)</code> "
        f"&nbsp;|&nbsp; <b>Jednostka przestrzenna:</b> <code>powiat (TERYT 0201–0265)</code> "
        f"&nbsp;|&nbsp; <b>Gatunek:</b> <code>{FORECAST_UI_SPECIES_OPTIONS.get(selected_species, selected_species)}</code>"
        f"</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Jak przejść główny scenariusz prezentacji (4 kroki — bez pomocy autora)", expanded=False):
        st.markdown(
            "1. **Krok 1 — Data i gatunek:** W lewym pasku wybierz scenariusz daty (np. *Szczyt października `2025-10-19`* "
            "lub *Wczesny październik `2025-10-05`* dla przeliczenia na żywo) oraz gatunek grzyba.\n"
            "2. **Krok 2 — Punkt startowy i promień:** Wybierz miasto odniesienia (np. *Wrocław*) i ustaw suwak "
            "*Promień od punktu [km]* (np. na `60 km`), aby odfiltrować mapę i **Ranking obszarów** pod mapą.\n"
            "3. **Krok 3 — Objaśnienie koloru i danych:** Najedź kursorem na powiat na mapie lub wskaż go w "
            "**Panelu informacji o wyniku i jakości danych** pod mapą, aby sprawdzić pogodę z okna `21d`, lasy BDL i pokrycie raportami.\n"
            "4. **Krok 4 — Przypadki brzegowe i audyt:** Wybierz scenariusz `2025-08-11` (test niepełnej historii 21d $\\rightarrow$ "
            "`NIEDOSTĘPNY / NULL`) lub przejdź do zakładki *Weryfikacja zgodności mapy z modelem (1:1)*."
        )

    freshness_info = get_cached_predictions_freshness(
        _file_signature(PROCESSED_DIR / "predictions.csv"),
        _file_signature(PROCESSED_DIR / "refresh_manifest.json"),
    )
    freshness_status = str(freshness_info.get("freshness_status") or "")
    if freshness_status in {"MISSING", "INVALID_OR_EMPTY"}:
        st.warning(
            f"**Brak prekomputowanego pliku `predictions.csv` (`{freshness_status}`):** "
            f"Aplikacja automatycznie przełączyła się na przeliczanie prognoz na żywo z zapisanego potoku ML "
            f"(`models/rf_yield_pipeline.joblib`). Aby odtworzyć plik CSV i manifest, uruchom: "
            f"`python scripts/refresh_demo_data.py`."
        )
    elif freshness_info.get("is_stale"):
        max_target = freshness_info.get("target_date_max", PRECOMPUTED_END_DATE)
        min_target = freshness_info.get("target_date_min", PRECOMPUTED_START_DATE)
        age_days = freshness_info.get("age_days_since_max_target")
        ref_date = freshness_info.get("reference_date", "")
        refreshed_at = freshness_info.get("refreshed_at_utc")
        age_note = f" (sprzed {age_days} dni względem `{ref_date}`)" if age_days is not None and ref_date else ""
        manifest_note = f" | Ostatnie odświeżenie manifestu: `{refreshed_at}`" if refreshed_at else ""
        st.warning(
            f"**Wyniki archiwalne (`{freshness_status or 'STALE_ARCHIVE'}`, `[GRZ-20]`):** "
            f"Oglądasz **zapisane wyniki historyczne z sezonu 2025** "
            f"(zakres prekomputowanych prognoz: `{min_target}` .. `{max_target}`, "
            f"ostatnia data docelowa: `{max_target}`{age_note}), **a nie bieżącą prognozę „na dziś”**. "
            f"Aktualizacja do bieżącej prognozy wymaga odświeżenia danych pogodowych.{manifest_note}"
        )

    if not pred_result.get("is_species_supported", True):
        st.warning(
            f"**Niewspierany gatunek (`[GRZ-18]`):** {pred_result['unsupported_species_message']}"
        )

    if int(pred_result["horizon_days"]) >= 2:
        st.info(
            f"**Ograniczenie dla horyzontu H = {pred_result['horizon_days']} dni (`[GRZ-17]`):** "
            f"Zgodnie z oceną na odłożonym zbiorze testowym (`N = 127`) klasyfikator obfitości poprawia baseline powiatowy "
            f"(`0.3918`) wyłącznie dla **H = 1 dzień** (`0.4518`), natomiast dla **H = 2–3 dni** jego skuteczność spada poniżej "
            f"prostej dominanty powiatowej (`0.369–0.381`). Wynik traktuj wyłącznie poglądowo."
        )

    if not in_filter_records:
        st.warning(
            f"**Pusty filtr przestrzenny (0 powiatów w zasięgu):** "
            f"Żaden powiat z aktywnego filtra (`{county_options.get(selected_county, selected_county)}`) "
            f"nie ma środka geometrycznego (centroidu) w promieniu `{int(radius_km)} km` od punktu `{selected_city}`. "
            f"Zwiększ suwak *Promień od punktu [km]* na pasku bocznym lub wybierz *Wszystkie powiaty*."
        )
    elif unavailable_records:
        st.warning(
            f"**Obszary niedostępne ({len(unavailable_records)} z {len(in_filter_records)} powiatów w filtrze):** "
            f"Dla daty docelowej `{pred_result['target_date']}` (odcięcie pogody `{pred_result['issued_at']}`) "
            f"brakuje pełnej 21-dniowej historii pogodowej ERA5-Land (`PARTIAL_HISTORY` / `NO_WEATHER_HISTORY`). "
            f"Zgodnie z kontraktem danych obszary bez wystarczających danych zostały jawnie oznaczone jako **NIEDOSTĘPNE** "
            f"(`predicted_yield_pcs_per_h = NULL`) zamiast generować fałszywą prognozę."
        )

    # --- KARTY KPI ---
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Dostępność prognozy w filtrze",
        f"{len(available_records)} z {len(in_filter_records)} pow.",
        delta=(
            "Pusty filtr przestrzenny (0 pow.)"
            if not in_filter_records
            else f"Niedostępne (brak danych): {len(unavailable_records)} pow."
        ),
        delta_color="off",
    )
    if available_records:
        best_rec = max(available_records, key=lambda r: float(r["predicted_yield_pcs_per_h"]))
        mean_pred = sum(float(r["predicted_yield_pcs_per_h"]) for r in available_records) / len(available_records)
        wysyp_cnt = sum(1 for r in available_records if r["abundance_class"] == "WYSYP")
        kpi2.metric(
            f"Najwyższa prognoza ({source_meta['badge']})",
            f"{best_rec['predicted_yield_pcs_per_h']:.2f} {pred_result['target_unit']}",
            delta=f"{best_rec['area_name']} ({best_rec['area_id']})",
            delta_color="off",
        )
        kpi3.metric(
            "Średnia prognoza w filtrze",
            f"{mean_pred:.2f} {pred_result['target_unit']}",
            delta=f"Powiaty w klasie WYSYP (>20 szt./h): {wysyp_cnt}",
            delta_color="off",
        )
        kpi4.metric(
            "Wersja i jednostka wyniku",
            pred_result["target_unit"],
            delta=f"{pred_result['model_version']}",
            delta_color="off",
        )
    elif not in_filter_records:
        kpi2.metric("Najwyższa prognoza", "BRAK W PROMIENIU", delta="0 powiatów spełnia filtr odległości", delta_color="off")
        kpi3.metric("Średnia prognoza w filtrze", "NULL", delta="Zwiększ promień lub wybierz Wszystkie powiaty", delta_color="off")
        kpi4.metric("Wersja i jednostka wyniku", pred_result["target_unit"], delta=pred_result["model_version"], delta_color="off")
    else:
        kpi2.metric("Najwyższa prognoza", "NIEDOSTĘPNA", delta="Brak wystarczających danych", delta_color="off")
        kpi3.metric("Średnia prognoza w filtrze", "NULL", delta="Wymagane pełne okno 21d", delta_color="off")
        kpi4.metric("Wersja i jednostka wyniku", pred_result["target_unit"], delta=pred_result["model_version"], delta_color="off")

    # --- ZAKŁADKI WIDOKU PROGNOZ ([GRZ-16]) ---
    tab_map, tab_audit, tab_compare = st.tabs(
        [
            f"Mapa prognoz ({source_meta['badge']}) i ranking powiatów",
            "Weryfikacja zgodności mapy z bezpośrednim wywołaniem modelu (1:1)",
            "Rozdzielenie źródeł (ML vs Regułowy vs Demo) i metadane",
        ]
    )

    with tab_map:
        c1, c2 = st.columns([5, 2])
        with c1:
            color_mode = st.radio(
                "Skala kolorów na mapie",
                options=["yield_scale", "predictions", "region_bdl"],
                format_func=lambda m: {
                    "yield_scale": "Skala ciągła wyniku [szt./h] (5 przedziałów + Niedostępny)",
                    "predictions": "3 klasy obfitości (BRAK <5 / ŚREDNIO 5–20 / WYSYP >20 szt./h)",
                    "region_bdl": "Tło siedliskowe: lesistość BDL [%]",
                }[m],
                horizontal=True,
            )
        with c2:
            bdl_available = bool(audit_samples.get("bdl_stands_geojson"))
            show_bdl_stands = st.checkbox(
                "Nałóż wydzielenia BDL (N=105)",
                value=False,
                help="Warstwa wektorowa 105 wydzieleń leśnych BDL w 7 klastrach na Dolnym Śląsku.",
            )

        st.markdown(
            f"#### Mapa prognoz wysypu grzybów (`{pred_result['target_unit']}`) — "
            f"data docelowa: `{pred_result['target_date']}` "
            f"(odcięcie pogody: `{pred_result['issued_at']}`, źródło: `{source_meta['badge']}`)"
        )

        render_legend(
            color_mode=color_mode,
            show_bdl_stands=(show_bdl_stands and bdl_available),
            show_report_points=False,
        )

        enriched_geojson = enrich_geojson_with_predictions(
            real_bundle.areas_geojson,
            records_by_area,
            color_mode=color_mode,
        )

        polygon_layer = pdk.Layer(
            "GeoJsonLayer",
            data=enriched_geojson,
            opacity=0.78,
            stroked=True,
            filled=True,
            extruded=False,
            wireframe=True,
            get_fill_color="properties.fill_color",
            get_line_color="properties.line_color",
            get_line_width=140,
            line_width_min_pixels=1.5,
            pickable=True,
            auto_highlight=True,
        )
        deck_layers = [polygon_layer]

        if show_bdl_stands and bdl_available:
            enriched_bdl = enrich_bdl_stands_geojson(audit_samples.get("bdl_stands_geojson"))
            if enriched_bdl:
                deck_layers.append(
                    pdk.Layer(
                        "GeoJsonLayer",
                        data=enriched_bdl,
                        opacity=0.88,
                        stroked=True,
                        filled=True,
                        extruded=False,
                        get_fill_color="properties.fill_color",
                        get_line_color="properties.line_color",
                        get_line_width=35,
                        line_width_min_pixels=1.2,
                        pickable=True,
                        auto_highlight=True,
                    )
                )

        deck_layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=[
                    {
                        "tooltip_header": f"Punkt odniesienia odległości: {selected_city}",
                        "tooltip_sub": f"Promień filtra: <b>{radius_km} km</b>",
                        "tooltip_bdl": f"Współrzędne WGS84: <code>{origin_lat:.4f}, {origin_lon:.4f}</code>",
                        "lat": origin_lat,
                        "lon": origin_lon,
                    }
                ],
                get_position="[lon, lat]",
                get_fill_color=[35, 78, 112, 235],
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=2,
                get_radius=4000,
                pickable=True,
            )
        )

        view_state = pdk.ViewState(
            latitude=PILOT_REGION.center_lat,
            longitude=PILOT_REGION.center_lon,
            zoom=PILOT_REGION.default_zoom,
            pitch=0,
        )
        tooltip = {
            "html": (
                "<b>{tooltip_header}</b><br/>"
                "{tooltip_sub}<hr style='margin:4px 0;'/>"
                "{tooltip_bdl}"
            ),
            "style": {
                "backgroundColor": "#1F2421",
                "color": "#F7F6F2",
                "fontSize": "12px",
                "padding": "10px",
                "borderRadius": "4px",
            },
        }
        st.pydeck_chart(
            pdk.Deck(
                layers=deck_layers,
                initial_view_state=view_state,
                tooltip=tooltip,
                map_style="light",
            ),
            use_container_width=True,
        )

        st.caption(
            f"Źródło prognozy: {source_meta['badge']} ({pred_result['model_version']}) | "
            f"Data docelowa: {pred_result['target_date']} | Odcięcie cech pogodowych: {pred_result['issued_at']} | "
            f"Jednostka wyniku: {pred_result['target_unit']} (szacunek z raportów) | "
            f"Jednostka przestrzenna: powiat (GUGiK PRG, 30 powiatów woj. dolnośląskiego, EPSG:4326)."
        )

        # --- PANEL INFORMACJI O WYNIKU I JAKOŚCI DANYCH ([GRZ-18] #18) ---
        render_result_and_data_quality_panel(
            pred_result=pred_result,
            real_bundle=real_bundle,
            color_mode=color_mode,
            selected_county_filter=selected_county,
        )

        st.divider()
        ranking_res = build_area_ranking(
            records=in_filter_records,
            radius_km=float(radius_km),
            origin_label=selected_city,
            enforce_radius_filter=(selected_county == "ALL"),
        )
        ranked_records = ranking_res["ranked_records"]

        st.markdown(
            f"#### Ranking obszarów w promieniu `{int(radius_km)} km` od `{selected_city}` "
            f"(na dzień `{pred_result['target_date']}` — {ranking_res['available_count']} dostępnych, "
            f"{ranking_res['unavailable_count']} niedostępnych)"
        )
        st.caption(DISTANCE_METHODOLOGY_NOTE)
        if not ranked_records:
            st.warning("Żaden powiat nie mieści się w aktywnym filtrze odległości/powiatu.")
        else:
            table_rows = []
            for r in ranked_records:
                obs_info = obs_mean_by_area.get(r["area_id"])
                table_rows.append(
                    {
                        "Pozycja": r["rank_label"],
                        "TERYT": r["area_id"],
                        "Powiat": r["area_name"],
                        "Odległość do centroidu [km]": r["distance_km"],
                        "Dostępność": "DOSTĘPNY" if r["is_available"] else "NIEDOSTĘPNY",
                        "Prognoza ML [szt./h]": r["ml_yield_pcs_per_h"],
                        "Wskaźnik regułowy [szt./h]": r["rule_based_yield_pcs_per_h"],
                        "Klasa (aktywne źródło)": r["abundance_class"],
                        "Klasyfikator ML": r["abundance_class_classifier"],
                        "Kompletność danych (heurystyka)": r["confidence_score"],
                        "Status historii [GRZ-15]": r["history_completeness"],
                        "Opad 21d [mm]": r["precip_lag_21d_mm"],
                        "Temp. min [°C]": r["temp_min_night_c"],
                        "Lesistość [%]": r["forest_cover_pct"],
                        "Raport grzyby.pl z tego dnia [szt./h]": (
                            f"{obs_info[0]:.1f} (n={obs_info[1]})" if obs_info else "brak wpisu"
                        ),
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    with tab_audit:
        st.markdown("#### Audyt zgodności 1:1 wartości na mapie z bezpośrednim wywołaniem modelu `.joblib`")
        st.caption(
            "Dla 6 wybranych powiatów (w tym powiatu bez profilu BDL `0218` oraz powiatu bez raportów w treningu `0217`) "
            "porównujemy wartość przekazaną do poligonu na mapie PyDeck (`enriched_geojson`) z niezależnym, "
            "bezpośrednim wywołaniem `joblib.load('models/rf_yield_pipeline.joblib').predict(...)`."
        )
        if prediction_engine != "ML_MODEL":
            st.info(
                "Obecnie wybrany jest tryb **Wskaźnika Regułowego (`RULE_BASED_INDEX`)**. "
                "Przełącz w panelu bocznym tryb na **`[ML] Mapa prognoz modelu`** — poniższy audyt "
                "weryfikuje zgodność warstwy mapy ML dla bieżącej daty i gatunku."
            )
            ml_for_audit = generate_predictions_for_date(
                target_date=target_date_str,
                horizon_days=int(horizon_days),
                species_filter=selected_species,
                prediction_engine="ML_MODEL",
                areas_by_id=real_bundle.areas_by_id,
                precomputed_df=precomputed_df,
                force_live=bool(force_live),
            )
            geo_for_audit = enrich_geojson_with_predictions(
                real_bundle.areas_geojson,
                ml_for_audit["records_by_area"],
                color_mode="yield_scale",
            )
        else:
            geo_for_audit = enriched_geojson

        in_filter_ids = {r["area_id"] for r in in_filter_records}
        default_audit_ids = ["0201", "0206", "0208", "0213", "0218", "0217"]
        if prediction_engine == "ML_MODEL" and in_filter_ids:
            audit_sample_ids = [aid for aid in default_audit_ids if aid in in_filter_ids]
            if not audit_sample_ids:
                audit_sample_ids = sorted(in_filter_ids)[:6]
        else:
            audit_sample_ids = default_audit_ids

        ver_res = verify_map_predictions_against_direct_model(
            enriched_geojson=geo_for_audit,
            target_date=target_date_str,
            horizon_days=int(horizon_days),
            species_filter=selected_species,
            sample_area_ids=audit_sample_ids,
        )
        if ver_res["all_match"]:
            st.success(
                f"ZGODNOŚĆ 1:1 POTWIERDZONA dla wszystkich {ver_res['checked_counties_count']} sprawdzonych powiatów "
                f"(data: `{ver_res['target_date']}`, gatunek: `{ver_res['species_filter']}`, model: `{ver_res['model_version']}`)."
            )
        else:
            st.error("Wykryto rozbieżność pomiędzy warstwą mapy a bezpośrednim wywołaniem modelu!")

        st.dataframe(pd.DataFrame(ver_res["checks"]), use_container_width=True, hide_index=True)

    with tab_compare:
        st.markdown("#### Jawne rozdzielenie źródeł danych i wyników w aplikacji (`[GRZ-16] Warunek #4`)")
        sources_table = [
            {
                "Odznaka w UI": PREDICTION_SOURCE_METADATA["ML_MODEL"]["badge"],
                "Wersja / Identyfikator": "rf_pipeline_v1.0",
                "Flaga is_demo": False,
                "Źródło obliczeń": "models/rf_yield_pipeline.joblib + data/processed/predictions.csv",
                "Opis": "Wytrenowany model RandomForestRegressor + RandomForestClassifier z potokiem imputacji i kodowania ([GRZ-14]).",
            },
            {
                "Odznaka w UI": PREDICTION_SOURCE_METADATA["RULE_BASED_INDEX"]["badge"],
                "Wersja / Identyfikator": "RULE_SUITABILITY_INDEX_v1.0",
                "Flaga is_demo": False,
                "Źródło obliczeń": "compute_rule_based_suitability_yield() w src/prediction_service.py",
                "Opis": "Deterministyczny Jawny Wskaźnik Warunków (opad 21d, wilg. gleby, przymrozki, lesistość BDL — Tor A z docs/data_audit.md).",
            },
            {
                "Odznaka w UI": PREDICTION_SOURCE_METADATA["REAL_OBSERVATIONS"]["badge"],
                "Wersja / Identyfikator": "reports.parquet / features.parquet (N=513)",
                "Flaga is_demo": False,
                "Źródło obliczeń": "data/processed/ (grzyby.pl + ERA5-Land + BDL)",
                "Opis": "Rzeczywiste, historyczne raporty grzybiarzy bez predykcji modelowej ([GRZ-12]).",
            },
            {
                "Odznaka w UI": PREDICTION_SOURCE_METADATA["DEMO_MOCK"]["badge"],
                "Wersja / Identyfikator": "DEMO_MOCK_v0",
                "Flaga is_demo": True,
                "Źródło obliczeń": "data/demo/predictions_demo.csv",
                "Opis": "Wyłącznie syntetyczna próbka interfejsu ze Sprintu 1 — nigdy nie mieszana z danymi produkcyjnymi.",
            },
        ]
        st.dataframe(pd.DataFrame(sources_table), use_container_width=True, hide_index=True)

        meta_path = MODELS_DIR / "model_metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            st.markdown("#### Metadane aktywnego potoku ML (`models/model_metadata.json`)")
            reg_m = meta["evaluation_and_baseline_comparison"]["regression_comparison_on_test"][
                "random_forest_regressor_primary"
            ]["test_metrics"]
            clf_m = meta["evaluation_and_baseline_comparison"]["classification_comparison_on_test"][
                "random_forest_classifier_primary"
            ]["test_metrics"]
            st.markdown(
                f"- **Wersja modelu:** `{meta['model_version']}` (`trained_at`: `{meta['trained_at']}`)\n"
                f"- **Okres treningu (`Train`, N=386):** `{meta['training_dates']['train_date_min']}` – `{meta['training_dates']['train_date_max']}`\n"
                f"- **Okres testu Out-of-Time (`Test`, N=127):** `{meta['training_dates']['test_date_min']}` – `{meta['training_dates']['test_date_max']}`\n"
                f"- **Cel i jednostka:** `{meta['target']['primary_regression_target']}` $\\rightarrow$ **`{meta['target']['target_unit']}`**\n"
                f"- **Wynik testowy regresji:** MAE = **`{reg_m['mae_pcs_per_h']} szt./h`**, RMSE = `{reg_m['rmse_pcs_per_h']} szt./h`, Spearman $\\rho$ = **`{reg_m['spearman_rho']:+.4f}`**\n"
                f"- **Wynik testowy klasyfikacji:** Macro-F1 = **`{clf_m['macro_f1']:.4f}`**, Weighted-F1 = `{clf_m['weighted_f1']:.4f}`"
            )
            st.info(
                "**Zakres zaufania i ograniczenia modelu (`[GRZ-17]`):** "
                "Ocena pochodzi z niewielkiej próby testowej (**N = 127**, **21/30** powiatów; dla 9 powiatów brak danych testowych). "
                "W ewaluacji horyzontowej przez generator wejścia `[GRZ-15]` (`heldout_error_analysis.json`) klasyfikator pokonuje baseline powiatowy (`0.3918`) "
                "wyłącznie dla horyzontu **H = 1 dzień** (`Macro-F1 = 0.4518`; na cechach bezpośrednich `features.parquet`: `0.4596`), "
                "natomiast dla **H = 2–3 dni** spada poniżej baseline'u (`0.369–0.381`), a skrajne wysypy (`> 20 szt./h`, a zwłaszcza `> 40 szt./h`) są zaniżane. "
                "Wskaźnik kompletności (`confidence_score`) i głosy klas są miarą heurystyczną / nieskalibrowanym wynikiem — "
                "nie stanowią skalibrowanego prawdopodobieństwa znalezienia grzybów."
            )


def _file_signature(path: Path) -> tuple[bool, int, int]:
    """Zwraca sygnaturę pliku (istnienie, mtime_ns, rozmiar), aby automatycznie odświeżyć cache po aktualizacji na dysku."""
    if not path.exists():
        return (False, 0, 0)
    stat = path.stat()
    return (True, int(stat.st_mtime_ns), int(stat.st_size))


@st.cache_resource(show_spinner=False)
def get_cached_real_observations_bundle() -> RealObservationsBundle:
    """Cache'uje pakiet danych obserwacyjnych i cech w pamięci procesu Streamlit ([GRZ-19])."""
    return load_real_observations_bundle()


@st.cache_resource(show_spinner=False)
def get_cached_audit_samples() -> dict[str, Any]:
    """Cache'uje próbki wektorowe BDL i audytowe w pamięci procesu Streamlit ([GRZ-19])."""
    return load_sprint1_audit_samples()


@st.cache_resource(show_spinner=False)
def get_cached_demo_bundle() -> DatasetBundle:
    """Cache'uje pakiet danych demonstracyjnych w pamięci procesu Streamlit ([GRZ-19])."""
    return load_dataset_bundle("demo")


@st.cache_resource(show_spinner=False)
def get_cached_precomputed_predictions(
    preds_sig: tuple[bool, int, int] = (False, 0, 0),
) -> pd.DataFrame | None:
    """Cache'uje prekomputowaną tabelę predictions.csv z automatycznym unieważnieniem po zmianie pliku ([GRZ-19], [GRZ-20])."""
    _ = preds_sig
    return load_precomputed_predictions_df()


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_predictions_freshness(
    preds_sig: tuple[bool, int, int] = (False, 0, 0),
    manifest_sig: tuple[bool, int, int] = (False, 0, 0),
) -> dict[str, Any]:
    """Sprawdza aktualność zapisanych prognoz (`STALE_ARCHIVE` vs `CURRENT`, [GRZ-20]) po każdej aktualizacji plików."""
    _ = (preds_sig, manifest_sig)
    return load_predictions_freshness_status()


def main() -> None:
    st.set_page_config(
        page_title="Gdzie na grzyby — Dolny Śląsk",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        f"<div class='app-header'>"
        f"<p class='app-title'>Gdzie na grzyby — mapa prognoz wysypu (Model ML) i eksploracja raportów</p>"
        f"<p class='app-subtitle'>"
        f"Obszar pilotażowy: <b>{PILOT_REGION.voivodeship_name} (TERYT {PILOT_REGION.voivodeship_id}, 30 powiatów)</b> "
        f"&nbsp;|&nbsp; Jednostka przestrzenna: <b>{PILOT_REGION.spatial_unit_name}</b> "
        f"&nbsp;|&nbsp; Jednostka wyniku: <b>szt./h</b>"
        f"</p></div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Tryb i źródło danych aplikacji")
        default_mode = get_app_setting("GRZYBY_DATA_ENV", "ml_forecast").lower()
        mode_options = {
            "ml_forecast": "[ML] Mapa prognoz modelu Random Forest ([GRZ-16])",
            "rule_forecast": "[REGUŁA] Jawny Wskaźnik Warunków (model regułowy)",
            "real": "[OBSERWACJE] Rzeczywiste raporty i pokrycie ([GRZ-12])",
            "demo": "[DEMO] Próbka demonstracyjna UI (is_demo=True, [GRZ-02])",
        }
        mode_keys = list(mode_options.keys())
        default_idx = mode_keys.index(default_mode) if default_mode in mode_keys else 0
        selected_mode = st.selectbox(
            "Wybierz tryb widoku",
            options=mode_keys,
            index=default_idx,
            format_func=lambda k: mode_options[k],
            help=(
                "Ścisłe rozdzielenie źródeł: [ML] uruchamia wytrenowany potok Random Forest (rf_pipeline_v1.0), "
                "[REGUŁA] liczy deterministyczny wskaźnik pogodowo-leśny, [OBSERWACJE] pokazuje historyczne "
                "raporty z grzyby.pl, a [DEMO] syntetyczną próbkę UI."
            ),
        )

    audit_samples = get_cached_audit_samples()

    if selected_mode in {"ml_forecast", "rule_forecast", "real"}:
        try:
            real_bundle = get_cached_real_observations_bundle()
            if selected_mode == "ml_forecast":
                render_forecast_map_view(
                    real_bundle=real_bundle,
                    audit_samples=audit_samples,
                    prediction_engine="ML_MODEL",
                )
            elif selected_mode == "rule_forecast":
                render_forecast_map_view(
                    real_bundle=real_bundle,
                    audit_samples=audit_samples,
                    prediction_engine="RULE_BASED_INDEX",
                )
            else:
                render_real_observations_view(real_bundle=real_bundle, audit_samples=audit_samples)
        except FileNotFoundError as exc:
            st.error(
                f"**Wykryto brak wymaganego pliku produkcyjnego lub artefaktu modelu (`[GRZ-23]`):** `{exc}`\n\n"
                f"Aby odtworzyć dane i prognozy, uruchom w terminalu: `python scripts/refresh_demo_data.py` "
                f"(lub `python scripts/train_model.py`). Poniżej automatycznie załadowano awaryjny tryb demonstracyjny (`data/demo/`)."
            )
            demo_bundle = get_cached_demo_bundle()
            render_demo_predictions_view(bundle=demo_bundle, audit_samples=audit_samples)
    else:
        demo_bundle = get_cached_demo_bundle()
        render_demo_predictions_view(bundle=demo_bundle, audit_samples=audit_samples)

    with st.sidebar:
        st.divider()
        with st.expander("Status wdrożenia i środowiska ([GRZ-19] / [GRZ-20])", expanded=False):
            public_url = get_app_setting("APP_PUBLIC_URL", "")
            url_txt = f"[{public_url}]({public_url})" if public_url else "Lokalna instancja / wpisz `APP_PUBLIC_URL` w `st.secrets`"
            st.caption(
                f"- **Plik wejściowy:** `app.py`\n"
                f"- **Adres wdrożenia:** {url_txt}\n"
                f"- **Cache zasobów (`@st.cache_resource`):** aktywny (brak scrapingu i treningu przy odświeżeniu)\n"
                f"- **Sekrety:** poza publicznym kodem (`st.secrets` / `.env`)"
            )
            if st.button("Przeładuj dane z dysku", use_container_width=True):
                st.cache_data.clear()
                st.cache_resource.clear()
                clear_all_runtime_caches()
                st.rerun()

    st.markdown(
        f"<div class='footer-note'>{ACADEMIC_ATTRIBUTION}</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
