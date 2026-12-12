"""
Punkt wejścia aplikacji Streamlit (v2): "Gdzie na grzyby?" — Lokalizacja, Prognoza na dziś i +7 dni oraz Archiwum.

Uruchomienie wersji v2 (domyślnej):
    streamlit run app.py

Równoległe uruchomienie zachowanej wersji klasycznej (v1 backup):
    streamlit run app_v1_classic.py --server.port 8502
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components

from src.config import (
    ABUNDANCE_CLASSES,
    ACADEMIC_ATTRIBUTION,
    FORECAST_UI_SPECIES_OPTIONS,
    MODELS_DIR,
    NO_GUARANTEED_HARVEST_DISCLAIMER,
    OBSERVATION_SPECIES_FILTER_LABELS,
    PILOT_REGION,
    PREDICTION_SOURCE_METADATA,
    PROCESSED_DIR,
    SPECIES_HABITAT_HINTS,
    SPECIES_LABELS,
    YIELD_COLOR_SCALE_BINS,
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
from src.forest_grid_service import (
    build_enriched_forest_heatmap_geojson,
    score_forest_units_for_forecast,
)
from src.live_weather import (
    build_7day_area_simulation_timeline,
    build_species_opportunities_in_radius,
    build_weekly_regional_matrix_and_recommendations,
    fetch_live_and_forecast_weather,
    run_live_or_custom_forecast,
)
from src.location_service import (
    QUICK_LOCATION_PRESETS,
    ResolvedLocation,
    resolve_user_location,
    suggest_places,
)
from src.prediction_service import (
    APP_FORECAST_MIN_DATE,
    build_area_result_and_quality_info,
    load_precomputed_predictions_df,
    verify_map_predictions_against_direct_model,
)
from src.ranking import DISTANCE_METHODOLOGY_NOTE, build_area_ranking
from src.refresh_pipeline import load_predictions_freshness_status


CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    h1, h2, h3, h4, h5, p, label, button, input, [data-baseweb="select"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 8% 3%, rgba(56, 142, 86, 0.16) 0%, transparent 38%),
            radial-gradient(circle at 92% 7%, rgba(28, 94, 52, 0.13) 0%, transparent 42%),
            linear-gradient(180deg, #ECF4EE 0%, #E2EDE5 54%, #D9E7DD 100%) !important;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #E3EFE6 0%, #D7E6DB 100%) !important;
        border-right: 1px solid rgba(36, 106, 62, 0.16) !important;
    }

    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 3rem;
        max-width: 1580px;
    }

    .hero-shell {
        background: rgba(255, 255, 255, 0.86);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(36, 106, 62, 0.20);
        border-radius: 20px;
        padding: 1.05rem 1.35rem 0.95rem 1.35rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 12px 30px -12px rgba(17, 50, 28, 0.12);
    }

    .hero-top-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.65rem;
        margin-bottom: 0.35rem;
    }

    .app-title {
        font-size: 1.38rem;
        font-weight: 800;
        color: #112418;
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.15;
    }

    .app-subtitle {
        font-size: 0.83rem;
        color: #465E4E;
        margin: 2px 0 0 0;
        font-weight: 500;
    }

    .header-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        background: linear-gradient(135deg, #E2F2E7 0%, #D3EBDC 100%);
        color: #174B2A;
        border: 1px solid rgba(36, 106, 62, 0.24);
    }

    .loc-resolved-strip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        padding: 0.5rem 0.9rem;
        border-radius: 12px;
        background: linear-gradient(90deg, #E5F3E9 0%, #F4FAF6 100%);
        border: 1px solid rgba(36, 106, 62, 0.20);
        color: #153B23;
        font-size: 0.82rem;
        margin-bottom: 0.85rem;
    }

    .loc-resolved-warn {
        background: linear-gradient(90deg, #FBF2E1 0%, #FDF8EE 100%);
        border-color: rgba(201, 142, 42, 0.38);
        color: #5C3D0C;
    }

    .region-card {
        background: linear-gradient(135deg, #164227 0%, #24683D 100%);
        color: #F4FAF6;
        border-radius: 18px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 12px 28px -10px rgba(21, 63, 37, 0.34);
        height: 100%;
    }

    .region-yield-big {
        font-size: 2.0rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.1;
        margin: 6px 0 4px 0;
    }

    .glass-card {
        background: rgba(255, 255, 255, 0.88);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(36, 106, 62, 0.17);
        border-radius: 18px;
        padding: 1.0rem 1.15rem;
        box-shadow: 0 10px 26px -12px rgba(17, 50, 28, 0.10);
    }

    .panel-kicker {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 9px;
        border-radius: 6px;
        background: #E2F1E6;
        color: #1B5732;
        font-size: 0.69rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.35rem;
    }

    .panel-heading {
        font-size: 1.02rem;
        font-weight: 700;
        color: #13281B;
        margin: 0 0 0.55rem 0;
    }

    .species-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding: 8px 11px;
        margin-bottom: 6px;
        background: linear-gradient(90deg, #F6FBF7 0%, #FFFFFF 100%);
        border: 1px solid rgba(36, 106, 62, 0.15);
        border-radius: 11px;
        font-size: 0.81rem;
    }

    .timeline-grid {
        display: grid;
        grid-template-columns: repeat(8, minmax(105px, 1fr));
        gap: 8px;
        overflow-x: auto;
        padding-bottom: 4px;
        margin-top: 6px;
    }

    .day-card {
        background: #FFFFFF;
        border: 1px solid rgba(36, 106, 62, 0.16);
        border-radius: 13px;
        padding: 9px 10px;
        text-align: center;
        transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
    }

    .day-card-active {
        background: linear-gradient(180deg, #E8F5EC 0%, #FFFFFF 100%);
        border: 2px solid #1E6B3A;
        box-shadow: 0 6px 16px -6px rgba(25, 84, 46, 0.25);
        transform: translateY(-2px);
    }

    .mini-bar-track {
        width: 100%;
        height: 7px;
        background: rgba(255, 255, 255, 0.20);
        border-radius: 999px;
        overflow: hidden;
        margin: 3px 0 8px 0;
    }

    .mini-bar-fill {
        height: 100%;
        border-radius: 999px;
    }

    .top-dir-item {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 8px 11px;
        margin-bottom: 6px;
        background: linear-gradient(90deg, #F6FBF7 0%, #FFFFFF 100%);
        border: 1px solid rgba(36, 106, 62, 0.15);
        border-radius: 11px;
        font-size: 0.82rem;
    }

    .rank-pill {
        display: inline-block;
        min-width: 26px;
        text-align: center;
        padding: 2px 7px;
        border-radius: 7px;
        background: linear-gradient(135deg, #1B5130 0%, #2E804C 100%);
        color: #FFFFFF;
        font-weight: 800;
        font-size: 0.72rem;
        margin-right: 7px;
    }

    div[data-testid="stDeckGlJsonChart"] {
        border-radius: 18px !important;
        overflow: hidden !important;
        border: 1.5px solid rgba(36, 106, 62, 0.20) !important;
        box-shadow: 0 14px 34px -12px rgba(15, 45, 25, 0.15) !important;
    }

    div.stButton > button {
        border-radius: 11px !important;
        border: 1px solid rgba(36, 106, 62, 0.24) !important;
        background: linear-gradient(180deg, #FFFFFF 0%, #EEF6F0 100%) !important;
        color: #164427 !important;
        font-weight: 700 !important;
        font-size: 0.80rem !important;
        padding: 0.35rem 0.75rem !important;
    }
    div.stButton > button:hover {
        border-color: #246A3E !important;
        background: linear-gradient(180deg, #F4FBF6 0%, #E1F0E5 100%) !important;
    }

    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.90);
        border: 1px solid rgba(36, 106, 62, 0.16);
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
    }

    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 7px;
        margin-top: 0.55rem;
        margin-bottom: 0.35rem;
        padding: 6px 10px;
        background: rgba(255, 255, 255, 0.80);
        border: 1px solid rgba(36, 106, 62, 0.15);
        border-radius: 13px;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 9px;
        background: #FFFFFF;
        border: 1px solid rgba(36, 106, 62, 0.14);
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        color: #162E1F;
    }
    .legend-swatch {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        display: inline-block;
    }
    .footer-note {
        font-size: 0.75rem;
        color: #465C4D;
        border-top: 1px solid rgba(36, 106, 62, 0.16);
        padding-top: 0.85rem;
        margin-top: 2.0rem;
        text-align: center;
    }
</style>
"""


def _file_signature(path: Path) -> tuple[bool, int, int]:
    if not path.exists():
        return (False, 0, 0)
    stat = path.stat()
    return (True, int(stat.st_mtime_ns), int(stat.st_size))


@st.cache_resource(show_spinner=False)
def get_cached_real_observations_bundle() -> RealObservationsBundle:
    return load_real_observations_bundle()


@st.cache_resource(show_spinner=False)
def get_cached_audit_samples() -> dict[str, Any]:
    return load_sprint1_audit_samples()


@st.cache_resource(show_spinner=False)
def get_cached_demo_bundle() -> DatasetBundle:
    return load_dataset_bundle("demo")


@st.cache_resource(show_spinner=False)
def get_cached_precomputed_predictions(
    preds_sig: tuple[bool, int, int] = (False, 0, 0),
) -> pd.DataFrame | None:
    _ = preds_sig
    return load_precomputed_predictions_df()


@st.cache_data(ttl=1800, show_spinner=False)
def get_cached_live_weather_bundle(refresh_nonce: int = 0) -> dict[str, Any]:
    """Pobiera i cache'uje (30 min w pamięci + 1h na dysku) pogodę 35d wstecz + 7d prognozy."""
    return fetch_live_and_forecast_weather(force_refresh=(refresh_nonce > 0))


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_resolved_location(query: str) -> ResolvedLocation:
    return resolve_user_location(query=query, allow_network=True)


def _class_badge_style(ab_cls: str) -> tuple[str, str]:
    styles = {
        "WYSYP": ("#2C6B3F", "#E3F3E8"),
        "SREDNIO": ("#9A6712", "#FBF2DF"),
        "BRAK": ("#993829", "#FBEAE7"),
        "NIEDOSTEPNY": ("#5E6360", "#ECEEED"),
        "BRAK_DANYCH": ("#5E6360", "#ECEEED"),
    }
    return styles.get(ab_cls, ("#355240", "#EBF3EE"))


def render_legend(
    color_mode: str = "yield_scale",
    show_bdl_stands: bool = False,
    show_report_points: bool = False,
) -> None:
    items_html = []
    if color_mode == "region_bdl":
        for hex_col, label in [
            ("#225C34", "Lesistość ≥ 45%"),
            ("#448452", "Lesistość 30–45%"),
            ("#7AA874", "Lesistość 18–30%"),
            ("#B2C6A5", "Lesistość < 18% / brak BDL"),
        ]:
            items_html.append(
                f"<div class='legend-item'><span class='legend-swatch' style='background:{hex_col};'></span>"
                f"<span>{label}</span></div>"
            )
    elif color_mode == "report_coverage":
        for hex_col, label in [
            ("#1D4E89", "Wysokie pokrycie (≥ 20 rap.)"),
            ("#3A7CA5", "Średnie pokrycie (5–19 rap.)"),
            ("#81B2CD", "Niskie pokrycie (1–4 rap.)"),
            ("#B4B4B4", "Brak danych (0 rap. — NULL)"),
        ]:
            items_html.append(
                f"<div class='legend-item'><span class='legend-swatch' style='background:{hex_col};'></span>"
                f"<span>{label}</span></div>"
            )
    elif color_mode == "yield_scale":
        for b in YIELD_COLOR_SCALE_BINS:
            items_html.append(
                f"<div class='legend-item'><span class='legend-swatch' style='background:{b['hex']};'></span>"
                f"<span>{b['label']}</span></div>"
            )
        unavail = ABUNDANCE_CLASSES["NIEDOSTEPNY"]
        items_html.append(
            f"<div class='legend-item'><span class='legend-swatch' style='background:{unavail['hex']};'></span>"
            f"<span>{unavail['label']}</span></div>"
        )
    else:
        keys = (
            ["WYSYP", "SREDNIO", "BRAK", "NIEDOSTEPNY"]
            if color_mode == "predictions"
            else ["WYSYP", "SREDNIO", "BRAK", "BRAK_DANYCH"]
        )
        for key in keys:
            info = ABUNDANCE_CLASSES[key]
            items_html.append(
                f"<div class='legend-item'><span class='legend-swatch' style='background:{info['hex']};'></span>"
                f"<span>{info['label']}</span></div>"
            )

    if show_report_points:
        items_html.append(
            "<div class='legend-item'><span class='legend-swatch' style='background:#1F2421;'></span>"
            "<span>Zgłoszenie punktowe (grzyby.pl)</span></div>"
        )
    if show_bdl_stands:
        for hex_col, label in [
            ("#2E8B57", "BDL: Sosna"),
            ("#1B4F72", "BDL: Świerk"),
            ("#B76E22", "BDL: Buk / Dąb"),
        ]:
            items_html.append(
                f"<div class='legend-item'><span class='legend-swatch' style='background:{hex_col};'></span>"
                f"<span>{label}</span></div>"
            )

    st.markdown(f"<div class='legend-bar'>{''.join(items_html)}</div>", unsafe_allow_html=True)


def render_result_and_data_quality_panel(
    pred_result: dict[str, Any],
    real_bundle: RealObservationsBundle,
    color_mode: str,
    selected_county_filter: str,
) -> None:
    """Szczegółowy panel informacji o wyniku i jakości danych ([GRZ-18])."""
    records = pred_result["records"]
    all_area_options: dict[str, str] = {}
    for r in records:
        aid = r["area_id"]
        y_txt = (
            f"{float(r['predicted_yield_pcs_per_h']):.2f} szt./h ({r['abundance_class']})"
            if r["predicted_yield_pcs_per_h"] is not None
            else "NIEDOSTĘPNY (NULL)"
        )
        all_area_options[aid] = f"{r['area_name']} (TERYT {aid}) — {y_txt}"

    area_keys = list(all_area_options.keys())
    default_idx = area_keys.index(selected_county_filter) if selected_county_filter in area_keys else 0
    inspected_area_id = st.selectbox(
        "Wybierz powiat do szczegółowego objaśnienia wyniku i jakości danych",
        options=area_keys,
        index=default_idx,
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

    for msg in alerts["missing_data_messages"]:
        st.warning(msg)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"- **Szacowany wynik dla `{info['area_name']}`:** **`{dm['predicted_value_label']}`**\n"
            f"- **Data docelowa prognozy:** `{dm['forecast_target_date']}` (odcięcie pogody: `{dm['weather_data_cutoff_date']}`)\n"
            f"- **Okno 21d pogody:** `{dm['weather_window_21d_range']}`\n"
            f"- **Raporty historyczne w powiecie (`grzyby.pl`):** `{cov['county_total_reports']}` wpisów "
            f"(Train: `{cov['county_train_reports']}`, Test: `{cov['county_test_reports']}`)\n"
            f"- **Jednostka `{dm['target_unit']}`:** {dm['unit_explanation']}"
        )
    with c2:
        st.markdown(
            f"- **Opad 7d / 14d / 21d:** `{preview['precip_lag_7d_mm']}` / `{preview['precip_lag_14d_mm']}` / `{preview['precip_lag_21d_mm']}` mm\n"
            f"- **Wilgotność i temp. gleby (0–7 cm):** `{preview['soil_moisture_0_7cm_m3m3']}` m³/m³ | `{preview['soil_temperature_0_7cm_c']}` °C\n"
            f"- **Lesistość BDL:** `{preview['forest_cover_pct']}`% (sosna: `{preview['pine_share_pct']}`%, dąb/buk: `{preview['oak_beech_share_pct']}`%, świerk: `{preview['spruce_share_pct']}`%)\n"
            f"- **Brak gwarancji zbiorów:** {trust['no_guaranteed_harvest_disclaimer']}"
        )


def render_browser_gps_button() -> None:
    """Renderuje kompaktowy przycisk geolokalizacji HTML5 (przekazuje współrzędne GPS do aplikacji)."""
    components.html(
        """
        <div style="display:flex;align-items:center;gap:6px;margin:0;padding:0;font-family:'Plus Jakarta Sans',sans-serif;">
          <button id="grz-gps-btn" type="button" style="
              width:100%;padding:6px 10px;border-radius:10px;
              border:1px solid rgba(36,106,62,0.28);
              background:linear-gradient(180deg,#FFFFFF 0%,#EAF5ED 100%);
              color:#164427;font-weight:700;font-size:12.5px;cursor:pointer;">
            🎯 Moja lokalizacja GPS
          </button>
          <span id="grz-gps-msg" style="font-size:11.5px;color:#235335;white-space:nowrap;"></span>
        </div>
        <script>
        (function() {
          const btn = document.getElementById('grz-gps-btn');
          const msg = document.getElementById('grz-gps-msg');
          if (!btn) return;
          btn.onclick = function() {
            if (!navigator.geolocation) {
              msg.textContent = 'Brak obsługi GPS';
              return;
            }
            btn.textContent = '⏳ Szukam GPS...';
            navigator.geolocation.getCurrentPosition(
              function(pos) {
                const lat = pos.coords.latitude.toFixed(5);
                const lon = pos.coords.longitude.toFixed(5);
                try {
                  const url = new URL(window.parent.location.href);
                  url.searchParams.set('gps_lat', lat);
                  url.searchParams.set('gps_lon', lon);
                  window.parent.location.href = url.toString();
                } catch (err) {
                  if (navigator.clipboard) navigator.clipboard.writeText(lat + ', ' + lon);
                  btn.textContent = '📋 ' + lat + ', ' + lon;
                  msg.textContent = 'Wklej w pole lokalizacji';
                }
              },
              function() {
                btn.textContent = '🎯 Moja lokalizacja GPS';
                msg.textContent = 'Brak zgody na GPS';
              },
              { enableHighAccuracy: false, timeout: 8000 }
            );
          };
        })();
        </script>
        """,
        height=38,
    )


def render_top_location_and_mode_bar(weather_bundle: dict[str, Any]) -> tuple[ResolvedLocation, int, str]:
    """
    Górny pasek aplikacji:
    1. Wprowadzenie lokalizacji (miejscowość / powiat / współrzędne / GPS) + szybkie pigułki miast.
    2. Suwak promienia okolicy [km].
    3. Wybór trybu czasu:
       - 'live_7d': Dziś + symulacja do 7 dni w przód (domyślny),
       - 'custom_day': Predykcja na wybrany dzień z kalendarza,
       - 'archive': Archiwalne obserwacje na bazie rzeczywistych raportów grzyby.pl.
    """
    if "user_location_query" not in st.session_state:
        st.session_state["user_location_query"] = "Wrocław"
    if "weather_refresh_nonce" not in st.session_state:
        st.session_state["weather_refresh_nonce"] = 0

    # Obsługa współrzędnych przekazanych z przycisku geolokalizacji przeglądarki
    try:
        qp = st.query_params
        gps_lat = qp.get("gps_lat")
        gps_lon = qp.get("gps_lon")
        if gps_lat and gps_lon:
            st.session_state["user_location_query"] = f"{gps_lat}, {gps_lon}"
            qp.clear()
    except Exception:
        pass

    w_status = weather_bundle["status"]
    if w_status in {"LIVE_API", "LIVE_CACHE"}:
        live_badge = f"🟢 Pogoda Open-Meteo Live ({weather_bundle['today_date']}, +7 dni)"
    elif w_status == "OFFLINE_STALE_CACHE":
        live_badge = f"🟡 Cache pogody ({weather_bundle['today_date']})"
    else:
        live_badge = "🟠 Tryb offline (archiwum pogodowe 2025)"

    st.markdown(
        f"<div class='hero-shell'>"
        f"<div class='hero-top-row'>"
        f"<div>"
        f"<p class='app-title'>🍄 Gdzie na grzyby?</p>"
        f"<p class='app-subtitle'>Wpisz swoją lokalizację, sprawdź warunki na dziś i zasymuluj wysyp w okolicy do 7 dni w przód</p>"
        f"</div>"
        f"<div><span class='header-pill'>{live_badge}</span></div>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    loc_col, rad_col, mode_col = st.columns([4.4, 2.5, 4.6], gap="medium")

    with loc_col:
        entered_loc = st.text_input(
            "📍 Wprowadź swoją lokalizację (miejscowość, powiat lub współrzędne)",
            value=st.session_state["user_location_query"],
            placeholder="np. Wrocław, Karpacz, Milicz, Bolesławiec, Kłodzko, 50.82, 15.52...",
            help="Wpisz dowolną miejscowość w Polsce, nazwę powiatu lub współrzędne GPS.",
        )
        if entered_loc.strip() and entered_loc.strip() != st.session_state["user_location_query"]:
            st.session_state["user_location_query"] = entered_loc.strip()
        render_browser_gps_button()

    with rad_col:
        radius_km = st.slider(
            "🧭 Promień okolicy [km]",
            min_value=20,
            max_value=160,
            value=70,
            step=10,
            help="Zasięg poszukiwania najlepszych lasów i powiatów wokół Twojej lokalizacji.",
        )

    with mode_col:
        view_mode = st.radio(
            "⏱️ Tryb danych i horyzont czasu",
            options=["live_7d", "custom_day", "archive"],
            index=0,
            format_func=lambda m: {
                "live_7d": "🟢 Dziś i symulacja +7 dni",
                "custom_day": "📅 Wybrany dzień",
                "archive": "📚 Archiwum (raporty)",
            }[m],
            horizontal=True,
        )

    # Pasek szybkiego wyboru popularnych lokalizacji + odświeżenie pogody
    preset_cols = st.columns(len(QUICK_LOCATION_PRESETS) + 1, gap="small")
    for idx, city_name in enumerate(QUICK_LOCATION_PRESETS):
        with preset_cols[idx]:
            if st.button(city_name, key=f"quick_loc_{idx}", use_container_width=True):
                st.session_state["user_location_query"] = city_name
                st.rerun()
    with preset_cols[-1]:
        if st.button("🔄 Odśwież pogodę", key="refresh_live_weather_btn", use_container_width=True):
            st.session_state["weather_refresh_nonce"] = int(st.session_state["weather_refresh_nonce"]) + 1
            get_cached_live_weather_bundle.clear()
            st.rerun()

    resolved = get_cached_resolved_location(st.session_state["user_location_query"])

    # Podpowiedzi ze słownika, gdy wpisana nazwa nie została odnaleziona
    if not resolved.found:
        suggs = suggest_places(st.session_state["user_location_query"][:3], limit=5)
        if suggs:
            s_cols = st.columns(len(suggs) + 1, gap="small")
            with s_cols[0]:
                st.caption("Czy chodziło o:")
            for s_i, s_name in enumerate(suggs):
                with s_cols[s_i + 1]:
                    if st.button(f"📍 {s_name}", key=f"sugg_loc_{s_i}", use_container_width=True):
                        st.session_state["user_location_query"] = s_name
                        st.rerun()

    strip_cls = (
        "loc-resolved-strip"
        if (resolved.found and resolved.in_pilot_region)
        else "loc-resolved-strip loc-resolved-warn"
    )
    icon = "📍" if (resolved.found and resolved.in_pilot_region) else "⚠️"
    st.markdown(
        f"<div class='{strip_cls}'>"
        f"<div>{icon} <b>{resolved.status_message}</b></div>"
        f"<div style='font-size:0.77rem;opacity:0.86;'>"
        f"Współrzędne: <code>{resolved.lat:.4f}, {resolved.lon:.4f}</code> • "
        f"Region bazowy: <b>{resolved.matched_area_name}</b> (TERYT {resolved.matched_area_id})"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    return resolved, int(radius_km), str(view_mode)


def render_forecast_and_simulation_view(
    resolved_loc: ResolvedLocation,
    radius_km: int,
    view_mode: str,
    real_bundle: RealObservationsBundle,
    audit_samples: dict[str, Any],
    weather_bundle: dict[str, Any],
) -> None:
    """
    Widok główny dla trybów:
    - `live_7d`: domyślnie na DZIŚ + wybór dnia do 7 dni w przód na bazie aktualnej prognozy pogody,
    - `custom_day`: wybór dowolnego dnia z kalendarza (bieżącego lub historycznego sezonu 2025).
    """
    today_iso = str(weather_bundle["today_date"])
    today_dt = datetime.date.fromisoformat(today_iso)

    # Widoczny na wierzchu szybki wybór gatunku grzyba (od razu przelicza mapę, oś 7d i ranking okolicy)
    quick_species_keys = [
        "all",
        "podgrzybek_brunatny",
        "borowik_szlachetny",
        "kurka",
        "maslak_zwyczajny",
        "kania",
    ]
    selected_species = st.radio(
        "🍄 Filtruj mapę i symulację pod konkretny gatunek grzyba:",
        options=quick_species_keys,
        index=0,
        format_func=lambda k: {
            "all": "Wszystkie gatunki",
            "podgrzybek_brunatny": "Podgrzybek brunatny",
            "borowik_szlachetny": "Borowik szlachetny",
            "kurka": "Kurka (pieprznik)",
            "maslak_zwyczajny": "Maślak zwyczajny",
            "kania": "Czubajka kania",
        }.get(k, SPECIES_LABELS.get(k, k)),
        horizontal=True,
    )

    # Ustawienia zaawansowane (zwinięte, aby nie zaśmiecać głównego ekranu)
    with st.expander("⚙️ Zaawansowane opcje silnika, korekty sezonowej i warstw mapy", expanded=False):
        adv1, adv2, adv3 = st.columns([3.4, 3.0, 3.6])
        with adv1:
            prediction_engine = st.selectbox(
                "Silnik predykcji",
                options=["ML_MODEL_V2", "ML_MODEL", "RULE_BASED_INDEX"],
                format_func=lambda e: {
                    "ML_MODEL_V2": "Model ML v2.0 (Monotoniczny HGB + Fenologia)",
                    "ML_MODEL": "Model ML v1.0 (Random Forest — baseline)",
                    "RULE_BASED_INDEX": "Jawny Wskaźnik Warunków (regułowy)",
                }[e],
                index=0,
            )
        with adv2:
            color_mode = st.selectbox(
                "Kolorowanie powiatów na mapie",
                options=["yield_scale", "predictions", "region_bdl"],
                format_func=lambda m: {
                    "yield_scale": "Wydajność [szt./h] (5 stopni)",
                    "predictions": "Klasy (BRAK / ŚREDNIO / WYSYP)",
                    "region_bdl": "Lesistość powiatów BDL [%]",
                }[m],
                index=0,
            )
        with adv3:
            apply_seasonal_guardrail = st.checkbox(
                "Korekta sezonowo-termiczna (zima/mróz)",
                value=True,
                help=(
                    "Uwzględnia porę roku i temperaturę gleby. Model ML był uczony na szczycie jesieni — "
                    "odznacz, jeśli chcesz podejrzeć surowy potencjał modelu bez tłumienia zimowego."
                ),
            )
            bdl_available = bool(audit_samples.get("bdl_stands_geojson"))
            show_bdl_stands = st.checkbox(
                "Pokaż wydzielenia leśne BDL (N=105)",
                value=False,
                disabled=not bdl_available,
            )

    # --- WYBÓR DNIA PROGNOZY (DZIŚ .. +7 DNI lub WYBRANY DZIEŃ Z KALENDARZA) ---
    weekday_pl = ["Pon", "Wt", "Śr", "Czw", "Pt", "Sob", "Ndz"]
    if view_mode == "live_7d":
        if not weather_bundle.get("is_live", False) and weather_bundle["status"] == "OFFLINE_ARCHIVE_FALLBACK":
            st.warning(
                "Brak połączenia z API Open-Meteo i brak zapisanego cache'u live — "
                "uruchomiono podgląd na ostatnim kompletnym oknie archiwalnym (`2025-10-19`)."
            )
        day_offsets = list(range(8))

        def _fmt_offset(off: int) -> str:
            d = today_dt + datetime.timedelta(days=off)
            wd = weekday_pl[d.weekday()]
            if off == 0:
                return f"Dziś ({wd} {d.strftime('%d.%m')})"
            if off == 1:
                return f"Jutro ({wd} {d.strftime('%d.%m')})"
            return f"+{off} dni ({wd} {d.strftime('%d.%m')})"

        selected_offset = st.radio(
            "🗓️ Wybierz dzień symulacji (domyślnie na dziś — do 7 dni w przód wg aktualnej prognozy pogody):",
            options=day_offsets,
            index=0,
            format_func=_fmt_offset,
            horizontal=True,
        )
        target_date_dt = today_dt + datetime.timedelta(days=int(selected_offset))
        target_date_str = target_date_dt.isoformat()
    else:
        c_pres, c_cal = st.columns([4.5, 4.5])
        live_min_d = datetime.date.fromisoformat(str(weather_bundle["min_date"])) + datetime.timedelta(days=21)
        live_max_d = datetime.date.fromisoformat(str(weather_bundle["max_date"]))
        with c_pres:
            custom_scope = st.selectbox(
                "Zakres kalendarza",
                options=[
                    "live_window",
                    "preset_2025_peak",
                    "preset_2025_early",
                    "preset_2025_late",
                    "archive_2025_custom",
                ],
                format_func=lambda k: {
                    "live_window": f"Bieżące okno pogodowe i prognoza ({live_min_d} .. {live_max_d})",
                    "preset_2025_peak": "Szczyt jesieni 2025 — wysyp (2025-10-19)",
                    "preset_2025_early": "Wczesny październik 2025 (2025-10-05)",
                    "preset_2025_late": "Późny październik 2025 (2025-10-25)",
                    "archive_2025_custom": "Dowolny dzień z sezonu archiwalnego 2025 (10.08–06.11.2025)",
                }[k],
            )
        with c_cal:
            if custom_scope == "live_window":
                safe_min = min(live_min_d, today_dt)
                safe_max = max(live_max_d, today_dt)
                picked_dt = st.date_input(
                    "Wybierz dzień predykcji",
                    value=today_dt,
                    min_value=safe_min,
                    max_value=safe_max,
                )
            elif custom_scope == "preset_2025_peak":
                picked_dt = datetime.date(2025, 10, 19)
                st.info("Wybrano scenariusz szczytu sezonu jesiennego: **2025-10-19**.")
            elif custom_scope == "preset_2025_early":
                picked_dt = datetime.date(2025, 10, 5)
                st.info("Wybrano wczesny październik: **2025-10-05**.")
            elif custom_scope == "preset_2025_late":
                picked_dt = datetime.date(2025, 10, 25)
                st.info("Wybrano późny październik: **2025-10-25**.")
            else:
                picked_dt = st.date_input(
                    "Wybierz dzień z archiwum 2025",
                    value=datetime.date(2025, 10, 19),
                    min_value=datetime.date.fromisoformat(APP_FORECAST_MIN_DATE),
                    max_value=datetime.date(2025, 11, 6),
                )
        target_date_str = picked_dt.isoformat()
        selected_offset = (picked_dt - today_dt).days

    # Jeśli użytkownik wpisał miasto daleko poza Dolnym Śląskiem, poszerz efektywny promień,
    # jeśli wybrany suwak nie objąłby nawet najbliższego powiatu (z zachowaniem informacji o pustym filtrze)
    effective_radius_km = float(radius_km)

    precomputed_df = get_cached_precomputed_predictions(
        _file_signature(PROCESSED_DIR / "predictions.csv")
    )

    pred_result = run_live_or_custom_forecast(
        target_date=target_date_str,
        origin_lat=resolved_loc.lat,
        origin_lon=resolved_loc.lon,
        radius_km=effective_radius_km,
        species_filter=selected_species,
        prediction_engine=prediction_engine,
        apply_seasonal_guardrail=apply_seasonal_guardrail,
        areas_by_id=real_bundle.areas_by_id,
        weather_bundle=weather_bundle,
        precomputed_df=precomputed_df,
    )

    records = pred_result["records"]
    records_by_area = pred_result["records_by_area"]
    home_area_id = resolved_loc.matched_area_id
    home_rec = records_by_area.get(home_area_id, {})

    in_filter_records = [r for r in records if r["in_radius"]]
    available_records = [r for r in in_filter_records if r["is_available"]]
    unavailable_records = [r for r in in_filter_records if not r["is_available"]]

    selected_county = "ALL"
    ranking_res = build_area_ranking(
        records=in_filter_records,
        radius_km=effective_radius_km,
        origin_label=resolved_loc.display_name,
        enforce_radius_filter=(selected_county == "ALL"),
    )
    ranked_records = ranking_res["ranked_records"]

    # Historyczne statystyki dla powiatu użytkownika z grzyby.pl
    county_hist_df = real_bundle.features_df[
        real_bundle.features_df["region_id"].astype(str).str.zfill(4) == home_area_id
    ]
    hist_cnt = int(len(county_hist_df))
    hist_mean = (
        round(float(county_hist_df["yield_pcs_per_h"].mean()), 1)
        if not county_hist_df.empty
        else None
    )

    # ==========================================================================
    # SEKCJA 1: STATYSTYKI DLA TWOJEGO REGIONU + JAKIE GRZYBY POJAWIĄ SIĘ W OKOLICY
    # ==========================================================================
    reg_col, sp_col = st.columns([5.2, 6.3], gap="medium")

    with reg_col:
        h_yield = home_rec.get("predicted_yield_pcs_per_h")
        h_raw_yield = home_rec.get("raw_model_yield_pcs_per_h")
        h_cls = str(home_rec.get("abundance_class") or "NIEDOSTEPNY")
        h_yield_txt = f"{float(h_yield):.1f} szt./h" if h_yield is not None else "NIEDOSTĘPNY"

        p21 = home_rec.get("precip_lag_21d_mm")
        p7 = home_rec.get("precip_lag_7d_mm")
        s_moist = home_rec.get("soil_moisture_0_7cm_m3m3")
        s_temp = home_rec.get("soil_temperature_0_7cm_c")
        fc_pct = home_rec.get("forest_cover_pct")
        d_precip = home_rec.get("target_day_precip_mm")
        d_tmin = home_rec.get("target_day_temp_min_c")
        d_tmax = home_rec.get("target_day_temp_max_c")
        frost_7d = home_rec.get("frost_nights_lag_7d_count", 0)
        f_days_used = int(pred_result.get("forecast_weather_days_in_21d") or 0)

        p21_bar = min(100, max(5, int((float(p21) / 90.0) * 100))) if p21 is not None else 0
        sm_bar = min(100, max(5, int((float(s_moist) / 0.45) * 100))) if s_moist is not None else 0
        fc_bar = min(100, max(5, int(float(fc_pct)))) if fc_pct is not None else 0

        p21_txt = f"{float(p21):.1f} mm (7d: {float(p7):.1f} mm)" if p21 is not None and p7 is not None else "brak"
        sm_txt = (
            f"{float(s_moist) * 100:.0f}% obj. • gleba {float(s_temp):.1f}°C"
            if s_moist is not None and s_temp is not None
            else "brak"
        )
        fc_txt = f"{float(fc_pct):.1f}% powierzchni powiatu" if fc_pct is not None else "brak"
        day_weather_txt = (
            f"{float(d_tmin):.1f}°C .. {float(d_tmax):.1f}°C • opad: {float(d_precip or 0.0):.1f} mm"
            if d_tmin is not None and d_tmax is not None
            else "brak danych dobowych"
        )
        hist_txt = f"{hist_cnt} rap. (śr. {hist_mean} szt./h)" if hist_mean is not None else "0 raportów"

        sim_tag = (
            f"Symulacja NWP ({f_days_used} dni prognozy w oknie 21d)"
            if pred_result.get("uses_weather_forecast")
            else "Na bazie zaobserwowanej pogody"
        )
        guard_note = ""
        if (
            apply_seasonal_guardrail
            and h_raw_yield is not None
            and h_yield is not None
            and float(h_raw_yield) - float(h_yield) >= 1.0
        ):
            guard_note = (
                f"<div style='margin-top:8px;padding:6px 10px;border-radius:9px;"
                f"background:rgba(255,255,255,0.13);font-size:0.75rem;line-height:1.35;'>"
                f"❄️ <b>{home_rec.get('seasonal_guardrail_badge')}:</b> {home_rec.get('seasonal_guardrail_note')}. "
                f"Surowy model jesienny (bez tłumienia porą roku) wskazałby <b>{float(h_raw_yield):.1f} szt./h</b>."
                f"</div>"
            )

        st.markdown(
            f"<div class='region-card'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;font-size:0.76rem;opacity:0.9;'>"
            f"<span>📍 TWÓJ REGION • <b>{home_rec.get('area_name', resolved_loc.matched_area_name)}</b> (TERYT {home_area_id})</span>"
            f"<span>Data: <b>{target_date_str}</b></span>"
            f"</div>"
            f"<div class='region-yield-big'>{h_yield_txt}</div>"
            f"<div style='display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;'>"
            f"<span style='padding:3px 10px;border-radius:999px;background:rgba(255,255,255,0.20);font-size:0.75rem;font-weight:700;'>"
            f"Klasa: {h_cls}</span>"
            f"<span style='padding:3px 10px;border-radius:999px;background:rgba(255,255,255,0.14);font-size:0.74rem;'>"
            f"{sim_tag}</span>"
            f"</div>"
            f"<div style='font-size:0.79rem;'>"
            f"<div style='display:flex;justify-content:space-between;'><span>🌧️ Skumulowany opad 21 dni</span><b>{p21_txt}</b></div>"
            f"<div class='mini-bar-track'><div class='mini-bar-fill' style='width:{p21_bar}%;background:#66C3E8;'></div></div>"
            f"<div style='display:flex;justify-content:space-between;'><span>💧 Wilgotność i temp. gleby (0–7 cm)</span><b>{sm_txt}</b></div>"
            f"<div class='mini-bar-track'><div class='mini-bar-fill' style='width:{sm_bar}%;background:#6EE094;'></div></div>"
            f"<div style='display:flex;justify-content:space-between;'><span>🌲 Lesistość siedlisk BDL</span><b>{fc_txt}</b></div>"
            f"<div class='mini-bar-track'><div class='mini-bar-fill' style='width:{fc_bar}%;background:#B8E994;'></div></div>"
            f"</div>"
            f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px;font-size:0.76rem;'>"
            f"<div style='background:rgba(255,255,255,0.12);border-radius:10px;padding:7px 9px;'>"
            f"<div style='opacity:0.82;'>Pogoda w dniu {target_date_str}</div>"
            f"<div style='font-weight:700;margin-top:2px;'>{day_weather_txt} (przymrozki 7d: {frost_7d})</div>"
            f"</div>"
            f"<div style='background:rgba(255,255,255,0.12);border-radius:10px;padding:7px 9px;'>"
            f"<div style='opacity:0.82;'>Historia raportów powiatu</div>"
            f"<div style='font-weight:700;margin-top:2px;'>{hist_txt}</div>"
            f"</div>"
            f"</div>"
            f"{guard_note}"
            f"</div>",
            unsafe_allow_html=True,
        )

    with sp_col:
        species_opps = build_species_opportunities_in_radius(
            forecast_result=pred_result,
            home_area_id=home_area_id,
        )
        rows_html = ""
        for sp in species_opps:
            fg_col, bg_col = _class_badge_style(sp["best_class"])
            home_v = (
                f"{float(sp['home_yield_pcs_per_h']):.1f} szt./h"
                if sp["home_yield_pcs_per_h"] is not None
                else "—"
            )
            best_v = (
                f"{float(sp['best_yield_pcs_per_h']):.1f} szt./h"
                if sp["best_yield_pcs_per_h"] is not None
                else "brak w zasięgu"
            )
            dist_lbl = (
                f"{sp['best_area_distance_km']} km"
                if sp["best_area_distance_km"] is not None
                else ""
            )
            rows_html += (
                f"<div class='species-row'>"
                f"<div style='min-width:0;'>"
                f"<div style='font-weight:700;color:#132B1C;'>🍄 {sp['species_label']}</div>"
                f"<div style='font-size:0.73rem;color:#526A5A;'>{sp['habitat_hint']}</div>"
                f"</div>"
                f"<div style='text-align:right;white-space:nowrap;'>"
                f"<div style='font-size:0.75rem;color:#3E5847;'>Twój powiat: <b>{home_v}</b></div>"
                f"<div style='margin-top:2px;'>"
                f"<span style='padding:2px 8px;border-radius:999px;background:{bg_col};color:{fg_col};"
                f"font-weight:700;font-size:0.74rem;'>Najlepiej do {radius_km} km: {sp['best_area_name']} ({dist_lbl}) • {best_v}</span>"
                f"</div>"
                f"</div>"
                f"</div>"
            )

        st.markdown(
            f"<div class='glass-card'>"
            f"<div class='panel-kicker'>🍄 Symulacja gatunków ({target_date_str})</div>"
            f"<p class='panel-heading'>Jakie grzyby i gdzie w okolicy mają najlepsze warunki?</p>"
            f"{rows_html}"
            f"<div style='font-size:0.73rem;color:#536B5B;margin-top:4px;'>"
            f"Wartości uwzględniają bazową prognozę pogody/gleby oraz dopasowanie drzewostanów BDL "
            f"(sosna, dąb/buk, świerk, wiek lasu) w promieniu {radius_km} km od lokalizacji <b>{resolved_loc.display_name}</b>."
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # ==========================================================================
    # SEKCJA 2: 8-DNIOWA OŚ SYMULACJI + REKOMENDACJA WYJAZDU W TYM TYGODNIU
    # ==========================================================================
    if view_mode == "live_7d":
        timeline = build_7day_area_simulation_timeline(
            area_id=home_area_id,
            start_date_str=today_iso,
            days_ahead=7,
            species_filter=selected_species,
            prediction_engine=prediction_engine,
            apply_seasonal_guardrail=apply_seasonal_guardrail,
            areas_by_id=real_bundle.areas_by_id,
            weather_bundle=weather_bundle,
        )
        weekly_plan = build_weekly_regional_matrix_and_recommendations(
            start_date_str=today_iso,
            origin_lat=resolved_loc.lat,
            origin_lon=resolved_loc.lon,
            radius_km=effective_radius_km,
            species_filter=selected_species,
            prediction_engine=prediction_engine,
            apply_seasonal_guardrail=apply_seasonal_guardrail,
            areas_by_id=real_bundle.areas_by_id,
            weather_bundle=weather_bundle,
            days_ahead=7,
        )

        cards_html = "<div class='timeline-grid'>"
        for item in timeline:
            is_sel = item["date"] == target_date_str
            c_cls = "day-card day-card-active" if is_sel else "day-card"
            fg_c, bg_c = _class_badge_style(item["abundance_class"])
            y_str = (
                f"{float(item['predicted_yield_pcs_per_h']):.1f}"
                if item["predicted_yield_pcs_per_h"] is not None
                else "—"
            )
            rain_d = f"{float(item['day_precip_mm'] or 0.0):.1f} mm"
            t_rng = (
                f"{float(item['day_temp_min_c']):.0f}°..{float(item['day_temp_max_c']):.0f}°C"
                if item["day_temp_min_c"] is not None and item["day_temp_max_c"] is not None
                else "—"
            )
            cards_html += (
                f"<div class='{c_cls}'>"
                f"<div style='font-size:0.73rem;font-weight:700;color:#2E4B38;'>{item['rel_label']}</div>"
                f"<div style='font-size:0.70rem;color:#607768;margin-bottom:4px;'>{item['weekday']} {item['short_date']}</div>"
                f"<div style='font-size:1.12rem;font-weight:800;color:#143D23;'>{y_str} <span style='font-size:0.68rem;font-weight:600;'>szt./h</span></div>"
                f"<div style='margin:4px 0;'><span style='padding:2px 7px;border-radius:999px;background:{bg_c};color:{fg_c};font-size:0.67rem;font-weight:700;'>"
                f"{item['abundance_class']}</span></div>"
                f"<div style='font-size:0.69rem;color:#46604F;'>🌧️ {rain_d} • 🌡️ {t_rng}</div>"
                f"</div>"
            )
        cards_html += "</div>"

        best_all = weekly_plan.get("best_overall_trip")
        best_wknd = weekly_plan.get("best_weekend_trip")
        rec_strip_html = ""
        if best_all:
            wknd_part = ""
            if best_wknd:
                wknd_part = (
                    f"<div style='background:#F3F9F5;border:1px solid rgba(36,106,62,0.18);border-radius:12px;padding:9px 12px;'>"
                    f"<div style='font-size:0.71rem;font-weight:800;color:#1F6338;text-transform:uppercase;'>🗓️ Najlepsza opcja na weekend</div>"
                    f"<div style='font-size:0.86rem;font-weight:700;color:#132B1C;margin-top:2px;'>"
                    f"{best_wknd['col_label']} → {best_wknd['area_name']} ({best_wknd['distance_km']} km)</div>"
                    f"<div style='font-size:0.76rem;color:#445E4D;margin-top:2px;'>"
                    f"Prognoza: <b>{best_wknd['predicted_yield_pcs_per_h']:.1f} szt./h</b> ({best_wknd['abundance_class']}) • "
                    f"opad w ten dzień: {best_wknd['day_precip_mm']} mm • gatunki: {', '.join(best_wknd['top_species'])}</div>"
                    f"</div>"
                )
            rec_strip_html = (
                f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:10px;margin-top:10px;'>"
                f"<div style='background:#EDF7F0;border:1px solid rgba(36,106,62,0.24);border-radius:12px;padding:9px 12px;'>"
                f"<div style='font-size:0.71rem;font-weight:800;color:#195930;text-transform:uppercase;'>🏆 Najlepsze okienko w najbliższych 7 dniach (do {radius_km} km)</div>"
                f"<div style='font-size:0.86rem;font-weight:700;color:#132B1C;margin-top:2px;'>"
                f"{best_all['col_label']} → {best_all['area_name']} ({best_all['distance_km']} km)</div>"
                f"<div style='font-size:0.76rem;color:#445E4D;margin-top:2px;'>"
                f"Prognoza: <b>{best_all['predicted_yield_pcs_per_h']:.1f} szt./h</b> ({best_all['abundance_class']}) • "
                f"opad w ten dzień: {best_all['day_precip_mm']} mm • gatunki: {', '.join(best_all['top_species'])}</div>"
                f"</div>"
                f"{wknd_part}"
                f"</div>"
            )

        st.markdown(
            f"<div class='glass-card' style='margin-top:0.85rem;margin-bottom:0.65rem;'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;'>"
            f"<div><span class='panel-kicker'>📈 Trend 7-dniowy</span> "
            f"<b style='color:#13281B;font-size:0.95rem;'>Symulacja warunków dzień po dniu — {home_rec.get('area_name', home_area_id)}</b></div>"
            f"<span style='font-size:0.75rem;color:#4F6857;'>Filtr: <b>{FORECAST_UI_SPECIES_OPTIONS.get(selected_species, selected_species)}</b></span>"
            f"</div>"
            f"{cards_html}"
            f"{rec_strip_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

        with st.expander("📊 Wykres pogody i grzybności na 7 dni oraz macierz porównawcza okolicy", expanded=False):
            t_chart, t_mat = st.tabs(
                [
                    f"Wykres opadów, temperatury i prognozy — {home_rec.get('area_name', home_area_id)}",
                    f"Macierz 8 dni × powiaty w promieniu {radius_km} km",
                ]
            )
            with t_chart:
                df_tl = pd.DataFrame(timeline)
                if not df_tl.empty:
                    chart_df = df_tl.set_index("label")[
                        ["predicted_yield_pcs_per_h", "day_precip_mm", "day_temp_max_c"]
                    ].rename(
                        columns={
                            "predicted_yield_pcs_per_h": "Prognoza grzybów [szt./h]",
                            "day_precip_mm": "Prognozowany opad dobowy [mm]",
                            "day_temp_max_c": "Temp. maks. w dzień [°C]",
                        }
                    )
                    st.line_chart(chart_df)
            with t_mat:
                if weekly_plan.get("matrix_rows"):
                    st.caption(
                        "Porównanie prognozowanej wydajności `[szt./h]` we wszystkich kolejnych dniach tygodnia dla najlepszych powiatów w Twoim zasięgu:"
                    )
                    st.dataframe(pd.DataFrame(weekly_plan["matrix_rows"]), use_container_width=True, hide_index=True)
                else:
                    st.info("Brak powiatów w wybranym promieniu.")
    else:
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # ==========================================================================
    # SEKCJA 3: MAPA OKOLICY (KOMPLEKSY LEŚNE BEZ MIAST vs POWIATY) + RANKING LASÓW
    # ==========================================================================
    forest_scores = score_forest_units_for_forecast(
        county_forecast_result=pred_result,
        origin_lat=resolved_loc.lat,
        origin_lon=resolved_loc.lon,
        radius_km=effective_radius_km,
        species_filter=selected_species,
        apply_seasonal_guardrail=apply_seasonal_guardrail,
        areas_by_id=real_bundle.areas_by_id,
        score_all_region_for_map=True,
    )

    map_col, dir_col = st.columns([7.3, 4.2], gap="medium")

    with map_col:
        map_granularity = st.radio(
            "🗺️ Rozdzielczość przestrzenna mapy:",
            options=["forests_only", "counties"],
            index=0 if forest_scores.get("available") else 1,
            format_func=lambda g: (
                f"🌲 Tylko tereny zalesione — kompleksy leśne BDL (bez miast i pól, N={forest_scores.get('total_forest_units', 638)})"
                if g == "forests_only"
                else "🏛️ Całe powiaty (widok regionalny, N=30)"
            ),
            horizontal=True,
        )

        enriched_geojson = enrich_geojson_with_predictions(
            real_bundle.areas_geojson,
            records_by_area,
            color_mode=color_mode,
        )
        for feat in enriched_geojson.get("features", []):
            props = feat.get("properties", {})
            if props.get("area_id") == home_area_id:
                props["line_color"] = [16, 48, 28, 255]

        deck_layers: list[Any] = []
        if map_granularity == "forests_only" and forest_scores.get("available"):
            # Delikatne kontury granic powiatów w tle (bez wypełnienia miast i pól!)
            deck_layers.append(
                pdk.Layer(
                    "GeoJsonLayer",
                    data=enriched_geojson,
                    opacity=0.25,
                    stroked=True,
                    filled=False,
                    get_line_color=[95, 115, 100, 130],
                    get_line_width=120,
                    line_width_min_pixels=1.0,
                    pickable=False,
                )
            )
            forest_fc = build_enriched_forest_heatmap_geojson(forest_scores["scored_by_unit_id"])
            if forest_fc:
                deck_layers.append(
                    pdk.Layer(
                        "GeoJsonLayer",
                        data=forest_fc,
                        opacity=0.86,
                        stroked=True,
                        filled=True,
                        extruded=False,
                        get_fill_color="properties.fill_color",
                        get_line_color="properties.line_color",
                        get_line_width=45,
                        line_width_min_pixels=0.8,
                        pickable=True,
                        auto_highlight=True,
                    )
                )
        else:
            deck_layers.append(
                pdk.Layer(
                    "GeoJsonLayer",
                    data=enriched_geojson,
                    opacity=0.78,
                    stroked=True,
                    filled=True,
                    extruded=False,
                    wireframe=True,
                    get_fill_color="properties.fill_color",
                    get_line_color="properties.line_color",
                    get_line_width=150,
                    line_width_min_pixels=1.6,
                    pickable=True,
                    auto_highlight=True,
                )
            )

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
                        "tooltip_header": f"Twoja lokalizacja: {resolved_loc.display_name}",
                        "tooltip_sub": f"Promień okolicy: <b>{radius_km} km</b> | Region: <b>{resolved_loc.matched_area_name}</b>",
                        "tooltip_bdl": f"Współrzędne WGS84: <code>{resolved_loc.lat:.4f}, {resolved_loc.lon:.4f}</code>",
                        "lat": resolved_loc.lat,
                        "lon": resolved_loc.lon,
                    }
                ],
                get_position="[lon, lat]",
                get_fill_color=[25, 88, 152, 240],
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=2.5,
                get_radius=4200,
                pickable=True,
            )
        )

        center_lat = resolved_loc.lat if resolved_loc.in_pilot_region else PILOT_REGION.center_lat
        center_lon = resolved_loc.lon if resolved_loc.in_pilot_region else PILOT_REGION.center_lon
        zoom_lvl = 8.1 if (resolved_loc.in_pilot_region and radius_km <= 80) else PILOT_REGION.default_zoom

        st.pydeck_chart(
            pdk.Deck(
                layers=deck_layers,
                initial_view_state=pdk.ViewState(
                    latitude=center_lat,
                    longitude=center_lon,
                    zoom=zoom_lvl,
                    pitch=0,
                ),
                tooltip={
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
                        "borderRadius": "6px",
                    },
                },
                map_style="light",
            ),
            use_container_width=True,
        )

        render_legend(
            color_mode=color_mode,
            show_bdl_stands=(show_bdl_stands and bdl_available),
            show_report_points=False,
        )

        if not in_filter_records:
            st.warning(
                f"**Pusty filtr przestrzenny (0 powiatów w zasięgu):** "
                f"Wprowadzona lokalizacja (`{resolved_loc.display_name}`) leży dalej niż `{radius_km} km` "
                f"od powiatów Dolnego Śląska. Zwiększ suwak *Promień okolicy [km]* u góry strony."
            )
        elif unavailable_records:
            st.warning(
                f"**Obszary niedostępne ({len(unavailable_records)} z {len(in_filter_records)} pow.):** "
                f"Dla daty `{target_date_str}` brakuje pełnego 21-dniowego okna pogody — oznaczono jako `NIEDOSTĘPNY`."
            )
        if not pred_result.get("is_species_supported", True):
            st.warning(f"**Niewspierany gatunek:** {pred_result['unsupported_species_message']}")

    with dir_col:
        tab_forests, tab_counties = st.tabs(
            [
                f"🌲 Konkretne lasy ({forest_scores.get('in_radius_forest_units', 0)})",
                f"🏛️ Powiaty ({len(available_records)})",
            ]
        )
        with tab_forests:
            top_f_list = forest_scores.get("top_forests") or []
            if top_f_list:
                f_html = ""
                for f_idx, f_rec in enumerate(top_f_list[:6], start=1):
                    fg_c, bg_c = _class_badge_style(f_rec["abundance_class"])
                    f_html += (
                        f"<div class='top-dir-item'>"
                        f"<div style='min-width:0;'>"
                        f"<span class='rank-pill'>#{f_idx}</span>"
                        f"<b>{f_rec['forest_name']}</b> <span style='font-size:0.74rem;color:#4C6655;'>({f_rec['inspectorate_name']})</span>"
                        f"<div style='font-size:0.72rem;color:#556E5E;margin-left:33px;'>"
                        f"{f_rec['distance_km']} km • {f_rec['dominant_stand_label']} • {f_rec['elevation_m']:.0f} m n.p.m."
                        f"</div>"
                        f"<div style='font-size:0.71rem;color:#2E5E3E;margin-left:33px;margin-top:2px;'>"
                        f"🍄 {', '.join(f_rec['top_species_labels'])} • "
                        f"<a href='{f_rec['google_maps_url']}' target='_blank' style='color:#185C32;font-weight:700;text-decoration:none;'>"
                        f"📍 Pinezka do lasu ↗</a>"
                        f"</div>"
                        f"</div>"
                        f"<div style='text-align:right;white-space:nowrap;'>"
                        f"<div style='font-weight:800;color:#174F2B;font-size:0.95rem;'>"
                        f"{f_rec['predicted_yield_pcs_per_h']:.1f} szt./h</div>"
                        f"<span style='padding:1px 7px;border-radius:999px;background:{bg_c};color:{fg_c};"
                        f"font-size:0.68rem;font-weight:700;'>{f_rec['abundance_class']}</span>"
                        f"</div>"
                        f"</div>"
                    )
                st.markdown(
                    f"<div class='glass-card'>"
                    f"<div class='panel-kicker'>🌲 Najlepsze lasy w okolicy ({target_date_str})</div>"
                    f"<p class='panel-heading'>Gdzie do lasu w promieniu {radius_km} km od: {resolved_loc.display_name}</p>"
                    f"{f_html}"
                    f"<div style='font-size:0.72rem;color:#536B5B;margin-top:5px;'>"
                    f"Uwzględniono wyłącznie fizyczne obszary leśne BDL (bez miast i pól) z interpolacją pogody IDW i wysokością n.p.m."
                    f"</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("Brak kompleksów leśnych w wybranym promieniu — zwiększ zasięg [km] u góry strony.")

        with tab_counties:
            top_dirs = [
                r
                for r in ranked_records
                if r.get("is_available") and r.get("predicted_yield_pcs_per_h") is not None
            ][:6]

            dir_html = ""
            if top_dirs:
                for r in top_dirs:
                    fg_c, bg_c = _class_badge_style(r["abundance_class"])
                    is_home = " • Twój powiat" if r["area_id"] == home_area_id else ""
                    dir_html += (
                        f"<div class='top-dir-item'>"
                        f"<div>"
                        f"<span class='rank-pill'>{r['rank_label']}</span>"
                        f"<b>{r['area_name']}</b>"
                        f"<div style='font-size:0.73rem;color:#556E5E;margin-left:33px;'>"
                        f"{r['distance_km']} km w linii prostej{is_home} • lasy {r.get('forest_cover_pct') or '—'}%"
                        f"</div>"
                        f"</div>"
                        f"<div style='text-align:right;white-space:nowrap;'>"
                        f"<div style='font-weight:800;color:#174F2B;font-size:0.95rem;'>"
                        f"{float(r['predicted_yield_pcs_per_h']):.1f} szt./h</div>"
                        f"<span style='padding:1px 7px;border-radius:999px;background:{bg_c};color:{fg_c};"
                        f"font-size:0.68rem;font-weight:700;'>{r['abundance_class']}</span>"
                        f"</div>"
                        f"</div>"
                    )
            else:
                dir_html = (
                    "<div style='padding:12px;border-radius:10px;background:#FBF3E4;color:#61420F;font-size:0.82rem;'>"
                    "Brak dostępnych powiatów w wybranym promieniu — przesuń suwak promienia w prawo."
                    "</div>"
                )

            st.markdown(
                f"<div class='glass-card'>"
                f"<div class='panel-kicker'>🏆 Gdzie jechać w okolicy ({target_date_str})</div>"
                f"<p class='panel-heading'>Najlepsze powiaty w promieniu {radius_km} km od: {resolved_loc.display_name}</p>"
                f"{dir_html}"
                f"<div style='font-size:0.73rem;color:#536B5B;margin-top:6px;'>"
                f"{DISTANCE_METHODOLOGY_NOTE}"
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ==========================================================================
    # SEKCJA 4: ROZWIJANE TABELE SZCZEGÓŁOWE, JAKOŚĆ DANYCH I AUDYT MODELU
    # ==========================================================================
    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    with st.expander(
        f"🌲 Pełna tabela kompleksów leśnych BDL w promieniu {radius_km} km ({forest_scores.get('in_radius_forest_units', 0)} lasów — bez miast i pól)",
        expanded=False,
    ):
        all_f = forest_scores.get("all_in_radius_forests") or []
        if all_f:
            f_rows = [
                {
                    "Las (Leśnictwo)": f["forest_name"],
                    "Nadleśnictwo": f["inspectorate_name"],
                    "Powiat": f["county_name"],
                    "Odległość [km]": f["distance_km"],
                    "Prognoza v2 [szt./h]": f["predicted_yield_pcs_per_h"],
                    "Klasa": f["abundance_class"],
                    "Drzewostan BDL": f["dominant_stand_label"],
                    "Wysokość [m n.p.m.]": f["elevation_m"],
                    "Pow. lasu [km²]": f["forest_area_km2"],
                    "Polecane gatunki": ", ".join(f["top_species_labels"]),
                    "Google Maps": f["google_maps_url"],
                }
                for f in all_f
            ]
            st.dataframe(pd.DataFrame(f_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Brak kompleksów leśnych w wybranym promieniu.")

    with st.expander(
        f"📋 Pełna tabela rankingu powiatów w zasięgu ({len(available_records)} dostępnych / {len(in_filter_records)} w promieniu {radius_km} km)",
        expanded=False,
    ):
        if ranked_records:
            table_rows = []
            for r in ranked_records:
                table_rows.append(
                    {
                        "Pozycja": r["rank_label"],
                        "TERYT": r["area_id"],
                        "Powiat": r["area_name"],
                        "Odległość [km]": r["distance_km"],
                        "Prognoza [szt./h]": r["predicted_yield_pcs_per_h"],
                        "Surowy ML bez korekty [szt./h]": r.get("raw_model_yield_pcs_per_h"),
                        "Klasa": r["abundance_class"],
                        "Opad 21d [mm]": r["precip_lag_21d_mm"],
                        "Gleba 0–7 cm [°C]": r["soil_temperature_0_7cm_c"],
                        "Gleba 0–7 cm [m³/m³]": r["soil_moisture_0_7cm_m3m3"],
                        "Lesistość BDL [%]": r["forest_cover_pct"],
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Brak powiatów w wybranym promieniu.")

    with st.expander("🔍 Szczegóły jakości danych, pokrycia raportami i ograniczeń modelu ([GRZ-18])", expanded=False):
        render_result_and_data_quality_panel(
            pred_result=pred_result,
            real_bundle=real_bundle,
            color_mode=color_mode,
            selected_county_filter=home_area_id,
        )

    with st.expander("🧪 Audyt zgodności z modelem (.joblib) i przewodnik użytkownika", expanded=False):
        st.markdown("##### Jak przejść główny scenariusz prezentacji / użytkowania (4 kroki)")
        st.markdown(
            "1. **Wprowadź lokalizację na górze strony** (np. *Wrocław*, *Karpacz*, *Milicz* lub współrzędne) i wybierz promień okolicy.\n"
            "2. **Sprawdź kartę Twojego regionu na dziś** oraz listę **5 gatunków grzybów** z podpowiedzią, gdzie w okolicy mają najlepsze warunki.\n"
            "3. **Wybierz dzień do +7 dni w przód**, aby zasymulować wpływ aktualnej prognozy opadów i temperatury z Open-Meteo.\n"
            "4. **Przełącz na tryb `📚 Archiwum (raporty)`**, aby porównać prognozy z rzeczywistymi historycznymi zbiorami z `grzyby.pl`."
        )
        if target_date_str <= "2025-11-05" and target_date_str >= "2025-08-22":
            ver_res = verify_map_predictions_against_direct_model(
                enriched_geojson=enrich_geojson_with_predictions(
                    real_bundle.areas_geojson,
                    run_live_or_custom_forecast(
                        target_date=target_date_str,
                        origin_lat=resolved_loc.lat,
                        origin_lon=resolved_loc.lon,
                        radius_km=160.0,
                        species_filter=selected_species,
                        prediction_engine="ML_MODEL",
                        apply_seasonal_guardrail=False,
                        areas_by_id=real_bundle.areas_by_id,
                        weather_bundle=weather_bundle,
                        precomputed_df=precomputed_df,
                    )["records_by_area"],
                    color_mode="yield_scale",
                ),
                target_date=target_date_str,
                horizon_days=1,
                species_filter=selected_species,
            )
            if ver_res["all_match"]:
                st.success(
                    f"Audyt 1:1 potwierdzony dla {ver_res['checked_counties_count']} powiatów z plikiem `models/rf_yield_pipeline.joblib`."
                )
        meta_path = MODELS_DIR / "model_metadata.json"
        meta_v2_path = MODELS_DIR / "model_v2_metadata.json"
        freshness_info = load_predictions_freshness_status()
        freshness_tag = freshness_info.get("freshness_status") or "STALE_ARCHIVE"
        if meta_v2_path.exists():
            meta_v2 = json.loads(meta_v2_path.read_text(encoding="utf-8"))
            v2_oot = meta_v2.get("heldout_test_comparison_2025_10_13_to_11_02", {}).get("v2_regression_metrics", {})
            l25_m = meta_v2.get("leave_2025_out_full_year_benchmark", {}).get("regression_metrics_full_year_2025", {})
            st.caption(
                f"Domyślny silnik v2: `{meta_v2.get('model_version')}` • Wielosezonowy trening `2022–2025` "
                f"(unikalne raporty przed testem: N = {meta_v2.get('unique_real_train_observations_pre_cutoff', '—')} + 5 klasyfikatorów ML gatunków) • "
                f"Test OoT `2025-10-13..11-02`: MAE = `{v2_oot.get('mae_pcs_per_h', '—')} szt./h`, RMSE = `{v2_oot.get('rmse_pcs_per_h', '—')}` • "
                f"Całoroczny test Leave-2025-Out (N = 775): MAE = `{l25_m.get('mae_pcs_per_h', '—')} szt./h`, Spearman = `{l25_m.get('spearman_rho', '—')}`."
            )
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            st.caption(
                f"Artefakt ML (baseline v1): `{meta['model_version']}` • Trening: `{meta['training_dates']['train_date_min']}..{meta['training_dates']['train_date_max']}` (N = 386) • "
                f"Test OoT: `{meta['training_dates']['test_date_min']}..{meta['training_dates']['test_date_max']}` (N = 127) • "
                f"Status archiwum CSV: `{freshness_tag}`. Uwaga: wynik i `confidence_score` są miarą heurystyczną i nie stanowią skalibrowanego prawdopodobieństwa zbioru."
            )


def render_archive_observations_for_location(
    resolved_loc: ResolvedLocation,
    radius_km: int,
    real_bundle: RealObservationsBundle,
    audit_samples: dict[str, Any],
) -> None:
    """
    Widok danych archiwalnych na bazie rzeczywistych raportów grzybiarzy (`grzyby.pl`, N=513),
    scentrowany wokół wprowadzonej przez użytkownika lokalizacji i jej powiatu.
    """
    min_d = datetime.date.fromisoformat(real_bundle.min_date)
    max_d = datetime.date.fromisoformat(real_bundle.max_date)
    home_area_id = resolved_loc.matched_area_id

    f_col1, f_col2, f_col3, f_col4 = st.columns([3.2, 3.2, 2.8, 2.5], gap="medium")
    with f_col1:
        date_mode = st.selectbox(
            "Zakres dat archiwum (sezon 2025)",
            options=["all_season", "sep_2025", "oct_early", "oct_late", "single_day", "custom_range"],
            format_func=lambda m: {
                "all_season": f"Cały sezon ({real_bundle.min_date} .. {real_bundle.max_date})",
                "sep_2025": "Wrzesień 2025 (01.09–30.09)",
                "oct_early": "Szczyt jesieni (01.10–15.10.2025)",
                "oct_late": "Późna jesień (16.10–02.11.2025)",
                "single_day": "Konkretny dzień z raportami...",
                "custom_range": "Własny przedział dat...",
            }[m],
        )
    with f_col2:
        if date_mode == "single_day":
            avail_dates = sorted(
                real_bundle.features_df["observation_date"].astype(str).unique().tolist(),
                reverse=True,
            )
            picked_single = st.selectbox("Dzień zbioru", options=avail_dates, index=0)
            date_from, date_to = picked_single, picked_single
        elif date_mode == "custom_range":
            picked_rng = st.date_input(
                "Przedział dat",
                value=(min_d, max_d),
                min_value=min_d,
                max_value=max_d,
            )
            if isinstance(picked_rng, (tuple, list)) and len(picked_rng) == 2:
                date_from, date_to = picked_rng[0].isoformat(), picked_rng[1].isoformat()
            elif isinstance(picked_rng, (tuple, list)) and len(picked_rng) == 1:
                date_from = date_to = picked_rng[0].isoformat()
            else:
                date_from = date_to = picked_rng.isoformat()  # type: ignore[union-attr]
        else:
            bounds = {
                "all_season": (min_d.isoformat(), max_d.isoformat()),
                "sep_2025": ("2025-09-01", "2025-09-30"),
                "oct_early": ("2025-10-01", "2025-10-15"),
                "oct_late": ("2025-10-16", max_d.isoformat()),
            }
            date_from, date_to = bounds[date_mode]
            st.text_input("Aktywny okres", value=f"{date_from} .. {date_to}", disabled=True)
    with f_col3:
        selected_species = st.selectbox(
            "Gatunek w raportach (`grzyby.pl`)",
            options=list(OBSERVATION_SPECIES_FILTER_LABELS.keys()),
            format_func=lambda k: OBSERVATION_SPECIES_FILTER_LABELS.get(k, k),
            index=0,
        )
    with f_col4:
        color_mode = st.selectbox(
            "Warstwa mapy archiwalnej",
            options=["observed_yield", "report_coverage", "region_bdl"],
            format_func=lambda m: {
                "observed_yield": "Średni zbiór [szt./h]",
                "report_coverage": "Liczba raportów",
                "region_bdl": "Lesistość BDL [%]",
            }[m],
        )

    filter_res = filter_real_observations_and_aggregate_by_county(
        real_bundle=real_bundle,
        date_from=date_from,
        date_to=date_to,
        species_filter=selected_species,
        origin_lat=resolved_loc.lat,
        origin_lon=resolved_loc.lon,
        radius_km=float(radius_km),
        region_filter="ALL",
    )
    filtered_df: pd.DataFrame = filter_res["filtered_reports_df"]
    county_records: list[dict[str, Any]] = filter_res["county_records"]
    county_by_id: dict[str, dict[str, Any]] = filter_res["county_by_id"]

    home_arch = county_by_id.get(home_area_id, {})
    in_filter_counties = [c for c in county_records if c["in_radius"]]
    counties_with_data = [c for c in in_filter_counties if c["has_reports"]]

    # Karty podsumowania dla wybranego regionu i okolicy
    k1, k2, k3, k4 = st.columns(4)
    home_cnt = int(home_arch.get("reports_count") or 0)
    home_mean = home_arch.get("mean_yield_pcs_per_h")
    k1.metric(
        f"Twój powiat ({resolved_loc.matched_area_name})",
        f"{home_mean:.1f} szt./h" if home_mean is not None else "BRAK RAPORTÓW (NULL)",
        delta=f"Liczba raportów w powiecie: {home_cnt}",
        delta_color="off",
    )
    k2.metric(
        f"Raporty w okolicy (do {radius_km} km)",
        f"{len(filtered_df)} wpisów",
        delta=f"Powiaty z danymi: {len(counties_with_data)} z {len(in_filter_counties)}",
        delta_color="off",
    )
    if not filtered_df.empty:
        k3.metric(
            "Średni zbiór w okolicy",
            f"{float(filtered_df['yield_pcs_per_h'].mean()):.1f} szt./h",
            delta=f"Maks. zgłoszenie: {float(filtered_df['yield_pcs_per_h'].max()):.0f} szt./h",
            delta_color="off",
        )
        top_sp_series = filtered_df["dominant_species"].dropna()
        dom_sp = str(top_sp_series.mode()[0]) if not top_sp_series.empty else "mieszane"
        k4.metric(
            "Najczęściej zgłaszane w okolicy",
            OBSERVATION_SPECIES_FILTER_LABELS.get(dom_sp, dom_sp).split("(")[0].strip(),
            delta=f"Okres: {date_from} .. {date_to}",
            delta_color="off",
        )
    else:
        k3.metric("Średni zbiór w okolicy", "BRAK DANYCH (NULL)", delta="0 raportów w filtrze", delta_color="off")
        k4.metric("Najczęściej zgłaszane", "—", delta=f"Okres: {date_from} .. {date_to}", delta_color="off")

    enriched_geojson = enrich_geojson_with_real_observations(
        real_bundle.areas_geojson,
        county_by_id,
        color_mode=color_mode,
    )
    deck_layers = [
        pdk.Layer(
            "GeoJsonLayer",
            data=enriched_geojson,
            opacity=0.74,
            stroked=True,
            filled=True,
            get_fill_color="properties.fill_color",
            get_line_color="properties.line_color",
            get_line_width=140,
            line_width_min_pixels=1.5,
            pickable=True,
            auto_highlight=True,
        )
    ]

    precise_points = build_precise_report_points_layer_data(filtered_df)
    if precise_points:
        deck_layers.append(
            pdk.Layer(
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
        )

    deck_layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=[
                {
                    "tooltip_header": f"Twoja lokalizacja: {resolved_loc.display_name}",
                    "tooltip_sub": f"Promień: <b>{radius_km} km</b>",
                    "tooltip_bdl": f"Współrzędne: <code>{resolved_loc.lat:.4f}, {resolved_loc.lon:.4f}</code>",
                    "lat": resolved_loc.lat,
                    "lon": resolved_loc.lon,
                }
            ],
            get_position="[lon, lat]",
            get_fill_color=[25, 88, 152, 240],
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=2.5,
            get_radius=4200,
            pickable=True,
        )
    )

    st.pydeck_chart(
        pdk.Deck(
            layers=deck_layers,
            initial_view_state=pdk.ViewState(
                latitude=resolved_loc.lat if resolved_loc.in_pilot_region else PILOT_REGION.center_lat,
                longitude=resolved_loc.lon if resolved_loc.in_pilot_region else PILOT_REGION.center_lon,
                zoom=7.8,
                pitch=0,
            ),
            tooltip={
                "html": "<b>{tooltip_header}</b><br/>{tooltip_sub}<hr style='margin:4px 0;'/>{tooltip_bdl}",
                "style": {
                    "backgroundColor": "#1F2421",
                    "color": "#F7F6F2",
                    "fontSize": "12px",
                    "padding": "10px",
                    "borderRadius": "6px",
                },
            },
            map_style="light",
        ),
        use_container_width=True,
    )
    render_legend(color_mode=color_mode, show_bdl_stands=False, show_report_points=bool(precise_points))

    if in_filter_counties:
        st.markdown(f"##### Statystyki archiwalne powiatów w promieniu {radius_km} km od: {resolved_loc.display_name}")
        df_c = pd.DataFrame(in_filter_counties)[
            [
                "area_id",
                "area_name",
                "distance_km",
                "reports_count",
                "status_code",
                "mean_yield_pcs_per_h",
                "max_yield_pcs_per_h",
                "last_report_date",
                "forest_cover_pct",
            ]
        ].rename(
            columns={
                "area_id": "TERYT",
                "area_name": "Powiat",
                "distance_km": "Odległość [km]",
                "reports_count": "Raporty",
                "status_code": "Status",
                "mean_yield_pcs_per_h": "Śr. zbiór [szt./h]",
                "max_yield_pcs_per_h": "Maks. [szt./h]",
                "last_report_date": "Ostatni raport",
                "forest_cover_pct": "Lesistość [%]",
            }
        )
        st.dataframe(df_c, use_container_width=True, hide_index=True)

    ms_arch_path = PROCESSED_DIR / "features_multiseason_v2.parquet"
    if ms_arch_path.exists():
        with st.expander(
            f"📅 Wieloletnia historia zbiorów 2022–2025 w Twojej okolicy (pełny zbiór v2: N = 3685 raportów z GPS)",
            expanded=True,
        ):
            ms_df = pd.read_parquet(ms_arch_path)
            ms_dists = [
                haversine_km(resolved_loc.lat, resolved_loc.lon, float(la), float(lo))
                for la, lo in zip(ms_df["lat"], ms_df["lon"])
            ]
            ms_df = ms_df.assign(dist_km=ms_dists)
            ms_near = ms_df[ms_df["dist_km"] <= float(radius_km)].copy()
            if not ms_near.empty:
                ms_near["Sezon"] = ms_near["harvest_date"].astype(str).str.slice(0, 4)
                yr_summary = (
                    ms_near.groupby("Sezon", as_index=False)
                    .agg(
                        Raporty=("report_id", "count"),
                        Sredni_zbior=("yield_pcs_per_h", lambda s: round(float(s.mean()), 1)),
                        Mediana=("yield_pcs_per_h", lambda s: round(float(s.median()), 1)),
                        Borowik_pct=("has_borowik", lambda s: round(100.0 * float(s.mean()), 0)),
                        Podgrzybek_pct=("has_podgrzybek", lambda s: round(100.0 * float(s.mean()), 0)),
                        Kurka_pct=("has_kurka", lambda s: round(100.0 * float(s.mean()), 0)),
                        Maslak_pct=("has_maslak", lambda s: round(100.0 * float(s.mean()), 0)),
                    )
                    .rename(
                        columns={
                            "Sredni_zbior": "Średnio [szt./h]",
                            "Mediana": "Mediana [szt./h]",
                            "Borowik_pct": "Borowik [% raportów]",
                            "Podgrzybek_pct": "Podgrzybek [% raportów]",
                            "Kurka_pct": "Kurka [% raportów]",
                            "Maslak_pct": "Maślak [% raportów]",
                        }
                    )
                )
                st.caption(
                    f"W promieniu **{radius_km} km** od **{resolved_loc.display_name}** zgromadzono "
                    f"**{len(ms_near)}** raportów historycznych z lat `2022–2025` z dokładnymi współrzędnymi GPS."
                )
                st.dataframe(yr_summary, use_container_width=True, hide_index=True)
            else:
                st.info("Brak wieloletnich raportów w wybranym promieniu.")

    with st.expander(f"📄 Lista pojedynczych raportów z grzyby.pl w okolicy (N = {len(filtered_df)}) i weryfikacja 1:1", expanded=False):
        if not filtered_df.empty:
            cols_map = {
                "report_id": "ID",
                "observation_date": "Data zbioru",
                "region_name": "Powiat",
                "location_raw": "Miejscowość / las",
                "yield_pcs_per_h": "Wydajność [szt./h]",
                "abundance_class": "Klasa",
                "dominant_species": "Gatunek",
                "precip_lag_21d_mm": "Opad 21d [mm]",
                "source_url": "Źródło",
            }
            avail_c = [c for c in cols_map if c in filtered_df.columns]
            st.dataframe(
                filtered_df[avail_c].sort_values("observation_date", ascending=False).rename(columns=cols_map),
                use_container_width=True,
                hide_index=True,
            )
            first_rid = str(filtered_df.iloc[0]["report_id"])
            ver = verify_record_against_source_tables(first_rid, real_bundle)
            if ver["all_fields_match"]:
                st.caption(f"Weryfikacja spójności tabel źródłowych dla `{first_rid}`: ZGODNY 1:1.")
        else:
            st.info("Brak raportów w wybranym filtrze — poszerz zakres dat lub promień.")
    _ = audit_samples


def render_demo_fallback_view(bundle: DatasetBundle) -> None:
    """Awaryjny widok demonstracyjny (`data/demo/`, `is_demo=True`), używany wyłącznie przy braku artefaktów."""
    st.warning(
        f"**Tryb demonstracyjny (`DEMO_MOCK_v0`, `is_demo = True`):** {bundle.status_message}"
    )
    st.dataframe(pd.DataFrame(bundle.predictions[:30]), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Gdzie na grzyby? — Lokalizacja, Prognoza +7 dni i Archiwum",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    try:
        real_bundle = get_cached_real_observations_bundle()
        audit_samples = get_cached_audit_samples()
        weather_bundle = get_cached_live_weather_bundle(
            int(st.session_state.get("weather_refresh_nonce", 0))
        )

        resolved_loc, radius_km, view_mode = render_top_location_and_mode_bar(weather_bundle)

        if view_mode in {"live_7d", "custom_day"}:
            render_forecast_and_simulation_view(
                resolved_loc=resolved_loc,
                radius_km=radius_km,
                view_mode=view_mode,
                real_bundle=real_bundle,
                audit_samples=audit_samples,
                weather_bundle=weather_bundle,
            )
        else:
            render_archive_observations_for_location(
                resolved_loc=resolved_loc,
                radius_km=radius_km,
                real_bundle=real_bundle,
                audit_samples=audit_samples,
            )
    except FileNotFoundError as exc:
        st.error(
            f"**Wykryto brak wymaganego pliku produkcyjnego lub artefaktu modelu:** `{exc}`\n\n"
            f"Uruchom `python scripts/train_model.py` lub `python scripts/refresh_demo_data.py`. "
            f"Załadowano awaryjny widok demonstracyjny (`data/demo/`)."
        )
        demo_bundle = get_cached_demo_bundle()
        render_demo_fallback_view(demo_bundle)

    st.markdown(
        f"<div class='footer-note'>"
        f"{NO_GUARANTEED_HARVEST_DISCLAIMER}<br/>"
        f"{ACADEMIC_ATTRIBUTION}"
        f"</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
