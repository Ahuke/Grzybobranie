"""
Punkt wejścia aplikacji Streamlit (v2): "Gdzie na grzyby?"
Przejrzysty, intuicyjny interfejs zorientowany na lokalizację użytkownika:
  1. Wpisz lokalizację (lub kliknij GPS) i wybierz promień wyjazdu.
  2. Sprawdź prognozę na DZIŚ lub kliknij dowolny dzień na pasku +7 dni.
  3. Zobacz na mapie konkretne lasy (bez miast i pól), polecane gatunki i otwórz pinezkę w Google Maps.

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
    PROCESSED_DIR,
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
from src.forest_grid_service import (
    build_enriched_forest_heatmap_geojson,
    score_forest_units_for_forecast,
)
from src.geo_utils import (
    build_precise_report_points_layer_data,
    enrich_bdl_stands_geojson,
    enrich_geojson_with_predictions,
    enrich_geojson_with_real_observations,
    haversine_km,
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
        background: linear-gradient(180deg, #F4F8F5 0%, #EAF2EC 100%) !important;
    }

    [data-testid="stSidebar"] {
        background: #EEF5F0 !important;
        border-right: 1px solid rgba(30, 88, 50, 0.14) !important;
    }

    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2.5rem;
        max-width: 1460px;
    }

    /* Górny nagłówek */
    .top-brand-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 0.7rem;
    }
    .brand-title {
        font-size: 1.5rem;
        font-weight: 800;
        color: #102617;
        letter-spacing: -0.025em;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.85rem;
        color: #4A6353;
        margin: 2px 0 0 0;
        font-weight: 500;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 13px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        background: #FFFFFF;
        color: #1A5430;
        border: 1px solid rgba(30, 88, 50, 0.22);
        box-shadow: 0 2px 8px rgba(16, 48, 28, 0.05);
    }

    /* Pasek potwierdzenia lokalizacji */
    .loc-banner {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        padding: 0.5rem 0.95rem;
        border-radius: 12px;
        background: #E8F4EC;
        border: 1px solid rgba(30, 88, 50, 0.18);
        color: #143A22;
        font-size: 0.82rem;
        margin: 0.35rem 0 0.75rem 0;
    }
    .loc-banner-warn {
        background: #FDF3E1;
        border-color: rgba(196, 136, 36, 0.38);
        color: #5E3E0B;
    }

    /* Karty główne */
    .surface-card {
        background: #FFFFFF;
        border: 1px solid rgba(30, 88, 50, 0.14);
        border-radius: 18px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 8px 24px -12px rgba(16, 48, 28, 0.08);
        height: 100%;
    }
    .verdict-card {
        background: linear-gradient(140deg, #153F25 0%, #21633A 100%);
        color: #F6FBF7;
        border-radius: 18px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 12px 28px -12px rgba(18, 58, 33, 0.35);
        height: 100%;
    }
    .verdict-number {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.08;
        margin: 6px 0 2px 0;
    }

    .section-tag {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 6px;
        background: #E6F3EA;
        color: #1A5731;
        font-size: 0.69rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.35rem;
    }
    .card-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: #12281A;
        margin: 0 0 0.55rem 0;
    }

    .mini-track {
        width: 100%;
        height: 6px;
        background: rgba(255, 255, 255, 0.18);
        border-radius: 999px;
        overflow: hidden;
        margin: 3px 0 8px 0;
    }
    .mini-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* Karty dni na osi +7 dni */
    .day-tile {
        background: #FFFFFF;
        border: 1px solid rgba(30, 88, 50, 0.16);
        border-radius: 13px;
        padding: 8px 6px;
        text-align: center;
        margin-bottom: 4px;
    }
    .day-tile-selected {
        background: linear-gradient(180deg, #E4F4E9 0%, #FFFFFF 100%);
        border: 2px solid #1C6B39;
        box-shadow: 0 6px 16px -6px rgba(24, 86, 46, 0.28);
    }

    /* Wiersze list (lasy / gatunki / powiaty) */
    .clean-list-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding: 8px 11px;
        margin-bottom: 6px;
        background: #F8FBF9;
        border: 1px solid rgba(30, 88, 50, 0.12);
        border-radius: 12px;
        font-size: 0.81rem;
    }
    .rank-badge {
        display: inline-block;
        min-width: 26px;
        text-align: center;
        padding: 2px 7px;
        border-radius: 7px;
        background: #1D5B34;
        color: #FFFFFF;
        font-weight: 800;
        font-size: 0.72rem;
        margin-right: 7px;
    }

    div[data-testid="stDeckGlJsonChart"] {
        border-radius: 16px !important;
        overflow: hidden !important;
        border: 1px solid rgba(30, 88, 50, 0.20) !important;
        box-shadow: 0 10px 28px -12px rgba(15, 45, 25, 0.14) !important;
    }

    div.stButton > button {
        border-radius: 10px !important;
        border: 1px solid rgba(30, 88, 50, 0.22) !important;
        background: #FFFFFF !important;
        color: #164427 !important;
        font-weight: 700 !important;
        font-size: 0.78rem !important;
        padding: 0.28rem 0.6rem !important;
    }
    div.stButton > button:hover {
        border-color: #1E6B3A !important;
        background: #EAF5ED !important;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid rgba(30, 88, 50, 0.14);
        border-radius: 14px;
        padding: 0.75rem 0.95rem;
    }

    .legend-strip {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 6px;
        margin-top: 0.5rem;
        padding: 6px 10px;
        background: #FFFFFF;
        border: 1px solid rgba(30, 88, 50, 0.13);
        border-radius: 12px;
    }
    .legend-chip {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 2px 8px;
        font-size: 0.73rem;
        font-weight: 600;
        color: #1B3323;
    }
    .legend-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        display: inline-block;
    }

    .app-footer {
        font-size: 0.74rem;
        color: #4D6354;
        border-top: 1px solid rgba(30, 88, 50, 0.14);
        padding-top: 0.85rem;
        margin-top: 1.8rem;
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
    return fetch_live_and_forecast_weather(force_refresh=(refresh_nonce > 0))


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_resolved_location(query: str) -> ResolvedLocation:
    return resolve_user_location(query=query, allow_network=True)


def _class_badge_style(ab_cls: str) -> tuple[str, str]:
    styles = {
        "WYSYP": ("#1F6337", "#E2F3E8"),
        "SREDNIO": ("#94620E", "#FBF1DC"),
        "BRAK": ("#963628", "#FCE9E6"),
        "NIEDOSTEPNY": ("#5A615D", "#ECEEED"),
        "BRAK_DANYCH": ("#5A615D", "#ECEEED"),
    }
    return styles.get(ab_cls, ("#355240", "#EBF3EE"))


def _verdict_human_copy(ab_cls: str, yield_val: float | None) -> tuple[str, str]:
    if yield_val is None or ab_cls == "NIEDOSTEPNY":
        return "⚪ Brak danych pogodowych", "Dla wybranej daty brakuje pełnej 21-dniowej historii pogody."
    if ab_cls == "WYSYP":
        return "🟢 WYSYP — świetne warunki!", "Wysoki potencjał owocnikowania w okolicznych lasach."
    if ab_cls == "SREDNIO":
        return "🟡 ŚREDNIO — umiarkowane zbiory", "Warto wybrać najlepiej ocenione lasy z listy poniżej."
    return "🔴 SŁABO / POZA SEZONEM", "Niska aktywność grzybni (chłód, susza lub pora pozasezonowa)."


def render_legend(
    color_mode: str = "yield_scale",
    show_bdl_stands: bool = False,
    show_report_points: bool = False,
) -> None:
    items_html: list[str] = []
    if color_mode == "region_bdl":
        for hex_col, label in [
            ("#225C34", "Lesistość ≥ 45%"),
            ("#448452", "30–45%"),
            ("#7AA874", "18–30%"),
            ("#B2C6A5", "< 18%"),
        ]:
            items_html.append(
                f"<span class='legend-chip'><span class='legend-dot' style='background:{hex_col};'></span>{label}</span>"
            )
    elif color_mode == "report_coverage":
        for hex_col, label in [
            ("#1D4E89", "≥ 20 raportów"),
            ("#3A7CA5", "5–19 raportów"),
            ("#81B2CD", "1–4 raporty"),
            ("#B4B4B4", "0 raportów (NULL)"),
        ]:
            items_html.append(
                f"<span class='legend-chip'><span class='legend-dot' style='background:{hex_col};'></span>{label}</span>"
            )
    elif color_mode == "yield_scale":
        for b in YIELD_COLOR_SCALE_BINS:
            items_html.append(
                f"<span class='legend-chip'><span class='legend-dot' style='background:{b['hex']};'></span>{b['label']}</span>"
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
                f"<span class='legend-chip'><span class='legend-dot' style='background:{info['hex']};'></span>{info['label']}</span>"
            )

    if show_report_points:
        items_html.append(
            "<span class='legend-chip'><span class='legend-dot' style='background:#1F2421;'></span>Punkt raportu</span>"
        )
    if show_bdl_stands:
        for hex_col, label in [
            ("#2E8B57", "Sosna"),
            ("#1B4F72", "Świerk"),
            ("#B76E22", "Buk / Dąb"),
        ]:
            items_html.append(
                f"<span class='legend-chip'><span class='legend-dot' style='background:{hex_col};'></span>{label}</span>"
            )

    st.markdown(f"<div class='legend-strip'>{''.join(items_html)}</div>", unsafe_allow_html=True)


def render_browser_gps_button() -> None:
    """Kompaktowy przycisk geolokalizacji HTML5."""
    components.html(
        """
        <div style="display:flex;align-items:center;gap:6px;margin:0;padding:0;font-family:'Plus Jakarta Sans',sans-serif;">
          <button id="grz-gps-btn" type="button" style="
              width:100%;padding:6px 10px;border-radius:10px;
              border:1px solid rgba(30,88,50,0.25);
              background:#F5FAF7;color:#164427;font-weight:700;font-size:12px;cursor:pointer;">
            🎯 Użyj mojego GPS
          </button>
          <span id="grz-gps-msg" style="font-size:11px;color:#235335;white-space:nowrap;"></span>
        </div>
        <script>
        (function() {
          const btn = document.getElementById('grz-gps-btn');
          const msg = document.getElementById('grz-gps-msg');
          if (!btn) return;
          btn.onclick = function() {
            if (!navigator.geolocation) {
              msg.textContent = 'Brak GPS';
              return;
            }
            btn.textContent = '⏳ Pobieram GPS...';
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
                  msg.textContent = 'Wklej w pole';
                }
              },
              function() {
                btn.textContent = '🎯 Użyj mojego GPS';
                msg.textContent = 'Brak zgody';
              },
              { enableHighAccuracy: false, timeout: 8000 }
            );
          };
        })();
        </script>
        """,
        height=36,
    )


def render_sidebar_advanced_settings(audit_samples: dict[str, Any]) -> dict[str, Any]:
    """
    Przenosi wszystkie techniczne przełączniki do bocznego panelu (domyślnie zwiniętego),
    dzięki czemu główny ekran aplikacji pozostaje czysty i prosty.
    """
    with st.sidebar:
        st.markdown("### ⚙️ Ustawienia zaawansowane")
        st.caption("Opcje dla zaawansowanych użytkowników i audytu modelu ML.")

        prediction_engine = st.selectbox(
            "Silnik predykcji",
            options=["ML_MODEL_V2", "ML_MODEL", "RULE_BASED_INDEX"],
            format_func=lambda e: {
                "ML_MODEL_V2": "Model ML v2.0 (wielosezonowy 2022–2025)",
                "ML_MODEL": "Model ML v1.0 (Random Forest — baseline)",
                "RULE_BASED_INDEX": "Wskaźnik regułowy (pogoda + las)",
            }[e],
            index=0,
        )
        color_mode = st.selectbox(
            "Skala kolorów na mapie",
            options=["yield_scale", "predictions", "region_bdl"],
            format_func=lambda m: {
                "yield_scale": "Wydajność [szt./h] (5 stopni)",
                "predictions": "3 klasy (BRAK / ŚREDNIO / WYSYP)",
                "region_bdl": "Lesistość powiatów [%]",
            }[m],
            index=0,
        )
        apply_seasonal_guardrail = st.checkbox(
            "Bezpiecznik zimowo-mrozowy",
            value=True,
            help="Tłumi prognozę przy zamarzniętej glebie i nocnych przymrozkach.",
        )
        bdl_available = bool(audit_samples.get("bdl_stands_geojson"))
        show_bdl_stands = st.checkbox(
            "Pokaż próbkę wydzieleń BDL (N=105)",
            value=False,
            disabled=not bdl_available,
        )

        st.divider()
        if st.button("🔄 Wymuś pobranie świeżej pogody", use_container_width=True):
            st.session_state["weather_refresh_nonce"] = int(st.session_state.get("weather_refresh_nonce", 0)) + 1
            get_cached_live_weather_bundle.clear()
            st.rerun()

        st.divider()
        st.markdown(
            "**💡 Szybka ściąga jednostek:**\n"
            "- **`szt./h`** — szacowana liczba grzybów na 1 godzinę zbierania przez 1 osobę.\n"
            "- **`BRAK`** (`< 5 szt./h`), **`ŚREDNIO`** (`5–20`), **`WYSYP`** (`> 20`)."
        )

    return {
        "prediction_engine": prediction_engine,
        "color_mode": color_mode,
        "apply_seasonal_guardrail": apply_seasonal_guardrail,
        "show_bdl_stands": show_bdl_stands and bdl_available,
    }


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


def render_top_control_panel(weather_bundle: dict[str, Any]) -> tuple[ResolvedLocation, int, str]:
    """
    Uporządkowany, intuicyjny panel startowy na samej górze strony:
    - Krok 1: Wprowadź lokalizację (lub kliknij GPS / szybkie miasto),
    - Krok 2: Ustaw zasięg w km,
    - Krok 3: Wybierz tryb (Prognoza na dziś i +7 dni / Wybrany dzień / Archiwum raportów).
    """
    if "user_location_query" not in st.session_state:
        st.session_state["user_location_query"] = "Wrocław"
    if "weather_refresh_nonce" not in st.session_state:
        st.session_state["weather_refresh_nonce"] = 0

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
        live_badge = f"🟢 Pogoda na żywo Open-Meteo • {weather_bundle['today_date']}"
    elif w_status == "OFFLINE_STALE_CACHE":
        live_badge = f"🟡 Zapisana pogoda • {weather_bundle['today_date']}"
    else:
        live_badge = "🟠 Tryb offline (archiwum 2025)"

    st.markdown(
        f"<div class='top-brand-bar'>"
        f"<div>"
        f"<p class='brand-title'>🍄 Gdzie na grzyby?</p>"
        f"<p class='brand-sub'>Podaj swoją lokalizację — sprawdzisz prognozę na dziś, symulację na 7 dni w przód oraz konkretne lasy w okolicy</p>"
        f"</div>"
        f"<div><span class='status-pill'>{live_badge}</span></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    c_loc, c_gps, c_rad, c_mode = st.columns([4.0, 1.5, 2.3, 4.2], gap="medium")

    with c_loc:
        entered_loc = st.text_input(
            "1️⃣ Twoja lokalizacja (miasto, wieś, powiat lub GPS)",
            value=st.session_state["user_location_query"],
            placeholder="np. Wrocław, Karpacz, Milicz, Zagórze Śląskie...",
        )
        if entered_loc.strip() and entered_loc.strip() != st.session_state["user_location_query"]:
            st.session_state["user_location_query"] = entered_loc.strip()
            st.session_state["selected_day_offset"] = 0

    with c_gps:
        st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        render_browser_gps_button()

    with c_rad:
        radius_km = st.slider(
            "2️⃣ Zasięg wyjazdu [km]",
            min_value=20,
            max_value=160,
            value=60,
            step=10,
        )

    with c_mode:
        view_mode = st.radio(
            "3️⃣ Co chcesz sprawdzić?",
            options=["live_7d", "custom_day", "archive"],
            index=0,
            format_func=lambda m: {
                "live_7d": "🟢 Dziś i +7 dni",
                "custom_day": "📅 Wybrany dzień",
                "archive": "📚 Archiwum zbiorów",
            }[m],
            horizontal=True,
        )

    # Kompaktowy pasek popularnych punktów wypadowych
    q_cols = st.columns([1.25] + [1.0] * len(QUICK_LOCATION_PRESETS), gap="small")
    with q_cols[0]:
        st.markdown(
            "<div style='font-size:0.76rem;color:#4E6656;padding-top:6px;font-weight:600;'>Szybki wybór:</div>",
            unsafe_allow_html=True,
        )
    for idx, city_name in enumerate(QUICK_LOCATION_PRESETS):
        with q_cols[idx + 1]:
            if st.button(city_name, key=f"quick_loc_{idx}", use_container_width=True):
                st.session_state["user_location_query"] = city_name
                st.session_state["selected_day_offset"] = 0
                st.rerun()

    resolved = get_cached_resolved_location(st.session_state["user_location_query"])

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

    banner_cls = "loc-banner" if (resolved.found and resolved.in_pilot_region) else "loc-banner loc-banner-warn"
    icon = "📍" if (resolved.found and resolved.in_pilot_region) else "⚠️"
    st.markdown(
        f"<div class='{banner_cls}'>"
        f"<div>{icon} <b>{resolved.display_name}</b> — przypisany powiat: <b>{resolved.matched_area_name}</b></div>"
        f"<div style='font-size:0.76rem;opacity:0.85;'>Szukam najlepszych lasów w promieniu <b>{radius_km} km</b></div>"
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
    adv_cfg: dict[str, Any],
) -> None:
    """Główny ekran prognozy (na dziś, +7 dni w przód lub wybrany dzień z kalendarza)."""
    today_iso = str(weather_bundle["today_date"])
    today_dt = datetime.date.fromisoformat(today_iso)

    prediction_engine: str = adv_cfg["prediction_engine"]
    color_mode: str = adv_cfg["color_mode"]
    apply_seasonal_guardrail: bool = adv_cfg["apply_seasonal_guardrail"]
    show_bdl_stands: bool = adv_cfg["show_bdl_stands"]

    if "selected_day_offset" not in st.session_state:
        st.session_state["selected_day_offset"] = 0

    # Pasek wyboru szukanego gatunku grzyba
    quick_species_keys = [
        "all",
        "podgrzybek_brunatny",
        "borowik_szlachetny",
        "kurka",
        "maslak_zwyczajny",
        "kania",
    ]
    selected_species = st.radio(
        "🍄 Jakich grzybów szukasz? (filtruje mapę lasów, prognozę na 7 dni i ranking):",
        options=quick_species_keys,
        index=0,
        format_func=lambda k: {
            "all": "Wszystkie gatunki",
            "podgrzybek_brunatny": "Podgrzybek",
            "borowik_szlachetny": "Borowik",
            "kurka": "Kurka",
            "maslak_zwyczajny": "Maślak",
            "kania": "Kania",
        }.get(k, SPECIES_LABELS.get(k, k)),
        horizontal=True,
    )

    home_area_id = resolved_loc.matched_area_id
    effective_radius_km = float(radius_km)

    # ==========================================================================
    # KROK CZASU: INTERAKTYWNY PASEK 8 DNI (DZIŚ .. +7 DNI) LUB KALENDARZ
    # ==========================================================================
    timeline: list[dict[str, Any]] = []
    weekly_plan: dict[str, Any] = {}

    if view_mode == "live_7d":
        if not weather_bundle.get("is_live", False) and weather_bundle["status"] == "OFFLINE_ARCHIVE_FALLBACK":
            st.warning(
                "Brak połączenia z API Open-Meteo — wyświetlono ostatnie kompletne okno archiwalne (`2025-10-19`)."
            )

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

        sel_off = int(st.session_state.get("selected_day_offset", 0))
        if sel_off < 0 or sel_off > 7:
            sel_off = 0
            st.session_state["selected_day_offset"] = 0

        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin:0.35rem 0 0.3rem 0;'>"
            f"<span style='font-size:0.86rem;font-weight:700;color:#142E1D;'>"
            f"🗓️ Symulacja na dziś i kolejne 7 dni ({resolved_loc.matched_area_name}) — kliknij dzień, aby przełączyć mapę:"
            f"</span>"
            f"<span style='font-size:0.75rem;color:#526B5B;'>Domyślnie: <b>Dziś ({today_iso})</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        d_cols = st.columns(8, gap="small")
        for off_idx, item in enumerate(timeline):
            with d_cols[off_idx]:
                is_active = off_idx == sel_off
                tile_cls = "day-tile day-tile-selected" if is_active else "day-tile"
                fg_c, bg_c = _class_badge_style(item["abundance_class"])
                y_str = (
                    f"{float(item['predicted_yield_pcs_per_h']):.1f}"
                    if item["predicted_yield_pcs_per_h"] is not None
                    else "—"
                )
                rain_d = f"{float(item['day_precip_mm'] or 0.0):.0f}mm"
                tmax_d = f"{float(item['day_temp_max_c']):.0f}°C" if item["day_temp_max_c"] is not None else "—"
                st.markdown(
                    f"<div class='{tile_cls}'>"
                    f"<div style='font-size:0.74rem;font-weight:800;color:#1D4D2E;'>{item['rel_label']}</div>"
                    f"<div style='font-size:0.69rem;color:#5D7465;'>{item['weekday']} {item['short_date']}</div>"
                    f"<div style='font-size:1.08rem;font-weight:800;color:#123820;margin:3px 0 2px 0;'>"
                    f"{y_str} <span style='font-size:0.65rem;font-weight:600;'>szt./h</span></div>"
                    f"<div><span style='padding:1px 6px;border-radius:999px;background:{bg_c};color:{fg_c};"
                    f"font-size:0.65rem;font-weight:700;'>{item['abundance_class']}</span></div>"
                    f"<div style='font-size:0.67rem;color:#4D6656;margin-top:3px;'>🌧️ {rain_d} · 🌡️ {tmax_d}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                btn_lbl = "✓ Wybrany" if is_active else "Pokaż"
                if st.button(btn_lbl, key=f"pick_day_{off_idx}", use_container_width=True):
                    st.session_state["selected_day_offset"] = off_idx
                    st.rerun()

        target_date_dt = today_dt + datetime.timedelta(days=sel_off)
        target_date_str = target_date_dt.isoformat()
    else:
        c_pres, c_cal = st.columns([4.5, 4.5], gap="medium")
        live_min_d = datetime.date.fromisoformat(str(weather_bundle["min_date"])) + datetime.timedelta(days=21)
        live_max_d = datetime.date.fromisoformat(str(weather_bundle["max_date"]))
        with c_pres:
            custom_scope = st.selectbox(
                "Wybierz okres kalendarza",
                options=[
                    "live_window",
                    "preset_2025_peak",
                    "preset_2025_early",
                    "preset_2025_late",
                    "archive_2025_custom",
                ],
                format_func=lambda k: {
                    "live_window": f"Bieżące okno pogodowe i prognoza ({live_min_d} .. {live_max_d})",
                    "preset_2025_peak": "Przykład wysypu — szczyt jesieni (2025-10-19)",
                    "preset_2025_early": "Przykład początku października (2025-10-05)",
                    "preset_2025_late": "Przykład późnej jesieni (2025-10-25)",
                    "archive_2025_custom": "Dowolny dzień z sezonu 2025 (10.08–06.11.2025)",
                }[k],
            )
        with c_cal:
            if custom_scope == "live_window":
                picked_dt = st.date_input(
                    "Dokładna data prognozy",
                    value=today_dt,
                    min_value=min(live_min_d, today_dt),
                    max_value=max(live_max_d, today_dt),
                )
            elif custom_scope == "preset_2025_peak":
                picked_dt = datetime.date(2025, 10, 19)
                st.info("Wybrano historyczny szczyt sezonu jesiennego: **2025-10-19**.")
            elif custom_scope == "preset_2025_early":
                picked_dt = datetime.date(2025, 10, 5)
                st.info("Wybrano wczesny październik: **2025-10-05**.")
            elif custom_scope == "preset_2025_late":
                picked_dt = datetime.date(2025, 10, 25)
                st.info("Wybrano późną jesień: **2025-10-25**.")
            else:
                picked_dt = st.date_input(
                    "Wybierz dzień z sezonu 2025",
                    value=datetime.date(2025, 10, 19),
                    min_value=datetime.date.fromisoformat(APP_FORECAST_MIN_DATE),
                    max_value=datetime.date(2025, 11, 6),
                )
        target_date_str = picked_dt.isoformat()

    # ==========================================================================
    # OBLICZENIE PROGNOZY DLA POWIATÓW ORAZ 638 FIZYCZNYCH LASÓW BDL
    # ==========================================================================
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

    records = pred_result["records"]
    records_by_area = pred_result["records_by_area"]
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

    # ==========================================================================
    # SEKCJA 1: TRZY CZYTELNE KARTY PODSUMOWANIA (WERDYKT / GDZIE JECHAĆ / GATUNKI)
    # ==========================================================================
    st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
    col_verdict, col_trip, col_species = st.columns([3.8, 3.8, 4.4], gap="medium")

    with col_verdict:
        h_yield = home_rec.get("predicted_yield_pcs_per_h")
        h_cls = str(home_rec.get("abundance_class") or "NIEDOSTEPNY")
        h_yield_txt = f"{float(h_yield):.1f} szt./h" if h_yield is not None else "NIEDOSTĘPNY"
        v_headline, v_desc = _verdict_human_copy(h_cls, h_yield)

        p21 = home_rec.get("precip_lag_21d_mm")
        s_moist = home_rec.get("soil_moisture_0_7cm_m3m3")
        s_temp = home_rec.get("soil_temperature_0_7cm_c")
        d_precip = home_rec.get("target_day_precip_mm")
        d_tmin = home_rec.get("target_day_temp_min_c")
        d_tmax = home_rec.get("target_day_temp_max_c")

        p21_bar = min(100, max(5, int((float(p21) / 90.0) * 100))) if p21 is not None else 0
        sm_bar = min(100, max(5, int((float(s_moist) / 0.45) * 100))) if s_moist is not None else 0

        p21_txt = f"{float(p21):.0f} mm" if p21 is not None else "—"
        sm_txt = (
            f"{float(s_moist) * 100:.0f}% · gleba {float(s_temp):.1f}°C"
            if s_moist is not None and s_temp is not None
            else "—"
        )
        day_w_txt = (
            f"{float(d_tmin):.0f}°..{float(d_tmax):.0f}°C · opad {float(d_precip or 0.0):.1f} mm"
            if d_tmin is not None and d_tmax is not None
            else "brak danych dobowych"
        )

        st.markdown(
            f"<div class='verdict-card'>"
            f"<div style='display:flex;justify-content:space-between;font-size:0.75rem;opacity:0.88;'>"
            f"<span>📍 {home_rec.get('area_name', resolved_loc.matched_area_name)}</span>"
            f"<span><b>{target_date_str}</b></span>"
            f"</div>"
            f"<div class='verdict-number'>{h_yield_txt}</div>"
            f"<div style='font-size:0.84rem;font-weight:700;margin-bottom:2px;'>{v_headline}</div>"
            f"<div style='font-size:0.75rem;opacity:0.86;margin-bottom:10px;'>{v_desc}</div>"
            f"<div style='font-size:0.77rem;'>"
            f"<div style='display:flex;justify-content:space-between;'><span>🌧️ Deszcz z ostatnich 21 dni</span><b>{p21_txt}</b></div>"
            f"<div class='mini-track'><div class='mini-fill' style='width:{p21_bar}%;background:#74C9EC;'></div></div>"
            f"<div style='display:flex;justify-content:space-between;'><span>💧 Wilgotność i temp. gleby</span><b>{sm_txt}</b></div>"
            f"<div class='mini-track'><div class='mini-fill' style='width:{sm_bar}%;background:#72E299;'></div></div>"
            f"</div>"
            f"<div style='margin-top:8px;padding:7px 10px;border-radius:10px;background:rgba(255,255,255,0.12);font-size:0.75rem;'>"
            f"🌤️ Pogoda w wybranym dniu: <b>{day_w_txt}</b>"
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_trip:
        top_forests = forest_scores.get("top_forests") or []
        best_f = top_forests[0] if top_forests else None
        best_wknd = weekly_plan.get("best_weekend_trip") if weekly_plan else None
        best_week = weekly_plan.get("best_overall_trip") if weekly_plan else None

        if best_f:
            fg_bf, bg_bf = _class_badge_style(best_f["abundance_class"])
            f_block = (
                f"<div style='padding:10px 12px;border-radius:12px;background:#F2F9F4;border:1px solid rgba(30,88,50,0.20);'>"
                f"<div style='display:flex;justify-content:space-between;align-items:flex-start;gap:8px;'>"
                f"<div>"
                f"<div style='font-size:0.93rem;font-weight:800;color:#11351F;'>🌲 {best_f['forest_name']}</div>"
                f"<div style='font-size:0.75rem;color:#496352;'>{best_f['inspectorate_name']} · {best_f['county_name']} · <b>{best_f['distance_km']} km</b></div>"
                f"</div>"
                f"<div style='text-align:right;white-space:nowrap;'>"
                f"<div style='font-size:1.05rem;font-weight:800;color:#17522D;'>{best_f['predicted_yield_pcs_per_h']:.1f} szt./h</div>"
                f"<span style='padding:1px 7px;border-radius:999px;background:{bg_bf};color:{fg_bf};font-size:0.68rem;font-weight:700;'>"
                f"{best_f['abundance_class']}</span>"
                f"</div>"
                f"</div>"
                f"<div style='font-size:0.74rem;color:#355240;margin-top:6px;'>"
                f"{best_f['dominant_stand_label']} · Najlepiej na: <b>{', '.join(best_f['top_species_labels'])}</b>"
                f"</div>"
                f"<div style='margin-top:7px;'>"
                f"<a href='{best_f['google_maps_url']}' target='_blank' "
                f"style='display:inline-block;padding:4px 11px;border-radius:8px;background:#1A5C32;color:#FFFFFF;"
                f"font-size:0.75rem;font-weight:700;text-decoration:none;'>📍 Otwórz pinezkę w Google Maps ↗</a>"
                f"</div>"
                f"</div>"
            )
        else:
            f_block = (
                "<div style='padding:10px;border-radius:11px;background:#FDF4E3;color:#5F400E;font-size:0.80rem;'>"
                "Brak lasów w tym promieniu — przesuń suwak <b>Zasięg wyjazdu [km]</b> w prawo."
                "</div>"
            )

        plan_note = ""
        if best_week:
            wk_line = (
                f"<div style='margin-top:4px;'>🗓️ <b>Weekend:</b> {best_wknd['col_label']} → "
                f"<b>{best_wknd['area_name']}</b> ({best_wknd['predicted_yield_pcs_per_h']:.1f} szt./h)</div>"
                if best_wknd
                else ""
            )
            plan_note = (
                f"<div style='margin-top:8px;padding:8px 10px;border-radius:11px;background:#F8FBF9;"
                f"border:1px solid rgba(30,88,50,0.12);font-size:0.75rem;color:#264230;'>"
                f"<div>🏆 <b>Najlepszy dzień tygodnia:</b> {best_week['col_label']} → "
                f"<b>{best_week['area_name']}</b> ({best_week['predicted_yield_pcs_per_h']:.1f} szt./h)</div>"
                f"{wk_line}"
                f"</div>"
            )

        st.markdown(
            f"<div class='surface-card'>"
            f"<span class='section-tag'>🧭 Rekomendacja wyjazdu</span>"
            f"<p class='card-title'>Najlepszy las w promieniu {radius_km} km ({target_date_str})</p>"
            f"{f_block}"
            f"{plan_note}"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_species:
        species_opps = build_species_opportunities_in_radius(
            forecast_result=pred_result,
            home_area_id=home_area_id,
        )
        sp_html = ""
        for sp in species_opps:
            fg_col, bg_col = _class_badge_style(sp["best_class"])
            best_v = (
                f"{float(sp['best_yield_pcs_per_h']):.1f} szt./h"
                if sp["best_yield_pcs_per_h"] is not None
                else "brak"
            )
            dist_lbl = f"{sp['best_area_distance_km']} km" if sp["best_area_distance_km"] is not None else ""
            sp_html += (
                f"<div class='clean-list-row' style='padding:6px 10px;margin-bottom:5px;'>"
                f"<div style='min-width:0;'>"
                f"<div style='font-weight:700;color:#132B1C;font-size:0.80rem;'>🍄 {sp['species_label']}</div>"
                f"<div style='font-size:0.71rem;color:#556E5E;'>Najlepiej: <b>{sp['best_area_name']}</b> ({dist_lbl})</div>"
                f"</div>"
                f"<div style='text-align:right;white-space:nowrap;'>"
                f"<span style='padding:2px 8px;border-radius:999px;background:{bg_col};color:{fg_col};"
                f"font-weight:800;font-size:0.74rem;'>{best_v}</span>"
                f"</div>"
                f"</div>"
            )

        st.markdown(
            f"<div class='surface-card'>"
            f"<span class='section-tag'>🍄 Jakie grzyby w okolicy?</span>"
            f"<p class='card-title'>Szanse na 5 głównych gatunków (do {radius_km} km)</p>"
            f"{sp_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # ==========================================================================
    # SEKCJA 2: MAPA LASÓW (BEZ MIAST I PÓL) + LISTA KONKRETNYCH LASÓW OBOK
    # ==========================================================================
    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    map_col, list_col = st.columns([7.4, 4.6], gap="medium")

    with map_col:
        m_hdr1, m_hdr2 = st.columns([5.2, 4.8])
        with m_hdr1:
            st.markdown(
                f"<div style='padding-top:4px;font-size:0.98rem;font-weight:800;color:#12291A;'>"
                f"🗺️ Mapa prognozy na dzień {target_date_str}</div>",
                unsafe_allow_html=True,
            )
        with m_hdr2:
            map_granularity = st.radio(
                "Widok mapy",
                options=["forests_only", "counties"],
                index=0 if forest_scores.get("available") else 1,
                format_func=lambda g: (
                    f"🌲 Tylko lasy BDL ({forest_scores.get('total_forest_units', 638)})"
                    if g == "forests_only"
                    else "🏛️ Całe powiaty (30)"
                ),
                horizontal=True,
                label_visibility="collapsed",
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
            deck_layers.append(
                pdk.Layer(
                    "GeoJsonLayer",
                    data=enriched_geojson,
                    opacity=0.22,
                    stroked=True,
                    filled=False,
                    get_line_color=[100, 120, 106, 125],
                    get_line_width=110,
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
                        opacity=0.88,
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

        if show_bdl_stands:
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
                        "tooltip_sub": f"Promień szukania: <b>{radius_km} km</b>",
                        "tooltip_bdl": f"Powiat: <b>{resolved_loc.matched_area_name}</b>",
                        "lat": resolved_loc.lat,
                        "lon": resolved_loc.lon,
                    }
                ],
                get_position="[lon, lat]",
                get_fill_color=[25, 88, 152, 240],
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=2.5,
                get_radius=4000,
                pickable=True,
            )
        )

        center_lat = resolved_loc.lat if resolved_loc.in_pilot_region else PILOT_REGION.center_lat
        center_lon = resolved_loc.lon if resolved_loc.in_pilot_region else PILOT_REGION.center_lon
        zoom_lvl = 8.15 if (resolved_loc.in_pilot_region and radius_km <= 80) else PILOT_REGION.default_zoom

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
                        "backgroundColor": "#1A231D",
                        "color": "#F7FAF8",
                        "fontSize": "12px",
                        "padding": "10px",
                        "borderRadius": "8px",
                    },
                },
                map_style="light",
            ),
            use_container_width=True,
        )

        render_legend(
            color_mode=color_mode,
            show_bdl_stands=show_bdl_stands,
            show_report_points=False,
        )

        if not in_filter_records:
            st.warning(
                f"**Pusty filtr przestrzenny (0 powiatów w zasięgu):** "
                f"Lokalizacja `{resolved_loc.display_name}` leży dalej niż `{radius_km} km` od Dolnego Śląska. "
                f"Zwiększ suwak **Zasięg wyjazdu [km]** u góry strony."
            )
        elif unavailable_records:
            st.warning(
                f"**Obszary niedostępne ({len(unavailable_records)} pow.):** "
                f"Dla daty `{target_date_str}` brakuje pełnych 21 dni historii pogody."
            )
        if not pred_result.get("is_species_supported", True):
            st.warning(f"**Niewspierany gatunek:** {pred_result['unsupported_species_message']}")

    with list_col:
        tab_forests, tab_counties = st.tabs(
            [
                f"🌲 Najlepsze lasy ({forest_scores.get('in_radius_forest_units', 0)})",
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
                        f"<div class='clean-list-row'>"
                        f"<div style='min-width:0;'>"
                        f"<span class='rank-badge'>#{f_idx}</span>"
                        f"<b>{f_rec['forest_name']}</b> "
                        f"<span style='font-size:0.73rem;color:#4E6857;'>({f_rec['inspectorate_name']})</span>"
                        f"<div style='font-size:0.72rem;color:#556E5E;margin-left:33px;'>"
                        f"<b>{f_rec['distance_km']} km</b> · {f_rec['dominant_stand_label']} · {f_rec['elevation_m']:.0f} m n.p.m."
                        f"</div>"
                        f"<div style='font-size:0.72rem;color:#2A5C3B;margin-left:33px;margin-top:2px;'>"
                        f"🍄 {', '.join(f_rec['top_species_labels'])} · "
                        f"<a href='{f_rec['google_maps_url']}' target='_blank' "
                        f"style='color:#175B31;font-weight:700;text-decoration:none;'>📍 Nawiguj ↗</a>"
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
                    f"<div class='surface-card'>"
                    f"<p class='card-title'>Top 6 konkretnych lasów do {radius_km} km</p>"
                    f"{f_html}"
                    f"<div style='font-size:0.72rem;color:#536B5B;margin-top:4px;'>"
                    f"Miasta i pola uprawne są wykluczone — oceniane są wyłącznie kompleksy leśne BDL."
                    f"</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("Brak kompleksów leśnych w wybranym promieniu — zwiększ zasięg [km].")

        with tab_counties:
            top_dirs = [
                r
                for r in ranked_records
                if r.get("is_available") and r.get("predicted_yield_pcs_per_h") is not None
            ][:6]
            if top_dirs:
                dir_html = ""
                for r in top_dirs:
                    fg_c, bg_c = _class_badge_style(r["abundance_class"])
                    is_home = " · Twój powiat" if r["area_id"] == home_area_id else ""
                    dir_html += (
                        f"<div class='clean-list-row'>"
                        f"<div>"
                        f"<span class='rank-badge'>{r['rank_label']}</span>"
                        f"<b>{r['area_name']}</b>"
                        f"<div style='font-size:0.72rem;color:#556E5E;margin-left:33px;'>"
                        f"{r['distance_km']} km{is_home} · lesistość {r.get('forest_cover_pct') or '—'}%"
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
                st.markdown(
                    f"<div class='surface-card'>"
                    f"<p class='card-title'>Najlepsze powiaty do {radius_km} km</p>"
                    f"{dir_html}"
                    f"<div style='font-size:0.72rem;color:#536B5B;margin-top:4px;'>{DISTANCE_METHODOLOGY_NOTE}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("Brak dostępnych powiatów w wybranym promieniu.")

    # ==========================================================================
    # SEKCJA 3: JEDEN ZBIORCZY PANEL SZCZEGÓŁÓW (ZAMIAST 4 OSOBNYCH EXPANDERÓW)
    # ==========================================================================
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    with st.expander("📊 Szczegółowe tabele, wykres 7-dniowy i diagnostyka modelu ML", expanded=False):
        t_week, t_all_forests, t_all_counties, t_model_info = st.tabs(
            [
                "📈 Wykres i macierz 7 dni",
                f"🌲 Wszystkie lasy w zasięgu ({forest_scores.get('in_radius_forest_units', 0)})",
                f"🏛️ Wszystkie powiaty ({len(available_records)})",
                "ℹ️ Jak działa model i jakość danych",
            ]
        )

        with t_week:
            if timeline:
                df_tl = pd.DataFrame(timeline)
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
                if weekly_plan.get("matrix_rows"):
                    st.caption(
                        f"Porównanie dzień po dniu (`[szt./h]`) dla powiatów w promieniu {radius_km} km "
                        f"(filtr: {FORECAST_UI_SPECIES_OPTIONS.get(selected_species, selected_species)}):"
                    )
                    st.dataframe(pd.DataFrame(weekly_plan["matrix_rows"]), use_container_width=True, hide_index=True)
            else:
                st.info("Wykres 7-dniowy jest dostępny w trybie **🟢 Dziś i +7 dni**.")

        with t_all_forests:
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

        with t_all_counties:
            if ranked_records:
                table_rows = [
                    {
                        "Pozycja": r["rank_label"],
                        "TERYT": r["area_id"],
                        "Powiat": r["area_name"],
                        "Odległość [km]": r["distance_km"],
                        "Prognoza [szt./h]": r["predicted_yield_pcs_per_h"],
                        "Klasa": r["abundance_class"],
                        "Opad 21d [mm]": r["precip_lag_21d_mm"],
                        "Gleba 0–7 cm [°C]": r["soil_temperature_0_7cm_c"],
                        "Gleba 0–7 cm [m³/m³]": r["soil_moisture_0_7cm_m3m3"],
                        "Lesistość BDL [%]": r["forest_cover_pct"],
                    }
                    for r in ranked_records
                ]
                st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
            else:
                st.info("Brak powiatów w wybranym promieniu.")

        with t_model_info:
            st.markdown("##### Jak przejść główny scenariusz prezentacji / użytkowania (4 kroki)")
            st.markdown(
                "1. **Wpisz lokalizację u góry strony** (np. *Wrocław*, *Karpacz*, *Milicz* lub kliknij GPS) i wybierz promień w km.\n"
                "2. **Odczytaj 3 karty podsumowania**: werdykt na dziś, najlepszy las z pinezką Google Maps oraz szanse na 5 gatunków.\n"
                "3. **Kliknij dowolny dzień na pasku `Dziś .. +7 dni`**, aby zasymulować wysyp na bazie prognozy pogody Open-Meteo.\n"
                "4. **Przełącz na `📚 Archiwum zbiorów`**, aby przejrzeć 4 lata rzeczywistych raportów grzybiarzy (`2022–2025`)."
            )
            st.divider()
            render_result_and_data_quality_panel(
                pred_result=pred_result,
                real_bundle=real_bundle,
                color_mode=color_mode,
                selected_county_filter=home_area_id,
            )
            if "2025-08-22" <= target_date_str <= "2025-11-05":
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
                    f"(N = {meta_v2.get('unique_real_train_observations_pre_cutoff', '—')} raportów + 5 klasyfikatorów ML gatunków) • "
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
    """Czytelny widok archiwalnych raportów z `grzyby.pl` wokół wybranej lokalizacji."""
    min_d = datetime.date.fromisoformat(real_bundle.min_date)
    max_d = datetime.date.fromisoformat(real_bundle.max_date)
    home_area_id = resolved_loc.matched_area_id

    f_col1, f_col2, f_col3, f_col4 = st.columns([3.2, 3.0, 3.0, 2.6], gap="medium")
    with f_col1:
        date_mode = st.selectbox(
            "Okres archiwum (mapa sezonu 2025)",
            options=["all_season", "sep_2025", "oct_early", "oct_late", "single_day", "custom_range"],
            format_func=lambda m: {
                "all_season": f"Cała jesień ({real_bundle.min_date} .. {real_bundle.max_date})",
                "sep_2025": "Wrzesień 2025 (01.09–30.09)",
                "oct_early": "Szczyt jesieni (01.10–15.10.2025)",
                "oct_late": "Późna jesień (16.10–02.11.2025)",
                "single_day": "Konkretny dzień...",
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
            st.text_input("Aktywny zakres", value=f"{date_from} .. {date_to}", disabled=True)
    with f_col3:
        selected_species = st.selectbox(
            "Gatunek w raportach",
            options=list(OBSERVATION_SPECIES_FILTER_LABELS.keys()),
            format_func=lambda k: OBSERVATION_SPECIES_FILTER_LABELS.get(k, k),
            index=0,
        )
    with f_col4:
        color_mode = st.selectbox(
            "Warstwa mapy",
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

    k1, k2, k3, k4 = st.columns(4)
    home_cnt = int(home_arch.get("reports_count") or 0)
    home_mean = home_arch.get("mean_yield_pcs_per_h")
    k1.metric(
        f"Twój powiat ({resolved_loc.matched_area_name})",
        f"{home_mean:.1f} szt./h" if home_mean is not None else "BRAK RAPORTÓW",
        delta=f"Raporty w powiecie: {home_cnt}",
        delta_color="off",
    )
    k2.metric(
        f"Raporty w okolicy (do {radius_km} km)",
        f"{len(filtered_df)} wpisów",
        delta=f"Powiaty z danymi: {len(counties_with_data)} / {len(in_filter_counties)}",
        delta_color="off",
    )
    if not filtered_df.empty:
        k3.metric(
            "Średni zbiór w okolicy",
            f"{float(filtered_df['yield_pcs_per_h'].mean()):.1f} szt./h",
            delta=f"Maksimum: {float(filtered_df['yield_pcs_per_h'].max()):.0f} szt./h",
            delta_color="off",
        )
        top_sp_series = filtered_df["dominant_species"].dropna()
        dom_sp = str(top_sp_series.mode()[0]) if not top_sp_series.empty else "mieszane"
        k4.metric(
            "Dominujący gatunek",
            OBSERVATION_SPECIES_FILTER_LABELS.get(dom_sp, dom_sp).split("(")[0].strip(),
            delta=f"{date_from} .. {date_to}",
            delta_color="off",
        )
    else:
        k3.metric("Średni zbiór w okolicy", "BRAK DANYCH", delta="0 raportów", delta_color="off")
        k4.metric("Dominujący gatunek", "—", delta=f"{date_from} .. {date_to}", delta_color="off")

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
                    "tooltip_bdl": f"Powiat: <b>{resolved_loc.matched_area_name}</b>",
                    "lat": resolved_loc.lat,
                    "lon": resolved_loc.lon,
                }
            ],
            get_position="[lon, lat]",
            get_fill_color=[25, 88, 152, 240],
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=2.5,
            get_radius=4000,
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
                    "backgroundColor": "#1A231D",
                    "color": "#F7FAF8",
                    "fontSize": "12px",
                    "padding": "10px",
                    "borderRadius": "8px",
                },
            },
            map_style="light",
        ),
        use_container_width=True,
    )
    render_legend(color_mode=color_mode, show_bdl_stands=False, show_report_points=bool(precise_points))

    # Zintegrowane zakładki archiwalne zamiast wielu osobnych bloków
    t_multi, t_counties, t_reports = st.tabs(
        [
            "📅 Historia 4 sezonów 2022–2025 (N = 3685)",
            f"🏛️ Powiaty w promieniu {radius_km} km",
            f"📄 Pojedyncze raporty (N = {len(filtered_df)})",
        ]
    )

    with t_multi:
        ms_arch_path = PROCESSED_DIR / "features_multiseason_v2.parquet"
        if ms_arch_path.exists():
            ms_df = pd.read_parquet(ms_arch_path)
            ms_dists = [
                haversine_km(resolved_loc.lat, resolved_loc.lon, float(la), float(lo))
                for la, lo in zip(ms_df["lat"], ms_df["lon"])
            ]
            ms_near = ms_df.assign(dist_km=ms_dists)
            ms_near = ms_near[ms_near["dist_km"] <= float(radius_km)].copy()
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
                    f"Porównanie sezonów `2022–2025` w promieniu **{radius_km} km** od **{resolved_loc.display_name}** "
                    f"(łącznie **{len(ms_near)}** raportów terenowych z GPS):"
                )
                st.dataframe(yr_summary, use_container_width=True, hide_index=True)
            else:
                st.info("Brak raportów wielosezonowych w tym promieniu.")
        else:
            st.info("Brak pliku wielosezonowego.")

    with t_counties:
        if in_filter_counties:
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

    with t_reports:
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
        page_title="Gdzie na grzyby? — Prognoza lasów na dziś i +7 dni",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    try:
        real_bundle = get_cached_real_observations_bundle()
        audit_samples = get_cached_audit_samples()
        adv_cfg = render_sidebar_advanced_settings(audit_samples)
        weather_bundle = get_cached_live_weather_bundle(
            int(st.session_state.get("weather_refresh_nonce", 0))
        )

        resolved_loc, radius_km, view_mode = render_top_control_panel(weather_bundle)

        if view_mode in {"live_7d", "custom_day"}:
            render_forecast_and_simulation_view(
                resolved_loc=resolved_loc,
                radius_km=radius_km,
                view_mode=view_mode,
                real_bundle=real_bundle,
                audit_samples=audit_samples,
                weather_bundle=weather_bundle,
                adv_cfg=adv_cfg,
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
        f"<div class='app-footer'>"
        f"{NO_GUARANTEED_HARVEST_DISCLAIMER}<br/>"
        f"{ACADEMIC_ATTRIBUTION}"
        f"</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
