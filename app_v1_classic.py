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
import streamlit.components.v1 as components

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
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    /* --- GLOBALNA TONACJA LEŚNO-BOTANICZNA I TYPOGRAFIA --- */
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
            radial-gradient(circle at 7% 4%, rgba(56, 142, 86, 0.16) 0%, transparent 38%),
            radial-gradient(circle at 93% 8%, rgba(28, 94, 52, 0.13) 0%, transparent 42%),
            radial-gradient(circle at 50% 96%, rgba(74, 138, 92, 0.10) 0%, transparent 45%),
            linear-gradient(180deg, #ECF4EE 0%, #E2EDE5 54%, #D9E7DD 100%) !important;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #E3EFE6 0%, #D7E6DB 100%) !important;
        border-right: 1px solid rgba(36, 106, 62, 0.16) !important;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1620px;
    }

    /* --- ANIMACJE WEJŚCIA I MIKRO-INTERAKCJI --- */
    @keyframes softFloatUp {
        from {
            opacity: 0;
            transform: translateY(12px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    @keyframes slideInRightDrawer {
        from {
            opacity: 0;
            transform: translateX(26px) scale(0.985);
        }
        to {
            opacity: 1;
            transform: translateX(0) scale(1);
        }
    }
    @keyframes cardStaggerIn {
        from {
            opacity: 0;
            transform: translateY(8px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    @keyframes barGrowWidth {
        from { transform: scaleX(0); }
        to { transform: scaleX(1); }
    }
    @keyframes expanderContentFade {
        from {
            opacity: 0;
            transform: translateY(-6px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    @keyframes gentleBounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(4px); }
    }

    /* --- NOWOCZESNY PŁYWAJĄCY NAGŁÓWEK (GLASSMORPHISM) --- */
    .app-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        background: rgba(255, 255, 255, 0.78);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(36, 106, 62, 0.17);
        border-radius: 18px;
        padding: 0.72rem 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 10px 28px -10px rgba(17, 50, 28, 0.11);
        animation: softFloatUp 0.35s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .brand-icon {
        width: 40px;
        height: 40px;
        border-radius: 12px;
        background: linear-gradient(135deg, #194A2C 0%, #2E854E 100%);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        box-shadow: 0 6px 14px rgba(25, 74, 44, 0.26);
        flex-shrink: 0;
    }
    .app-title {
        font-size: 1.28rem;
        font-weight: 800;
        color: #112418;
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.15;
    }
    .app-subtitle {
        font-size: 0.8rem;
        color: #465E4E;
        margin: 2px 0 0 0;
        font-weight: 500;
    }
    .header-pills-row {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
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
        border: 1px solid rgba(36, 106, 62, 0.22);
        letter-spacing: 0.01em;
    }
    .header-pill-subtle {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 5px 11px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.75);
        color: #2D4635;
        border: 1px solid rgba(36, 106, 62, 0.16);
    }

    /* Etykiety sekcji (kicker) */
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
        margin: 0 0 0.65rem 0;
        letter-spacing: -0.01em;
    }

    /* --- KOKPIT GŁÓWNY (DESKTOP: Filtry po lewej | Mapa w centrum | Wysuwany panel po prawej) --- */
    div[data-testid="stColumn"]:has(.grz-col-filters) {
        background: rgba(255, 255, 255, 0.86);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(36, 106, 62, 0.17);
        border-radius: 18px;
        padding: 1.05rem 1.1rem 1.1rem 1.1rem;
        box-shadow: 0 14px 34px -12px rgba(17, 50, 28, 0.10);
        align-self: flex-start;
        transition: box-shadow 0.26s ease, transform 0.26s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease;
        animation: softFloatUp 0.4s cubic-bezier(0.16, 1, 0.3, 1);
    }
    div[data-testid="stColumn"]:has(.grz-col-filters):hover {
        border-color: rgba(36, 106, 62, 0.32);
        box-shadow: 0 18px 40px -12px rgba(17, 50, 28, 0.15);
    }

    /* Kontener mapy z oprawą wizualną i płynną animacją chowania/przywracania */
    div[data-testid="stColumn"]:has(.grz-col-map) {
        max-height: 1200px;
        opacity: 1;
        transform: perspective(1200px) rotateX(0deg) translateY(0) scale(1);
        filter: blur(0px);
        transform-origin: top center;
        transition:
            max-height 0.58s cubic-bezier(0.22, 1, 0.36, 1),
            opacity 0.42s ease,
            transform 0.54s cubic-bezier(0.22, 1, 0.36, 1),
            filter 0.38s ease,
            margin 0.48s ease,
            padding 0.48s ease;
        animation: softFloatUp 0.36s cubic-bezier(0.16, 1, 0.3, 1);
    }
    div[data-testid="stColumn"]:has(.grz-col-map).grz-map-collapsed {
        max-height: 0px !important;
        opacity: 0 !important;
        transform: perspective(1200px) rotateX(4deg) translateY(-34px) scale(0.95) !important;
        filter: blur(5px) !important;
        overflow: hidden !important;
        pointer-events: none !important;
        margin-top: 0 !important;
        margin-bottom: 0 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
    }

    /* Zaokrąglona oprawa samej ramki mapy PyDeck (bez ingerencji w warstwy mapy) */
    div[data-testid="stDeckGlJsonChart"] {
        border-radius: 18px !important;
        overflow: hidden !important;
        border: 1.5px solid rgba(36, 106, 62, 0.20) !important;
        box-shadow: 0 16px 38px -12px rgba(15, 45, 25, 0.16) !important;
        transition: box-shadow 0.28s ease, border-color 0.28s ease;
    }
    div[data-testid="stDeckGlJsonChart"]:hover {
        border-color: rgba(36, 106, 62, 0.36) !important;
        box-shadow: 0 20px 44px -12px rgba(15, 45, 25, 0.21) !important;
    }

    /* Prawy wysuwany panel informacyjny */
    div[data-testid="stColumn"]:has(.grz-col-drawer) {
        background: rgba(255, 255, 255, 0.88);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(36, 106, 62, 0.18);
        border-radius: 18px;
        padding: 1.05rem 1.1rem 1.1rem 1.1rem;
        box-shadow: -6px 14px 36px -12px rgba(17, 50, 28, 0.12);
        align-self: flex-start;
        animation: slideInRightDrawer 0.36s cubic-bezier(0.22, 1, 0.36, 1);
    }

    /* --- PRZYCISKI, KONTROLKI I ANIMACJE PO KLIKNIĘCIU --- */
    div.stButton > button {
        position: relative;
        overflow: hidden;
        border-radius: 12px !important;
        border: 1px solid rgba(36, 106, 62, 0.26) !important;
        background: linear-gradient(180deg, #FFFFFF 0%, #EEF6F0 100%) !important;
        color: #164427 !important;
        font-weight: 700 !important;
        font-size: 0.82rem !important;
        padding: 0.42rem 0.85rem !important;
        box-shadow: 0 3px 10px rgba(22, 68, 39, 0.07) !important;
        transition:
            transform 0.18s cubic-bezier(0.22, 1, 0.36, 1),
            box-shadow 0.2s ease,
            background 0.2s ease,
            border-color 0.2s ease !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        border-color: #246A3E !important;
        background: linear-gradient(180deg, #F5FBF7 0%, #E2F1E6 100%) !important;
        box-shadow: 0 7px 18px rgba(22, 68, 39, 0.14) !important;
    }
    div.stButton > button:active {
        transform: scale(0.955) translateY(1px) !important;
        box-shadow: 0 2px 6px rgba(22, 68, 39, 0.12) !important;
    }

    /* Stylizacja pól wyboru (Selectbox / DateInput) */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: #FAFDFB !important;
        border-radius: 11px !important;
        border: 1px solid rgba(36, 106, 62, 0.20) !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.15s ease !important;
    }
    div[data-baseweb="select"] > div:hover,
    div[data-baseweb="input"] > div:hover {
        border-color: #2A7B48 !important;
    }
    div[data-baseweb="select"] > div:focus-within,
    div[data-baseweb="input"] > div:focus-within {
        border-color: #246A3E !important;
        box-shadow: 0 0 0 3px rgba(36, 106, 62, 0.16) !important;
    }

    /* Stylizacja rozwijanych sekcji (Expander) z płynnym przejściem */
    details[data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.80) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(36, 106, 62, 0.16) !important;
        border-radius: 14px !important;
        margin-bottom: 0.65rem !important;
        box-shadow: 0 4px 14px -6px rgba(17, 50, 28, 0.06) !important;
        transition: border-color 0.22s ease, box-shadow 0.22s ease, background 0.22s ease !important;
        overflow: hidden;
    }
    details[data-testid="stExpander"]:hover {
        border-color: rgba(36, 106, 62, 0.34) !important;
        box-shadow: 0 8px 22px -8px rgba(17, 50, 28, 0.11) !important;
    }
    details[data-testid="stExpander"][open] {
        background: rgba(255, 255, 255, 0.94) !important;
        border-color: rgba(36, 106, 62, 0.38) !important;
        box-shadow: 0 12px 28px -10px rgba(17, 50, 28, 0.13) !important;
    }
    details[data-testid="stExpander"][open] > div[data-testid="stExpanderDetails"] {
        animation: expanderContentFade 0.28s cubic-bezier(0.16, 1, 0.3, 1);
    }
    details[data-testid="stExpander"] > summary {
        position: relative;
        overflow: hidden;
        padding: 0.65rem 0.95rem !important;
        font-weight: 600 !important;
        transition: background 0.18s ease !important;
    }
    details[data-testid="stExpander"] > summary:active {
        transform: scale(0.992);
    }

    /* Efekt fali po kliknięciu (wstrzykiwany przez JS) */
    @keyframes grzRippleAnim {
        0% {
            transform: translate(-50%, -50%) scale(0.15);
            opacity: 0.55;
        }
        100% {
            transform: translate(-50%, -50%) scale(2.8);
            opacity: 0;
        }
    }
    .grz-ripple-dot {
        position: fixed;
        width: 56px;
        height: 56px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(46, 133, 78, 0.42) 0%, rgba(46, 133, 78, 0) 72%);
        pointer-events: none;
        z-index: 99998;
        animation: grzRippleAnim 0.52s cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }

    /* --- UKŁAD MOBILNY (<= 860px): MAPA NA 1. MIEJSCU, PROSTE FILTRY TUŻ POD SPODEM --- */
    @media (max-width: 860px) {
        .block-container {
            padding-top: 1.1rem;
            padding-left: 0.7rem;
            padding-right: 0.7rem;
        }
        div[data-testid="stHorizontalBlock"]:has(.grz-col-map) {
            display: flex !important;
            flex-direction: column !important;
            gap: 0.9rem !important;
        }
        div[data-testid="stColumn"]:has(.grz-col-map) {
            order: 1 !important;
            width: 100% !important;
            flex: 1 1 100% !important;
        }
        div[data-testid="stColumn"]:has(.grz-col-filters) {
            order: 2 !important;
            width: 100% !important;
            flex: 1 1 100% !important;
        }
        div[data-testid="stColumn"]:has(.grz-col-drawer) {
            order: 3 !important;
            width: 100% !important;
            flex: 1 1 100% !important;
        }
    }

    /* --- KARTA SPOTLIGHT I TOP 3 W PRAWYM PANELU --- */
    .drawer-spotlight {
        background: linear-gradient(135deg, #174328 0%, #25683E 100%);
        color: #F4FAF6;
        border-radius: 14px;
        padding: 12px 14px;
        margin-bottom: 12px;
        box-shadow: 0 8px 20px -6px rgba(21, 63, 37, 0.32);
        transition: transform 0.22s ease;
    }
    .drawer-spotlight:hover {
        transform: translateY(-2px);
    }
    .spotlight-yield {
        font-size: 1.48rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 1.15;
        margin: 4px 0;
    }
    .top3-item {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 9px 12px;
        margin-bottom: 7px;
        background: linear-gradient(90deg, #F6FBF7 0%, #FFFFFF 100%);
        border: 1px solid rgba(36, 106, 62, 0.15);
        border-radius: 11px;
        font-size: 0.82rem;
        cursor: default;
        animation: cardStaggerIn 0.34s cubic-bezier(0.16, 1, 0.3, 1) both;
        transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.18s ease, box-shadow 0.18s ease;
    }
    .top3-item:nth-child(1) { animation-delay: 0.04s; }
    .top3-item:nth-child(2) { animation-delay: 0.10s; }
    .top3-item:nth-child(3) { animation-delay: 0.16s; }
    .top3-item:hover {
        transform: translateX(4px) translateY(-1px);
        border-color: #246A3E;
        box-shadow: 0 5px 14px rgba(25, 74, 44, 0.10);
    }
    .top3-item:active {
        transform: scale(0.98);
    }
    .rank-pill {
        display: inline-block;
        min-width: 27px;
        text-align: center;
        padding: 2px 7px;
        border-radius: 7px;
        background: linear-gradient(135deg, #1B5130 0%, #2E804C 100%);
        color: #FFFFFF;
        font-weight: 800;
        font-size: 0.73rem;
        margin-right: 8px;
        box-shadow: 0 2px 6px rgba(27, 81, 48, 0.22);
    }
    .mini-bar-track {
        width: 100%;
        height: 8px;
        background: #E2ECE4;
        border-radius: 999px;
        overflow: hidden;
        margin: 4px 0 10px 0;
    }
    .mini-bar-fill {
        height: 100%;
        border-radius: 999px;
        transform-origin: left center;
        animation: barGrowWidth 0.55s cubic-bezier(0.22, 1, 0.36, 1);
        transition: width 0.4s cubic-bezier(0.22, 1, 0.36, 1);
    }

    /* Pasek gestu przejścia do szczegółów poniżej kokpitu */
    .grz-swipe-cue {
        margin: 1.35rem auto 1.75rem auto;
        padding: 0.72rem 1.4rem;
        max-width: 660px;
        text-align: center;
        background: linear-gradient(135deg, rgba(255,255,255,0.92) 0%, rgba(226,241,230,0.92) 100%);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(36, 106, 62, 0.24);
        border-radius: 999px;
        color: #173F25;
        font-size: 0.83rem;
        font-weight: 600;
        cursor: pointer;
        box-shadow: 0 6px 20px -6px rgba(22, 68, 39, 0.12);
        transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease, border-color 0.2s ease;
        user-select: none;
    }
    .grz-swipe-cue:hover {
        transform: translateY(-2px);
        border-color: #246A3E;
        box-shadow: 0 10px 24px -6px rgba(22, 68, 39, 0.20);
    }
    .grz-swipe-cue:active {
        transform: scale(0.97);
    }
    .grz-swipe-chevron {
        display: inline-block;
        margin-right: 7px;
        font-weight: 800;
        color: #246A3E;
        animation: gentleBounce 2.1s infinite ease-in-out;
    }

    .status-banner {
        padding: 0.65rem 1rem;
        border-left: 4px solid #246A3E;
        background-color: rgba(255, 255, 255, 0.82);
        color: #122318;
        font-size: 0.85rem;
        border-radius: 0 10px 10px 0;
        margin-bottom: 0.75rem;
    }
    .status-banner-warn {
        border-left-color: #C98E2A;
        background-color: #FBF3E4;
    }
    .source-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 5px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-right: 6px;
        vertical-align: middle;
    }
    .context-strip {
        padding: 0.5rem 0.85rem;
        background-color: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(36, 106, 62, 0.16);
        border-radius: 10px;
        font-size: 0.81rem;
        color: #1D3525;
        margin-top: 0.45rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.90);
        border: 1px solid rgba(36, 106, 62, 0.16);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        box-shadow: 0 4px 14px -6px rgba(17, 50, 28, 0.07);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px -6px rgba(17, 50, 28, 0.12);
    }
    div[data-testid="stMetricLabel"] p {
        white-space: normal;
        line-height: 1.25;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.48rem;
        font-weight: 800;
        color: #164427;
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

    /* Zintegrowana pigułkowa legenda pod mapą */
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 7px;
        margin-top: 0.65rem;
        margin-bottom: 0.35rem;
        padding: 7px 12px;
        background: rgba(255, 255, 255, 0.78);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(36, 106, 62, 0.15);
        border-radius: 14px;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        background: #FFFFFF;
        border: 1px solid rgba(36, 106, 62, 0.14);
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        color: #162E1F;
        transition: transform 0.15s ease, border-color 0.15s ease;
    }
    .legend-item:hover {
        transform: translateY(-1px);
        border-color: #246A3E;
    }
    .legend-swatch {
        width: 11px;
        height: 11px;
        border-radius: 50%;
        display: inline-block;
        box-shadow: inset 0 0 0 1px rgba(0,0,0,0.18);
    }
    .footer-note {
        font-size: 0.75rem;
        color: #465C4D;
        border-top: 1px solid rgba(36, 106, 62, 0.16);
        padding-top: 0.9rem;
        margin-top: 2.4rem;
        text-align: center;
    }
</style>
"""


def inject_swipe_and_map_collapse_controller() -> None:
    """
    Wstrzykuje kontroler animacji interakcji i gestu swipe/scroll w dół:
    1. Efekt świetlnej fali (ripple) i sprężystego kliknięcia na przyciskach, kartach i rozwijakach.
    2. Subtelny pasek postępu/odświeżenia u góry ekranu po każdym przeliczeniu widoku.
    3. Płynne chowanie mapy (`.grz-map-collapsed`) przy mocniejszym swipe'ie w dół (z pominięciem `<canvas>` mapy)
       oraz pływająca pigułka `Wróć do mapy ↑`.
    """
    components.html(
        """
        <script>
        (function() {
            const parentWin = window.parent;
            const doc = parentWin.document;
            if (!doc) return;

            // 1. Subtelny pasek odświeżenia u samej góry przy przeliczeniu widoku
            let topBar = doc.getElementById('grz-top-shimmer');
            if (!topBar) {
                topBar = doc.createElement('div');
                topBar.id = 'grz-top-shimmer';
                Object.assign(topBar.style, {
                    position: 'fixed',
                    top: '0',
                    left: '0',
                    height: '3px',
                    width: '0%',
                    zIndex: '100000',
                    background: 'linear-gradient(90deg, #1B5130 0%, #3CB368 55%, #1B5130 100%)',
                    boxShadow: '0 0 10px rgba(60, 179, 104, 0.55)',
                    transition: 'width 0.38s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.28s ease',
                    pointerEvents: 'none',
                    opacity: '0'
                });
                doc.body.appendChild(topBar);
            }
            topBar.style.transition = 'none';
            topBar.style.width = '18%';
            topBar.style.opacity = '1';
            requestAnimationFrame(() => {
                requestAnimationFrame(() => {
                    topBar.style.transition = 'width 0.42s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.3s ease';
                    topBar.style.width = '100%';
                    setTimeout(() => { topBar.style.opacity = '0'; }, 380);
                });
            });

            function getScrollEl() {
                return (
                    doc.querySelector('section[data-testid="stMain"]') ||
                    doc.querySelector('div[data-testid="stAppViewContainer"]') ||
                    doc.scrollingElement ||
                    doc.documentElement
                );
            }

            function getMapColumn() {
                const marker = doc.querySelector('.grz-col-map');
                return marker ? marker.closest('div[data-testid="stColumn"]') : null;
            }

            let pill = doc.getElementById('grz-restore-map-pill');
            if (!pill) {
                pill = doc.createElement('button');
                pill.id = 'grz-restore-map-pill';
                pill.type = 'button';
                pill.innerHTML = '🗺️ Wróć do mapy ↑';
                Object.assign(pill.style, {
                    position: 'fixed',
                    top: '16px',
                    left: '50%',
                    transform: 'translateX(-50%) translateY(-85px)',
                    opacity: '0',
                    zIndex: '99999',
                    background: 'linear-gradient(135deg, #184A2B 0%, #2B7B48 100%)',
                    color: '#FFFFFF',
                    border: '1px solid rgba(255,255,255,0.28)',
                    borderRadius: '999px',
                    padding: '9px 20px',
                    fontFamily: "'Plus Jakarta Sans', sans-serif",
                    fontSize: '13px',
                    fontWeight: '700',
                    cursor: 'pointer',
                    boxShadow: '0 10px 26px rgba(17, 52, 30, 0.34)',
                    transition: 'transform 0.38s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.28s ease',
                    pointerEvents: 'none'
                });
                doc.body.appendChild(pill);
            }

            function setMapCollapsed(collapsed, scrollToDetails) {
                const mapCol = getMapColumn();
                if (!mapCol) return;
                if (collapsed) {
                    mapCol.classList.add('grz-map-collapsed');
                    pill.style.transform = 'translateX(-50%) translateY(0)';
                    pill.style.opacity = '1';
                    pill.style.pointerEvents = 'auto';
                    if (scrollToDetails) {
                        const detailsEl = doc.getElementById('grz-details-zone');
                        if (detailsEl) {
                            setTimeout(() => {
                                detailsEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
                            }, 95);
                        }
                    }
                } else {
                    mapCol.classList.remove('grz-map-collapsed');
                    pill.style.transform = 'translateX(-50%) translateY(-85px)';
                    pill.style.opacity = '0';
                    pill.style.pointerEvents = 'none';
                }
            }

            pill.onclick = function() {
                setMapCollapsed(false, false);
                const sc = getScrollEl();
                if (sc && sc.scrollTo) {
                    sc.scrollTo({ top: 0, behavior: 'smooth' });
                }
            };

            const cue = doc.getElementById('grz-swipe-cue');
            if (cue) {
                cue.onclick = function() {
                    const mapCol = getMapColumn();
                    const isCollapsed = mapCol && mapCol.classList.contains('grz-map-collapsed');
                    if (isCollapsed) {
                        setMapCollapsed(false, false);
                    } else {
                        setMapCollapsed(true, true);
                    }
                };
            }

            if (!parentWin.__grzInteractionsBound) {
                parentWin.__grzInteractionsBound = true;

                // 2. Wizualny efekt fali (ripple) przy kliknięciu kontrolek
                doc.addEventListener('pointerdown', function(e) {
                    const target = e.target;
                    if (!target || !target.closest) return;
                    if (target.tagName === 'CANVAS' || target.closest('.stDeckGlJsonChart')) return;
                    const interactive = target.closest(
                        'button, summary, [data-baseweb="select"], [data-baseweb="radio"], .top3-item, .grz-swipe-cue'
                    );
                    if (!interactive) return;

                    const dot = doc.createElement('span');
                    dot.className = 'grz-ripple-dot';
                    dot.style.left = e.clientX + 'px';
                    dot.style.top = e.clientY + 'px';
                    doc.body.appendChild(dot);
                    setTimeout(() => { dot.remove(); }, 540);
                }, { passive: true });

                // 3. Obsługa mocniejszego swipe'u w dół na ekranach dotykowych
                let touchStartY = null;
                let touchStartTime = 0;
                let ignoreTouch = false;

                doc.addEventListener('touchstart', function(e) {
                    if (!e.touches || e.touches.length !== 1) return;
                    const t = e.target;
                    if (t && (t.tagName === 'CANVAS' || (t.closest && t.closest('.stDeckGlJsonChart')))) {
                        ignoreTouch = true;
                        return;
                    }
                    ignoreTouch = false;
                    touchStartY = e.touches[0].clientY;
                    touchStartTime = Date.now();
                }, { passive: true });

                doc.addEventListener('touchend', function(e) {
                    if (ignoreTouch || touchStartY === null || !e.changedTouches || !e.changedTouches.length) return;
                    const endY = e.changedTouches[0].clientY;
                    const deltaY = touchStartY - endY;
                    const dt = Math.max(1, Date.now() - touchStartTime);
                    const velocity = Math.abs(deltaY) / dt;
                    const sc = getScrollEl();
                    const topPos = sc ? (sc.scrollTop || 0) : 0;

                    if (deltaY > 105 && (velocity > 0.32 || deltaY > 165)) {
                        setMapCollapsed(true, topPos < 160);
                    } else if (deltaY < -95 && topPos < 220) {
                        setMapCollapsed(false, false);
                    }
                    touchStartY = null;
                }, { passive: true });

                const attachScrollWatch = function() {
                    const sc = getScrollEl();
                    if (!sc || sc.__grzScrollAttached) return;
                    sc.__grzScrollAttached = true;
                    sc.addEventListener('scroll', function() {
                        const y = sc.scrollTop || 0;
                        const detailsEl = doc.getElementById('grz-details-zone');
                        if (y < 35) {
                            setMapCollapsed(false, false);
                        } else if (detailsEl) {
                            const rect = detailsEl.getBoundingClientRect();
                            if (rect.top < 170 && y > 210) {
                                setMapCollapsed(true, false);
                            }
                        }
                    }, { passive: true });
                };
                attachScrollWatch();
                setTimeout(attachScrollWatch, 600);
            }
        })();
        </script>
        """,
        height=0,
    )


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


def render_right_slideout_drawer(
    pred_result: dict[str, Any],
    ranked_records: list[dict[str, Any]],
    real_bundle: RealObservationsBundle,
    color_mode: str,
    selected_county: str,
) -> None:
    """
    Renderuje prawy, wysuwany panel informacyjny obok mapy:
    - przycisk szybkiego schowania panelu,
    - wyróżnioną kartę wybranego powiatu (spotlight, kolor HEX, szacunek szt./h, paski pogody i lasu),
    - Top 3 dostępne powiaty w wybranym promieniu.
    """
    st.markdown("<div class='grz-col-drawer'></div>", unsafe_allow_html=True)

    head_c1, head_c2 = st.columns([2.9, 1.35])
    with head_c1:
        st.markdown(
            "<div class='panel-kicker'>📊 Raport obszaru</div>"
            "<p class='panel-heading' style='margin-bottom:0.15rem;'>Panel informacyjny</p>",
            unsafe_allow_html=True,
        )
    with head_c2:
        if st.button("Schowaj ✕", key="close_right_drawer_btn", use_container_width=True):
            st.session_state["info_drawer_open"] = False
            st.rerun()

    top_available = [
        r for r in ranked_records if r.get("is_available") and r.get("predicted_yield_pcs_per_h") is not None
    ][:3]

    records = pred_result["records"]
    area_opts: dict[str, str] = {}
    rec_lookup: dict[str, dict[str, Any]] = {}
    for r in records:
        rec_lookup[r["area_id"]] = r
        y_lbl = (
            f"{float(r['predicted_yield_pcs_per_h']):.1f} szt./h"
            if r["predicted_yield_pcs_per_h"] is not None
            else "NIEDOSTĘPNY"
        )
        area_opts[r["area_id"]] = f"{r['area_name']} ({y_lbl})"
    area_keys = list(area_opts.keys())
    if selected_county != "ALL" and selected_county in area_keys:
        default_idx = area_keys.index(selected_county)
    elif top_available and top_available[0]["area_id"] in area_keys:
        default_idx = area_keys.index(top_available[0]["area_id"])
    else:
        default_idx = 0

    picked_drawer_area = st.selectbox(
        "Podgląd powiatu",
        options=area_keys,
        index=default_idx,
        format_func=lambda k: area_opts[k],
        key="drawer_area_select",
    )

    d_info = build_area_result_and_quality_info(
        area_id=picked_drawer_area,
        pred_result=pred_result,
        features_df=real_bundle.features_df,
        color_mode=color_mode,
    )
    dm = d_info["dates_and_result_meaning"]
    pv = d_info["area_weather_and_habitat_preview"]
    cov = d_info["training_scope_and_report_coverage"]
    picked_rec = rec_lookup.get(picked_drawer_area, {})
    picked_name = picked_rec.get("area_name", picked_drawer_area)
    picked_dist = picked_rec.get("distance_km")
    dist_badge = f" • {picked_dist} km" if picked_dist is not None else ""

    st.markdown(
        f"<div class='drawer-spotlight'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;font-size:0.74rem;opacity:0.88;'>"
        f"<span>Powiat <b>{picked_name}</b></span>"
        f"<span>TERYT {picked_drawer_area}{dist_badge}</span>"
        f"</div>"
        f"<div class='spotlight-yield'>{dm['predicted_value_label']}</div>"
        f"<div style='display:inline-flex;align-items:center;gap:7px;margin-top:5px;"
        f"padding:3px 9px;border-radius:999px;background:rgba(255,255,255,0.14);font-size:0.75rem;'>"
        f"<span style='display:inline-block;width:11px;height:11px;background:{dm['map_color_hex']};"
        f"border-radius:50%;border:1px solid rgba(255,255,255,0.65);flex-shrink:0;'></span>"
        f"<span>{dm['map_color_scale_label']}</span>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    rain_21 = float(pv["precip_lag_21d_mm"]) if pv["precip_lag_21d_mm"] is not None and not pd.isna(pv["precip_lag_21d_mm"]) else None
    soil_m = float(pv["soil_moisture_0_7cm_m3m3"]) if pv["soil_moisture_0_7cm_m3m3"] is not None and not pd.isna(pv["soil_moisture_0_7cm_m3m3"]) else None
    forest_pct = float(pv["forest_cover_pct"]) if pv["forest_cover_pct"] is not None and not pd.isna(pv["forest_cover_pct"]) else None
    t_night = pv["temp_min_night_c"]

    rain_bar = min(100, max(4, int((rain_21 / 90.0) * 100))) if rain_21 is not None else 0
    soil_bar = min(100, max(4, int((soil_m / 0.45) * 100))) if soil_m is not None else 0
    forest_bar = min(100, max(4, int(forest_pct))) if forest_pct is not None else 0

    rain_txt = f"{rain_21:.1f} mm" if rain_21 is not None else "brak danych"
    soil_txt = f"{soil_m * 100:.0f}% obj." if soil_m is not None else "brak danych"
    forest_txt = f"{forest_pct:.1f}%" if forest_pct is not None else "brak danych"
    tnight_txt = f"{float(t_night):.1f} °C" if t_night is not None and not pd.isna(t_night) else "brak danych"

    st.markdown(
        f"<div style='font-size:0.79rem;color:#1D3324;'>"
        f"<div style='display:flex;justify-content:space-between;'><span>🌧️ Opad z 21 dni</span><b>{rain_txt}</b></div>"
        f"<div class='mini-bar-track'><div class='mini-bar-fill' style='width:{rain_bar}%;background:linear-gradient(90deg,#2C7DA0,#469BC0);'></div></div>"
        f"<div style='display:flex;justify-content:space-between;'><span>💧 Wilgotność gleby (0–7 cm)</span><b>{soil_txt}</b></div>"
        f"<div class='mini-bar-track'><div class='mini-bar-fill' style='width:{soil_bar}%;background:linear-gradient(90deg,#267342,#3EA362);'></div></div>"
        f"<div style='display:flex;justify-content:space-between;'><span>🌲 Lesistość powiatu (BDL)</span><b>{forest_txt}</b></div>"
        f"<div class='mini-bar-track'><div class='mini-bar-fill' style='width:{forest_bar}%;background:linear-gradient(90deg,#1B4D2E,#2E7D4B);'></div></div>"
        f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px;margin-bottom:10px;'>"
        f"<div style='background:#F3F9F5;border:1px solid rgba(36,106,62,0.15);border-radius:10px;padding:7px 9px;'>"
        f"<div style='font-size:0.7rem;color:#526B5B;'>Temp. min. w nocy</div>"
        f"<div style='font-weight:700;font-size:0.84rem;color:#153822;'>{tnight_txt}</div></div>"
        f"<div style='background:#F3F9F5;border:1px solid rgba(36,106,62,0.15);border-radius:10px;padding:7px 9px;'>"
        f"<div style='font-size:0.7rem;color:#526B5B;'>Raporty w historii</div>"
        f"<div style='font-weight:700;font-size:0.84rem;color:#153822;'>{cov['county_total_reports']} wpisów</div></div>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<div class='panel-kicker' style='margin-top:0.2rem;'>🏆 Top 3 w zasięgu ({pred_result['target_date']})</div>",
        unsafe_allow_html=True,
    )
    if top_available:
        cards_html = "<div>"
        for r in top_available:
            cards_html += (
                f"<div class='top3-item'>"
                f"<div><span class='rank-pill'>{r['rank_label']}</span>"
                f"<b>{r['area_name']}</b> <span style='color:#587060;font-size:0.76rem;'>({r['distance_km']} km)</span></div>"
                f"<div style='font-weight:800;color:#1A5932;white-space:nowrap;'>{float(r['predicted_yield_pcs_per_h']):.1f} szt./h</div>"
                f"</div>"
            )
        cards_html += "</div>"
        st.markdown(cards_html, unsafe_allow_html=True)
    else:
        st.info("Brak dostępnych prognoz w wybranym promieniu — zwiększ zasięg lub zmień datę.")

    st.caption("Szczegóły jakości danych i pełna tabela 30 powiatów czekają poniżej po przewinięciu w dół.")


def render_forecast_map_view(
    real_bundle: RealObservationsBundle,
    audit_samples: dict[str, Any],
    prediction_engine: str = "ML_MODEL",
) -> None:
    """
    Główny widok mapy prognoz w układzie Map-First:
    - Desktop: [Lewe filtry na wierzchu | Mapa w centrum | Prawy wysuwany panel informacyjny]
    - Mobile:  [Mapa na 1. miejscu -> Proste filtry pod spodem]
    - Poniżej: Szczegóły na żądanie po mocniejszym swipe/scrollu w dół z animacją chowania mapy.
    """
    source_meta = PREDICTION_SOURCE_METADATA[prediction_engine]
    precomputed_df = get_cached_precomputed_predictions(_file_signature(PROCESSED_DIR / "predictions.csv"))

    min_d = datetime.date.fromisoformat(APP_FORECAST_MIN_DATE)
    max_d = datetime.date.fromisoformat(APP_FORECAST_MAX_DATE)
    default_d = datetime.date.fromisoformat(APP_FORECAST_DEFAULT_DATE)

    if "info_drawer_open" not in st.session_state:
        st.session_state["info_drawer_open"] = True

    drawer_open = bool(st.session_state["info_drawer_open"])

    # Zbalansowany pasek szybkiego dostępu nad kokpitem (wyświetlany wyłącznie, gdy prawy panel jest schowany)
    if not drawer_open:
        top_bar_left, top_bar_right = st.columns([8.6, 2.4], gap="small")
        with top_bar_left:
            st.markdown(
                "<div class='context-strip' style='margin-top:0;margin-bottom:0.45rem;'>"
                "🌿 <b>Widok szeroki mapy aktywny</b> — prawy panel informacyjny został schowany, aby powiększyć obszar mapy."
                "</div>",
                unsafe_allow_html=True,
            )
        with top_bar_right:
            if st.button("◀ Wysuń panel informacyjny", key="open_right_drawer_btn", use_container_width=True):
                st.session_state["info_drawer_open"] = True
                st.rerun()

    if drawer_open:
        col_filters, col_map, col_drawer = st.columns([2.6, 6.0, 3.05], gap="medium")
    else:
        col_filters, col_map = st.columns([2.6, 9.05], gap="medium")
        col_drawer = None

    county_options = {"ALL": "Wszystkie powiaty (30 jednostek)"}
    for aid, aprops in sorted(
        real_bundle.areas_by_id.items(), key=lambda kv: kv[1].get("area_name", kv[0])
    ):
        county_options[aid] = f"{aprops.get('area_name', aid)} (TERYT {aid})"

    scenario_presets = {
        "2025-10-19": "Szczyt jesieni (19.10.2025)",
        "2025-10-25": "Późny październik (25.10.2025)",
        "2025-10-05": "Wczesny październik (05.10 — na żywo)",
        "2025-08-11": "Brak pełnej historii 21d (11.08)",
        "2025-11-08": "Poza archiwum pogody (08.11)",
        "custom": "Własna data z kalendarza...",
    }

    # --- LEWA KOLUMNA (DESKTOP) / POD MAPĄ (MOBILE): FILTRY PODSTAWOWE + ZAAWANSOWANE ---
    with col_filters:
        st.markdown(
            "<div class='grz-col-filters'></div>"
            "<div class='panel-kicker'>🧭 Planer wyprawy</div>"
            "<p class='panel-heading'>Podstawowe filtry</p>",
            unsafe_allow_html=True,
        )

        selected_city = st.selectbox(
            "Skąd ruszasz?",
            options=list(REFERENCE_CITIES.keys()),
            index=0,
        )
        origin_lat, origin_lon = REFERENCE_CITIES[selected_city]

        radius_km = st.slider(
            "Zasięg w linii prostej [km]",
            min_value=20,
            max_value=160,
            value=120,
            step=10,
            help="Odległość geodezyjna (Haversine) do środka powiatu.",
        )

        selected_species = st.selectbox(
            "Jakich grzybów szukasz?",
            options=list(FORECAST_UI_SPECIES_OPTIONS.keys()),
            format_func=lambda k: FORECAST_UI_SPECIES_OPTIONS.get(k, k),
            index=0,
        )

        selected_preset = st.selectbox(
            "Kiedy planujesz wyjazd?",
            options=list(scenario_presets.keys()),
            format_func=lambda k: scenario_presets[k],
            index=0,
        )

        if selected_preset == "custom":
            picked_target_date = st.date_input(
                "Wybierz datę z kalendarza",
                value=default_d,
                min_value=min_d,
                max_value=max_d,
                key=f"forecast_date_{prediction_engine}_custom",
            )
        else:
            picked_target_date = datetime.date.fromisoformat(selected_preset)
        target_date_str = picked_target_date.isoformat()

        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
        bdl_available = bool(audit_samples.get("bdl_stands_geojson"))
        with st.expander("Więcej filtrów ⚙️", expanded=False):
            horizon_days = st.radio(
                "Wyprzedzenie prognozy",
                options=[1, 2, 3],
                format_func=lambda h: f"+{h} {'dzień' if h == 1 else 'dni'}",
                horizontal=True,
            )
            selected_county = st.selectbox(
                "Konkretny powiat",
                options=list(county_options.keys()),
                format_func=lambda k: county_options[k],
                index=0,
            )
            color_mode = st.selectbox(
                "Warstwa kolorystyczna mapy",
                options=["yield_scale", "predictions", "region_bdl"],
                format_func=lambda m: {
                    "yield_scale": "Wydajność [szt./h] (5 stopni)",
                    "predictions": "3 klasy (BRAK / ŚREDNIO / WYSYP)",
                    "region_bdl": "Lesistość powiatów BDL [%]",
                }[m],
            )
            show_bdl_stands = st.checkbox(
                "Pokaż wydzielenia leśne BDL (N=105)",
                value=False,
            )
            force_live = st.checkbox(
                "Wymuś przeliczenie na żywo z modelu",
                value=False,
                disabled=(prediction_engine != "ML_MODEL"),
            )

    # Subtelne potwierdzenie zmiany filtrów (toast, pomijany przy pierwszym wejściu na stronę)
    current_filter_sig = f"{selected_city}|{radius_km}|{selected_species}|{target_date_str}|{horizon_days}|{selected_county}|{color_mode}"
    prev_sig = st.session_state.get("_prev_filter_sig")
    if prev_sig is not None and prev_sig != current_filter_sig:
        sp_short = FORECAST_UI_SPECIES_OPTIONS.get(selected_species, selected_species).split("(")[0].strip()
        st.toast(f"Zaktualizowano mapę: {target_date_str} • {sp_short} • do {radius_km} km")
    st.session_state["_prev_filter_sig"] = current_filter_sig

    # --- OBLICZENIA PREDYKCJI I RANKINGU ---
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

    ranking_res = build_area_ranking(
        records=in_filter_records,
        radius_km=float(radius_km),
        origin_label=selected_city,
        enforce_radius_filter=(selected_county == "ALL"),
    )
    ranked_records = ranking_res["ranked_records"]

    freshness_info = get_cached_predictions_freshness(
        _file_signature(PROCESSED_DIR / "predictions.csv"),
        _file_signature(PROCESSED_DIR / "refresh_manifest.json"),
    )
    freshness_status = str(freshness_info.get("freshness_status") or "")

    # --- ŚRODKOWA KOLUMNA (DESKTOP) / 1. MIEJSCE NA GÓRZE (MOBILE): MAPA BEZ ZMIAN ---
    with col_map:
        st.markdown("<div class='grz-col-map'></div>", unsafe_allow_html=True)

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

        render_legend(
            color_mode=color_mode,
            show_bdl_stands=(show_bdl_stands and bdl_available),
            show_report_points=False,
        )

        # Kompaktowe komunikaty sytuacyjne tuż pod legendą (tylko gdy wystąpi sytuacja wyjątkowa)
        if not in_filter_records:
            st.warning(
                f"**Pusty filtr przestrzenny (0 powiatów w zasięgu):** "
                f"Wybrany obszar leży dalej niż `{int(radius_km)} km` od `{selected_city}`. "
                f"Zwiększ zasięg lub ustaw powiat na *Wszystkie powiaty*."
            )
        elif unavailable_records:
            st.warning(
                f"**Obszary niedostępne ({len(unavailable_records)} z {len(in_filter_records)} pow.):** "
                f"Dla daty `{pred_result['target_date']}` brakuje pełnego 21-dniowego okna pogody — "
                f"obszary oznaczono jako **NIEDOSTĘPNE (`NULL`)**."
            )
        if not pred_result.get("is_species_supported", True):
            st.warning(f"**Niewspierany gatunek:** {pred_result['unsupported_species_message']}")
        if int(pred_result["horizon_days"]) >= 2:
            st.info(
                f"**Horyzont +{pred_result['horizon_days']} dni:** skuteczność klasyfikatora spada poniżej baseline'u powiatowego — wynik orientacyjny."
            )

    # --- PRAWA KOLUMNA (WYSUWANY PANEL INFORMACYJNY) ---
    if col_drawer is not None:
        with col_drawer:
            render_right_slideout_drawer(
                pred_result=pred_result,
                ranked_records=ranked_records,
                real_bundle=real_bundle,
                color_mode=color_mode,
                selected_county=selected_county,
            )

    # --- STREFA PRZEJŚCIA / GESTU SWIPE W DÓŁ DO SZCZEGÓŁÓW ---
    st.markdown(
        "<div id='grz-swipe-cue' class='grz-swipe-cue'>"
        "<span class='grz-swipe-chevron'>⌄</span>"
        "<span>Przesuń mocniej w dół (lub kliknij tutaj), aby schować mapę i otworzyć szczegóły, pełny ranking i audyt</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    inject_swipe_and_map_collapse_controller()

    # ==========================================================================
    # STREFA SZCZEGÓŁÓW NA ŻĄDANIE (PONIŻEJ PIERWSZEGO EKRANU)
    # ==========================================================================
    st.markdown("<div id='grz-details-zone'></div>", unsafe_allow_html=True)
    st.markdown("#### Szczegółowe dane, ranking obszarów i audyt modelu *(na żądanie)*")
    st.caption(
        f"Źródło: `{source_meta['badge']}` (`{pred_result['model_version']}`) • "
        f"Data prognozy: `{pred_result['target_date']}` (odcięcie pogody: `{pred_result['issued_at']}`) • "
        f"Jednostka: `{pred_result['target_unit']}` (szacunek z raportów grzyby.pl)"
    )

    if freshness_status in {"MISSING", "INVALID_OR_EMPTY"}:
        st.warning(
            f"**Brak prekomputowanego pliku `predictions.csv` (`{freshness_status}`):** "
            f"Aplikacja automatycznie przełączyła się na przeliczanie prognoz na żywo z zapisanego potoku ML "
            f"(`models/rf_yield_pipeline.joblib`)."
        )
    elif freshness_info.get("is_stale"):
        max_target = freshness_info.get("target_date_max", PRECOMPUTED_END_DATE)
        min_target = freshness_info.get("target_date_min", PRECOMPUTED_START_DATE)
        st.caption(
            f"ℹ️ Status świeżości danych (`{freshness_status or 'STALE_ARCHIVE'}`, `[GRZ-20]`): "
            f"zestaw obejmuje historyczny sezon 2025 (`{min_target}` .. `{max_target}`), a nie bieżącą prognozę „na dziś”."
        )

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

    with st.expander(
        f"🏆 Pełny ranking obszarów w promieniu {int(radius_km)} km od {selected_city} "
        f"({ranking_res['available_count']} dostępnych / {len(in_filter_records)} w zasięgu)",
        expanded=False,
    ):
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

    with st.expander("🔍 Pełny panel informacji o wyniku, pokryciu raportami i ograniczeniach ([GRZ-18])", expanded=False):
        render_result_and_data_quality_panel(
            pred_result=pred_result,
            real_bundle=real_bundle,
            color_mode=color_mode,
            selected_county_filter=selected_county,
        )

    with st.expander("🧪 Weryfikacja zgodności mapy z modelem (1:1) oraz metadane źródeł ([GRZ-16] / [GRZ-17])", expanded=False):
        tab_audit, tab_compare = st.tabs(
            [
                "Audyt zgodności 1:1 z wywołaniem .joblib",
                "Rozdzielenie źródeł (ML vs Regułowy vs Demo) i metryki modelu",
            ]
        )
        with tab_audit:
            st.caption(
                "Porównanie wartości przekazanej do poligonu na mapie PyDeck (`enriched_geojson`) z niezależnym, "
                "bezpośrednim wywołaniem `models/rf_yield_pipeline.joblib`."
            )
            if prediction_engine != "ML_MODEL":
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
                    "Opis": "Deterministyczny Jawny Wskaźnik Warunków (opad 21d, wilg. gleby, przymrozki, lesistość BDL).",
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
                    "Opis": "Syntetyczna próbka interfejsu ze Sprintu 1 — nigdy nie mieszana z danymi produkcyjnymi.",
                },
            ]
            st.dataframe(pd.DataFrame(sources_table), use_container_width=True, hide_index=True)

            meta_path = MODELS_DIR / "model_metadata.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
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

    with st.expander("🧭 Jak przejść główny scenariusz prezentacji (4 kroki — bez pomocy autora)", expanded=False):
        st.markdown(
            "1. **Krok 1 — Podstawowe filtry:** Po lewej stronie (na telefonie: pod mapą) wybierz skąd ruszasz, zasięg w km, gatunek grzyba oraz datę.\n"
            "2. **Krok 2 — Mapa i prawy panel informacyjny:** Odczytaj kolor powiatów na mapie oraz sprawdź **Top 3 kierunki** i paski pogody/lasu w wysuwanym panelu po prawej.\n"
            "3. **Krok 3 — Więcej filtrów:** Rozwiń *Więcej filtrów ⚙️*, aby zmienić wyprzedzenie (`+1/+2/+3 dni`), skalę kolorów lub nałożyć wydzielenia leśne BDL.\n"
            "4. **Krok 4 — Szczegóły na żądanie:** Przewiń mocniej w dół (mapa płynnie się schowa), aby otworzyć pełny ranking 30 powiatów, panel jakości danych lub audyt 1:1."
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
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.subheader("Tryb i źródło danych")
        default_mode = get_app_setting("GRZYBY_DATA_ENV", "ml_forecast").lower()
        mode_options = {
            "ml_forecast": "[ML] Mapa prognoz modelu Random Forest",
            "rule_forecast": "[REGUŁA] Jawny Wskaźnik Warunków",
            "real": "[OBSERWACJE] Historyczne raporty z grzyby.pl",
            "demo": "[DEMO] Próbka demonstracyjna UI (is_demo=True)",
        }
        mode_keys = list(mode_options.keys())
        default_idx = mode_keys.index(default_mode) if default_mode in mode_keys else 0
        selected_mode = st.selectbox(
            "Wybierz tryb widoku",
            options=mode_keys,
            index=default_idx,
            format_func=lambda k: mode_options[k],
        )

    mode_badge_txt = {
        "ml_forecast": "Model ML • Dolny Śląsk",
        "rule_forecast": "Wskaźnik regułowy • Dolny Śląsk",
        "real": "Obserwacje terenowe • Dolny Śląsk",
        "demo": "Tryb demonstracyjny • Dolny Śląsk",
    }.get(selected_mode, "Dolny Śląsk")

    st.markdown(
        f"<div class='app-header'>"
        f"<div><p class='app-title'>🍄 Gdzie na grzyby?</p>"
        f"<p class='app-subtitle'>Mapa prognoz wysypu dla powiatów woj. dolnośląskiego</p></div>"
        f"<div><span class='header-pill'>{mode_badge_txt}</span></div>"
        f"</div>",
        unsafe_allow_html=True,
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
        with st.expander("Status środowiska", expanded=False):
            public_url = get_app_setting("APP_PUBLIC_URL", "")
            url_txt = f"[{public_url}]({public_url})" if public_url else "Lokalna instancja"
            st.caption(
                f"- **Plik wejściowy:** `app.py`\n"
                f"- **Adres:** {url_txt}\n"
                f"- **Cache (`@st.cache_resource`):** aktywny"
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
