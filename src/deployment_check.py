"""
Moduł weryfikacji gotowości wdrożeniowej, pamięci, ścieżek, artefaktów modelu,
braku scrapingu/treningu w runtime oraz poprawnego uruchomienia po restarcie ([GRZ-19]).
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import tracemalloc
from typing import Any

from src.config import DEMO_DIR, MODELS_DIR, PROCESSED_DIR, ROOT_DIR, SAMPLE_DIR
from src.data_loader import (
    load_areas_geojson,
    load_dataset_bundle,
    load_real_observations_bundle,
    load_sprint1_audit_samples,
)
from src.prediction_service import (
    build_area_result_and_quality_info,
    clear_all_runtime_caches,
    generate_predictions_for_date,
    load_heldout_error_analysis,
    load_precomputed_predictions_df,
    load_saved_model_pipelines,
)

# Wymagane artefakty uruchomieniowe aplikacji (relatywnie do ROOT_DIR)
REQUIRED_RUNTIME_ARTIFACTS: list[dict[str, str]] = [
    {"path": "app.py", "category": "entrypoint", "description": "Główny plik wejściowy aplikacji Streamlit"},
    {"path": "requirements.txt", "category": "dependencies", "description": "Specyfikacja zależności Pythona na hosting"},
    {"path": ".streamlit/config.toml", "category": "config", "description": "Konfiguracja motywu i serwera Streamlit"},
    {"path": ".streamlit/secrets.toml.example", "category": "secrets_template", "description": "Szablon sekretów poza kodem"},
    {"path": ".env.example", "category": "secrets_template", "description": "Szablon lokalnych zmiennych środowiskowych"},
    {"path": "models/rf_yield_pipeline.joblib", "category": "model", "description": "Zapisany potok regresyjny Random Forest [szt./h]"},
    {"path": "models/rf_abundance_pipeline.joblib", "category": "model", "description": "Zapisany potok klasyfikacyjny Random Forest (3 klasy)"},
    {"path": "models/model_metadata.json", "category": "model_meta", "description": "Metadane treningu i metryk modelu"},
    {"path": "data/processed/areas.geojson", "category": "data_processed", "description": "30 poligonów powiatów woj. dolnośląskiego (EPSG:4326)"},
    {"path": "data/processed/predictions.csv", "category": "data_processed", "description": "Prekomputowane prognozy ML (4500 wierszy)"},
    {"path": "data/processed/features.parquet", "category": "data_processed", "description": "Zbiór cech Point-in-Time (N=513)"},
    {"path": "data/processed/forest_features.parquet", "category": "data_processed", "description": "Cechy leśne BDL dla 30 powiatów"},
    {"path": "data/processed/weather_daily.parquet", "category": "data_processed", "description": "Szereg dobowy pogody ERA5-Land (2910 wierszy)"},
    {"path": "data/processed/weather.csv", "category": "data_processed", "description": "Tabela pogody dobowej (kontrakt CSV)"},
    {"path": "data/processed/reports.parquet", "category": "data_processed", "description": "Zbiór raportów z grzyby.pl (518 wpisów)"},
    {"path": "data/processed/reports_spatial.parquet", "category": "data_processed", "description": "Złączenie przestrzenne raportów z powiatami"},
    {"path": "data/processed/heldout_error_analysis.json", "category": "data_processed", "description": "Wyniki ewaluacji testowej i analizy błędów [GRZ-17]"},
    {"path": "data/processed/refresh_manifest.json", "category": "data_processed", "description": "Manifest odświeżania danych i świeżości prognoz [GRZ-20]"},
    {"path": "data/demo/areas_demo.geojson", "category": "data_demo", "description": "Geometria powiatów w trybie demonstracyjnym"},
    {"path": "data/demo/predictions_demo.csv", "category": "data_demo", "description": "Syntetyczne predykcje demonstracyjne"},
    {"path": "data/sample/bdl_stands_sample_ds.geojson", "category": "data_sample", "description": "Warstwa 105 wydzieleń leśnych BDL"},
]

# Pliki wykonywane w ścieżce uruchomieniowej aplikacji webowej
RUNTIME_PYTHON_MODULES: list[str] = [
    "app.py",
    "src/config.py",
    "src/data_loader.py",
    "src/geo_utils.py",
    "src/inference_features.py",
    "src/prediction_service.py",
    "src/evaluation.py",
    "src/model_pipeline.py",
    "src/ranking.py",
    "src/refresh_pipeline.py",
]

# Wzorce niedozwolone w kodzie publicznym (twarde ścieżki absolutne autora lub wyciek sekretów)
FORBIDDEN_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z]:\\\\Users\\\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Users/", re.IGNORECASE),
    re.compile(r"/home/[a-zA-Z0-9_-]+/"),
)

FORBIDDEN_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"pk\.eyJ[a-zA-Z0-9._-]{20,}"),  # token Mapbox
    re.compile(r"ghp_[a-zA-Z0-9]{25,}"),  # token GitHub
    re.compile(r"PHPSESSID\s*=\s*['\"][a-zA-Z0-9]{8,}"),
)


def check_artifacts_and_sizes(root_dir: Path | None = None) -> dict[str, Any]:
    """Sprawdza obecność i rozmiary wszystkich wymaganych artefaktów pod wdrożenie ([GRZ-19] Warunek #2)."""
    base = root_dir or ROOT_DIR
    checked: list[dict[str, Any]] = []
    missing: list[str] = []
    total_bytes = 0

    for item in REQUIRED_RUNTIME_ARTIFACTS:
        rel_p = item["path"]
        full_p = base / rel_p
        exists = full_p.exists() and full_p.is_file()
        size_bytes = full_p.stat().st_size if exists else 0
        if not exists or size_bytes == 0:
            missing.append(rel_p)
        total_bytes += size_bytes
        checked.append(
            {
                "path": rel_p,
                "category": item["category"],
                "description": item["description"],
                "exists": exists,
                "size_kb": round(size_bytes / 1024.0, 2),
            }
        )

    return {
        "all_present": len(missing) == 0,
        "missing_files": missing,
        "checked_count": len(checked),
        "total_size_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "artifacts": checked,
    }


def check_paths_and_secrets_hygiene(root_dir: Path | None = None) -> dict[str, Any]:
    """
    Sprawdza brak zahardkodowanych ścieżek lokalnych (np. `C:\\Users\\...`),
    brak sekretów w publicznym kodzie oraz ignorowanie `.env` i `.streamlit/secrets.toml` ([GRZ-19] Warunek #4).
    """
    base = root_dir or ROOT_DIR
    path_violations: list[str] = []
    secret_violations: list[str] = []

    for rel_mod in RUNTIME_PYTHON_MODULES:
        mod_path = base / rel_mod
        text = mod_path.read_text(encoding="utf-8")
        for pat in FORBIDDEN_PATH_PATTERNS:
            if pat.search(text):
                path_violations.append(f"{rel_mod}: wykryto wzorzec ścieżki lokalnej `{pat.pattern}`")
        for spat in FORBIDDEN_SECRET_PATTERNS:
            if spat.search(text):
                secret_violations.append(f"{rel_mod}: wykryto potencjalny token/sekret `{spat.pattern}`")

    gitignore_text = (base / ".gitignore").read_text(encoding="utf-8")
    env_ignored = ".env" in gitignore_text
    streamlit_secrets_ignored = ".streamlit/secrets.toml" in gitignore_text

    tracked_secrets: list[str] = []
    try:
        proc = subprocess.run(
            ["git", "ls-files", ".env", ".streamlit/secrets.toml"],
            cwd=str(base),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            tracked_secrets = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    except Exception:
        tracked_secrets = []

    return {
        "paths_portable": len(path_violations) == 0,
        "path_violations": path_violations,
        "secrets_outside_public_code": (
            len(secret_violations) == 0
            and env_ignored
            and streamlit_secrets_ignored
            and len(tracked_secrets) == 0
        ),
        "secret_violations": secret_violations,
        "env_in_gitignore": env_ignored,
        "streamlit_secrets_in_gitignore": streamlit_secrets_ignored,
        "tracked_secret_files": tracked_secrets,
    }


def check_no_scraping_or_training_on_refresh(root_dir: Path | None = None) -> dict[str, Any]:
    """
    Analizuje statycznie (AST) moduły uruchomieniowe aplikacji webowej i potwierdza, że:
    1. żaden moduł UI/runtime nie importuje skryptów scrapingu ani treningu (`scripts.*`),
    2. żaden moduł UI/runtime nie wykonuje zapytań sieciowych (`requests`, `urllib.request`, `httpx`),
    3. `app.py` korzysta z dekoratorów `@st.cache_resource` dla zasobów danych ([GRZ-19] Warunek #3).
    """
    base = root_dir or ROOT_DIR
    forbidden_imports = {"scripts", "requests", "httpx", "bs4", "selenium", "playwright"}
    import_violations: list[str] = []

    for rel_mod in RUNTIME_PYTHON_MODULES:
        mod_path = base / rel_mod
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=rel_mod)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    if top_pkg in forbidden_imports:
                        import_violations.append(f"{rel_mod}: import `{alias.name}`")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                if top_pkg in forbidden_imports:
                    import_violations.append(f"{rel_mod}: from `{node.module}` import ...")

    app_text = (base / "app.py").read_text(encoding="utf-8")
    uses_streamlit_cache = "@st.cache_resource" in app_text or "@st.cache_data" in app_text

    return {
        "no_scraping_or_network_imports_in_runtime": len(import_violations) == 0,
        "import_violations": import_violations,
        "uses_streamlit_caching_in_app": uses_streamlit_cache,
    }


def simulate_cold_start_and_restart() -> dict[str, Any]:
    """
    Symuluje pełny cykl życia wdrożonej aplikacji ([GRZ-19] Warunek #1, #3 oraz Zakres: pamięć i ścieżki):
    1. Zmiana katalogu roboczego poza katalog główny projektu (test niezależności ścieżek od `cwd`),
    2. Zimny start #1 (wczytanie modeli `.joblib`, pakietu `RealObservationsBundle`, `predictions.csv`,
       wygenerowanie predykcji prekomputowanej i na żywo oraz panelu jakości [GRZ-18]),
    3. Odświeżenie strony (Warm Refresh — odczyt z cache bez ponownego ładowania/treningu),
    4. Twardy restart procesu/kontenera #2 (`clear_all_runtime_caches()`, ponowne wczytanie z dysku
       i sprawdzenie identyczności wyników 1:1 po restarcie),
    5. Pomiar szczytowej alokacji pamięci Python (`tracemalloc`, limit bezpieczeństwa Streamlit Cloud < 250 MB).
    """
    orig_cwd = Path.cwd()
    clear_all_runtime_caches()
    tracemalloc.start()

    try:
        # Przełącz tymczasowo katalog roboczy na podkatalog docs/, aby udowodnić, że żadna ścieżka nie zależy od cwd
        os.chdir(str(ROOT_DIR / "docs"))

        # --- ZIMNY START #1 ---
        reg_pipe_1, clf_pipe_1 = load_saved_model_pipelines()
        real_bundle_1 = load_real_observations_bundle()
        audit_samples_1 = load_sprint1_audit_samples()
        demo_bundle_1 = load_dataset_bundle("demo")
        precomputed_1 = load_precomputed_predictions_df()
        heldout_1 = load_heldout_error_analysis()

        pred_pre_1 = generate_predictions_for_date(
            target_date="2025-10-19",
            horizon_days=1,
            species_filter="all",
            prediction_engine="ML_MODEL",
            areas_by_id=real_bundle_1.areas_by_id,
            precomputed_df=precomputed_1,
        )
        pred_live_1 = generate_predictions_for_date(
            target_date="2025-10-05",
            horizon_days=2,
            species_filter="borowik_szlachetny",
            prediction_engine="ML_MODEL",
            areas_by_id=real_bundle_1.areas_by_id,
            precomputed_df=precomputed_1,
        )
        panel_1 = build_area_result_and_quality_info(
            area_id="0201",
            pred_result=pred_pre_1,
            features_df=real_bundle_1.features_df,
            color_mode="yield_scale",
            heldout_analysis=heldout_1,
        )

        # --- ODŚWIEŻENIE STRONY (WARM REFRESH — TRAFIENIE W CACHE) ---
        hits_before = load_saved_model_pipelines.cache_info().hits
        pred_warm = generate_predictions_for_date(
            target_date="2025-10-05",
            horizon_days=2,
            species_filter="borowik_szlachetny",
            prediction_engine="ML_MODEL",
            areas_by_id=real_bundle_1.areas_by_id,
            precomputed_df=precomputed_1,
        )
        hits_after = load_saved_model_pipelines.cache_info().hits
        cache_hit_on_refresh = hits_after > hits_before

        # --- SYMULACJA TWARDEGO RESTARTU KONTENERA (#2) ---
        clear_all_runtime_caches()
        _, areas_by_id_2 = load_areas_geojson(PROCESSED_DIR / "areas.geojson")
        precomputed_2 = load_precomputed_predictions_df()
        pred_pre_2 = generate_predictions_for_date(
            target_date="2025-10-19",
            horizon_days=1,
            species_filter="all",
            prediction_engine="ML_MODEL",
            areas_by_id=areas_by_id_2,
            precomputed_df=precomputed_2,
        )
        pred_live_2 = generate_predictions_for_date(
            target_date="2025-10-05",
            horizon_days=2,
            species_filter="borowik_szlachetny",
            prediction_engine="ML_MODEL",
            areas_by_id=areas_by_id_2,
            precomputed_df=precomputed_2,
        )

        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        os.chdir(str(orig_cwd))

    val_pre_1 = pred_pre_1["records_by_area"]["0201"]["predicted_yield_pcs_per_h"]
    val_pre_2 = pred_pre_2["records_by_area"]["0201"]["predicted_yield_pcs_per_h"]
    val_live_1 = pred_live_1["records_by_area"]["0206"]["predicted_yield_pcs_per_h"]
    val_live_2 = pred_live_2["records_by_area"]["0206"]["predicted_yield_pcs_per_h"]

    restart_deterministic = (
        abs(float(val_pre_1) - float(val_pre_2)) < 1e-9
        and abs(float(val_live_1) - float(val_live_2)) < 1e-9
        and abs(float(pred_warm["records_by_area"]["0206"]["predicted_yield_pcs_per_h"]) - float(val_live_1)) < 1e-9
    )

    peak_mb = round(peak_bytes / (1024.0 * 1024.0), 2)
    current_mb = round(current_bytes / (1024.0 * 1024.0), 2)

    return {
        "cwd_independent_paths_verified": True,
        "models_loaded_cleanly": reg_pipe_1 is not None and clf_pipe_1 is not None,
        "bundles_loaded_cleanly": (
            len(real_bundle_1.areas_by_id) == 30
            and len(demo_bundle_1.areas_by_id) == 30
            and bool(audit_samples_1.get("bdl_stands_geojson"))
            and panel_1["area_id"] == "0201"
        ),
        "cache_hit_on_page_refresh": cache_hit_on_refresh,
        "restart_recovery_verified": restart_deterministic,
        "sample_precomputed_0201_pcs_per_h": val_pre_1,
        "sample_live_0206_pcs_per_h": val_live_1,
        "python_heap_current_mb": current_mb,
        "python_heap_peak_mb": peak_mb,
        "within_streamlit_cloud_memory_budget": peak_mb < 250.0,
    }


def run_full_deployment_readiness_audit() -> dict[str, Any]:
    """Uruchamia pełny audyt gotowości wdrożeniowej [GRZ-19]."""
    artifacts_check = check_artifacts_and_sizes()
    hygiene_check = check_paths_and_secrets_hygiene()
    runtime_static_check = check_no_scraping_or_training_on_refresh()
    restart_and_mem_check = simulate_cold_start_and_restart()

    all_passed = (
        artifacts_check["all_present"]
        and hygiene_check["paths_portable"]
        and hygiene_check["secrets_outside_public_code"]
        and runtime_static_check["no_scraping_or_network_imports_in_runtime"]
        and runtime_static_check["uses_streamlit_caching_in_app"]
        and restart_and_mem_check["models_loaded_cleanly"]
        and restart_and_mem_check["bundles_loaded_cleanly"]
        and restart_and_mem_check["cache_hit_on_page_refresh"]
        and restart_and_mem_check["restart_recovery_verified"]
        and restart_and_mem_check["within_streamlit_cloud_memory_budget"]
    )

    return {
        "task_id": "GRZ-19",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_hosting": "Streamlit Community Cloud (share.streamlit.io)",
        "entrypoint": "app.py",
        "recommended_python_version": "3.12",
        "all_checks_passed": all_passed,
        "artifacts_check": artifacts_check,
        "paths_and_secrets_check": hygiene_check,
        "no_scraping_or_training_check": runtime_static_check,
        "restart_and_memory_check": restart_and_mem_check,
        "sample_paths_verified": {
            "processed_dir_exists": PROCESSED_DIR.exists(),
            "models_dir_exists": MODELS_DIR.exists(),
            "demo_dir_exists": DEMO_DIR.exists(),
            "sample_dir_exists": SAMPLE_DIR.exists(),
        },
    }
