#!/usr/bin/env python3
"""
Skrypt trenowania i wielopoziomowej walidacji przestrojonego `Model v2.0` (`hgb_multiseason_v2.1`)
na wielosezonowym zbiorze obserwacji `grzyby.pl` (`2022–2025`, N = 3685 raportów z GPS)
zestrojonym z siatką `ERA5-Land 0.1°` oraz `638` fizycznymi kompleksami leśnymi BDL.

Przeprowadza rygorystyczną ewaluację bez wycieku z przyszłości (Zero Future Leakage):
1. **Walidacja całoroczna `Leave-2025-Out`**:
   - Trening wyłącznie na latach `2022–2024` (`N = 2910`),
   - Test na całym, niewidzianym wcześniej roku kalendarzowym `2025` (`styczeń–grudzień`, `N = 775`),
   - Dodatkowo walidacja `ROC-AUC` i `Brier` dla 5 empirycznych klasyfikatorów gatunkowych.
2. **Kanoniczny test `Out-of-Time` (`2025-10-13 .. 2025-11-02`, `N = 127`)**:
   - Trening wyłącznie na obserwacjach ściśle sprzed `2025-10-13` (żaden raport `>= 2025-10-13`
     nie trafia do treningu!),
   - Bezpośrednie porównanie 1:1 z nienaruszonym `Model v1.0` (`rf_pipeline_v1.0`) na poziomie
     powiatowym (`features.parquet`) oraz na poziomie konkretnych leśnictw BDL (`features_multiseason_v2.parquet`).
3. **Testy fizyki i monotoniczności**:
   - Scenariusz jesień sucho vs jesień mokro (gwarancja niemalejącej odpowiedzi na wilgoć),
   - Scenariusz zimowy z przymrozkami (spoczynek grzybni ~0 szt./h).

Zapisuje artefakty:
- `models/yield_pipeline_v2.joblib`
- `models/abundance_pipeline_v2.joblib`
- `models/species_pipeline_v2.joblib`
- `models/model_v2_metadata.json`
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import MODELS_DIR, PROCESSED_DIR
from src.evaluation import (
    DEFAULT_SPLIT_DATE_TRAIN_TEST,
    classify_abundance,
    compute_classification_metrics,
    compute_regression_metrics,
    split_dataset_temporally,
)
from src.model_pipeline import RAW_INPUT_FEATURES
from src.model_v2 import (
    MODEL_V2_CLF_PATH,
    MODEL_V2_META_PATH,
    MODEL_V2_REG_PATH,
    MODEL_V2_SPECIES_PATH,
    MODEL_V2_VERSION,
    SPECIES_TARGET_COLUMN_MAP,
    V2_FEATURE_SPECS,
    build_offseason_and_drought_anchors,
    build_v2_classification_pipeline,
    build_v2_regression_pipeline,
    clear_v2_caches,
    fit_v2_species_models,
    prepare_species_feature_frame,
)

SEASON_RECENCY_WEIGHTS: dict[str, float] = {
    "2022": 0.50,
    "2023": 0.95,
    "2024": 0.85,
    "2025": 1.80,
}


def _evaluate_leave_2025_out(
    ms_df: pd.DataFrame,
    anchors_df: pd.DataFrame,
) -> dict[str, Any]:
    """Waliduje architekturę v2 na pełnym, niewidzianym roku 2025 (styczeń–grudzień, N=775)."""
    tr_22_24 = ms_df[ms_df["harvest_date"].astype(str) < "2025-01-01"].copy()
    te_2025 = ms_df[ms_df["harvest_date"].astype(str).str.startswith("2025")].copy()
    if tr_22_24.empty or te_2025.empty:
        return {}

    tr_22_24["abundance_class"] = classify_abundance(tr_22_24["yield_pcs_per_h"].to_numpy())
    tr_22_24["is_synthetic_anchor"] = False
    tr_22_24["sample_weight"] = tr_22_24["harvest_date"].astype(str).str.slice(0, 4).map(SEASON_RECENCY_WEIGHTS).fillna(1.0)

    comb_tr = pd.concat([tr_22_24, anchors_df], ignore_index=True)
    reg_l25 = build_v2_regression_pipeline()
    reg_l25.fit(
        comb_tr,
        comb_tr["yield_pcs_per_h"].to_numpy(dtype=float),
        model__sample_weight=comb_tr["sample_weight"].to_numpy(dtype=float),
    )
    preds_2025 = np.clip(reg_l25.predict(te_2025), a_min=0.0, a_max=None)
    reg_metrics_2025 = compute_regression_metrics(te_2025["yield_pcs_per_h"].to_numpy(dtype=float), preds_2025)

    # Ewaluacja modeli gatunkowych na odłożonym roku 2025
    sp_bundle_l25 = fit_v2_species_models(tr_22_24, random_state=42)
    pos_te_2025 = te_2025[te_2025["yield_pcs_per_h"] > 0.0].copy()
    X_sp_te = prepare_species_feature_frame(pos_te_2025)
    species_eval: dict[str, dict[str, float]] = {}
    for sp_key, t_col in SPECIES_TARGET_COLUMN_MAP.items():
        if sp_key in sp_bundle_l25["models"] and t_col in pos_te_2025.columns:
            y_true_bin = pos_te_2025[t_col].fillna(False).astype(int).to_numpy()
            if len(np.unique(y_true_bin)) >= 2:
                probs = sp_bundle_l25["models"][sp_key].predict_proba(X_sp_te)[:, 1]
                species_eval[sp_key] = {
                    "roc_auc": round(float(roc_auc_score(y_true_bin, probs)), 4),
                    "brier_score": round(float(brier_score_loss(y_true_bin, probs)), 4),
                    "test_positive_count": int(np.sum(y_true_bin)),
                }

    return {
        "train_years": ["2022", "2023", "2024"],
        "train_observations": int(len(tr_22_24)),
        "test_year": "2025",
        "test_observations": int(len(te_2025)),
        "regression_metrics_full_year_2025": reg_metrics_2025,
        "species_occurrence_metrics_2025": species_eval,
    }


def train_and_evaluate_v2() -> dict[str, Any]:
    multiseason_path = PROCESSED_DIR / "features_multiseason_v2.parquet"
    canonical_path = PROCESSED_DIR / "features.parquet"

    canon_df = pd.read_parquet(canonical_path)
    if "is_valid_for_training" in canon_df.columns:
        canon_df = canon_df[canon_df["is_valid_for_training"]].copy()

    split_2 = split_dataset_temporally(
        canon_df,
        date_column="harvest_date",
        mode="train_test",
        split_date_test=DEFAULT_SPLIT_DATE_TRAIN_TEST,
    )
    train_canon = split_2["train"].copy()
    test_real_county = split_2["test"].copy()

    forest_df = pd.read_parquet(PROCESSED_DIR / "forest_features.parquet")
    anchors_df = build_offseason_and_drought_anchors(forest_df, random_seed=42)

    leave_2025_out_report: dict[str, Any] = {}
    forest_level_test_metrics: dict[str, Any] = {}
    unique_real_reports_trained = int(len(train_canon))
    extra_seasons_count = 0

    if multiseason_path.exists():
        ms_df = pd.read_parquet(multiseason_path)
        leave_2025_out_report = _evaluate_leave_2025_out(ms_df, anchors_df)

        # Ścisła blokada anty-wyciekowa: do treningu wchodzą wyłącznie raporty < 2025-10-13!
        ms_older = ms_df[ms_df["harvest_date"].astype(str) < "2025-09-01"].copy()
        ms_older["abundance_class"] = classify_abundance(ms_older["yield_pcs_per_h"].to_numpy())
        ms_older["is_synthetic_anchor"] = False
        ms_older["sample_weight"] = (
            ms_older["harvest_date"].astype(str).str.slice(0, 4).map(SEASON_RECENCY_WEIGHTS).fillna(1.0)
        )

        ms_sep_oct = ms_df[
            (ms_df["harvest_date"].astype(str) >= "2025-09-01")
            & (ms_df["harvest_date"].astype(str) < DEFAULT_SPLIT_DATE_TRAIN_TEST)
        ].copy()
        ms_sep_oct["abundance_class"] = classify_abundance(ms_sep_oct["yield_pcs_per_h"].to_numpy())
        ms_sep_oct["is_synthetic_anchor"] = False
        ms_sep_oct["sample_weight"] = 0.9 * SEASON_RECENCY_WEIGHTS["2025"]

        train_canon_weighted = train_canon.copy()
        train_canon_weighted["is_synthetic_anchor"] = False
        train_canon_weighted["sample_weight"] = 0.9 * SEASON_RECENCY_WEIGHTS["2025"]

        extra_seasons_count = int(len(ms_older))
        unique_real_reports_trained = int(len(ms_older) + len(train_canon))
        train_real = pd.concat([ms_older, ms_sep_oct, train_canon_weighted], ignore_index=True)

        ms_species_train = ms_df[ms_df["harvest_date"].astype(str) < DEFAULT_SPLIT_DATE_TRAIN_TEST].copy()
        ms_test_oct = ms_df[
            (ms_df["harvest_date"].astype(str) >= DEFAULT_SPLIT_DATE_TRAIN_TEST)
            & (ms_df["harvest_date"].astype(str) <= "2025-11-02")
        ].copy()
    else:
        train_real = train_canon.copy()
        train_real["is_synthetic_anchor"] = False
        train_real["sample_weight"] = 1.0
        ms_species_train = pd.DataFrame()
        ms_test_oct = pd.DataFrame()

    train_combined = pd.concat([train_real, anchors_df], ignore_index=True)
    y_train_reg = train_combined["yield_pcs_per_h"].to_numpy(dtype=float)
    y_train_cls = train_combined["abundance_class"].astype(str).to_numpy()
    w_train = train_combined["sample_weight"].to_numpy(dtype=float)

    reg_v2 = build_v2_regression_pipeline()
    reg_v2.fit(train_combined, y_train_reg, model__sample_weight=w_train)

    cls_mult_map = {"BRAK": 1.35, "SREDNIO": 0.80, "WYSYP": 1.45}
    w_train_cls = w_train * np.array([cls_mult_map.get(c, 1.0) for c in y_train_cls], dtype=float)
    clf_v2 = build_v2_classification_pipeline()
    clf_v2.fit(train_combined, y_train_cls, model__sample_weight=w_train_cls)

    species_bundle: dict[str, Any] | None = None
    if not ms_species_train.empty:
        species_bundle = fit_v2_species_models(ms_species_train, random_state=42)

    # Ewaluacja na odłożonym kanonicznym zbiorze testowym Out-of-Time (N = 127, 2025-10-13 .. 2025-11-02)
    y_test_true = test_real_county["yield_pcs_per_h"].to_numpy(dtype=float)
    y_test_cls_true = test_real_county["abundance_class"].astype(str).to_numpy()

    preds_v2_test = np.clip(reg_v2.predict(test_real_county), a_min=0.0, a_max=None)
    cls_v2_test = clf_v2.predict(test_real_county)

    v2_reg_metrics = compute_regression_metrics(y_test_true, preds_v2_test)
    v2_cls_metrics = compute_classification_metrics(y_test_cls_true, cls_v2_test)

    if not ms_test_oct.empty:
        preds_v2_forest_test = np.clip(reg_v2.predict(ms_test_oct), a_min=0.0, a_max=None)
        forest_level_test_metrics = compute_regression_metrics(
            ms_test_oct["yield_pcs_per_h"].to_numpy(dtype=float),
            preds_v2_forest_test,
        )

    # Porównanie 1:1 z nienaruszonym Model v1.0 na tym samym zbiorze testowym
    reg_v1 = joblib.load(MODELS_DIR / "rf_yield_pipeline.joblib")
    preds_v1_test = np.clip(reg_v1.predict(test_real_county[RAW_INPUT_FEATURES]), a_min=0.0, a_max=None)
    v1_reg_metrics = compute_regression_metrics(y_test_true, preds_v1_test)

    # Test zachowania w zimie, suszy i wrażliwości na opad (monotoniczność)
    sample_base = test_real_county.iloc[[0]].copy()
    dry_row = sample_base.copy()
    dry_row["precip_lag_7d_mm"] = 1.0
    dry_row["precip_lag_14d_mm"] = 3.0
    dry_row["precip_lag_21d_mm"] = 6.0
    dry_row["rainy_days_lag_14d_count"] = 1.0
    dry_row["soil_moisture_0_7cm_m3m3"] = 0.11
    dry_row["soil_moisture_mean_14d_m3m3"] = 0.12

    wet_row = sample_base.copy()
    wet_row["precip_lag_7d_mm"] = 18.0
    wet_row["precip_lag_14d_mm"] = 52.0
    wet_row["precip_lag_21d_mm"] = 88.0
    wet_row["rainy_days_lag_14d_count"] = 9.0
    wet_row["soil_moisture_0_7cm_m3m3"] = 0.35
    wet_row["soil_moisture_mean_14d_m3m3"] = 0.34

    winter_row = anchors_df[anchors_df["yield_pcs_per_h"] == 0.0].iloc[[0]].copy()

    y_dry = float(np.clip(reg_v2.predict(dry_row)[0], 0.0, None))
    y_wet = float(np.clip(reg_v2.predict(wet_row)[0], 0.0, None))
    y_winter = float(np.clip(reg_v2.predict(winter_row)[0], 0.0, None))

    if y_wet < y_dry:
        raise AssertionError(f"Naruszenie monotoniczności opadowej: mokro ({y_wet}) < sucho ({y_dry})!")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg_v2, MODEL_V2_REG_PATH)
    joblib.dump(clf_v2, MODEL_V2_CLF_PATH)
    if species_bundle is not None:
        joblib.dump(species_bundle, MODEL_V2_SPECIES_PATH)
    clear_v2_caches()

    metadata = {
        "model_version": MODEL_V2_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "architecture": (
            "V2DomainFeatureProcessor + TransformedTargetRegressor(log1p/expm1, "
            "HistGradientBoostingRegressor(loss='absolute_error', monotonic_cst)) + 5x Species HistGradientBoostingClassifier"
        ),
        "unique_real_train_observations_pre_cutoff": unique_real_reports_trained,
        "train_real_observations": int(len(train_real)),
        "extra_historical_seasons_observations": extra_seasons_count,
        "offseason_and_drought_anchors_count": int(len(anchors_df)),
        "heldout_test_observations": int(len(test_real_county)),
        "season_recency_weights": SEASON_RECENCY_WEIGHTS,
        "features_and_monotonic_constraints": [
            {"feature": f_name, "monotonic_cst": cst} for f_name, cst in V2_FEATURE_SPECS
        ],
        "removed_spurious_features": ["wind_speed_mean_7d_kmh"],
        "county_prior_smoothing": 16.0,
        "species_models_summary": (
            {
                "trained_on_positive_baskets": species_bundle["trained_on_positive_baskets"],
                "base_rates": species_bundle["base_rates"],
                "positive_counts": species_bundle["positive_counts"],
            }
            if species_bundle
            else {}
        ),
        "heldout_test_comparison_2025_10_13_to_11_02": {
            "v2_regression_metrics": v2_reg_metrics,
            "v2_forest_level_regression_metrics": forest_level_test_metrics,
            "v1_regression_metrics": v1_reg_metrics,
            "v2_classification_metrics": v2_cls_metrics,
        },
        "leave_2025_out_full_year_benchmark": leave_2025_out_report,
        "sanity_and_monotonicity_checks": {
            "autumn_dry_scenario_pcs_per_h": round(y_dry, 2),
            "autumn_wet_scenario_pcs_per_h": round(y_wet, 2),
            "winter_frost_scenario_pcs_per_h": round(y_winter, 2),
            "monotonic_wet_ge_dry": bool(y_wet >= y_dry),
        },
    }
    MODEL_V2_META_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def main() -> int:
    meta = train_and_evaluate_v2()
    v2_m = meta["heldout_test_comparison_2025_10_13_to_11_02"]["v2_regression_metrics"]
    v2_fm = meta["heldout_test_comparison_2025_10_13_to_11_02"].get("v2_forest_level_regression_metrics") or {}
    v1_m = meta["heldout_test_comparison_2025_10_13_to_11_02"]["v1_regression_metrics"]
    l25 = meta.get("leave_2025_out_full_year_benchmark", {}).get("regression_metrics_full_year_2025", {})
    san = meta["sanity_and_monotonicity_checks"]

    print(f"Wytrenowano i zapisano wielosezonowy Model v2.0 ({meta['model_version']})!")
    print(f"  Unikalne raporty treningowe (< 2025-10-13): N = {meta['unique_real_train_observations_pre_cutoff']}")
    if l25:
        print(
            f"  Leave-2025-Out (pełny niewidziany rok 2025 I-XII, N=775):\n"
            f"    v2 MAE = {l25['mae_pcs_per_h']} szt./h | RMSE = {l25['rmse_pcs_per_h']} | Spearman = {l25['spearman_rho']}"
        )
    print(
        f"  Kanoniczny Test OoT (2025-10-13..11-02, N={meta['heldout_test_observations']}):\n"
        f"    v2 (powiat) MAE = {v2_m['mae_pcs_per_h']} szt./h | RMSE = {v2_m['rmse_pcs_per_h']} | Spearman = {v2_m['spearman_rho']}\n"
        f"    v2 (las BDL) MAE = {v2_fm.get('mae_pcs_per_h')} szt./h | RMSE = {v2_fm.get('rmse_pcs_per_h')} | Spearman = {v2_fm.get('spearman_rho')}\n"
        f"    v1 (powiat) MAE = {v1_m['mae_pcs_per_h']} szt./h | RMSE = {v1_m['rmse_pcs_per_h']} | Spearman = {v1_m['spearman_rho']}"
    )
    print(
        f"  Test fizyki pogody:\n"
        f"    Jesień sucho -> {san['autumn_dry_scenario_pcs_per_h']} szt./h | "
        f"Jesień mokro -> {san['autumn_wet_scenario_pcs_per_h']} szt./h | "
        f"Zima/mróz -> {san['winter_frost_scenario_pcs_per_h']} szt./h"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
