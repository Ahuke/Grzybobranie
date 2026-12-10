#!/usr/bin/env python3
"""
Skrypt trenowania i walidacji porównawczej przestrojonego `Model v2.0` (`hgb_monotonic_v2.0`).

Porównuje `Model v2.0` z dotychczasowym `Model v1.0` (`rf_pipeline_v1.0`, który pozostaje nienaruszony!)
na dokładnie tym samym odłożonym zbiorze testowym Out-of-Time (`2025-10-13 .. 2025-11-02`, N = 127)
oraz weryfikuje zachowanie w scenariuszach pozasezonowych (zima, przymrozki, susza) i wrażliwość
na opad atmosferyczny (test monotoniczności).

Zapisuje artefakty:
- `models/yield_pipeline_v2.joblib`
- `models/abundance_pipeline_v2.joblib`
- `models/model_v2_metadata.json`

Użycie:
    python scripts/train_model_v2.py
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

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import MODELS_DIR, PROCESSED_DIR
from src.evaluation import (
    DEFAULT_SPLIT_DATE_TRAIN_TEST,
    compute_classification_metrics,
    compute_regression_metrics,
    split_dataset_temporally,
)
from src.model_pipeline import RAW_INPUT_FEATURES
from src.model_v2 import (
    MODEL_V2_CLF_PATH,
    MODEL_V2_META_PATH,
    MODEL_V2_REG_PATH,
    MODEL_V2_VERSION,
    V2_FEATURE_SPECS,
    build_offseason_and_drought_anchors,
    build_v2_classification_pipeline,
    build_v2_regression_pipeline,
)


def train_and_evaluate_v2() -> dict[str, Any]:
    # Jeśli dostępny jest rozbudowany zbiór wieloletni (gdy użytkownik dociągnie lata 2022-2024),
    # użyj go do treningu; w przeciwnym razie trenuj na kanonicznym features.parquet + kotwice pozasezonowe.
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
    train_real = split_2["train"].copy()
    test_real = split_2["test"].copy()

    # Dołącz ewentualne starsze sezony (< 2025-09-01) z features_multiseason_v2.parquet, nigdy nie dotykając test_real!
    extra_seasons_count = 0
    if multiseason_path.exists():
        ms_df = pd.read_parquet(multiseason_path)
        older_df = ms_df[ms_df["harvest_date"].astype(str) < "2025-09-01"].copy()
        if not older_df.empty:
            from src.evaluation import classify_abundance

            older_df["abundance_class"] = classify_abundance(older_df["yield_pcs_per_h"].to_numpy())
            older_df["is_synthetic_anchor"] = False
            older_df["sample_weight"] = 1.0
            extra_seasons_count = int(len(older_df))
            train_real = pd.concat([older_df, train_real], ignore_index=True)

    train_real["is_synthetic_anchor"] = False
    train_real["sample_weight"] = 1.0

    forest_df = pd.read_parquet(PROCESSED_DIR / "forest_features.parquet")
    anchors_df = build_offseason_and_drought_anchors(forest_df, random_seed=42)

    train_combined = pd.concat([train_real, anchors_df], ignore_index=True)
    y_train_reg = train_combined["yield_pcs_per_h"].to_numpy(dtype=float)
    y_train_cls = train_combined["abundance_class"].astype(str).to_numpy()
    w_train = train_combined["sample_weight"].to_numpy(dtype=float)

    reg_v2 = build_v2_regression_pipeline()
    reg_v2.fit(train_combined, y_train_reg, model__sample_weight=w_train)

    cls_mult_map = {"BRAK": 1.45, "SREDNIO": 0.72, "WYSYP": 1.85}
    w_train_cls = w_train * np.array([cls_mult_map.get(c, 1.0) for c in y_train_cls], dtype=float)
    clf_v2 = build_v2_classification_pipeline()
    clf_v2.fit(train_combined, y_train_cls, model__sample_weight=w_train_cls)

    # Ewaluacja na odłożonym zbiorze testowym Out-of-Time (N = 127, 2025-10-13 .. 2025-11-02)
    y_test_true = test_real["yield_pcs_per_h"].to_numpy(dtype=float)
    y_test_cls_true = test_real["abundance_class"].astype(str).to_numpy()

    preds_v2_test = np.clip(reg_v2.predict(test_real), a_min=0.0, a_max=None)
    cls_v2_test = clf_v2.predict(test_real)

    v2_reg_metrics = compute_regression_metrics(y_test_true, preds_v2_test)
    v2_cls_metrics = compute_classification_metrics(y_test_cls_true, cls_v2_test)

    # Porównanie 1:1 z dotychczasowym v1 na tym samym zbiorze testowym
    reg_v1 = joblib.load(MODELS_DIR / "rf_yield_pipeline.joblib")
    preds_v1_test = np.clip(reg_v1.predict(test_real[RAW_INPUT_FEATURES]), a_min=0.0, a_max=None)
    v1_reg_metrics = compute_regression_metrics(y_test_true, preds_v1_test)

    # Test zachowania w zimie, suszy i wrażliwości na opad (monotoniczność)
    sample_base = test_real.iloc[[0]].copy()
    dry_row = sample_base.copy()
    dry_row["precip_lag_7d_mm"] = 1.0
    dry_row["precip_lag_14d_mm"] = 3.0
    dry_row["precip_lag_21d_mm"] = 6.0
    dry_row["soil_moisture_0_7cm_m3m3"] = 0.11

    wet_row = sample_base.copy()
    wet_row["precip_lag_7d_mm"] = 28.0
    wet_row["precip_lag_14d_mm"] = 58.0
    wet_row["precip_lag_21d_mm"] = 88.0
    wet_row["soil_moisture_0_7cm_m3m3"] = 0.35

    winter_row = anchors_df[anchors_df["yield_pcs_per_h"] == 0.0].iloc[[0]].copy()

    y_dry = float(np.clip(reg_v2.predict(dry_row)[0], 0.0, None))
    y_wet = float(np.clip(reg_v2.predict(wet_row)[0], 0.0, None))
    y_winter = float(np.clip(reg_v2.predict(winter_row)[0], 0.0, None))

    if y_wet < y_dry:
        raise AssertionError(f"Naruszenie monotoniczności opadowej: mokro ({y_wet}) < sucho ({y_dry})!")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg_v2, MODEL_V2_REG_PATH)
    joblib.dump(clf_v2, MODEL_V2_CLF_PATH)

    metadata = {
        "model_version": MODEL_V2_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "architecture": "V2DomainFeatureProcessor + TransformedTargetRegressor(log1p, HistGradientBoostingRegressor(monotonic_cst))",
        "train_real_observations": int(len(train_real)),
        "extra_historical_seasons_observations": extra_seasons_count,
        "offseason_and_drought_anchors_count": int(len(anchors_df)),
        "heldout_test_observations": int(len(test_real)),
        "features_and_monotonic_constraints": [
            {"feature": f_name, "monotonic_cst": cst} for f_name, cst in V2_FEATURE_SPECS
        ],
        "removed_spurious_features": ["wind_speed_mean_7d_kmh"],
        "county_prior_smoothing": 22.0,
        "heldout_test_comparison_2025_10_13_to_11_02": {
            "v2_regression_metrics": v2_reg_metrics,
            "v1_regression_metrics": v1_reg_metrics,
            "v2_classification_metrics": v2_cls_metrics,
        },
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
    v1_m = meta["heldout_test_comparison_2025_10_13_to_11_02"]["v1_regression_metrics"]
    san = meta["sanity_and_monotonicity_checks"]
    print(f"Wytrenowano i zapisano Model v2.0 ({meta['model_version']})!")
    print(
        f"  Test OoT (N={meta['heldout_test_observations']}):\n"
        f"    v2 MAE = {v2_m['mae_pcs_per_h']} szt./h | RMSE = {v2_m['rmse_pcs_per_h']} | Spearman = {v2_m['spearman_rho']}\n"
        f"    v1 MAE = {v1_m['mae_pcs_per_h']} szt./h | RMSE = {v1_m['rmse_pcs_per_h']} | Spearman = {v1_m['spearman_rho']}"
    )
    print(
        f"  Test fizyki pogody (bez zewnętrznego mnożnika!):\n"
        f"    Jesień sucho -> {san['autumn_dry_scenario_pcs_per_h']} szt./h | "
        f"Jesień mokro -> {san['autumn_wet_scenario_pcs_per_h']} szt./h | "
        f"Zima/mróz -> {san['winter_frost_scenario_pcs_per_h']} szt./h"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
