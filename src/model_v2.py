"""
Moduł przestrojonego wielosezonowego modelu uczenia maszynowego `Model v2.0` (`hgb_multiseason_v2.1`)
zaprojektowanego pod całoroczną symulację pogodową `Dziś .. +7 dni` oraz scoring 638 konkretnych
kompleksów leśnych (Leśnictw BDL PGL LP, z wyłączeniem miast i pól).

Główne filary `Model v2.0` (przeuczonego na 4 pełnych sezonach `2022–2025`, `N = 3685` raportów z GPS):
1. Mediana warunkowa w przestrzeni logarytmicznej: `log1p(yield_pcs_per_h)` + `HistGradientBoostingRegressor(loss="absolute_error")`.
   Dzięki monotonicznej niezmienniczości kwantyli `expm1(Median(log1p(Y) | X)) == Median(Y | X)` predykcja
   jest całkowicie wolna od obciążenia Jensena (`E[log1p(Y)]`), odporna na skrajne zgłoszenia `100+ szt./h`
   i modeluje multiplikatywną interakcję pogoda × gleba × siedlisko leśne.
2. Fizyczne i mikologiczne więzy monotoniczne (`monotonic_cst`):
   - opady opóźnione (`8–14d`, `15–21d`, `21d`), liczba dni deszczowych `14d`, wilgotność gleby (`1d` i średnia `14d`)
     oraz lesistość krajobrazowo-kompleksowa mają więz `+1`,
   - opad bieżący `1–7d` pozostaje swobodny (`0`), ponieważ wysyp owocników następuje 8–21 dni po opadzie
     (a nie w trakcie ulewnego, zimnego frontu),
   - liczba nocy z przymrozkiem ma więz `-1`,
   - temperatury gleby (`1d`, `7d`), powietrza (`14d`, nocne) oraz profil drzewostanu BDL (`sosna`, `dąb/buk`,
     `świerk`, `wiek`, `wysokość n.p.m.`) są nieliniowe (`0`).
3. Empiryczne modele ML występowania 5 głównych gatunków (`models/species_pipeline_v2.joblib`, `HistGradientBoostingClassifier`
   wytrenowane na >3000 rzeczywistych koszykach z lat 2022–2025), łączone gładko z regułami siedliskowo-fenologicznymi.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR
from src.evaluation import classify_abundance

MODEL_V2_VERSION: str = "hgb_multiseason_v2.1"
MODEL_V2_REG_PATH: Path = MODELS_DIR / "yield_pipeline_v2.joblib"
MODEL_V2_CLF_PATH: Path = MODELS_DIR / "abundance_pipeline_v2.joblib"
MODEL_V2_SPECIES_PATH: Path = MODELS_DIR / "species_pipeline_v2.joblib"
MODEL_V2_META_PATH: Path = MODELS_DIR / "model_v2_metadata.json"

# Uporządkowana lista 24 cech wchodzących do HistGradientBoostingRegressor wraz z więzami monotonicznymi:
# +1 = niemalejąca względem cechy, -1 = nierosnąca, 0 = dowolna zależność nieliniowa (optimum termiczne / siedlisko)
V2_FEATURE_SPECS: list[tuple[str, int]] = [
    ("precip_lag_21d_mm", 1),
    ("precip_slice_15_21d_mm", 1),
    ("precip_slice_8_14d_mm", 1),
    ("precip_lag_7d_mm", 0),
    ("rainy_days_lag_14d_count", 1),
    ("forest_x_precip_21d", 1),
    ("soil_moisture_0_7cm_m3m3", 1),
    ("soil_moisture_mean_14d_m3m3", 1),
    ("frost_nights_lag_7d_count", -1),
    ("soil_temperature_0_7cm_c", 0),
    ("soil_temp_mean_7d_c", 0),
    ("temp_mean_14d_c", 0),
    ("temp_min_night_c", 0),
    ("temp_min_lag_3d_c", 0),
    ("forest_cover_pct", 1),
    ("pine_share_pct", 0),
    ("oak_beech_share_pct", 0),
    ("spruce_share_pct", 0),
    ("mean_stand_age_years", 0),
    ("moisture_code_num", 0),
    ("grid_elevation_m", 0),
    ("county_hist_mean_reg", 1),
    ("county_hist_wysyp_reg", 1),
    ("is_weekend", 0),
]

V2_ENGINEERED_FEATURES: list[str] = [name for name, _ in V2_FEATURE_SPECS]
V2_MONOTONIC_CST: list[int] = [cst for _, cst in V2_FEATURE_SPECS]

V2_SPECIES_FEATURES: list[str] = [
    "day_of_year_sin",
    "day_of_year_cos",
    "soil_temperature_0_7cm_c",
    "soil_temp_mean_7d_c",
    "temp_mean_14d_c",
    "temp_min_lag_3d_c",
    "soil_moisture_0_7cm_m3m3",
    "soil_moisture_mean_14d_m3m3",
    "precip_lag_7d_mm",
    "precip_slice_8_14d_mm",
    "precip_lag_21d_mm",
    "forest_cover_pct",
    "pine_share_pct",
    "oak_beech_share_pct",
    "spruce_share_pct",
    "mean_stand_age_years",
    "moisture_code_num",
    "grid_elevation_m",
]

SPECIES_TARGET_COLUMN_MAP: dict[str, str] = {
    "podgrzybek_brunatny": "has_podgrzybek",
    "borowik_szlachetny": "has_borowik",
    "kurka": "has_kurka",
    "maslak_zwyczajny": "has_maslak",
    "kania": "has_kania",
}

_MOISTURE_TO_NUM: dict[str, float] = {
    "suche": 0.0,
    "swieze": 1.0,
    "wilgotne": 2.0,
    "bagienne": 1.5,
}


class V2DomainFeatureProcessor(BaseEstimator, TransformerMixin):
    """
    Transformator cech dla `Model v2.0`:
    - regularyzowany geometryczny prior powiatu (`smoothing=16.0`, z uwzględnieniem wag sezonowych),
    - okna różnicowe opadów (`8–14d` oraz `15–21d`) i interakcja `forest_x_precip_21d`,
    - bezpieczne uzupełnianie okien wielodniowych gleby/temperatury przy pojedynczych wierszach inferencyjnych,
    - zachowanie `np.nan` dla brakujących danych BDL (natywna obsługa braków w `HistGradientBoosting`).
    """

    def __init__(self, smoothing: float = 16.0) -> None:
        self.smoothing = smoothing

    @staticmethod
    def _to_df(X: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if "is_demo" in df.columns and df["is_demo"].fillna(False).astype(bool).any():
            raise ValueError("Naruszenie kontraktu: wykryto rekordy is_demo=True na wejściu Model v2.0!")
        if "area_id" not in df.columns and "region_id" in df.columns:
            df["area_id"] = df["region_id"]
        elif "area_id" not in df.columns:
            df["area_id"] = "__UNKNOWN__"
        df["area_id"] = (
            df["area_id"]
            .fillna("__UNKNOWN__")
            .astype(str)
            .str.strip()
            .apply(lambda s: s.zfill(4) if s.isdigit() and len(s) <= 4 else s)
        )
        return df

    def fit(self, X: pd.DataFrame | list[dict[str, Any]], y: Any = None) -> V2DomainFeatureProcessor:
        df = self._to_df(X)
        self.global_mean_: float = 12.5
        self.global_wysyp_rate_: float = 0.28
        self.county_mean_reg_: dict[str, float] = {}
        self.county_wysyp_reg_: dict[str, float] = {}

        if y is not None:
            y_arr = np.asarray(y)
            if np.issubdtype(y_arr.dtype, np.number):
                y_num = np.minimum(np.maximum(y_arr.astype(float), 0.0), 70.0)
                y_cls = np.asarray(classify_abundance(y_arr.astype(float)), dtype=str)
            else:
                y_cls = y_arr.astype(str)
                mid = {"BRAK": 2.0, "SREDNIO": 12.0, "WYSYP": 30.0}
                y_num = np.array([mid.get(str(v), 12.0) for v in y_cls], dtype=float)

            real_mask = (
                ~df["is_synthetic_anchor"].fillna(False).astype(bool).to_numpy()
                if "is_synthetic_anchor" in df.columns
                else np.ones(len(df), dtype=bool)
            )
            if not np.any(real_mask):
                real_mask = np.ones(len(df), dtype=bool)

            sw_all = (
                pd.to_numeric(df["sample_weight"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
                if "sample_weight" in df.columns
                else np.ones(len(df), dtype=float)
            )
            y_real = y_num[real_mask]
            y_cls_real = y_cls[real_mask]
            w_real = np.maximum(sw_all[real_mask], 1e-4)

            ly_real = np.log1p(y_real)
            g_log_mean = float(np.average(ly_real, weights=w_real))
            self.global_mean_ = float(np.expm1(g_log_mean))
            self.global_wysyp_rate_ = float(np.average((y_cls_real == "WYSYP").astype(float), weights=w_real))

            grp_df = pd.DataFrame(
                {
                    "area_id": df.loc[real_mask, "area_id"].astype(str).to_numpy(),
                    "ly": ly_real,
                    "is_wysyp": (y_cls_real == "WYSYP").astype(float),
                    "sw": w_real,
                }
            )
            for aid, grp in grp_df.groupby("area_id"):
                if aid == "__UNKNOWN__":
                    continue
                n_eff = float(grp["sw"].sum())
                wt = n_eff / (n_eff + float(self.smoothing))
                c_geom = float(np.expm1(np.average(grp["ly"], weights=grp["sw"])))
                c_wys = float(np.average(grp["is_wysyp"], weights=grp["sw"]))
                self.county_mean_reg_[aid] = wt * c_geom + (1.0 - wt) * self.global_mean_
                self.county_wysyp_reg_[aid] = wt * c_wys + (1.0 - wt) * self.global_wysyp_rate_

        return self

    def transform(self, X: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
        df = self._to_df(X)

        num_raw_cols = [
            "precip_lag_7d_mm",
            "precip_lag_14d_mm",
            "precip_lag_21d_mm",
            "rainy_days_lag_14d_count",
            "soil_moisture_0_7cm_m3m3",
            "soil_moisture_mean_14d_m3m3",
            "frost_nights_lag_7d_count",
            "soil_temperature_0_7cm_c",
            "soil_temp_mean_7d_c",
            "temp_mean_14d_c",
            "temp_min_night_c",
            "temp_min_lag_3d_c",
            "forest_cover_pct",
            "pine_share_pct",
            "oak_beech_share_pct",
            "spruce_share_pct",
            "mean_stand_age_years",
            "grid_elevation_m",
        ]
        for col in num_raw_cols:
            if col not in df.columns:
                df[col] = np.nan
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Bezpieczne uzupełnienie okien średnich 7d/14d, gdy wywołujący przekazał tylko pomiar z doby odcięcia
        df["soil_moisture_mean_14d_m3m3"] = df["soil_moisture_mean_14d_m3m3"].fillna(df["soil_moisture_0_7cm_m3m3"])
        df["soil_temp_mean_7d_c"] = df["soil_temp_mean_7d_c"].fillna(df["soil_temperature_0_7cm_c"])
        df["temp_mean_14d_c"] = df["temp_mean_14d_c"].fillna(df["soil_temp_mean_7d_c"])
        df["rainy_days_lag_14d_count"] = df["rainy_days_lag_14d_count"].fillna(
            (df["precip_lag_14d_mm"] / 4.5).clip(lower=0.0, upper=14.0)
        )

        if "is_weekend" not in df.columns:
            df["is_weekend"] = 0.0
        else:
            df["is_weekend"] = (
                df["is_weekend"]
                .map(
                    lambda v: 0.0
                    if v is None or pd.isna(v)
                    else (1.0 if bool(v) and str(v).lower() not in {"false", "0"} else 0.0)
                )
                .astype(float)
            )

        if "dominant_moisture_type" in df.columns:
            df["moisture_code_num"] = df["dominant_moisture_type"].map(
                lambda v: np.nan
                if v is None or pd.isna(v)
                else _MOISTURE_TO_NUM.get(str(v).strip().lower(), np.nan)
            )
        else:
            df["moisture_code_num"] = np.nan

        df["precip_slice_8_14d_mm"] = df["precip_lag_14d_mm"] - df["precip_lag_7d_mm"]
        df["precip_slice_15_21d_mm"] = df["precip_lag_21d_mm"] - df["precip_lag_14d_mm"]
        df["forest_x_precip_21d"] = (df["forest_cover_pct"] * df["precip_lag_21d_mm"]) / 100.0
        df["county_hist_mean_reg"] = (
            df["area_id"].astype(str).map(self.county_mean_reg_).fillna(self.global_mean_).astype(float)
        )
        df["county_hist_wysyp_reg"] = (
            df["area_id"].astype(str).map(self.county_wysyp_reg_).fillna(self.global_wysyp_rate_).astype(float)
        )

        return df[V2_ENGINEERED_FEATURES].astype(float)


def _log1p_winsorized_target(y: Any) -> np.ndarray:
    y_clipped = np.clip(np.asarray(y, dtype=float), a_min=0.0, a_max=75.0)
    return np.log1p(y_clipped)


def _expm1_nonnegative_target(y_log: Any) -> np.ndarray:
    return np.maximum(np.expm1(np.asarray(y_log, dtype=float)), 0.0)


def build_v2_regression_pipeline(
    smoothing: float = 16.0,
    max_iter: int = 160,
    learning_rate: float = 0.035,
    max_depth: int = 5,
    min_samples_leaf: int = 22,
    l2_regularization: float = 3.0,
    random_state: int = 42,
) -> Pipeline:
    """
    Buduje wielosezonowy potok regresyjny `Model v2.0`:
    `V2DomainFeatureProcessor` -> `TransformedTargetRegressor(log1p/expm1, HistGradientBoostingRegressor(loss='absolute_error'))`.
    """
    hgb = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        monotonic_cst=V2_MONOTONIC_CST,
        random_state=random_state,
    )
    ttr = TransformedTargetRegressor(
        regressor=hgb,
        func=_log1p_winsorized_target,
        inverse_func=_expm1_nonnegative_target,
        check_inverse=False,
    )
    return Pipeline(
        steps=[
            ("domain_fe", V2DomainFeatureProcessor(smoothing=smoothing)),
            ("model", ttr),
        ]
    )


def build_v2_classification_pipeline(
    smoothing: float = 18.0,
    max_iter: int = 130,
    learning_rate: float = 0.04,
    max_depth: int = 4,
    min_samples_leaf: int = 20,
    l2_regularization: float = 3.0,
    random_state: int = 42,
) -> Pipeline:
    """Buduje pomocniczy potok klasyfikacyjny `Model v2.0` (`BRAK / SREDNIO / WYSYP`)."""
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        random_state=random_state,
    )
    return Pipeline(
        steps=[
            ("domain_fe", V2DomainFeatureProcessor(smoothing=smoothing)),
            ("model", clf),
        ]
    )


def prepare_species_feature_frame(df_in: pd.DataFrame) -> pd.DataFrame:
    """Buduje ujednoliconą ramkę 18 cech wejściowych dla klasyfikatorów gatunkowych `species_pipeline_v2`."""
    df = df_in.copy()
    for c in [
        "day_of_year_sin",
        "day_of_year_cos",
        "soil_temperature_0_7cm_c",
        "soil_temp_mean_7d_c",
        "temp_mean_14d_c",
        "temp_min_lag_3d_c",
        "temp_min_night_c",
        "soil_moisture_0_7cm_m3m3",
        "soil_moisture_mean_14d_m3m3",
        "precip_lag_7d_mm",
        "precip_lag_14d_mm",
        "precip_lag_21d_mm",
        "forest_cover_pct",
        "pine_share_pct",
        "oak_beech_share_pct",
        "spruce_share_pct",
        "mean_stand_age_years",
        "grid_elevation_m",
    ]:
        if c not in df.columns:
            df[c] = np.nan
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    missing_doy = df["day_of_year_sin"].isna() | df["day_of_year_cos"].isna()
    if missing_doy.any():
        date_col = next(
            (c for c in ("target_date", "harvest_date", "observation_date", "date") if c in df.columns),
            None,
        )
        if date_col is not None:
            sins: list[float] = []
            coss: list[float] = []
            for idx_r, row in df.iterrows():
                if not missing_doy.loc[idx_r]:
                    sins.append(float(row["day_of_year_sin"]))
                    coss.append(float(row["day_of_year_cos"]))
                else:
                    d_raw = str(row.get(date_col) or "")
                    try:
                        doy = date.fromisoformat(d_raw[:10]).timetuple().tm_yday
                        ang = 2.0 * math.pi * float(doy) / 365.25
                        sins.append(math.sin(ang))
                        coss.append(math.cos(ang))
                    except Exception:
                        sins.append(0.0)
                        coss.append(0.0)
            df["day_of_year_sin"] = sins
            df["day_of_year_cos"] = coss

    df["soil_temp_mean_7d_c"] = df["soil_temp_mean_7d_c"].fillna(df["soil_temperature_0_7cm_c"])
    df["temp_mean_14d_c"] = df["temp_mean_14d_c"].fillna(df["soil_temp_mean_7d_c"])
    df["temp_min_lag_3d_c"] = df["temp_min_lag_3d_c"].fillna(df["temp_min_night_c"])
    df["soil_moisture_mean_14d_m3m3"] = df["soil_moisture_mean_14d_m3m3"].fillna(df["soil_moisture_0_7cm_m3m3"])
    df["precip_lag_14d_mm"] = df["precip_lag_14d_mm"].fillna(df["precip_lag_7d_mm"] * 1.8)
    df["precip_lag_21d_mm"] = df["precip_lag_21d_mm"].fillna(df["precip_lag_14d_mm"] * 1.45)
    df["precip_slice_8_14d_mm"] = df["precip_lag_14d_mm"] - df["precip_lag_7d_mm"]

    if "elevation_m" in df.columns:
        df["grid_elevation_m"] = df["grid_elevation_m"].fillna(pd.to_numeric(df["elevation_m"], errors="coerce"))

    if "dominant_moisture_type" in df.columns:
        df["moisture_code_num"] = df["dominant_moisture_type"].map(
            lambda v: np.nan
            if v is None or pd.isna(v)
            else _MOISTURE_TO_NUM.get(str(v).strip().lower(), np.nan)
        )
    else:
        df["moisture_code_num"] = np.nan

    return df[V2_SPECIES_FEATURES].astype(float)


def fit_v2_species_models(
    multiseason_train_df: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Trenuje zestaw 5 empirycznych klasyfikatorów ML (`HistGradientBoostingClassifier`)
    przewidujących prawdopodobieństwo obecności każdego gatunku w koszyku na bazie
    pory roku, temperatury i wilgotności gleby, opadów, składu drzewostanu BDL i wysokości n.p.m.
    """
    pos_df = multiseason_train_df[
        (pd.to_numeric(multiseason_train_df["yield_pcs_per_h"], errors="coerce") > 0.0)
        & (~multiseason_train_df.get("is_synthetic_anchor", pd.Series(False, index=multiseason_train_df.index)).fillna(False).astype(bool))
    ].copy()

    X_sp = prepare_species_feature_frame(pos_df)
    models: dict[str, HistGradientBoostingClassifier] = {}
    base_rates: dict[str, float] = {}
    positive_counts: dict[str, int] = {}

    for sp_key, target_col in SPECIES_TARGET_COLUMN_MAP.items():
        if target_col not in pos_df.columns:
            continue
        y_bin = pos_df[target_col].fillna(False).astype(int).to_numpy()
        if len(np.unique(y_bin)) < 2:
            continue
        clf = HistGradientBoostingClassifier(
            max_iter=95,
            learning_rate=0.04,
            max_depth=3,
            min_samples_leaf=25,
            l2_regularization=4.0,
            random_state=random_state,
        )
        clf.fit(X_sp, y_bin)
        models[sp_key] = clf
        base_rates[sp_key] = round(float(np.mean(y_bin)), 4)
        positive_counts[sp_key] = int(np.sum(y_bin))

    return {
        "version": MODEL_V2_VERSION,
        "feature_names": V2_SPECIES_FEATURES,
        "models": models,
        "base_rates": base_rates,
        "positive_counts": positive_counts,
        "trained_on_positive_baskets": int(len(pos_df)),
    }


@lru_cache(maxsize=2)
def load_v2_species_bundle(path_str: str | None = None) -> dict[str, Any] | None:
    path = Path(path_str) if path_str else MODEL_V2_SPECIES_PATH
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


def clear_v2_caches() -> None:
    """Czyści cache wczytanych modeli gatunkowych po przetrenowaniu w tym samym procesie."""
    load_v2_species_bundle.cache_clear()


def build_offseason_and_drought_anchors(
    forest_df: pd.DataFrame,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generuje fizycznie uzasadnione rekordy kotwiczące tło pozasezonowe i suszowe do treningu `Model v2.0`
    (wyłącznie jako uzupełnienie zbioru treningowego, nigdy nie trafiają do zbioru testowego!):
    - spoczynek zimowy (styczeń–marzec, grudzień; zamarznięta/zimna gleba <= 1.2°C, przymrozki) -> `0.0 szt./h`,
    - ekstremalna susza letnia (lipiec–sierpień; opad 21d <= 2 mm, wilg. gleby < 0.09) -> `0.3 szt./h`.
    """
    rng = np.random.default_rng(random_seed)
    anchors: list[dict[str, Any]] = []

    winter_dates = ["2025-01-15", "2025-02-12", "2025-03-08", "2025-12-10", "2025-12-22"]
    drought_dates = ["2025-07-20", "2025-08-05"]

    def _doy_trig(d_str: str) -> tuple[float, float, int]:
        dt = date.fromisoformat(d_str)
        doy = dt.timetuple().tm_yday
        ang = 2.0 * math.pi * float(doy) / 365.25
        return math.sin(ang), math.cos(ang), int(dt.weekday() in (5, 6))

    sampled_counties = forest_df.sample(n=min(18, len(forest_df)), random_state=random_seed)

    for _, f_row in sampled_counties.iterrows():
        aid = str(f_row["region_id"]).zfill(4)
        common_f = {
            "area_id": aid,
            "region_id": aid,
            "forest_cover_pct": f_row.get("forest_cover_pct"),
            "pine_share_pct": f_row.get("pine_share_pct"),
            "oak_beech_share_pct": f_row.get("oak_beech_share_pct"),
            "spruce_share_pct": f_row.get("spruce_share_pct"),
            "mean_stand_age_years": f_row.get("mean_stand_age_years"),
            "dominant_moisture_type": f_row.get("dominant_moisture_type"),
            "grid_elevation_m": 240.0,
            "is_synthetic_anchor": True,
            "is_demo": False,
        }

        for wd in rng.choice(winter_dates, size=2, replace=False):
            s_sin, s_cos, wknd = _doy_trig(str(wd))
            p7 = float(rng.uniform(2.0, 14.0))
            p14 = p7 + float(rng.uniform(3.0, 16.0))
            p21 = p14 + float(rng.uniform(4.0, 18.0))
            sm = round(float(rng.uniform(0.24, 0.36)), 3)
            frost_cnt = int(rng.integers(5, 8))
            st = round(float(rng.uniform(-2.5, 1.2)), 2)
            tmin1 = round(float(rng.uniform(-8.0, -2.5)), 1)
            tmin3 = round(float(rng.uniform(-10.0, -3.5)), 1)
            anchors.append(
                {
                    **common_f,
                    "target_date": str(wd),
                    "harvest_date": str(wd),
                    "precip_lag_7d_mm": round(p7, 1),
                    "precip_lag_14d_mm": round(p14, 1),
                    "precip_lag_21d_mm": round(p21, 1),
                    "soil_moisture_0_7cm_m3m3": sm,
                    "soil_moisture_mean_14d_m3m3": sm,
                    "frost_nights_lag_7d_count": frost_cnt,
                    "soil_temperature_0_7cm_c": st,
                    "soil_temp_mean_7d_c": st,
                    "temp_min_night_c": tmin1,
                    "temp_min_lag_3d_c": tmin3,
                    "day_of_year_sin": s_sin,
                    "day_of_year_cos": s_cos,
                    "is_weekend": wknd,
                    "yield_pcs_per_h": 0.0,
                    "abundance_class": "BRAK",
                    "sample_weight": 0.45,
                }
            )

        for dd in rng.choice(drought_dates, size=1, replace=False):
            s_sin, s_cos, wknd = _doy_trig(str(dd))
            p14_d = round(float(rng.uniform(0.0, 1.0)), 1)
            p21_d = round(float(rng.uniform(0.0, 2.0)), 1)
            sm_d = round(float(rng.uniform(0.05, 0.09)), 3)
            st_d = round(float(rng.uniform(22.5, 26.5)), 2)
            anchors.append(
                {
                    **common_f,
                    "target_date": str(dd),
                    "harvest_date": str(dd),
                    "precip_lag_7d_mm": 0.0,
                    "precip_lag_14d_mm": p14_d,
                    "precip_lag_21d_mm": p21_d,
                    "soil_moisture_0_7cm_m3m3": sm_d,
                    "soil_moisture_mean_14d_m3m3": sm_d,
                    "frost_nights_lag_7d_count": 0,
                    "soil_temperature_0_7cm_c": st_d,
                    "soil_temp_mean_7d_c": st_d,
                    "temp_min_night_c": 16.5,
                    "temp_min_lag_3d_c": 15.5,
                    "day_of_year_sin": s_sin,
                    "day_of_year_cos": s_cos,
                    "is_weekend": wknd,
                    "yield_pcs_per_h": 0.3,
                    "abundance_class": "BRAK",
                    "sample_weight": 0.40,
                }
            )

    return pd.DataFrame(anchors)


# Kalendarz fenologiczny (miesiąc 1..12 -> aktywność względna gatunku w sezonie [0.02..1.18])
_SPECIES_MONTHLY_PHENOLOGY: dict[str, dict[int, float]] = {
    "podgrzybek_brunatny": {
        1: 0.02, 2: 0.02, 3: 0.02, 4: 0.04, 5: 0.18,
        6: 0.45, 7: 0.62, 8: 0.85, 9: 1.12, 10: 1.18, 11: 0.90, 12: 0.06,
    },
    "borowik_szlachetny": {
        1: 0.02, 2: 0.02, 3: 0.02, 4: 0.05, 5: 0.35,
        6: 0.88, 7: 0.92, 8: 0.95, 9: 1.15, 10: 1.05, 11: 0.45, 12: 0.03,
    },
    "kurka": {
        1: 0.02, 2: 0.02, 3: 0.02, 4: 0.06, 5: 0.38,
        6: 0.98, 7: 1.18, 8: 1.15, 9: 0.95, 10: 0.68, 11: 0.30, 12: 0.03,
    },
    "maslak_zwyczajny": {
        1: 0.02, 2: 0.02, 3: 0.02, 4: 0.08, 5: 0.55,
        6: 0.88, 7: 0.92, 8: 1.02, 9: 1.12, 10: 1.00, 11: 0.52, 12: 0.03,
    },
    "kania": {
        1: 0.02, 2: 0.02, 3: 0.02, 4: 0.05, 5: 0.25,
        6: 0.62, 7: 0.85, 8: 1.08, 9: 1.15, 10: 1.02, 11: 0.48, 12: 0.03,
    },
}


def compute_v2_species_multiplier(
    species_filter: str,
    target_date_str: str | None,
    forest_cover_pct: float | None,
    pine_share_pct: float | None,
    oak_beech_share_pct: float | None,
    spruce_share_pct: float | None,
    mean_stand_age_years: float | None,
    dominant_moisture_type: str | None = None,
    elevation_m: float | None = None,
    soil_temp_c: float | None = None,
    precip_7d_mm: float | None = None,
    ml_species_prob: float | None = None,
) -> tuple[float, str]:
    """
    Hybrydowy (ML + fenologia siedliskowa BDL) mnożnik gatunkowy `Model v2.0`:
    łączy wyuczone z lat 2022–2025 prawdopodobieństwo obecności gatunku w koszyku (`species_pipeline_v2`)
    ze składem drzewostanu BDL, wysokością n.p.m., porą roku i temperaturą gleby.
    """
    from src.model_pipeline import compute_species_habitat_multiplier

    sp = (species_filter or "all").strip().lower()
    if sp in {"all", "mieszane", "__null__"}:
        fc_txt = f"{float(forest_cover_pct):.1f}%" if forest_cover_pct is not None and not pd.isna(forest_cover_pct) else "—"
        return 1.0, f"Prognoza ogólna v2 dla wszystkich gatunków leśnych (lesistość: {fc_txt})."

    if sp not in _SPECIES_MONTHLY_PHENOLOGY:
        return 1.0, f"Gatunek '{sp}' poza słownikiem fenologicznym — mnożnik neutralny 1.00x."

    hab_mult, hab_note = compute_species_habitat_multiplier(
        species_filter=sp,
        forest_cover_pct=forest_cover_pct,
        pine_share_pct=pine_share_pct,
        oak_beech_share_pct=oak_beech_share_pct,
        spruce_share_pct=spruce_share_pct,
        mean_stand_age_years=mean_stand_age_years,
    )

    month = 10
    if target_date_str:
        try:
            month = date.fromisoformat(str(target_date_str)[:10]).month
        except Exception:
            month = 10
    pheno_mult = _SPECIES_MONTHLY_PHENOLOGY[sp].get(month, 1.0)

    elev = float(elevation_m) if elevation_m is not None and not pd.isna(elevation_m) else 240.0
    st_val = float(soil_temp_c) if soil_temp_c is not None and not pd.isna(soil_temp_c) else 11.0
    p7 = float(precip_7d_mm) if precip_7d_mm is not None and not pd.isna(precip_7d_mm) else 10.0
    moist = (
        "swieze"
        if dominant_moisture_type is None or pd.isna(dominant_moisture_type)
        else str(dominant_moisture_type).strip().lower()
    )

    micro_bonus = 1.0
    if sp == "borowik_szlachetny" and 350.0 <= elev <= 920.0:
        micro_bonus *= 1.08
    elif sp == "podgrzybek_brunatny" and moist in {"swieze", "wilgotne"} and 6.0 <= st_val <= 14.5:
        micro_bonus *= 1.06
    elif sp == "kurka" and st_val >= 13.0 and elev <= 650.0:
        micro_bonus *= 1.08
    elif sp == "maslak_zwyczajny" and p7 >= 12.0 and st_val >= 10.0:
        micro_bonus *= 1.10
    elif sp == "kania" and elev <= 600.0 and 10.0 <= st_val <= 17.5:
        micro_bonus *= 1.06

    domain_mult = float(np.clip(hab_mult * pheno_mult * micro_bonus, 0.02, 1.45))

    # Dołącz empiryczny sygnał z wielosezonowego klasyfikatora ML (jeśli wytrenowany artefakt jest dostępny)
    sp_bundle = load_v2_species_bundle()
    prob_val = ml_species_prob
    base_rate: float | None = None
    if sp_bundle and sp in sp_bundle.get("models", {}):
        base_rate = float(sp_bundle["base_rates"].get(sp, 0.35))
        if prob_val is None and month in {4, 5, 6, 7, 8, 9, 10, 11}:
            single_row = pd.DataFrame(
                [
                    {
                        "target_date": target_date_str or "2025-10-01",
                        "soil_temperature_0_7cm_c": st_val,
                        "soil_moisture_0_7cm_m3m3": 0.25,
                        "precip_lag_7d_mm": p7,
                        "precip_lag_14d_mm": p7 * 1.85,
                        "precip_lag_21d_mm": p7 * 2.65,
                        "forest_cover_pct": forest_cover_pct,
                        "pine_share_pct": pine_share_pct,
                        "oak_beech_share_pct": oak_beech_share_pct,
                        "spruce_share_pct": spruce_share_pct,
                        "mean_stand_age_years": mean_stand_age_years,
                        "dominant_moisture_type": moist,
                        "grid_elevation_m": elev,
                    }
                ]
            )
            X_one = prepare_species_feature_frame(single_row)
            prob_val = float(sp_bundle["models"][sp].predict_proba(X_one)[0, 1])

    if prob_val is not None and base_rate is not None and base_rate > 0.01 and month in {4, 5, 6, 7, 8, 9, 10, 11}:
        ml_lift = float(np.clip((prob_val / base_rate) ** 0.55, 0.22, 1.42))
        total_mult = float(np.clip(0.55 * domain_mult + 0.45 * (domain_mult * ml_lift), 0.02, 1.48))
        note = (
            f"{hab_note} Fenologia (mies. {month}): {pheno_mult:.2f}x, "
            f"szansa ML w koszyku: {prob_val*100:.0f}% (lift {ml_lift:.2f}x) → łącznie {total_mult:.2f}x."
        )
    else:
        total_mult = domain_mult
        note = f"{hab_note} Fenologia (mies. {month}): {pheno_mult:.2f}x → łącznie {total_mult:.2f}x."

    return round(total_mult, 4), note


def predict_v2_species_probabilities_batch(inputs_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Wektorowo wylicza prawdopodobieństwa obecności 5 gatunków dla całej ramki powiatów lub 638 lasów BDL."""
    sp_bundle = load_v2_species_bundle()
    if inputs_df.empty or not sp_bundle or not sp_bundle.get("models"):
        return {}
    X_sp = prepare_species_feature_frame(inputs_df)
    out_probs: dict[str, np.ndarray] = {}
    for sp_key, clf in sp_bundle["models"].items():
        out_probs[sp_key] = clf.predict_proba(X_sp)[:, 1]
    return out_probs


def load_v2_pipelines(
    reg_path: Path = MODEL_V2_REG_PATH,
    clf_path: Path = MODEL_V2_CLF_PATH,
) -> tuple[Pipeline, Pipeline]:
    """Wczytuje wytrenowane potoki `Model v2.0` z dysku."""
    if not reg_path.exists() or not clf_path.exists():
        raise FileNotFoundError(
            f"Brak artefaktów Model v2.0 ({reg_path}). Uruchom: python scripts/train_model_v2.py"
        )
    return joblib.load(reg_path), joblib.load(clf_path)


def score_dataframe_with_v2(
    inputs_df: pd.DataFrame,
    species_filter: str = "all",
    reg_pipe: Pipeline | None = None,
    clf_pipe: Pipeline | None = None,
) -> list[dict[str, Any]]:
    """Wykonuje wektorowy scoring `Model v2.0` dla tabeli cech powiatów lub konkretnych leśnictw."""
    if inputs_df.empty:
        return []
    if reg_pipe is None or clf_pipe is None:
        reg_pipe, clf_pipe = load_v2_pipelines()

    base_preds = np.clip(reg_pipe.predict(inputs_df), a_min=0.0, a_max=None)
    cls_preds = clf_pipe.predict(inputs_df)
    cls_probs = clf_pipe.predict_proba(inputs_df)
    classes_list = [str(c) for c in clf_pipe.named_steps["model"].classes_]

    sp_norm = (species_filter or "all").strip().lower()
    batch_sp_probs = predict_v2_species_probabilities_batch(inputs_df)
    sel_sp_probs = batch_sp_probs.get(sp_norm)

    out: list[dict[str, Any]] = []
    for i, (_, row) in enumerate(inputs_df.iterrows()):
        base_y = float(base_preds[i])
        t_date = str(row.get("target_date") or row.get("harvest_date") or "")
        el_raw = row.get("elevation_m")
        elev_in = el_raw if (el_raw is not None and not pd.isna(el_raw)) else row.get("grid_elevation_m")
        ml_p = float(sel_sp_probs[i]) if sel_sp_probs is not None else None

        mult, note = compute_v2_species_multiplier(
            species_filter=species_filter,
            target_date_str=t_date,
            forest_cover_pct=row.get("forest_cover_pct"),
            pine_share_pct=row.get("pine_share_pct"),
            oak_beech_share_pct=row.get("oak_beech_share_pct"),
            spruce_share_pct=row.get("spruce_share_pct"),
            mean_stand_age_years=row.get("mean_stand_age_years"),
            dominant_moisture_type=row.get("dominant_moisture_type"),
            elevation_m=elev_in,
            soil_temp_c=row.get("soil_temperature_0_7cm_c"),
            precip_7d_mm=row.get("precip_lag_7d_mm"),
            ml_species_prob=ml_p,
        )
        adj_y = round(max(0.0, base_y * mult), 2)
        prob_map = {
            c_name: round(float(cls_probs[i, ci]), 4)
            for ci, c_name in enumerate(classes_list)
        }
        sp_prob_row = {
            sk: round(float(arr[i]), 4) for sk, arr in batch_sp_probs.items()
        }
        out.append(
            {
                "base_predicted_yield_pcs_per_h": round(base_y, 2),
                "predicted_yield_pcs_per_h": adj_y,
                "species_habitat_multiplier": mult,
                "species_ml_probabilities": sp_prob_row,
                "abundance_class": str(classify_abundance(adj_y)),
                "abundance_class_classifier": str(cls_preds[i]),
                "class_probabilities": prob_map,
                "habitat_match_note": f"[Model ML {MODEL_V2_VERSION}] {note}",
                "model_version": MODEL_V2_VERSION,
            }
        )
    return out
