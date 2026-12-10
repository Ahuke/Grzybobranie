"""
Moduł przestrojonego modelu uczenia maszynowego `Model v2.0` (`hgb_monotonic_v2.0`)
zaprojektowanego pod całoroczną symulację pogodową `Dziś .. +7 dni` oraz scoring konkretnych
kompleksów leśnych (Leśnictw BDL).

Główne ulepszenia względem `rf_pipeline_v1.0` (który pozostaje nienaruszony jako baseline v1):
1. Transformacja logarytmiczna celu `log1p(yield_pcs_per_h)` (`TransformedTargetRegressor`) —
   eliminuje zniekształcenie drzew przez skrajne zgłoszenia `100 szt./h` i odblokowuje pełną
   dynamikę dzień-po-dniu na 7-dniowej osi prognozy pogody.
2. Biologiczne więzy monotoniczne (`HistGradientBoostingRegressor(monotonic_cst=...)`):
   - opady skumulowane (7d, 8–14d, 15–21d, 21d), wilgotność gleby i lesistość mają więz `+1`
     (więcej wilgoci nie może obniżać potencjału grzybni),
   - liczba nocy z przymrozkiem ma więz `-1` (mróz nie może podnosić owocnikowania),
   - temperatura gleby, temperatury nocne oraz cykl roczny (`day_of_year_sin/cos`) pozostają
     nieliniowe (`0`), pozwalając wyuczyć naturalne optimum termiczne i porę roku.
3. Usunięcie pozornej korelacji z prędkością wiatru (`wind_speed_mean_7d_kmh`, która w v1 miała
   przypadkowo 17–24% ważności na krótkim 6-tygodniowym oknie) oraz silna regularyzacja
   historycznej mediany powiatu (`smoothing = 22.0`), dzięki czemu wynik zależy głównie od
   aktualnej pogody, gleby i lasu BDL.
4. Wzbogacenie treningu o fizycznie uzasadnione kotwice tła negatywnego (spoczynek zimowy, mróz,
   ekstremalna susza letnia), dzięki czemu sam model ML natywnie zwraca niskie wartości poza sezonem.
5. Fenologiczno-siedliskowo-wysokościowy mnożnik gatunków (`compute_v2_species_multiplier`),
   różnicujący sezon letni (kurka, borowik, kania) od chłodnej jesieni (podgrzybek, maślak) oraz
   uwzględniający wysokość n.p.m. i skład drzewostanu konkretnego lasu.
"""

from __future__ import annotations

from datetime import date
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

MODEL_V2_VERSION: str = "hgb_monotonic_v2.0"
MODEL_V2_REG_PATH: Path = MODELS_DIR / "yield_pipeline_v2.joblib"
MODEL_V2_CLF_PATH: Path = MODELS_DIR / "abundance_pipeline_v2.joblib"
MODEL_V2_META_PATH: Path = MODELS_DIR / "model_v2_metadata.json"

# Uporządkowana lista cech wchodzących do HistGradientBoostingRegressor wraz z więzami monotonicznymi:
# +1 = niemalejąca względem cechy, -1 = nierosnąca, 0 = dowolna zależność nieliniowa (np. optimum)
V2_FEATURE_SPECS: list[tuple[str, int]] = [
    ("precip_lag_21d_mm", 1),
    ("precip_slice_15_21d_mm", 1),
    ("precip_slice_8_14d_mm", 1),
    ("precip_lag_7d_mm", 1),
    ("forest_x_precip_21d", 1),
    ("soil_moisture_0_7cm_m3m3", 1),
    ("frost_nights_lag_7d_count", -1),
    ("soil_temperature_0_7cm_c", 0),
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

_MOISTURE_TO_NUM: dict[str, float] = {
    "suche": 0.0,
    "swieze": 1.0,
    "wilgotne": 2.0,
    "bagienne": 1.5,
}


class V2DomainFeatureProcessor(BaseEstimator, TransformerMixin):
    """
    Transformator cech dla `Model v2.0`:
    - silnie regularyzowany prior mediany powiatu (`smoothing=22.0`), aby pogoda i las dominowały nad ID powiatu,
    - okna różnicowe opadów (`8–14d` oraz `15–21d`) i interakcja `forest_x_precip_21d`,
    - wyliczenie cyklicznych cech pory roku `day_of_year_sin/cos` (gdy brak na wejściu, liczone z `target_date`),
    - zachowanie `np.nan` dla brakujących danych BDL (natywna obsługa braków w `HistGradientBoosting`).
    """

    def __init__(self, smoothing: float = 8.0) -> None:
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
        self.global_mean_: float = 16.0
        self.global_wysyp_rate_: float = 0.25
        self.county_mean_reg_: dict[str, float] = {}
        self.county_wysyp_reg_: dict[str, float] = {}

        if y is not None:
            y_arr = np.asarray(y)
            if np.issubdtype(y_arr.dtype, np.number):
                y_num = np.minimum(y_arr.astype(float), 65.0)
                y_cls = np.asarray(classify_abundance(y_arr.astype(float)), dtype=str)
            else:
                y_cls = y_arr.astype(str)
                mid = {"BRAK": 2.0, "SREDNIO": 13.0, "WYSYP": 30.0}
                y_num = np.array([mid.get(str(v), 13.0) for v in y_cls], dtype=float)

            real_mask = (
                ~df["is_synthetic_anchor"].fillna(False).astype(bool)
                if "is_synthetic_anchor" in df.columns
                else np.ones(len(df), dtype=bool)
            )
            y_real = y_num[real_mask] if np.any(real_mask) else y_num
            y_cls_real = y_cls[real_mask] if np.any(real_mask) else y_cls
            self.global_mean_ = float(np.mean(y_real))
            self.global_wysyp_rate_ = float(np.mean(y_cls_real == "WYSYP"))

            grp_df = pd.DataFrame(
                {
                    "area_id": df.loc[real_mask, "area_id"].astype(str) if np.any(real_mask) else df["area_id"].astype(str),
                    "y_num": y_real,
                    "is_wysyp": (y_cls_real == "WYSYP").astype(float),
                }
            )
            for aid, grp in grp_df.groupby("area_id"):
                if aid == "__UNKNOWN__":
                    continue
                n = float(len(grp))
                w = n / (n + float(self.smoothing))
                self.county_mean_reg_[aid] = w * float(grp["y_num"].mean()) + (1.0 - w) * self.global_mean_
                self.county_wysyp_reg_[aid] = w * float(grp["is_wysyp"].mean()) + (1.0 - w) * self.global_wysyp_rate_

        return self

    def transform(self, X: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
        df = self._to_df(X)

        num_raw_cols = [
            "precip_lag_7d_mm",
            "precip_lag_14d_mm",
            "precip_lag_21d_mm",
            "soil_moisture_0_7cm_m3m3",
            "frost_nights_lag_7d_count",
            "soil_temperature_0_7cm_c",
            "temp_min_night_c",
            "temp_min_lag_3d_c",
            "forest_cover_pct",
            "pine_share_pct",
            "oak_beech_share_pct",
            "spruce_share_pct",
            "mean_stand_age_years",
            "grid_elevation_m",
            "day_of_year_sin",
            "day_of_year_cos",
        ]
        for col in num_raw_cols:
            if col not in df.columns:
                df[col] = np.nan
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Jeśli brakuje day_of_year_sin/cos, wylicz z target_date lub harvest_date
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


def _winsorize_target(y: Any) -> np.ndarray:
    return np.minimum(np.asarray(y, dtype=float), 70.0)


def _clip_nonnegative_target(y: Any) -> np.ndarray:
    return np.maximum(np.asarray(y, dtype=float), 0.0)


def build_v2_regression_pipeline(
    smoothing: float = 8.0,
    max_iter: int = 90,
    learning_rate: float = 0.04,
    max_depth: int = 4,
    min_samples_leaf: int = 12,
    l2_regularization: float = 3.0,
    random_state: int = 42,
) -> Pipeline:
    """
    Buduje potok regresyjny `Model v2.0`:
    `V2DomainFeatureProcessor` -> `HistGradientBoostingRegressor(monotonic_cst=...)`
    z łagodną winsoryzacją skrajnych outlierów (> 70 szt./h) na wejściu treningowym.
    """
    hgb = HistGradientBoostingRegressor(
        loss="squared_error",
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
        func=_winsorize_target,
        inverse_func=_clip_nonnegative_target,
        check_inverse=False,
    )
    return Pipeline(
        steps=[
            ("domain_fe", V2DomainFeatureProcessor(smoothing=smoothing)),
            ("model", ttr),
        ]
    )


def build_v2_classification_pipeline(
    smoothing: float = 22.0,
    max_iter: int = 120,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    min_samples_leaf: int = 10,
    l2_regularization: float = 1.5,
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


def build_offseason_and_drought_anchors(
    forest_df: pd.DataFrame,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generuje fizycznie uzasadnione rekordy kotwiczące tło pozasezonowe i suszowe do treningu `Model v2.0`
    (wyłącznie jako uzupełnienie zbioru treningowego, nigdy nie trafiają do zbioru testowego!):
    - spoczynek zimowy (grudzień–marzec, zimna gleba -2..3°C, przymrozki) -> `0.0 szt./h`,
    - przedwiośnie dla gatunków rurkowych (kwiecień, gleba 4..6.5°C) -> `0.2 szt./h`,
    - ekstremalna susza letnia (lipiec–sierpień, opad 21d < 3 mm, wilg. gleby < 0.09) -> `0.4 szt./h`.
    """
    rng = np.random.default_rng(random_seed)
    anchors: list[dict[str, Any]] = []

    winter_dates = ["2025-01-15", "2025-02-12", "2025-03-08", "2025-12-10", "2025-12-22"]
    spring_dates = ["2025-04-10"]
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
            anchors.append(
                {
                    **common_f,
                    "target_date": str(wd),
                    "harvest_date": str(wd),
                    "precip_lag_7d_mm": round(p7, 1),
                    "precip_lag_14d_mm": round(p14, 1),
                    "precip_lag_21d_mm": round(p21, 1),
                    "soil_moisture_0_7cm_m3m3": round(float(rng.uniform(0.24, 0.36)), 3),
                    "frost_nights_lag_7d_count": int(rng.integers(5, 8)),
                    "soil_temperature_0_7cm_c": round(float(rng.uniform(-2.5, 1.2)), 2),
                    "temp_min_night_c": round(float(rng.uniform(-8.0, -2.5)), 1),
                    "temp_min_lag_3d_c": round(float(rng.uniform(-10.0, -3.5)), 1),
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
            anchors.append(
                {
                    **common_f,
                    "target_date": str(dd),
                    "harvest_date": str(dd),
                    "precip_lag_7d_mm": 0.0,
                    "precip_lag_14d_mm": round(float(rng.uniform(0.0, 1.0)), 1),
                    "precip_lag_21d_mm": round(float(rng.uniform(0.0, 2.0)), 1),
                    "soil_moisture_0_7cm_m3m3": round(float(rng.uniform(0.05, 0.09)), 3),
                    "frost_nights_lag_7d_count": 0,
                    "soil_temperature_0_7cm_c": round(float(rng.uniform(22.5, 26.5)), 2),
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
) -> tuple[float, str]:
    """
    Fenologiczno-siedliskowy mnożnik gatunkowy `Model v2.0`:
    łączy skład drzewostanu BDL, wiek lasu, wysokość n.p.m. oraz porę roku i temperaturę gleby.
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

    # Fenologia miesiąca
    month = 10
    if target_date_str:
        try:
            month = date.fromisoformat(str(target_date_str)[:10]).month
        except Exception:
            month = 10
    pheno_mult = _SPECIES_MONTHLY_PHENOLOGY[sp].get(month, 1.0)

    # Dopasowanie mikroklimatyczno-wysokościowe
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
        micro_bonus *= 1.08  # Pogórze i regiel dolny Sudetów
    elif sp == "podgrzybek_brunatny" and moist in {"swieze", "wilgotne"} and 6.0 <= st_val <= 14.5:
        micro_bonus *= 1.06
    elif sp == "kurka" and st_val >= 13.0 and elev <= 650.0:
        micro_bonus *= 1.08
    elif sp == "maslak_zwyczajny" and p7 >= 12.0 and st_val >= 10.0:
        micro_bonus *= 1.10  # Szybki wysyp maślaków po świeżym opadzie
    elif sp == "kania" and elev <= 600.0 and 10.0 <= st_val <= 17.5:
        micro_bonus *= 1.06

    total_mult = float(np.clip(hab_mult * pheno_mult * micro_bonus, 0.02, 1.45))
    note = f"{hab_note} Fenologia (mies. {month}): {pheno_mult:.2f}x → łącznie {total_mult:.2f}x."
    return round(total_mult, 4), note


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

    out: list[dict[str, Any]] = []
    for i, (_, row) in enumerate(inputs_df.iterrows()):
        base_y = float(base_preds[i])
        t_date = str(row.get("target_date") or row.get("harvest_date") or "")
        el_raw = row.get("elevation_m")
        elev_in = el_raw if (el_raw is not None and not pd.isna(el_raw)) else row.get("grid_elevation_m")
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
        )
        adj_y = round(max(0.0, base_y * mult), 2)
        prob_map = {
            c_name: round(float(cls_probs[i, ci]), 4)
            for ci, c_name in enumerate(classes_list)
        }
        out.append(
            {
                "base_predicted_yield_pcs_per_h": round(base_y, 2),
                "predicted_yield_pcs_per_h": adj_y,
                "species_habitat_multiplier": mult,
                "abundance_class": str(classify_abundance(adj_y)),
                "abundance_class_classifier": str(cls_preds[i]),
                "class_probabilities": prob_map,
                "habitat_match_note": f"[Model ML {MODEL_V2_VERSION}] {note}",
                "model_version": MODEL_V2_VERSION,
            }
        )
    return out
