"""Causal panel feature engineering, year-based expanding CV, and ML metrics for Q6."""

import numpy as np
import pandas as pd

FEATURE_COLS = [
    "l_CO2e", "l_CO2", "l_CH4", "l_N2O",
    "d1", "d2", "d3", "d5",
    "l_CO2_d3", "l_CH4_d3", "l_N2O_d3",
    "roll_std5", "roll_max_abs5",
    "s_CO2", "s_CH4", "log_ch4_n2o_ratio",
]

DEFAULT_VAL_BLOCKS = [(2009, 2011), (2012, 2014), (2015, 2017)]


def build_forecast_frame(
    wide_df: pd.DataFrame,
    horizon: int = 3,
    min_median_co2e: float = 10.0,
    target_col: str = "CO2e",
) -> pd.DataFrame:
    """Build strictly causal panel dataset for h-year-ahead log-growth forecasting.

    Every feature at row (area, year=t) uses only information available up to time t.
    Requires contiguous annual observations over [t-5, t] and at target year t+horizon.
    """
    df = wide_df.sort_values(["area", "year"]).copy()
    med = df.groupby("area")[target_col].median()
    keep_areas = med[med > min_median_co2e].index
    df = df[df["area"].isin(keep_areas)].copy()

    g = df.groupby("area", sort=False)
    df["l_CO2e"] = np.log1p(df["CO2e"])
    df["l_CO2"] = np.log1p(df["CO2"])
    df["l_CH4"] = np.log1p(df["CH4"])
    df["l_N2O"] = np.log1p(df["N2O"])
    df["l_target"] = np.log1p(df[target_col])

    # Check contiguity of lag years and target year
    df["year_lag5"] = g["year"].shift(5)
    df["year_lead"] = g["year"].shift(-horizon)
    df["target_year"] = df["year"] + horizon
    df["target_lead"] = g["l_target"].shift(-horizon)
    df["level_target"] = g[target_col].shift(-horizon)

    for k in (1, 2, 3, 5):
        df[f"d{k}"] = df["l_CO2e"] - g["l_CO2e"].shift(k)

    for gas in ("CO2", "CH4", "N2O"):
        df[f"l_{gas}_d3"] = df[f"l_{gas}"] - g[f"l_{gas}"].shift(3)

    d1_series = g["l_CO2e"].diff()
    df["roll_std5"] = d1_series.groupby(df["area"]).transform(lambda s: s.rolling(5).std())
    df["roll_max_abs5"] = d1_series.abs().groupby(df["area"]).transform(lambda s: s.rolling(5).max())

    denom = df["CO2e"].replace(0.0, np.nan)
    df["s_CO2"] = df["CO2"] / denom
    df["s_CH4"] = df["CH4e"] / denom
    df["log_ch4_n2o_ratio"] = np.log((df["CH4e"] + 1e-3) / (df["N2Oe"] + 1e-3))

    # Enforce strict temporal contiguity and complete target/features
    valid = (
        (df["year_lag5"] == df["year"] - 5)
        & (df["year_lead"] == df["target_year"])
    )
    out = df.loc[valid].copy()
    out["y"] = out["target_lead"] - out["l_target"]
    out["level_t"] = out[target_col]
    out["dom_gas_t"] = np.where(out["s_CO2"] > 0.5, "CO2-dominated", "Non-CO2-dominated")

    keep_cols = (
        ["m49", "area", "year", "target_year", "level_t", "level_target", "l_target", "dom_gas_t", "y"]
        + FEATURE_COLS
    )
    out = out[keep_cols].dropna(subset=FEATURE_COLS + ["y"]).reset_index(drop=True)
    return out


def year_folds(
    df_train: pd.DataFrame,
    val_blocks: list[tuple[int, int]] = DEFAULT_VAL_BLOCKS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate expanding-window CV folds strictly partitioned by target_year."""
    folds = []
    ty = df_train["target_year"].to_numpy()
    for val_start, val_end in val_blocks:
        tr_idx = np.where(ty < val_start)[0]
        va_idx = np.where((ty >= val_start) & (ty <= val_end))[0]
        if len(tr_idx) > 0 and len(va_idx) > 0:
            folds.append((tr_idx, va_idx))
    return folds


def wape(y_true_level: np.ndarray, y_pred_level: np.ndarray) -> float:
    """Weighted Absolute Percentage Error on original kt emission scale."""
    yt = np.asarray(y_true_level, dtype=float)
    yp = np.asarray(y_pred_level, dtype=float)
    return float(np.sum(np.abs(yt - yp)) / np.sum(np.abs(yt)))


def skill_score(mae_model: float, mae_baseline: float) -> float:
    """Relative MAE improvement over baseline (positive = beats baseline)."""
    return float(1.0 - (mae_model / mae_baseline))
