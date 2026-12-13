"""Data loading, cleaning, auditing, CO2e conversion, and geopolitical bloc utilities."""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from .config import (
    ALL_ZERO_AREAS,
    BLOC_MAP,
    BLOC_MEMBERS,
    EXPECTED_RAW_COLUMNS,
    EXPECTED_RAW_SHAPE,
    GWP,
    PREDECESSOR_AREAS,
    PRIMARY_GWP,
    PROCESSED_DIR,
    RAW_PATH,
)

ELEMENT_TO_GAS = {
    "Emissions (CH4)": "CH4",
    "Emissions (CO2)": "CO2",
    "Emissions (N2O)": "N2O",
}


class AuditLogger:
    """Tracks row and column counts after every data-changing step."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def reset(self) -> None:
        self.records.clear()

    def log_step(
        self,
        df_before: Optional[pd.DataFrame],
        df_after: pd.DataFrame,
        step: str,
        reason: str,
        verbose: bool = True,
    ) -> pd.DataFrame:
        rows_before = len(df_before) if df_before is not None else len(df_after)
        cols_before = df_before.shape[1] if df_before is not None else df_after.shape[1]
        rows_after, cols_after = df_after.shape
        delta_rows = rows_after - rows_before
        record = {
            "step": step,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "delta_rows": delta_rows,
            "cols_before": cols_before,
            "cols_after": cols_after,
            "reason": reason,
        }
        self.records.append(record)
        if verbose:
            print(
                f"[AUDIT] {step}: rows {rows_before:,} -> {rows_after:,} "
                f"(delta={delta_rows:+,}) | cols {cols_before} -> {cols_after} | {reason}"
            )
        return df_after

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)


_DEFAULT_LOGGER = AuditLogger()


def reset_audit() -> None:
    """Clear the default module-level audit trail."""
    _DEFAULT_LOGGER.reset()


def log_step(
    df_before: Optional[pd.DataFrame],
    df_after: pd.DataFrame,
    step: str,
    reason: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """Record a transformation step in the default audit trail and print a summary."""
    return _DEFAULT_LOGGER.log_step(df_before, df_after, step, reason, verbose=verbose)


def audit_table() -> pd.DataFrame:
    """Return the accumulated audit log as a DataFrame."""
    return _DEFAULT_LOGGER.to_dataframe()


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw FAOSTAT CSV and assert expected schema and dimensions."""
    df = pd.read_csv(path)
    assert df.shape == EXPECTED_RAW_SHAPE, f"Expected {EXPECTED_RAW_SHAPE}, got {df.shape}"
    assert list(df.columns) == EXPECTED_RAW_COLUMNS, f"Unexpected columns: {list(df.columns)}"
    return df


def clean_long(
    df: pd.DataFrame,
    logger: Optional[AuditLogger] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Apply global cleaning decisions C1-C4 to produce a tidy long table."""
    log = logger or _DEFAULT_LOGGER

    # C1: Drop 9 constant metadata columns
    constant_cols = [
        "Domain Code", "Domain", "Item Code", "Item",
        "Source Code", "Source", "Unit", "Flag", "Flag Description",
    ]
    for col in constant_cols:
        assert df[col].nunique(dropna=False) == 1, f"Column {col} is not constant!"
    df1 = df.drop(columns=constant_cols).copy()
    log.log_step(df, df1, "C1_drop_constant_cols", "Drop 9 zero-variance metadata columns", verbose=verbose)

    # C2: Drop 100%-missing Note column
    assert df1["Note"].isna().all(), "Expected Note to be 100% NaN"
    df2 = df1.drop(columns=["Note"]).copy()
    log.log_step(df1, df2, "C2_drop_note", "Drop 100%-missing Note column", verbose=verbose)

    # C3: Drop redundant code columns (Year Code == Year, Element Code 1-to-1 with Element)
    assert (df2["Year Code"] == df2["Year"]).all(), "Year Code differs from Year"
    df3 = df2.drop(columns=["Year Code", "Element Code"]).copy()
    df3 = df3.rename(columns={
        "Area Code (M49)": "m49",
        "Area": "area",
        "Element": "gas",
        "Year": "year",
        "Value": "value_kt",
    })
    df3["gas"] = df3["gas"].map(ELEMENT_TO_GAS)
    assert df3["gas"].isna().sum() == 0, "Unmapped Element values found"
    log.log_step(df2, df3, "C3_drop_redundant_codes", "Drop Year Code & Element Code; standardize names", verbose=verbose)

    # C4: Drop aggregate China (M49=159) to eliminate exact double counting with its 4 sub-entities
    df4 = df3[df3["area"] != "China"].copy()
    assert len(df4) == 22120, f"Expected 22120 rows after dropping China, got {len(df4)}"
    log.log_step(
        df3, df4, "C4_drop_china_aggregate",
        "Remove aggregate 'China' (M49=159); keep mainland/HK/Macao/Taiwan to prevent double counting",
        verbose=verbose,
    )
    return df4.reset_index(drop=True)


def to_wide(
    long_df: pd.DataFrame,
    logger: Optional[AuditLogger] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Pivot long table to (m49, area, year) wide format and apply decision C5."""
    log = logger or _DEFAULT_LOGGER
    assert not long_df.duplicated(subset=["area", "year", "gas"]).any(), "Duplicate (area, year, gas) keys!"

    wide = long_df.pivot(index=["m49", "area", "year"], columns="gas", values="value_kt").reset_index()
    wide.columns.name = None
    wide = wide[["m49", "area", "year", "CH4", "CO2", "N2O"]].sort_values(["area", "year"]).reset_index(drop=True)
    log.log_step(long_df, wide, "Pivot_to_wide", "Reshape to (m49, area, year) with columns CH4, CO2, N2O", verbose=verbose)

    # C5: Holy See has 0.0 for CO2 and N2O in all 32 years and structurally absent CH4 -> fill with 0.0
    missing_mask = wide[["CH4", "CO2", "N2O"]].isna().any(axis=1)
    assert set(wide.loc[missing_mask, "area"].unique()) == {"Holy See"}, "Unexpected missing gas rows outside Holy See"
    wide_clean = wide.copy()
    wide_clean["CH4"] = wide_clean["CH4"].fillna(0.0)
    assert wide_clean[["CH4", "CO2", "N2O"]].isna().sum().sum() == 0, "Remaining NaNs in gas columns"
    log.log_step(
        wide, wide_clean, "C5_fill_holy_see_ch4",
        "Set Holy See's 32 structurally absent CH4 cells to 0.0 (CO2 and N2O are 0.0 in all years)",
        verbose=verbose,
    )
    return wide_clean


def add_co2e(wide_df: pd.DataFrame, primary: str = PRIMARY_GWP) -> pd.DataFrame:
    """Compute CO2e columns under AR6_100, AR5_100, AR6_20 plus primary gas shares."""
    out = wide_df.copy()
    for name, weights in GWP.items():
        out[f"CO2e_{name}"] = (
            weights["CO2"] * out["CO2"]
            + weights["CH4"] * out["CH4"]
            + weights["N2O"] * out["N2O"]
        )

    pw = GWP[primary]
    out["CO2e"] = out[f"CO2e_{primary}"]
    out["CH4e"] = pw["CH4"] * out["CH4"]
    out["N2Oe"] = pw["N2O"] * out["N2O"]
    out["nonCO2e"] = out["CH4e"] + out["N2Oe"]

    denom = out["CO2e"].replace(0.0, np.nan)
    out["s_CO2"] = out["CO2"] / denom
    out["s_CH4"] = out["CH4e"] / denom
    out["s_N2O"] = out["N2Oe"] / denom
    return out


def check_no_overlap(wide_df: pd.DataFrame) -> None:
    """Verify no geopolitical bloc has both predecessor and successor observations in the same year."""
    for bloc, members in BLOC_MEMBERS.items():
        sub = wide_df[wide_df["area"].isin(members)]
        if sub.empty:
            continue
        preds = sub[sub["area"].isin(PREDECESSOR_AREAS)]
        succs = sub[~sub["area"].isin(PREDECESSOR_AREAS)]
        overlap_years = set(preds["year"]).intersection(set(succs["year"]))
        # Yugoslavia has Yugoslav SFR (1990-91) -> Serbia and Montenegro (1992-2005) + others (1992-2021)
        # Serbia and Montenegro is also a predecessor to Serbia + Montenegro (2006-2021), which is non-overlapping with S&M
        if bloc == "Former Yugoslavia":
            ysfr = set(sub[sub["area"] == "Yugoslav SFR"]["year"])
            others = set(sub[sub["area"] != "Yugoslav SFR"]["year"])
            assert not ysfr.intersection(others), f"Overlap in Yugoslav SFR: {ysfr.intersection(others)}"
            sm = set(sub[sub["area"] == "Serbia and Montenegro"]["year"])
            sr_mn = set(sub[sub["area"].isin(["Serbia", "Montenegro"])]["year"])
            assert not sm.intersection(sr_mn), f"Overlap in Serbia & Montenegro: {sm.intersection(sr_mn)}"
        else:
            assert not overlap_years, f"Temporal overlap inside {bloc}: {overlap_years}"


def build_area_meta(wide_df: pd.DataFrame) -> pd.DataFrame:
    """Create area-level metadata table (status, bloc, baseline CO2e, scale tier, 1990s dominant gas)."""
    rows = []
    for area, grp in wide_df.groupby("area"):
        grp = grp.sort_values("year")
        first_y = int(grp["year"].min())
        last_y = int(grp["year"].max())
        n_y = int(len(grp))
        total_co2e = float(grp["CO2e"].sum())
        all_zero = (total_co2e == 0.0) or (area in ALL_ZERO_AREAS)
        any_zero_co2e = bool((grp["CO2e"] == 0.0).any())

        if all_zero:
            status = "all_zero"
        elif n_y == 32:
            status = "continuous"
        elif area in PREDECESSOR_AREAS:
            status = "predecessor"
        else:
            status = "successor"

        if first_y <= 1990:
            base_win = grp[grp["year"] <= 1994]
        else:
            base_win = grp.iloc[:3]

        baseline_co2e = float(base_win["CO2e"].mean())
        co2_m = float(base_win["CO2"].mean())
        ch4e_m = float(base_win["CH4e"].mean())
        n2oe_m = float(base_win["N2Oe"].mean())
        if baseline_co2e == 0.0:
            dom_gas = "Zero"
        else:
            dom_gas = max({"CO2": co2_m, "CH4": ch4e_m, "N2O": n2oe_m}, key=lambda k: {"CO2": co2_m, "CH4": ch4e_m, "N2O": n2oe_m}[k])

        rows.append({
            "m49": int(grp["m49"].iloc[0]),
            "area": area,
            "first_year": first_y,
            "last_year": last_y,
            "n_years": n_y,
            "status": status,
            "bloc": BLOC_MAP.get(area, area),
            "all_zero": all_zero,
            "any_zero_co2e": any_zero_co2e,
            "baseline_CO2e": baseline_co2e,
            "dom_gas_1990s": dom_gas,
        })

    meta = pd.DataFrame(rows).sort_values("area").reset_index(drop=True)

    # Quartile scale tiers computed strictly on continuous non-zero areas
    cont_nz = meta[(meta["status"] == "continuous") & (meta["baseline_CO2e"] > 0)]["baseline_CO2e"]
    q25, q50, q75 = cont_nz.quantile([0.25, 0.50, 0.75]).to_list()

    def _tier(val: float, is_zero: bool) -> str:
        if is_zero or val <= 0:
            return "Zero"
        if val <= q25:
            return "Q1 Small"
        if val <= q50:
            return "Q2 Medium"
        if val <= q75:
            return "Q3 Large"
        return "Q4 Mega"

    meta["scale_tier"] = [_tier(v, z) for v, z in zip(meta["baseline_CO2e"], meta["all_zero"])]
    return meta


def reconstruct_blocs(
    wide_df: pd.DataFrame,
    logger: Optional[AuditLogger] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Aggregate historical/successor entities into 1990-boundary geopolitical blocs."""
    check_no_overlap(wide_df)
    log = logger or _DEFAULT_LOGGER

    tmp = wide_df.copy()
    tmp["bloc"] = tmp["area"].map(BLOC_MAP).fillna(tmp["area"])
    blocs = (
        tmp.groupby(["bloc", "year"], as_index=False)[["CH4", "CO2", "N2O"]]
        .sum()
        .rename(columns={"bloc": "area"})
    )
    blocs = add_co2e(blocs)

    # Conservation check: yearly global sums must match exactly across all gases
    g_raw = wide_df.groupby("year")[["CH4", "CO2", "N2O"]].sum()
    g_bloc = blocs.groupby("year")[["CH4", "CO2", "N2O"]].sum()
    assert np.allclose(g_raw.values, g_bloc.values, rtol=1e-10, atol=1e-8), "Global sum conservation failed!"

    log.log_step(
        wide_df, blocs, "Reconstruct_1990_blocs",
        "Collapse 41 predecessor/successor entities into 7 1990-boundary blocs (global totals conserved)",
        verbose=verbose,
    )
    return blocs


def save_processed(
    long_df: pd.DataFrame,
    wide_df: pd.DataFrame,
    blocs_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    out_dir: Path = PROCESSED_DIR,
) -> None:
    """Persist processed panels, metadata, and audit trail to CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(out_dir / "panel_long.csv", index=False)
    wide_df.to_csv(out_dir / "panel_wide.csv", index=False)
    blocs_df.to_csv(out_dir / "panel_blocs.csv", index=False)
    meta_df.to_csv(out_dir / "area_meta.csv", index=False)
    audit_df.to_csv(out_dir / "audit_log.csv", index=False)


def load_processed(in_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Load all processed CSV artifacts produced by Notebook 01."""
    return {
        "long": pd.read_csv(in_dir / "panel_long.csv"),
        "wide": pd.read_csv(in_dir / "panel_wide.csv"),
        "blocs": pd.read_csv(in_dir / "panel_blocs.csv"),
        "meta": pd.read_csv(in_dir / "area_meta.csv"),
        "audit": pd.read_csv(in_dir / "audit_log.csv"),
    }
