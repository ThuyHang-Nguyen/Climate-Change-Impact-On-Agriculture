"""Non-parametric trend tests, bootstrap CIs, concentration metrics, and effect sizes."""

from typing import Callable, Iterable, Optional
import numpy as np
from scipy import stats

from .config import RANDOM_STATE


def theil_sen(y: Iterable[float], x: Optional[Iterable[float]] = None) -> dict[str, float]:
    """Compute Theil-Sen robust linear slope with 95% confidence interval."""
    y_arr = np.asarray(list(y), dtype=float)
    x_arr = np.arange(len(y_arr), dtype=float) if x is None else np.asarray(list(x), dtype=float)
    res = stats.theilslopes(y_arr, x_arr, alpha=0.95)
    return {
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "ci_low": float(res.low_slope),
        "ci_high": float(res.high_slope),
    }


def mann_kendall(y: Iterable[float], x: Optional[Iterable[float]] = None) -> dict[str, float]:
    """Compute Kendall's tau trend statistic (caveat: unadjusted for serial autocorrelation)."""
    y_arr = np.asarray(list(y), dtype=float)
    x_arr = np.arange(len(y_arr), dtype=float) if x is None else np.asarray(list(x), dtype=float)
    tau, p_val = stats.kendalltau(x_arr, y_arr)
    return {"tau": float(tau), "p_value": float(p_val)}


def array_bootstrap_ci(
    values: Iterable[float],
    stat_fn: Callable[[np.ndarray], float] = np.median,
    B: int = 5000,
    seed: int = RANDOM_STATE,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Fast vectorized percentile bootstrap CI for 1D cross-country arrays."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    point = float(stat_fn(arr))
    n = len(arr)
    if n < 2:
        return point, point, point

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    samples = arr[idx]
    if stat_fn is np.median:
        boot = np.median(samples, axis=1)
    elif stat_fn is np.mean:
        boot = np.mean(samples, axis=1)
    else:
        boot = np.array([stat_fn(row) for row in samples])
    return point, float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def gini(x: Iterable[float]) -> float:
    """Compute the Gini coefficient of non-negative emissions."""
    arr = np.sort(np.asarray(list(x), dtype=float))
    arr = arr[arr >= 0]
    n = len(arr)
    if n == 0 or arr.sum() == 0:
        return float("nan")
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * arr) / (n * np.sum(arr))) - (n + 1) / n)


def hhi(x: Iterable[float]) -> float:
    """Herfindahl-Hirschman Index (sum of squared shares in [0, 1])."""
    arr = np.asarray(list(x), dtype=float)
    arr = arr[arr >= 0]
    tot = arr.sum()
    if tot <= 0:
        return float("nan")
    shares = arr / tot
    return float(np.sum(shares ** 2))


def effective_n(x: Iterable[float]) -> float:
    """Effective number of equal-sized emitters (1 / HHI)."""
    h = hhi(x)
    return float(1.0 / h) if h and not np.isnan(h) else float("nan")


def topk_share(x: Iterable[float], k: int) -> float:
    """Fraction of total emissions held by the top k emitters."""
    arr = np.sort(np.asarray(list(x), dtype=float))[::-1]
    tot = arr.sum()
    if tot <= 0:
        return float("nan")
    return float(arr[:k].sum() / tot)


def rank_biserial_paired(diff: Iterable[float]) -> float:
    """Matched-pairs rank-biserial correlation from non-zero signed differences."""
    d = np.asarray(list(diff), dtype=float)
    d = d[(~np.isnan(d)) & (d != 0.0)]
    n = len(d)
    if n == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    w_plus = np.sum(ranks[d > 0])
    w_minus = np.sum(ranks[d < 0])
    return float((w_plus - w_minus) / (w_plus + w_minus))


def holm_bonferroni(pvals: Iterable[float]) -> np.ndarray:
    """Apply Holm-Bonferroni step-down multiple-testing p-value adjustment."""
    p = np.asarray(list(pvals), dtype=float)
    m = len(p)
    order = np.argsort(p)
    sorted_p = p[order]
    adj_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for i, val in enumerate(sorted_p):
        cand = min(1.0, (m - i) * val)
        running_max = max(running_max, cand)
        adj_sorted[i] = running_max
    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted
    return adj
