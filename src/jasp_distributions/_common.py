"""Shared QML unwrapping, D11 decoding, GoF tests, Hessian/delta-method SEs, and VL6 charts."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import stats

import jasp
import jasp_graphs as jg
from jasp_graphs import histogram_bin_edges
from jasp_stats import (
    r_quantile,
    shapiro_francia as shapiro_francia_test,
    shapiro_wilk_safe as shapiro_wilk_test,
)


# ── QML Envelope & Option Coercion ───────────────────────────────────────────


def unwrap_qml(val: Any) -> Any:
    """Unwrap JASP QML `{value, types}`, `{value, optionKey}`, and `$jaspFloat` wire payloads."""
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return float("inf")
            if tag in ("-inf", "-infinity"):
                return float("-inf")
            if tag == "nan":
                return float("nan")
        if "value" in val and ("types" in val or "optionKey" in val):
            return val["value"]
    return val


def coerce_single_str(val: Any) -> str:
    v = unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, list):
        return str(unwrap_qml(v[0])) if v else ""
    return str(v)


def normalize_ci_level(val: Any) -> Any:
    """Normalize CI / PercentField level in `(0, 1)` (accepting `(1, 100)` percentages from QML)."""
    v = unwrap_qml(val)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and 1.0 < float(v) < 100.0:
        return float(v) / 100.0
    return v


def coerce_int_seed(val: Any, default: int = 1) -> int:
    v = unwrap_qml(val)
    if v is None or isinstance(v, bool):
        return default
    try:
        f = float(v)
        if not math.isfinite(f):
            return default
        return abs(int(round(f)))
    except (TypeError, ValueError):
        return default


# ── Dataset Projection & D11 Label Decoding ──────────────────────────────────


def display_label(data: jasp.Dataset | jasp.DatasetView | None, col: str) -> str:
    """Decode D11 storage tokens using dataset schema metadata with stateless fallback."""
    if not col:
        return ""
    if data is not None and col in data.columns:
        return data.display_name(col)
    return jg.decode_label(col)


def extract_numeric_column(
    data: jasp.Dataset,
    col: str,
) -> tuple[np.ndarray, np.ndarray, str, bool]:
    """Project `col` strictly via `data.select([col])`.

    Returns `(finite_vals, row_ids, display_name, has_nonfinite)`.
    """
    if not col or col not in data.columns:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            display_label(data, col),
            False,
        )
    sub = data.select([col])
    label = sub.display_name(col)
    df = sub.to_polars(include_row_id=True)
    if df.height == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            label,
            False,
        )
    series_raw = df.get_column(col)
    not_null = series_raw.is_not_null().to_numpy()
    series_num = series_raw.cast(pl.Float64, strict=False)
    vals_raw = series_num.to_numpy()
    rids_raw = df.get_column("__row_id").cast(pl.Int64).to_numpy()
    has_inf = bool(np.any(np.isinf(vals_raw[not_null]))) if np.any(not_null) else False
    mask = not_null & np.isfinite(vals_raw)
    return vals_raw[mask].astype(np.float64), rids_raw[mask].astype(np.int64), label, has_inf


def extract_factor_column(
    data: jasp.Dataset,
    col: str,
) -> tuple[np.ndarray, list[str], np.ndarray, str]:
    """Project categorical column preserving declared factor level ordering.

    Returns `(codes_0based, levels, row_ids, display_name)`.
    """
    if not col or col not in data.columns:
        return (
            np.empty(0, dtype=np.int64),
            [],
            np.empty(0, dtype=np.int64),
            display_label(data, col),
        )
    sub = data.select([col])
    label = sub.display_name(col)
    df = sub.to_polars(include_row_id=True)
    if df.height == 0:
        return (
            np.empty(0, dtype=np.int64),
            [],
            np.empty(0, dtype=np.int64),
            label,
        )
    series = df.get_column(col)
    levels = [str(lv) for lv in jasp.factor_levels(series)]
    not_null = series.is_not_null().to_numpy()
    rids = df.get_column("__row_id").cast(pl.Int64).to_numpy()[not_null]
    non_null_vals = series.drop_nulls().cast(pl.Utf8).to_list()
    if not levels:
        seen: list[str] = []
        for v in non_null_vals:
            if v not in seen:
                seen.append(v)
        levels = seen
    lvl_to_idx = {lv: i for i, lv in enumerate(levels)}
    codes = np.array([lvl_to_idx[v] for v in non_null_vals if v in lvl_to_idx], dtype=np.int64)
    return codes, levels, rids, label


# ── Goodness-of-Fit Tests (Exact R `stats` / `goftest` / `nortest` Parity) ──


def _ad_inf(z: float) -> float:
    """Asymptotic Anderson-Darling CDF (Marsaglia & Marsaglia, 2004, `adinf`)."""
    if not math.isfinite(z) or z <= 0.0:
        return 0.0
    if z >= 100.0:
        return 1.0
    if z < 2.0:
        return math.exp(-1.2337141 / z) / math.sqrt(z) * (
            2.00012
            + (0.247105 - (0.0649821 - (0.0347962 - (0.0116720 - 0.00168691 * z) * z) * z) * z) * z
        )
    return math.exp(
        -math.exp(
            1.0776
            - (2.30695 - (0.43424 - (0.082433 - (0.008056 - 0.0003146 * z) * z) * z) * z) * z
        )
    )


def _ad_errfix(n: int, x: float) -> float:
    """Finite-sample Anderson-Darling CDF correction (Marsaglia & Marsaglia, 2004, `errfix`)."""
    c = 0.01265 + 0.1757 / n
    if x >= 0.8:
        return x + (
            -130.2137
            + (745.2337 - (1705.091 - (1950.646 - (1116.360 - 255.7844 * x) * x) * x) * x) * x
        ) / n
    if x < c:
        t = x / c
        t = math.sqrt(max(0.0, t)) * (1.0 - t) * (49.0 * t - 102.0)
        return x + t * (0.0037 / (n * n) + 0.00078 / n + 0.00006) / n
    t = (x - c) / (0.8 - c)
    t = -0.00022633 + (
        6.54034 - (14.6538 - (14.458 - (8.259 - 1.91864 * t) * t) * t) * t
    ) * t
    return x + t * (0.04213 + 0.01365 / n) / n


def ad_stat_from_u(u: np.ndarray) -> float:
    """Compute Anderson-Darling A^2 statistic from uniformized PIT values `u = F(x)`."""
    u_sorted = np.sort(np.asarray(u, dtype=np.float64))
    n = len(u_sorted)
    if n < 1 or not np.all(np.isfinite(u_sorted)):
        return math.nan
    if np.any(u_sorted <= 0.0) or np.any(u_sorted >= 1.0):
        return math.inf
    i = np.arange(1, n + 1, dtype=np.float64)
    s = np.mean((2.0 * i - 1.0) * (np.log(u_sorted) + np.log1p(-u_sorted[::-1])))
    val = float(-n - s)
    return val if math.isfinite(val) else math.inf


def simple_ad_test_from_u(u: np.ndarray) -> tuple[float, float]:
    """Simple-null Anderson-Darling test matching `goftest::ad.test(..., estimated=FALSE)`."""
    u_arr = np.asarray(u, dtype=np.float64)
    n = len(u_arr)
    if n < 2:
        return math.nan, math.nan
    a2 = ad_stat_from_u(u_arr)
    if math.isnan(a2):
        return math.nan, math.nan
    if not math.isfinite(a2):
        return a2, 0.0
    cdf = _ad_errfix(n, _ad_inf(a2))
    return float(a2), float(max(0.0, min(1.0, 1.0 - cdf)))


def cvm_stat_from_u(u: np.ndarray) -> float:
    """Compute Cramér-von Mises W^2 statistic from PIT values `u = F(x)`."""
    u_sorted = np.sort(np.asarray(u, dtype=np.float64))
    n = len(u_sorted)
    if n < 1:
        return math.nan
    grid = (2.0 * np.arange(1, n + 1, dtype=np.float64) - 1.0) / (2.0 * n)
    return float(1.0 / (12.0 * n) + np.sum((u_sorted - grid) ** 2))


def simple_cvm_test_from_u(u: np.ndarray) -> tuple[float, float]:
    """Simple-null Cramér-von Mises test matching `goftest::cvm.test(..., estimated=FALSE)`."""
    u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    if len(u_arr) < 2:
        return math.nan, math.nan
    res = stats.cramervonmises(u_arr, "uniform")
    pval = float(res.pvalue)
    if pval < 2e-10:
        pval = 0.0
    elif 1.0 - pval < 2e-10:
        pval = 1.0
    return float(res.statistic), float(max(0.0, min(1.0, pval)))


def ks_stat_from_u(u: np.ndarray) -> float:
    """Compute two-sided Kolmogorov-Smirnov D statistic from PIT values `u = F(x)`."""
    u_sorted = np.sort(np.asarray(u, dtype=np.float64))
    n = len(u_sorted)
    if n < 1:
        return math.nan
    d_plus = float(np.max(np.arange(1, n + 1, dtype=np.float64) / n - u_sorted))
    d_minus = float(np.max(u_sorted - np.arange(0, n, dtype=np.float64) / n))
    return max(d_plus, d_minus)


def ks_test_from_cdf(x: np.ndarray, cdf_fn: Callable[[np.ndarray], np.ndarray]) -> tuple[float, float]:
    """Two-sided Kolmogorov-Smirnov test matching R `stats::ks.test`."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return math.nan, math.nan
    has_ties = len(np.unique(arr)) < n
    method = "asymp" if (n >= 100 or has_ties) else "exact"
    u = np.clip(np.asarray(cdf_fn(arr), dtype=np.float64), 0.0, 1.0)
    if not np.all(np.isfinite(u)):
        return math.nan, math.nan
    res = stats.kstest(u, "uniform", method=method)
    return float(res.statistic), float(max(0.0, min(1.0, res.pvalue)))


def _braun_split_groups(n: int, seed: int = 1) -> tuple[int, np.ndarray]:
    m = max(1, int(round(math.sqrt(n))))
    rng = np.random.default_rng(seed)
    groups = rng.permutation(np.arange(n, dtype=np.int64) % m)
    return m, groups


def composite_cvm_test(
    x: np.ndarray,
    cdf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int = 1,
) -> tuple[float, float]:
    """Braun (1980) composite Cramér-von Mises test matching `goftest::cvm.test(..., estimated=TRUE)`."""
    u = np.clip(np.asarray(cdf_fn(np.asarray(x, dtype=np.float64)), dtype=np.float64), 0.0, 1.0)
    n = len(u)
    if n < 2 or not np.all(np.isfinite(u)):
        return math.nan, math.nan
    if n <= 4:
        return simple_cvm_test_from_u(u)
    m, groups = _braun_split_groups(n, seed=seed)
    sub_stats: list[float] = []
    sub_pvals: list[float] = []
    for g in range(m):
        ug = u[groups == g]
        if len(ug) < 2:
            continue
        sg, pg = simple_cvm_test_from_u(ug)
        sub_stats.append(sg)
        sub_pvals.append(pg)
    if not sub_stats:
        return simple_cvm_test_from_u(u)
    m_eff = len(sub_stats)
    p_comb = 1.0 - (1.0 - min(sub_pvals)) ** m_eff
    return float(max(sub_stats)), float(max(0.0, min(1.0, p_comb)))


def composite_ad_test(
    x: np.ndarray,
    cdf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int = 1,
) -> tuple[float, float]:
    """Braun (1980) composite Anderson-Darling test matching `goftest::ad.test(..., estimated=TRUE)`."""
    u = np.clip(np.asarray(cdf_fn(np.asarray(x, dtype=np.float64)), dtype=np.float64), 0.0, 1.0)
    n = len(u)
    if n < 2 or not np.all(np.isfinite(u)):
        return math.nan, math.nan
    if n <= 4:
        return simple_ad_test_from_u(u)
    m, groups = _braun_split_groups(n, seed=seed)
    sub_stats: list[float] = []
    sub_pvals: list[float] = []
    for g in range(m):
        ug = u[groups == g]
        if len(ug) < 2:
            continue
        sg, pg = simple_ad_test_from_u(ug)
        sub_stats.append(sg)
        sub_pvals.append(pg)
    if not sub_stats:
        return simple_ad_test_from_u(u)
    m_eff = len(sub_stats)
    p_comb = 1.0 - (1.0 - min(sub_pvals)) ** m_eff
    return float(max(sub_stats)), float(max(0.0, min(1.0, p_comb)))


def lilliefors_test(x: np.ndarray) -> tuple[float, float]:
    """Lilliefors normality test matching R `nortest::lillie.test`."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return math.nan, math.nan
    sd = float(np.std(arr, ddof=1))
    if not math.isfinite(sd) or sd <= 0.0:
        return math.nan, math.nan

    z = np.sort((arr - float(np.mean(arr))) / sd)
    p = stats.norm.cdf(z)
    d_plus = float(np.max(np.arange(1, n + 1, dtype=np.float64) / n - p))
    d_minus = float(np.max(p - np.arange(0, n, dtype=np.float64) / n))
    d_stat = max(d_plus, d_minus)

    if n > 100:
        kd = d_stat * ((n / 100.0) ** 0.49)
        nd = 100.0
    else:
        kd = d_stat
        nd = float(n)

    pval = math.exp(
        -7.01256 * (kd**2) * (nd + 2.78019)
        + 2.99587 * kd * math.sqrt(nd + 2.78019)
        - 0.122119
        + 0.974598 / math.sqrt(nd)
        + 1.67997 / nd
    )
    if pval > 0.1:
        kk = (math.sqrt(n) - 0.01 + 0.85 / math.sqrt(n)) * d_stat
        if kk <= 0.302:
            pval = 1.0
        elif kk <= 0.5:
            pval = (
                2.76773
                - 19.828315 * kk
                + 80.709644 * (kk**2)
                - 138.55152 * (kk**3)
                + 81.218052 * (kk**4)
            )
        elif kk <= 0.9:
            pval = (
                -4.901232
                + 40.662806 * kk
                - 97.490286 * (kk**2)
                + 94.029866 * (kk**3)
                - 32.355711 * (kk**4)
            )
        elif kk <= 1.31:
            pval = (
                6.198765
                - 19.558097 * kk
                + 23.186922 * (kk**2)
                - 12.234627 * (kk**3)
                + 2.423045 * (kk**4)
            )
        else:
            pval = 0.0
    return float(d_stat), float(max(0.0, min(1.0, pval)))


def cvm_norm_test(
    x: np.ndarray,
    *,
    mu_est: float | None = None,
    sd_est: float | None = None,
) -> tuple[float, float]:
    """Cramér-von Mises normality test matching R `nortest::cvm.test` (`n > 7`) and `goftest` (`n <= 7`)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return math.nan, math.nan
    sd = float(np.std(arr, ddof=1))
    if not math.isfinite(sd) or sd <= 0.0:
        return math.nan, math.nan

    if n <= 7:
        loc = mu_est if mu_est is not None else float(np.mean(arr))
        scale = sd_est if (sd_est is not None and math.isfinite(sd_est) and sd_est > 0.0) else sd
        return composite_cvm_test(arr, lambda v: stats.norm.cdf(v, loc=loc, scale=scale))

    z = np.sort((arr - float(np.mean(arr))) / sd)
    p = stats.norm.cdf(z)
    w = 1.0 / (12.0 * n) + float(
        np.sum((p - (2.0 * np.arange(1, n + 1, dtype=np.float64) - 1.0) / (2.0 * n)) ** 2)
    )
    ww = (1.0 + 0.5 / n) * w
    if ww < 0.0275:
        pval = 1.0 - math.exp(-13.953 + 775.5 * ww - 12542.61 * (ww**2))
    elif ww < 0.051:
        pval = 1.0 - math.exp(-5.903 + 179.546 * ww - 1515.29 * (ww**2))
    elif ww < 0.092:
        pval = math.exp(0.886 - 31.62 * ww + 10.897 * (ww**2))
    elif ww < 1.1:
        pval = math.exp(1.111 - 34.242 * ww + 12.832 * (ww**2))
    else:
        pval = 7.37e-10
    return float(w), float(max(0.0, min(1.0, pval)))


def ad_norm_test(
    x: np.ndarray,
    *,
    mu_est: float | None = None,
    sd_est: float | None = None,
) -> tuple[float, float]:
    """Anderson-Darling normality test matching R `nortest::ad.test` (`n > 7`) and `goftest` (`n <= 7`)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return math.nan, math.nan
    sd = float(np.std(arr, ddof=1))
    if not math.isfinite(sd) or sd <= 0.0:
        return math.nan, math.nan

    if n <= 7:
        loc = mu_est if mu_est is not None else float(np.mean(arr))
        scale = sd_est if (sd_est is not None and math.isfinite(sd_est) and sd_est > 0.0) else sd
        return composite_ad_test(arr, lambda v: stats.norm.cdf(v, loc=loc, scale=scale))

    z = np.sort((arr - float(np.mean(arr))) / sd)
    logp1 = stats.norm.logcdf(z)
    logp2 = stats.norm.logsf(z)
    h = (2.0 * np.arange(1, n + 1, dtype=np.float64) - 1.0) * (logp1 + logp2[::-1])
    a2 = -n - float(np.mean(h))
    aa = (1.0 + 0.75 / n + 2.25 / (n**2)) * a2
    if aa < 0.2:
        pval = 1.0 - math.exp(-13.436 + 101.14 * aa - 223.73 * (aa**2))
    elif aa < 0.34:
        pval = 1.0 - math.exp(-8.318 + 42.796 * aa - 59.938 * (aa**2))
    elif aa < 0.6:
        pval = math.exp(0.9177 - 4.279 * aa - 1.38 * (aa**2))
    elif aa < 10.0:
        pval = math.exp(1.2937 - 5.709 * aa + 0.0186 * (aa**2))
    else:
        pval = 3.7e-24
    return float(a2), float(max(0.0, min(1.0, pval)))


def chi_square_discrete_test(
    x: np.ndarray,
    pmf_fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[float, float]:
    """Pearson chi-square goodness-of-fit test matching R `stats::chisq.test(table(x), p=..., rescale.p=TRUE)`."""
    arr = np.asarray(x, dtype=np.float64)
    uniq, counts = np.unique(np.round(arr).astype(np.int64), return_counts=True)
    if len(uniq) < 2:
        return math.nan, math.nan
    probs = np.asarray(pmf_fn(uniq.astype(np.float64)), dtype=np.float64)
    if not np.all(np.isfinite(probs)):
        return math.nan, math.nan
    prob_sum = float(np.sum(probs))
    if not math.isfinite(prob_sum) or prob_sum <= 0.0:
        return math.nan, math.nan
    expected = float(np.sum(counts)) * (probs / prob_sum)
    if np.any(expected <= 0.0):
        return math.nan, math.nan
    res = stats.chisquare(counts.astype(np.float64), f_exp=expected)
    return float(res.statistic), float(max(0.0, min(1.0, res.pvalue)))


# ── Numerical Hessian & Delta-Method Inference ───────────────────────────────


def compute_hessian_vcov(
    nll_fn: Callable[[np.ndarray], float],
    theta_hat: np.ndarray,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
) -> np.ndarray | None:
    """Estimate asymptotic covariance matrix `inv(Hessian(NLL))` via central differences."""
    theta = np.asarray(theta_hat, dtype=np.float64)
    k = len(theta)
    if k == 0:
        return np.zeros((0, 0), dtype=np.float64)

    f0 = float(nll_fn(theta))
    if not math.isfinite(f0):
        return None

    eps = np.zeros(k, dtype=np.float64)
    for i in range(k):
        h = 1e-4 * max(1.0, abs(float(theta[i])))
        if bounds is not None:
            lo, hi = bounds[i]
            if lo is not None and math.isfinite(lo):
                margin = float(theta[i]) - float(lo)
                if margin <= 1e-12:
                    return None
                h = min(h, 0.25 * margin)
            if hi is not None and math.isfinite(hi):
                margin = float(hi) - float(theta[i])
                if margin <= 1e-12:
                    return None
                h = min(h, 0.25 * margin)
        if h <= 1e-14:
            return None
        eps[i] = h

    H = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        ei = np.zeros(k, dtype=np.float64)
        ei[i] = eps[i]
        fp = float(nll_fn(theta + ei))
        fm = float(nll_fn(theta - ei))
        if not (math.isfinite(fp) and math.isfinite(fm)):
            return None
        H[i, i] = (fp - 2.0 * f0 + fm) / (eps[i] ** 2)
        for j in range(i + 1, k):
            ej = np.zeros(k, dtype=np.float64)
            ej[j] = eps[j]
            fpp = float(nll_fn(theta + ei + ej))
            fpm = float(nll_fn(theta + ei - ej))
            fmp = float(nll_fn(theta - ei + ej))
            fmm = float(nll_fn(theta - ei - ej))
            if not (math.isfinite(fpp) and math.isfinite(fpm) and math.isfinite(fmp) and math.isfinite(fmm)):
                return None
            val = (fpp - fpm - fmp + fmm) / (4.0 * eps[i] * eps[j])
            H[i, j] = val
            H[j, i] = val

    if not np.all(np.isfinite(H)):
        return None
    try:
        vcov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(vcov)):
        return None
    if np.any(np.diag(vcov) < 0.0):
        return None
    return vcov


def delta_method_estimate(
    theta: np.ndarray,
    vcov: np.ndarray | None,
    fn: Callable[[np.ndarray], float],
    ci_level: float = 0.95,
) -> tuple[float, float | None, float | None, float | None]:
    """Evaluate `g(theta)` and its delta-method SE & Wald CI `(est, se, lo, hi)`."""
    th = np.asarray(theta, dtype=np.float64)
    est = float(fn(th))
    if vcov is None or not math.isfinite(est) or len(th) == 0:
        return est, None, None, None
    grad = np.zeros(len(th), dtype=np.float64)
    for i in range(len(th)):
        h = 1e-6 * max(1.0, abs(float(th[i])))
        tp = th.copy()
        tm = th.copy()
        tp[i] += h
        tm[i] -= h
        try:
            gp = float(fn(tp))
            gm = float(fn(tm))
            if math.isfinite(gp) and math.isfinite(gm):
                grad[i] = (gp - gm) / (2.0 * h)
            else:
                return est, None, None, None
        except Exception:
            return est, None, None, None
    var = float(grad @ vcov @ grad)
    if not math.isfinite(var) or var < 0.0:
        return est, None, None, None
    se = math.sqrt(var)
    z = float(stats.norm.ppf(0.5 + 0.5 * ci_level))
    return est, se, est - z * se, est + z * se


# ── Theme-Free Vega-Lite v6 Plot Builders ────────────────────────────────────


def _safe_grid(lo: float, hi: float, n: int = 240) -> np.ndarray:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        lo, hi = -3.0, 3.0
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, n)


def build_hist_density_chart(
    values: np.ndarray,
    var_label: str,
    pdf_curves: Sequence[tuple[str, Callable[[np.ndarray], np.ndarray]]],
    *,
    bin_width_type: str = "sturges",
    manual_bins: int = 30,
    show_rug: bool = True,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | alt.Chart:
    """Empirical density histogram (R-parity `pretty()` bins) overlaid with 1+ theoretical PDF curves."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    edges, _ = histogram_bin_edges(arr, bin_width_type=bin_width_type, manual_bins=manual_bins)
    counts, _ = np.histogram(arr, bins=edges)
    widths = np.maximum(np.diff(edges), 1e-12)
    densities = counts / (len(arr) * widths)

    x_lo = float(min(edges[0], np.min(arr)))
    x_hi = float(max(edges[-1], np.max(arr)))
    if x_hi <= x_lo:
        x_lo, x_hi = x_lo - 0.5, x_hi + 0.5

    hist_df = pl.DataFrame(
        {
            "bin_start": edges[:-1].tolist(),
            "bin_end": edges[1:].tolist(),
            "density": densities.tolist(),
            "count": counts.astype(int).tolist(),
        }
    )
    y_title = "Density"
    max_hist = float(np.max(densities)) if len(densities) > 0 else 1.0

    # Evaluate curves on interior grid (nudged slightly inward from boundary singularities)
    span = x_hi - x_lo
    gx = np.linspace(x_lo + 1e-6 * span, x_hi - 1e-6 * span, 260)
    curve_rows: list[dict[str, Any]] = []
    max_curve = 0.0
    y_cap = max(max_hist * 3.5, 1e-6)
    for label, pdf_fn in pdf_curves:
        try:
            gy = np.asarray(pdf_fn(gx), dtype=np.float64)
        except Exception:
            continue
        ok = np.isfinite(gy) & (gy >= 0.0) & (gy <= y_cap * 10.0)
        if not np.any(ok):
            continue
        gy_ok = gy[ok]
        gx_ok = gx[ok]
        finite_cap = float(np.percentile(gy_ok, 99)) if len(gy_ok) > 10 else float(np.max(gy_ok))
        max_curve = max(max_curve, min(float(np.max(gy_ok)), max(max_hist * 2.5, finite_cap * 1.15)))
        for xv, yv in zip(gx_ok.tolist(), gy_ok.tolist()):
            curve_rows.append({"x": float(xv), "y": float(yv), "distribution": label})

    y_top = max(max_hist, max_curve, 1e-6) * 1.12
    x_scale = alt.Scale(domain=[x_lo, x_hi], nice=False)
    y_scale = alt.Scale(domain=[0.0, y_top], nice=False)

    bars = (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.65, strokeWidth=0.6, clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=var_label, scale=x_scale),
            x2="bin_end:Q",
            y=alt.Y("density:Q", title=y_title, scale=y_scale),
            tooltip=[
                alt.Tooltip("bin_start:Q", format=".3f", title="Bin Start"),
                alt.Tooltip("bin_end:Q", format=".3f", title="Bin End"),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("density:Q", format=".4f", title="Density"),
            ],
        )
    )
    layers: list[alt.Chart] = [bars]

    multi = len(pdf_curves) > 1
    if curve_rows:
        curve_df = pl.DataFrame(curve_rows)
        enc: dict[str, Any] = {
            "x": alt.X("x:Q", title=var_label, scale=x_scale),
            "y": alt.Y("y:Q", title=y_title, scale=y_scale),
            "tooltip": [
                alt.Tooltip("distribution:N", title="Distribution"),
                alt.Tooltip("x:Q", format=".3f", title=var_label),
                alt.Tooltip("y:Q", format=".4f", title="Density"),
            ],
        }
        if multi:
            enc["color"] = alt.Color(
                "distribution:N",
                title="Distribution",
                legend=alt.Legend(title="Distribution"),
            )
        layers.append(alt.Chart(curve_df).mark_line(strokeWidth=2.0, clip=True).encode(**enc))

    if show_rug and len(arr) > 0:
        rug_vals = arr if len(arr) <= 2000 else np.random.default_rng(42).choice(arr, size=2000, replace=False)
        rug_df = pl.DataFrame({"x": rug_vals.tolist(), "y": [0.0] * len(rug_vals)})
        layers.append(
            alt.Chart(rug_df)
            .mark_tick(thickness=1.0, size=7, opacity=0.45, clip=True)
            .encode(
                x=alt.X("x:Q", title=var_label, scale=x_scale),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
            )
        )

    chart = alt.layer(*layers).properties(width=width, height=height)
    if multi and curve_rows:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


def build_ecdf_cdf_chart(
    values: np.ndarray,
    var_label: str,
    cdf_curves: Sequence[tuple[str, Callable[[np.ndarray], np.ndarray]]] | None = None,
    *,
    show_rug: bool = True,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | alt.Chart:
    """Empirical step CDF optionally overlaid with 1+ fitted theoretical CDF curves."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    probs = np.arange(1, n + 1, dtype=np.float64) / float(n)
    x_lo = float(arr[0])
    x_hi = float(arr[-1])
    if x_hi <= x_lo:
        x_lo, x_hi = x_lo - 0.5, x_hi + 0.5
    pad = 0.02 * (x_hi - x_lo)
    x_scale = alt.Scale(domain=[x_lo - pad, x_hi + pad], nice=False)
    y_scale = alt.Scale(domain=[0.0, 1.0], nice=False)
    y_title = "Probability P(X ≤ x)"

    has_curves = bool(cdf_curves)
    emp_df = pl.DataFrame(
        {"x": arr.tolist(), "y": probs.tolist(), "series": ["Empirical"] * n}
    )
    emp_enc: dict[str, Any] = {
        "x": alt.X("x:Q", title=var_label, scale=x_scale),
        "y": alt.Y("y:Q", title=y_title, scale=y_scale),
        "tooltip": [
            alt.Tooltip("x:Q", format=".3f", title=var_label),
            alt.Tooltip("y:Q", format=".4f", title="Empirical CDF"),
        ],
    }
    if has_curves:
        emp_enc["color"] = alt.Color("series:N", title="Curve", legend=alt.Legend(title="Curve"))

    layers: list[alt.Chart] = [
        alt.Chart(emp_df)
        .mark_line(interpolate="step-after", strokeWidth=2.0, clip=True)
        .encode(**emp_enc)
    ]

    if cdf_curves:
        gx = np.linspace(x_lo, x_hi, 240)
        fit_rows: list[dict[str, Any]] = []
        for label, cdf_fn in cdf_curves:
            try:
                gy = np.clip(np.asarray(cdf_fn(gx), dtype=np.float64), 0.0, 1.0)
            except Exception:
                continue
            ok = np.isfinite(gy)
            for xv, yv in zip(gx[ok].tolist(), gy[ok].tolist()):
                fit_rows.append({"x": float(xv), "y": float(yv), "series": label})
        if fit_rows:
            fit_df = pl.DataFrame(fit_rows)
            layers.append(
                alt.Chart(fit_df)
                .mark_line(strokeDash=[5, 3], strokeWidth=2.0, clip=True)
                .encode(
                    x=alt.X("x:Q", title=var_label, scale=x_scale),
                    y=alt.Y("y:Q", title=y_title, scale=y_scale),
                    color=alt.Color("series:N", title="Curve", legend=alt.Legend(title="Curve")),
                    tooltip=[
                        alt.Tooltip("series:N", title="Curve"),
                        alt.Tooltip("x:Q", format=".3f", title=var_label),
                        alt.Tooltip("y:Q", format=".4f", title="CDF"),
                    ],
                )
            )

    if show_rug and n > 0:
        rug_vals = arr if n <= 2000 else np.random.default_rng(42).choice(arr, size=2000, replace=False)
        rug_df = pl.DataFrame({"x": rug_vals.tolist(), "y": [0.0] * len(rug_vals)})
        layers.append(
            alt.Chart(rug_df)
            .mark_tick(thickness=1.0, size=7, opacity=0.45, clip=True)
            .encode(
                x=alt.X("x:Q", title=var_label, scale=x_scale),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
            )
        )

    chart = alt.layer(*layers).properties(width=width, height=height)
    if has_curves:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


def build_qq_chart(
    values: np.ndarray,
    row_ids: np.ndarray,
    ppf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    pdf_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ci_level: float | None = None,
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart:
    """Fitted Q-Q plot with `_row_id` selection and optional Fox (2016) CI ribbon."""
    order = np.argsort(values, kind="mergesort")
    sample_sorted = np.asarray(values, dtype=np.float64)[order]
    rids_sorted = np.asarray(row_ids, dtype=np.int64)[order]
    n = len(sample_sorted)
    a = 0.375 if n <= 10 else 0.5
    probs = (np.arange(1, n + 1, dtype=np.float64) - a) / (n + 1.0 - 2.0 * a)
    theo = np.asarray(ppf_fn(probs), dtype=np.float64)

    ok = np.isfinite(theo) & np.isfinite(sample_sorted)
    if not np.any(ok):
        theo = sample_sorted.copy()
        ok = np.ones(n, dtype=bool)
    theo_ok = theo[ok]
    samp_ok = sample_sorted[ok]
    rids_ok = rids_sorted[ok]
    probs_ok = probs[ok]

    x_min, x_max = float(np.min(theo_ok)), float(np.max(theo_ok))
    y_min, y_max = float(np.min(samp_ok)), float(np.max(samp_ok))
    lo = min(x_min, y_min)
    hi = max(x_max, y_max)
    if hi <= lo:
        lo, hi = lo - 1.0, hi + 1.0
    pad_x = 0.05 * max(x_max - x_min, 1e-6)
    pad_y = 0.05 * max(y_max - y_min, 1e-6)
    x_scale = alt.Scale(domain=[x_min - pad_x, x_max + pad_x], nice=False)
    y_scale = alt.Scale(domain=[y_min - pad_y, y_max + pad_y], nice=False)

    layers: list[alt.Chart] = []
    if ci_level is not None and pdf_fn is not None and len(theo_ok) >= 3:
        slope = float(np.polyfit(theo_ok, samp_ok, 1)[0]) if float(np.ptp(theo_ok)) > 0 else 1.0
        z_crit = float(stats.norm.ppf(0.5 + 0.5 * ci_level))
        dens = np.asarray(pdf_fn(theo_ok), dtype=np.float64)
        valid_d = np.isfinite(dens) & (dens > 1e-12)
        if np.any(valid_d):
            se = np.sqrt(probs_ok[valid_d] * (1.0 - probs_ok[valid_d]) / n) * abs(slope) / dens[valid_d]
            span_y = max(y_max - y_min, 1.0)
            lower = np.clip(theo_ok[valid_d] - z_crit * se, y_min - 2.0 * span_y, y_max + 2.0 * span_y)
            upper = np.clip(theo_ok[valid_d] + z_crit * se, y_min - 2.0 * span_y, y_max + 2.0 * span_y)
            band_df = pl.DataFrame(
                {"x": theo_ok[valid_d].tolist(), "lower": lower.tolist(), "upper": upper.tolist()}
            )
            layers.append(
                alt.Chart(band_df)
                .mark_area(opacity=0.22, clip=True)
                .encode(
                    x=alt.X("x:Q", title="Theoretical", scale=x_scale),
                    y=alt.Y("lower:Q", title="Sample", scale=y_scale),
                    y2="upper:Q",
                )
            )

    ref_df = pl.DataFrame({"x": [lo, hi], "y": [lo, hi]})
    layers.append(
        alt.Chart(ref_df)
        .mark_line(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75, clip=True)
        .encode(
            x=alt.X("x:Q", title="Theoretical", scale=x_scale),
            y=alt.Y("y:Q", title="Sample", scale=y_scale),
        )
    )
    pts_df = pl.DataFrame(
        {
            "_row_id": rids_ok.tolist(),
            "theoretical": theo_ok.tolist(),
            "sample": samp_ok.tolist(),
        }
    )
    layers.append(
        alt.Chart(pts_df)
        .mark_circle(size=45, opacity=0.8, clip=True)
        .encode(
            x=alt.X("theoretical:Q", title="Theoretical", scale=x_scale),
            y=alt.Y("sample:Q", title="Sample", scale=y_scale),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("theoretical:Q", format=".3f", title="Theoretical"),
                alt.Tooltip("sample:Q", format=".3f", title="Sample"),
            ],
        )
    )
    return alt.layer(*layers).properties(width=width, height=height)


def build_pp_chart(
    values: np.ndarray,
    row_ids: np.ndarray,
    cdf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    ci_level: float | None = None,
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart:
    """Fitted P-P plot with `_row_id` selection and optional Beta CI ribbon."""
    order = np.argsort(values, kind="mergesort")
    sample_sorted = np.asarray(values, dtype=np.float64)[order]
    rids_sorted = np.asarray(row_ids, dtype=np.int64)[order]
    n = len(sample_sorted)
    a = 0.375 if n <= 10 else 0.5
    emp_p = (np.arange(1, n + 1, dtype=np.float64) - a) / (n + 1.0 - 2.0 * a)
    theo_p = np.sort(np.clip(np.asarray(cdf_fn(sample_sorted), dtype=np.float64), 0.0, 1.0))

    scale01 = alt.Scale(domain=[0.0, 1.0], nice=False)
    layers: list[alt.Chart] = []
    if ci_level is not None and n >= 3:
        alpha = 1.0 - ci_level
        idx = np.arange(1, n + 1, dtype=np.float64)
        lower = np.clip(stats.beta.ppf(alpha / 2.0, idx, n - idx + 1.0), 0.0, 1.0)
        upper = np.clip(stats.beta.ppf(1.0 - alpha / 2.0, idx, n - idx + 1.0), 0.0, 1.0)
        band_df = pl.DataFrame(
            {"y": emp_p.tolist(), "lower": lower.tolist(), "upper": upper.tolist()}
        )
        layers.append(
            alt.Chart(band_df)
            .mark_area(orient="horizontal", opacity=0.22, clip=True)
            .encode(
                x=alt.X("lower:Q", title="Theoretical", scale=scale01),
                x2="upper:Q",
                y=alt.Y("y:Q", title="Sample", scale=scale01),
            )
        )

    ref_df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    layers.append(
        alt.Chart(ref_df)
        .mark_line(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75, clip=True)
        .encode(
            x=alt.X("x:Q", title="Theoretical", scale=scale01),
            y=alt.Y("y:Q", title="Sample", scale=scale01),
        )
    )
    pts_df = pl.DataFrame(
        {
            "_row_id": rids_sorted.tolist(),
            "theoretical": theo_p.tolist(),
            "sample": emp_p.tolist(),
        }
    )
    layers.append(
        alt.Chart(pts_df)
        .mark_circle(size=45, opacity=0.8, clip=True)
        .encode(
            x=alt.X("theoretical:Q", title="Theoretical", scale=scale01),
            y=alt.Y("sample:Q", title="Sample", scale=scale01),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("theoretical:Q", format=".3f", title="Theoretical"),
                alt.Tooltip("sample:Q", format=".3f", title="Sample"),
            ],
        )
    )
    return alt.layer(*layers).properties(width=width, height=height)


def build_empirical_hist_chart(
    values: np.ndarray,
    var_label: str,
    *,
    n_bins: int = 30,
    width: int = 500,
    height: int = 300,
) -> alt.Chart:
    """Empirical relative-frequency histogram for LDGenerateDisplayData."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    edges, _ = histogram_bin_edges(arr, bin_width_type="manual", manual_bins=max(1, n_bins), use_pretty=False)
    counts, _ = np.histogram(arr, bins=edges)
    rel_freq = counts.astype(np.float64) / float(max(n, 1))
    hist_df = pl.DataFrame(
        {
            "bin_start": edges[:-1].tolist(),
            "bin_end": edges[1:].tolist(),
            "rel_freq": rel_freq.tolist(),
            "count": counts.astype(int).tolist(),
        }
    )
    return (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.82, strokeWidth=0.6, clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=var_label),
            x2="bin_end:Q",
            y=alt.Y("rel_freq:Q", title=f"Rel. Freq ({var_label} in bin)"),
            tooltip=[
                alt.Tooltip("bin_start:Q", format=".3f", title="Bin Start"),
                alt.Tooltip("bin_end:Q", format=".3f", title="Bin End"),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("rel_freq:Q", format=".4f", title="Rel. Freq"),
            ],
        )
        .properties(width=width, height=height)
    )


def build_discrete_empirical_bar_chart(
    values: np.ndarray,
    var_label: str,
    *,
    pmf_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    width: int = 500,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Empirical discrete bar chart (relative frequencies), optionally overlaid with fitted PMF points."""
    arr = np.round(np.asarray(values, dtype=np.float64)).astype(np.int64)
    n = len(arr)
    lo_k, hi_k = int(np.min(arr)), int(np.max(arr))
    if hi_k - lo_k <= 200:
        ks = np.arange(lo_k, hi_k + 1, dtype=np.int64)
    else:
        ks = np.unique(arr)
    uniq, cnts = np.unique(arr, return_counts=True)
    cnt_map = dict(zip(uniq.tolist(), cnts.tolist()))
    rel_freqs = [cnt_map.get(int(k), 0) / float(n) for k in ks.tolist()]

    y_title = "Probability Mass" if pmf_fn is not None else f"Rel. Freq ({var_label})"
    df = pl.DataFrame({"k": [int(k) for k in ks.tolist()], "y": rel_freqs})
    bars = (
        alt.Chart(df)
        .mark_bar(opacity=0.75, strokeWidth=0.6, clip=True)
        .encode(
            x=alt.X("k:O", title=var_label),
            y=alt.Y("y:Q", title=y_title, scale=alt.Scale(zero=True)),
            tooltip=[
                alt.Tooltip("k:O", title=var_label),
                alt.Tooltip("y:Q", format=".4f", title="Rel. Freq"),
            ],
        )
    )
    if pmf_fn is None:
        return bars.properties(width=width, height=height)
    pmf_vals = np.clip(np.asarray(pmf_fn(ks.astype(np.float64)), dtype=np.float64), 0.0, 1.0)
    pmf_df = pl.DataFrame({"k": [int(k) for k in ks.tolist()], "pmf": pmf_vals.tolist()})
    pts = (
        alt.Chart(pmf_df)
        .mark_point(filled=True, size=65, clip=True)
        .encode(
            x=alt.X("k:O", title=var_label),
            y=alt.Y("pmf:Q", title=y_title),
            tooltip=[
                alt.Tooltip("k:O", title=var_label),
                alt.Tooltip("pmf:Q", format=".4f", title="Theoretical PMF"),
            ],
        )
    )
    return alt.layer(bars, pts).properties(width=width, height=height)


def build_factor_bar_chart(
    levels: Sequence[str],
    counts: Sequence[int],
    var_label: str,
    *,
    width: int = 460,
    height: int = 300,
) -> alt.Chart:
    """Bar chart for binary/categorical variables (Bernoulli)."""
    total = max(sum(counts), 1)
    df = pl.DataFrame(
        {
            "level": list(levels),
            "count": [int(c) for c in counts],
            "rel_freq": [c / float(total) for c in counts],
        }
    )
    return (
        alt.Chart(df)
        .mark_bar(opacity=0.82, strokeWidth=0.6, clip=True)
        .encode(
            x=alt.X("level:N", sort=list(levels), title=var_label),
            y=alt.Y("rel_freq:Q", title=f"Rel. Freq ({var_label})", scale=alt.Scale(domain=[0.0, 1.0])),
            tooltip=[
                alt.Tooltip("level:N", title=var_label),
                alt.Tooltip("count:Q", title="n"),
                alt.Tooltip("rel_freq:Q", format=".4f", title="Rel. Freq"),
            ],
        )
        .properties(width=width, height=height)
    )


def _highlight_bounds_cont(
    highlight_type: str,
    min_x: float,
    max_x: float,
    hl_min: float,
    hl_max: float,
    lower_max: float,
    upper_min: float,
) -> tuple[float, float]:
    if highlight_type == "minmax":
        return min(hl_min, hl_max), max(hl_min, hl_max)
    if highlight_type == "lower":
        return min_x, lower_max
    return upper_min, max_x


def build_theoretical_pdf_chart(
    pdf_fn: Callable[[np.ndarray], np.ndarray],
    cdf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    min_x: float,
    max_x: float,
    highlight_density: bool = False,
    highlight_probability: bool = False,
    highlight_type: str = "minmax",
    hl_min: float = 0.0,
    hl_max: float = 1.0,
    lower_max: float = 0.0,
    upper_min: float = 0.0,
    width: int = 520,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Theoretical PDF curve with optional probability shading and density point highlights."""
    lo_x = min(float(min_x), float(max_x))
    hi_x = max(float(min_x), float(max_x))
    if hi_x <= lo_x:
        hi_x = lo_x + 1.0
    span = hi_x - lo_x
    xs = np.linspace(lo_x + 1e-6 * span, hi_x - 1e-6 * span, 240)
    ys = np.asarray(pdf_fn(xs), dtype=np.float64)
    ok = np.isfinite(ys) & (ys >= 0.0)
    if not np.any(ok):
        xs_ok = np.array([lo_x, hi_x], dtype=np.float64)
        ys_ok = np.array([0.0, 0.0], dtype=np.float64)
    else:
        xs_ok = xs[ok]
        ys_ok = ys[ok]
    p99 = float(np.percentile(ys_ok, 99)) if len(ys_ok) > 10 else float(np.max(ys_ok))
    max_y = min(float(np.max(ys_ok)), max(p99 * 1.5, 1e-6))
    y_top = max(max_y, 1e-6) * 1.15

    x_scale = alt.Scale(domain=[lo_x, hi_x], nice=False)
    y_scale = alt.Scale(domain=[0.0, y_top], nice=False)
    x_title = "x"
    y_title = "Density"

    curve = (
        alt.Chart(pl.DataFrame({"x": xs_ok.tolist(), "y": ys_ok.tolist()}))
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title="x"),
                alt.Tooltip("y:Q", format=".4f", title=y_title),
            ],
        )
    )
    layers: list[alt.Chart] = []

    h_lo, h_hi = _highlight_bounds_cont(highlight_type, lo_x, hi_x, hl_min, hl_max, lower_max, upper_min)
    if highlight_probability:
        cdf_lo = -math.inf if highlight_type == "lower" else h_lo
        cdf_hi = math.inf if highlight_type == "upper" else h_hi
        c_lo = 0.0 if math.isinf(cdf_lo) and cdf_lo < 0 else float(np.clip(cdf_fn(np.array([cdf_lo]))[0], 0.0, 1.0))
        c_hi = 1.0 if math.isinf(cdf_hi) and cdf_hi > 0 else float(np.clip(cdf_fn(np.array([cdf_hi]))[0], 0.0, 1.0))
        prob_val = max(0.0, min(1.0, c_hi - c_lo))
        shade_lo = max(lo_x, min(hi_x, h_lo))
        shade_hi = max(lo_x, min(hi_x, h_hi))
        if shade_hi > shade_lo:
            s_span = shade_hi - shade_lo
            sx = np.linspace(shade_lo + 1e-6 * s_span, shade_hi - 1e-6 * s_span, 140)
            sy = np.asarray(pdf_fn(sx), dtype=np.float64)
            sok = np.isfinite(sy) & (sy >= 0.0)
            if np.any(sok):
                sx_ok, sy_ok = sx[sok], sy[sok]
                layers.append(
                    alt.Chart(pl.DataFrame({"x": sx_ok.tolist(), "y": sy_ok.tolist()}))
                    .mark_area(opacity=0.35, clip=True)
                    .encode(
                        x=alt.X("x:Q", title=x_title, scale=x_scale),
                        y=alt.Y("y:Q", title=y_title, scale=y_scale),
                    )
                )
                w_sum = float(np.sum(sy_ok))
                x_mid = float(np.sum(sx_ok * sy_ok) / w_sum) if w_sum > 0 else 0.5 * (shade_lo + shade_hi)
                y_at_mid = float(pdf_fn(np.array([x_mid]))[0])
                if not math.isfinite(y_at_mid):
                    y_at_mid = max_y * 0.4
                y_mid = min(max(y_at_mid * 0.4, 0.08 * max_y), 0.9 * y_top)
                layers.append(
                    alt.Chart(pl.DataFrame({"x": [x_mid], "y": [y_mid], "label": [f"P = {prob_val:.3f}"]}))
                    .mark_text(fontSize=12, fontWeight="bold", clip=True)
                    .encode(
                        x=alt.X("x:Q", title=x_title, scale=x_scale),
                        y=alt.Y("y:Q", title=y_title, scale=y_scale),
                        text="label:N",
                    )
                )

    layers.append(curve)

    if highlight_density:
        if highlight_type == "minmax":
            pts_x = [h_lo, h_hi] if h_lo != h_hi else [h_lo]
        elif highlight_type == "lower":
            pts_x = [lower_max]
        else:
            pts_x = [upper_min]
        pts_y = np.asarray(pdf_fn(np.array(pts_x, dtype=np.float64)), dtype=np.float64)
        valid_rows = [
            {
                "x": float(xv),
                "y": float(yv),
                "y0": 0.0,
                "label": f"f({xv:.2f}) = {yv:.3f}",
            }
            for xv, yv in zip(pts_x, pts_y.tolist())
            if math.isfinite(xv) and math.isfinite(yv) and lo_x <= xv <= hi_x
        ]
        if valid_rows:
            pts_df = pl.DataFrame(valid_rows)
            layers.append(
                alt.Chart(pts_df)
                .mark_rule(strokeDash=[4, 3], strokeWidth=1.4, clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_title, scale=x_scale),
                    y=alt.Y("y0:Q", title=y_title, scale=y_scale),
                    y2="y:Q",
                )
            )
            layers.append(
                alt.Chart(pts_df)
                .mark_point(filled=True, size=80, clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_title, scale=x_scale),
                    y=alt.Y("y:Q", title=y_title, scale=y_scale),
                    tooltip=[
                        alt.Tooltip("x:Q", format=".3f", title="x"),
                        alt.Tooltip("y:Q", format=".4f", title="Density"),
                    ],
                )
            )
            layers.append(
                alt.Chart(pts_df)
                .mark_text(dy=-10, fontSize=11, clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_title, scale=x_scale),
                    y=alt.Y("y:Q", title=y_title, scale=y_scale),
                    text="label:N",
                )
            )

    if len(layers) == 1:
        return curve.properties(width=width, height=height)
    return alt.layer(*layers).properties(width=width, height=height)


def build_theoretical_cdf_chart(
    pdf_fn: Callable[[np.ndarray], np.ndarray],
    cdf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    min_x: float,
    max_x: float,
    highlight_density: bool = False,
    highlight_probability: bool = False,
    highlight_type: str = "minmax",
    hl_min: float = 0.0,
    hl_max: float = 1.0,
    lower_max: float = 0.0,
    upper_min: float = 0.0,
    width: int = 520,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Theoretical CDF curve with optional probability/slope highlights."""
    lo_x = min(float(min_x), float(max_x))
    hi_x = max(float(min_x), float(max_x))
    if hi_x <= lo_x:
        hi_x = lo_x + 1.0
    xs = _safe_grid(lo_x, hi_x, 240)
    ys = np.clip(np.asarray(cdf_fn(xs), dtype=np.float64), 0.0, 1.0)
    ok = np.isfinite(ys)
    x_scale = alt.Scale(domain=[lo_x, hi_x], nice=False)
    y_scale = alt.Scale(domain=[0.0, 1.0], nice=False)
    x_title = "x"
    y_title = "Probability P(X ≤ x)"

    curve = (
        alt.Chart(pl.DataFrame({"x": xs[ok].tolist(), "y": ys[ok].tolist()}))
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title="x"),
                alt.Tooltip("y:Q", format=".4f", title=y_title),
            ],
        )
    )
    layers: list[alt.Chart] = [curve]

    if highlight_probability or highlight_density:
        h_lo, h_hi = _highlight_bounds_cont(highlight_type, lo_x, hi_x, hl_min, hl_max, lower_max, upper_min)
        if highlight_type == "minmax":
            pts_x = [h_lo, h_hi] if h_lo != h_hi else [h_lo]
        elif highlight_type == "lower":
            pts_x = [lower_max]
        else:
            pts_x = [upper_min]
        px_arr = np.array(pts_x, dtype=np.float64)
        pts_cdf = np.clip(np.asarray(cdf_fn(px_arr), dtype=np.float64), 0.0, 1.0)
        pts_pdf = np.asarray(pdf_fn(px_arr), dtype=np.float64)
        valid_rows = []
        for xv, cv, dv in zip(pts_x, pts_cdf.tolist(), pts_pdf.tolist()):
            if math.isfinite(xv) and math.isfinite(cv) and lo_x <= xv <= hi_x:
                lbl = f"F={cv:.3f}"
                if highlight_density and math.isfinite(dv):
                    lbl += f" (f={dv:.3f})"
                valid_rows.append({"x": float(xv), "y": float(cv), "y0": 0.0, "x0": lo_x, "label": lbl})
        if valid_rows:
            pts_df = pl.DataFrame(valid_rows)
            if highlight_probability:
                layers.append(
                    alt.Chart(pts_df)
                    .mark_rule(strokeDash=[4, 3], strokeWidth=1.2, clip=True)
                    .encode(
                        x=alt.X("x:Q", title=x_title, scale=x_scale),
                        y=alt.Y("y0:Q", title=y_title, scale=y_scale),
                        y2="y:Q",
                    )
                )
                layers.append(
                    alt.Chart(pts_df)
                    .mark_rule(strokeDash=[4, 3], strokeWidth=1.2, clip=True)
                    .encode(
                        x=alt.X("x0:Q", title=x_title, scale=x_scale),
                        x2="x:Q",
                        y=alt.Y("y:Q", title=y_title, scale=y_scale),
                    )
                )
            layers.append(
                alt.Chart(pts_df)
                .mark_point(filled=True, size=80, clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_title, scale=x_scale),
                    y=alt.Y("y:Q", title=y_title, scale=y_scale),
                    tooltip=[
                        alt.Tooltip("x:Q", format=".3f", title="x"),
                        alt.Tooltip("y:Q", format=".4f", title=y_title),
                    ],
                )
            )
            layers.append(
                alt.Chart(pts_df)
                .mark_text(dx=6, dy=-8, align="left", fontSize=11, clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_title, scale=x_scale),
                    y=alt.Y("y:Q", title=y_title, scale=y_scale),
                    text="label:N",
                )
            )

    if len(layers) == 1:
        return curve.properties(width=width, height=height)
    return alt.layer(*layers).properties(width=width, height=height)


def build_theoretical_qf_chart(
    cdf_fn: Callable[[np.ndarray], np.ndarray],
    ppf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    min_x: float,
    max_x: float,
    width: int = 520,
    height: int = 300,
) -> alt.Chart:
    """Theoretical Quantile Function plot Q(p)."""
    lo_x = min(float(min_x), float(max_x))
    hi_x = max(float(min_x), float(max_x))
    if hi_x <= lo_x:
        hi_x = lo_x + 1.0
    prange = np.clip(np.asarray(cdf_fn(np.array([lo_x, hi_x], dtype=np.float64)), dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p_lo, p_hi = float(prange[0]), float(prange[1])
    if not (math.isfinite(p_lo) and math.isfinite(p_hi)) or p_hi <= p_lo:
        p_lo, p_hi = 0.001, 0.999
    ps = np.linspace(p_lo, p_hi, 180)
    qs = np.asarray(ppf_fn(ps), dtype=np.float64)
    ok = np.isfinite(qs)
    if not np.any(ok):
        ps_ok = np.array([0.0, 1.0], dtype=np.float64)
        qs_ok = np.array([lo_x, hi_x], dtype=np.float64)
    else:
        ps_ok, qs_ok = ps[ok], qs[ok]
    return (
        alt.Chart(pl.DataFrame({"p": ps_ok.tolist(), "q": qs_ok.tolist()}))
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("p:Q", title="Probability P(X ≤ x)", scale=alt.Scale(domain=[0.0, 1.0], nice=False)),
            y=alt.Y("q:Q", title="x", scale=alt.Scale(domain=[lo_x, hi_x], nice=False)),
            tooltip=[
                alt.Tooltip("p:Q", format=".3f", title="p"),
                alt.Tooltip("q:Q", format=".3f", title="Quantile x"),
            ],
        )
        .properties(width=width, height=height)
    )


def build_theoretical_pmf_chart(
    pmf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    min_x: float,
    max_x: float,
    highlight_density: bool = False,
    highlight_probability: bool = False,
    hl_min: int = 0,
    hl_max: int = 5,
    width: int = 520,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Theoretical discrete PMF bar chart with optional mass/interval highlights."""
    lo_k = int(math.floor(min(min_x, max_x)))
    hi_k = int(math.ceil(max(min_x, max_x)))
    if hi_k < lo_k:
        hi_k = lo_k
    if hi_k - lo_k > 300:
        hi_k = lo_k + 300
    ks = np.arange(lo_k, hi_k + 1, dtype=np.int64)
    pmf = np.clip(np.asarray(pmf_fn(ks.astype(np.float64)), dtype=np.float64), 0.0, 1.0)
    pmf = np.where(np.isfinite(pmf), pmf, 0.0)

    h_lo, h_hi = min(int(hl_min), int(hl_max)), max(int(hl_min), int(hl_max))
    status = []
    for k in ks.tolist():
        if highlight_probability and h_lo <= k <= h_hi:
            status.append("Highlighted Interval")
        elif highlight_density and k in (h_lo, h_hi):
            status.append("Selected Point")
        else:
            status.append("Mass")

    df = pl.DataFrame({"k": [int(k) for k in ks.tolist()], "pmf": pmf.tolist(), "status": status})
    x_title = "x"
    y_title = "Probability P(X = x)"
    has_hl = any(s != "Mass" for s in status)
    bars_enc: dict[str, Any] = {
        "x": alt.X("k:O", title=x_title),
        "y": alt.Y("pmf:Q", title=y_title, scale=alt.Scale(zero=True)),
        "tooltip": [
            alt.Tooltip("k:O", title="x"),
            alt.Tooltip("pmf:Q", format=".4f", title="P(X = x)"),
        ],
    }
    if has_hl:
        bars_enc["color"] = alt.Color("status:N", title="Region", legend=alt.Legend(title="Region"))
    bars = alt.Chart(df).mark_bar(opacity=0.85, strokeWidth=0.8, clip=True).encode(**bars_enc)
    layers: list[alt.Chart] = [bars]

    if highlight_probability:
        hl_ks = np.arange(h_lo, min(h_hi, h_lo + 10_000) + 1, dtype=np.int64)
        hl_pmf = np.asarray(pmf_fn(hl_ks.astype(np.float64)), dtype=np.float64)
        p_sum = float(np.sum(np.where(np.isfinite(hl_pmf), hl_pmf, 0.0)))
        in_view = ks[(ks >= h_lo) & (ks <= h_hi)]
        if len(in_view) > 0:
            in_pmf = np.asarray(pmf_fn(in_view.astype(np.float64)), dtype=np.float64)
            peak_idx = int(np.argmax(np.where(np.isfinite(in_pmf), in_pmf, -1.0)))
            k_lbl = int(in_view[peak_idx])
            y_lbl = float(in_pmf[peak_idx]) + 0.04 * max(float(np.max(pmf)), 1e-3)
            layers.append(
                alt.Chart(pl.DataFrame({"k": [k_lbl], "y": [y_lbl], "text": [f"P = {p_sum:.3f}"]}))
                .mark_text(dy=-8, fontSize=11, fontWeight="bold", clip=True)
                .encode(x=alt.X("k:O", title=x_title), y=alt.Y("y:Q", title=y_title), text="text:N")
            )

    if highlight_density:
        pts_k = [k for k in sorted({h_lo, h_hi}) if lo_k <= k <= hi_k]
        if pts_k:
            pts_y = np.asarray(pmf_fn(np.array(pts_k, dtype=np.float64)), dtype=np.float64)
            layers.append(
                alt.Chart(
                    pl.DataFrame(
                        {
                            "k": pts_k,
                            "y": [float(v) for v in pts_y.tolist()],
                            "text": [f"{v:.3f}" for v in pts_y.tolist()],
                        }
                    )
                )
                .mark_text(dy=-10, fontSize=10, clip=True)
                .encode(x=alt.X("k:O", title=x_title), y=alt.Y("y:Q", title=y_title), text="text:N")
            )

    if len(layers) == 1:
        return bars.properties(width=width, height=height)
    chart = alt.layer(*layers).properties(width=width, height=height)
    if has_hl:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


def build_theoretical_cmf_chart(
    cdf_fn: Callable[[np.ndarray], np.ndarray],
    *,
    min_x: float,
    max_x: float,
    highlight_density: bool = False,
    highlight_probability: bool = False,
    hl_min: int = 0,
    hl_max: int = 5,
    width: int = 520,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Theoretical discrete CMF bar chart with optional highlights."""
    lo_k = int(math.floor(min(min_x, max_x)))
    hi_k = int(math.ceil(max(min_x, max_x)))
    if hi_k < lo_k:
        hi_k = lo_k
    if hi_k - lo_k > 300:
        hi_k = lo_k + 300
    ks = np.arange(lo_k, hi_k + 1, dtype=np.int64)
    cmf = np.clip(np.asarray(cdf_fn(ks.astype(np.float64)), dtype=np.float64), 0.0, 1.0)
    cmf = np.where(np.isfinite(cmf), cmf, 0.0)

    h_lo, h_hi = min(int(hl_min), int(hl_max)), max(int(hl_min), int(hl_max))
    hl_keys = {h_lo, h_hi} if (highlight_probability or highlight_density) else set()
    status = ["Selected" if int(k) in hl_keys else "CDF" for k in ks.tolist()]

    df = pl.DataFrame({"k": [int(k) for k in ks.tolist()], "cmf": cmf.tolist(), "status": status})
    x_title = "x"
    y_title = "Probability P(X ≤ x)"
    has_hl = bool(hl_keys)
    enc: dict[str, Any] = {
        "x": alt.X("k:O", title=x_title),
        "y": alt.Y("cmf:Q", title=y_title, scale=alt.Scale(domain=[0.0, 1.0], nice=False)),
        "tooltip": [
            alt.Tooltip("k:O", title="x"),
            alt.Tooltip("cmf:Q", format=".4f", title="P(X ≤ x)"),
        ],
    }
    if has_hl:
        enc["color"] = alt.Color("status:N", title="Region", legend=alt.Legend(title="Region"))
    bars = alt.Chart(df).mark_bar(opacity=0.85, strokeWidth=0.8, clip=True).encode(**enc)
    layers: list[alt.Chart] = [bars]

    if highlight_probability:
        pts_k = [k for k in sorted(hl_keys) if lo_k <= k <= hi_k]
        if pts_k:
            pts_y = np.clip(np.asarray(cdf_fn(np.array(pts_k, dtype=np.float64)), dtype=np.float64), 0.0, 1.0)
            layers.append(
                alt.Chart(
                    pl.DataFrame(
                        {
                            "k": pts_k,
                            "y": [float(v) for v in pts_y.tolist()],
                            "text": [f"{v:.2f}" for v in pts_y.tolist()],
                        }
                    )
                )
                .mark_text(dy=-8, fontSize=10, clip=True)
                .encode(x=alt.X("k:O", title=x_title), y=alt.Y("y:Q", title=y_title), text="text:N")
            )

    if len(layers) == 1:
        return bars.properties(width=width, height=height)
    chart = alt.layer(*layers).properties(width=width, height=height)
    if has_hl:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


__all__ = [
    "ad_norm_test",
    "ad_stat_from_u",
    "build_discrete_empirical_bar_chart",
    "build_ecdf_cdf_chart",
    "build_empirical_hist_chart",
    "build_factor_bar_chart",
    "build_hist_density_chart",
    "build_pp_chart",
    "build_qq_chart",
    "build_theoretical_cdf_chart",
    "build_theoretical_cmf_chart",
    "build_theoretical_pdf_chart",
    "build_theoretical_pmf_chart",
    "build_theoretical_qf_chart",
    "chi_square_discrete_test",
    "coerce_int_seed",
    "coerce_single_str",
    "composite_ad_test",
    "composite_cvm_test",
    "compute_hessian_vcov",
    "cvm_norm_test",
    "cvm_stat_from_u",
    "delta_method_estimate",
    "display_label",
    "extract_factor_column",
    "extract_numeric_column",
    "histogram_bin_edges",
    "ks_stat_from_u",
    "ks_test_from_cdf",
    "lilliefors_test",
    "normalize_ci_level",
    "r_quantile",
    "shapiro_francia_test",
    "shapiro_wilk_test",
    "simple_ad_test_from_u",
    "simple_cvm_test_from_u",
    "unwrap_qml",
]
