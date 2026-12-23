"""Declarative specifications for all 40 individual `LD*` distribution analyses.

31 Continuous distributions + 9 Discrete distributions matching Classic JASP's
`jaspDistributions` QML forms, parameterizations, defaults, transformations,
support constraints, analytic estimators, and ParsSupportMoments descriptions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
from scipy import optimize, special, stats

import jasp

from ._common import compute_hessian_vcov, delta_method_estimate
from ._families import (
    amoroso_cdf,
    amoroso_logpdf,
    amoroso_ppf,
    betaprime_cdf,
    betaprime_logpdf,
    betaprime_ppf,
    frechet_cdf,
    frechet_logpdf,
    frechet_ppf,
    gompertz_cdf,
    gompertz_logpdf,
    gompertz_ppf,
    loglogistic_cdf,
    loglogistic_logpdf,
    loglogistic_ppf,
    mix_norm_norm_cdf,
    mix_norm_norm_logpdf,
    mix_norm_norm_ppf,
    mix_norm_unif_cdf,
    mix_norm_unif_logpdf,
    mix_norm_unif_ppf,
    pareto_cdf,
    pareto_logpdf,
    pareto_ppf,
    sgt_cdf,
    sgt_logpdf,
    sgt_ppf,
    skewt_cdf,
    skewt_logpdf,
    skewt_ppf,
    skewt_rvs,
    triangular_cdf,
    triangular_logpdf,
    triangular_ppf,
    wald_cdf,
    wald_logpdf,
    wald_ppf,
    wald_rvs,
    zinb_cdf,
    zinb_logpmf,
    zinb_ppf,
    zip_cdf,
    zip_logpmf,
    zip_ppf,
)


@dataclass(frozen=True)
class LDRuntimeDist:
    """Evaluatable distribution instance for a specific set of parameters."""

    pdf: Callable[[np.ndarray], np.ndarray]  # PDF (continuous) or PMF (discrete)
    logpdf: Callable[[np.ndarray], np.ndarray]
    cdf: Callable[[np.ndarray], np.ndarray]
    ppf: Callable[[np.ndarray], np.ndarray]
    rvs: Callable[[np.random.Generator, int], np.ndarray]


@dataclass(frozen=True)
class LDFieldDef:
    py_name: str
    alias: str
    annotation: Any
    default: Any


@dataclass(frozen=True)
class LDDistSpec:
    func_name: str
    title: str
    kind: str  # "continuous" | "discrete" | "factor"
    fields: tuple[LDFieldDef, ...]
    default_min_x: float = -3.0
    default_max_x: float = 3.0
    default_hl_min: float = 0.0
    default_hl_max: float = 1.0
    default_lower_max: float = 0.0
    default_upper_min: float = 0.0
    has_mle: bool = True
    is_normal: bool = False
    sim_column_type: str = "scale"
    # Callables taking a plain dict of option values (by alias/qml name)
    make_dist: Callable[[Mapping[str, Any]], LDRuntimeDist] = field(default=lambda o: _dummy_dist())
    validate_opts: Callable[[Mapping[str, Any]], str | None] = field(default=lambda o: None)
    support_bounds: Callable[[Mapping[str, Any]], tuple[float, float]] = field(
        default=lambda o: (-math.inf, math.inf)
    )
    pars_support_moments: Callable[[Mapping[str, Any]], tuple[list[str], str, tuple[str, str]]] = field(
        default=lambda o: ([], "x ∈ ℝ", ("—", "—"))
    )
    formula_text: Callable[[Mapping[str, Any]], str] = field(default=lambda o: "")
    fit_mle: Callable[[np.ndarray, Mapping[str, Any], float], dict[str, Any]] | None = None


def _dummy_dist() -> LDRuntimeDist:
    z = lambda x: np.zeros_like(np.asarray(x, dtype=np.float64))  # noqa: E731
    return LDRuntimeDist(z, z, z, z, lambda rng, n: np.zeros(n))


def _exp_safe(lp: np.ndarray) -> np.ndarray:
    with np.errstate(under="ignore", over="ignore"):
        return np.where(lp > -745.0, np.exp(lp), 0.0)


def _generic_mle(
    x: np.ndarray,
    *,
    param_names: list[str],
    starts: list[list[float]],
    bounds: list[tuple[float | None, float | None]],
    logpdf_vec: Callable[[np.ndarray, np.ndarray], np.ndarray],
    make_fitted_dist: Callable[[np.ndarray], LDRuntimeDist],
    transforms: list[tuple[str, str, Callable[[np.ndarray], float]]],
    ci_level: float,
    footnotes: list[str] | None = None,
) -> dict[str, Any]:
    """Generic multi-start bounded MLE + numerical Hessian + delta-method table rows."""

    def _nll(th: np.ndarray) -> float:
        lp = logpdf_vec(x, th)
        if not np.all(np.isfinite(lp)):
            return 1e30
        val = -float(np.sum(lp))
        return val if math.isfinite(val) else 1e30

    best_x: np.ndarray | None = None
    best_f = math.inf
    converged = False

    for idx, s in enumerate(starts):
        jasp.check_cancelled()
        x0 = np.array(s, dtype=np.float64)
        for i, (lo, hi) in enumerate(bounds):
            if lo is not None and x0[i] < lo:
                x0[i] = lo + 1e-4 * max(1.0, abs(lo))
            if hi is not None and x0[i] > hi:
                x0[i] = hi - 1e-4 * max(1.0, abs(hi))
        if idx > 0 and _nll(x0) >= 1e29:
            continue
        try:
            res = optimize.minimize(
                _nll,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 400},
            )
            if math.isfinite(float(res.fun)) and float(res.fun) < best_f and float(res.fun) < 1e29:
                best_f = float(res.fun)
                best_x = res.x.copy()
                converged = bool(res.success) or converged
        except Exception:
            pass

    if best_x is None or not converged:
        x0 = best_x if best_x is not None else np.array(starts[0], dtype=np.float64)
        try:
            jasp.check_cancelled()
            res_nm = optimize.minimize(
                _nll,
                x0,
                method="Nelder-Mead",
                bounds=bounds,
                options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 1500},
            )
            if math.isfinite(float(res_nm.fun)) and float(res_nm.fun) < best_f and float(res_nm.fun) < 1e29:
                best_f = float(res_nm.fun)
                best_x = res_nm.x.copy()
                converged = bool(res_nm.success)
                res_p = optimize.minimize(
                    _nll,
                    res_nm.x,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 250},
                )
                if math.isfinite(float(res_p.fun)) and float(res_p.fun) <= best_f:
                    best_f = float(res_p.fun)
                    best_x = res_p.x.copy()
                    converged = True
        except Exception:
            pass

    if best_x is None or not math.isfinite(best_f) or best_f >= 1e29:
        raise ValueError(
            "Estimation failed: Optimization did not converge. "
            "Try adjusting parameter values, checking outliers, or verifying the feasibility of the distribution."
        )

    vcov = compute_hessian_vcov(_nll, best_x, bounds=bounds)
    rows: list[dict[str, Any]] = []
    for key, label, fn in transforms:
        est, se, lo, hi = delta_method_estimate(best_x, vcov, fn, ci_level=ci_level)
        rows.append({"par": key, "parName": label, "estimate": est, "se": se, "lower": lo, "upper": hi})

    return {
        "theta": best_x.tolist(),
        "param_names": param_names,
        "rows": rows,
        "fitted_dist": make_fitted_dist(best_x),
        "converged": converged,
        "se_possible": vcov is not None,
        "ci_possible": vcov is not None,
        "delta_method": True,
        "footnotes": list(footnotes or []),
    }


def _scipy_cont_dist(dist_obj: Any) -> LDRuntimeDist:
    return LDRuntimeDist(
        pdf=lambda x: np.asarray(dist_obj.pdf(x), dtype=np.float64),
        logpdf=lambda x: np.asarray(dist_obj.logpdf(x), dtype=np.float64),
        cdf=lambda x: np.asarray(dist_obj.cdf(x), dtype=np.float64),
        ppf=lambda p: np.asarray(dist_obj.ppf(p), dtype=np.float64),
        rvs=lambda rng, n: np.asarray(dist_obj.rvs(size=n, random_state=rng), dtype=np.float64),
    )


def _scipy_disc_dist(dist_obj: Any) -> LDRuntimeDist:
    return LDRuntimeDist(
        pdf=lambda x: np.asarray(dist_obj.pmf(x), dtype=np.float64),
        logpdf=lambda x: np.asarray(dist_obj.logpmf(x), dtype=np.float64),
        cdf=lambda x: np.asarray(dist_obj.cdf(x), dtype=np.float64),
        ppf=lambda p: np.asarray(dist_obj.ppf(p), dtype=np.float64),
        rvs=lambda rng, n: np.asarray(dist_obj.rvs(size=n, random_state=rng), dtype=np.float64),
    )


# ── Individual Distribution Builders ─────────────────────────────────────────


def _normal_sd(parametrization: str, val: float) -> float:
    if parametrization == "sigma2":
        return math.sqrt(val)
    if parametrization == "sigma":
        return val
    if parametrization == "tau":
        return 1.0 / math.sqrt(val)
    return 1.0 / val  # kappa


def _fit_normal_analytic(x: np.ndarray, opts: Mapping[str, Any], ci_level: float) -> dict[str, Any]:
    n = len(x)
    df = n - 1
    p_lo = (1.0 - ci_level) / 2.0
    p_hi = 1.0 - p_lo
    var_s = float(np.var(x, ddof=1))
    chi_lo, chi_hi = stats.chi2.ppf([p_lo, p_hi], df=df).tolist()
    bias_corr = bool(opts.get("biasCorrected", False))
    if bias_corr:
        sigma2 = var_s
        sigma2_ci = (sigma2 * df / chi_hi, sigma2 * df / chi_lo)
        se_scale = float(df)
    else:
        sigma2 = var_s * df / n
        sigma2_ci = (sigma2 * n / chi_hi, sigma2 * n / chi_lo)
        se_scale = float(n)
    mu = float(np.mean(x))
    mu_se = math.sqrt(sigma2 / n)
    t_crit = float(stats.t.ppf(p_hi, df=df))
    loc_row = {
        "par": "mu",
        "parName": "μ",
        "estimate": mu,
        "se": mu_se,
        "lower": mu - t_crit * mu_se,
        "upper": mu + t_crit * mu_se,
    }
    pm = str(opts.get("parametrization", "sigma2"))
    if pm == "sigma2":
        sc_row = {
            "par": "sigma2",
            "parName": "σ²",
            "estimate": sigma2,
            "se": sigma2 * math.sqrt(2.0 / se_scale),
            "lower": sigma2_ci[0],
            "upper": sigma2_ci[1],
        }
    elif pm == "sigma":
        sc_row = {
            "par": "sigma",
            "parName": "σ",
            "estimate": math.sqrt(sigma2),
            "se": math.sqrt(sigma2 / (2.0 * se_scale)),
            "lower": math.sqrt(sigma2_ci[0]),
            "upper": math.sqrt(sigma2_ci[1]),
        }
    elif pm == "tau":
        sc_row = {
            "par": "tau",
            "parName": "τ",
            "estimate": 1.0 / sigma2,
            "se": math.sqrt(2.0 / se_scale) / sigma2,
            "lower": 1.0 / sigma2_ci[1],
            "upper": 1.0 / sigma2_ci[0],
        }
    else:
        sc_row = {
            "par": "kappa",
            "parName": "κ",
            "estimate": 1.0 / math.sqrt(sigma2),
            "se": 1.0 / math.sqrt(2.0 * sigma2 * se_scale),
            "lower": 1.0 / math.sqrt(sigma2_ci[1]),
            "upper": 1.0 / math.sqrt(sigma2_ci[0]),
        }
    sd_hat = math.sqrt(sigma2)
    notes = ["Unbiased with Bessel's correction."] if bias_corr else []
    return {
        "theta": [mu, sd_hat],
        "param_names": ["mean", "sd"],
        "rows": [loc_row, sc_row],
        "fitted_dist": _scipy_cont_dist(stats.norm(loc=mu, scale=sd_hat)),
        "converged": True,
        "se_possible": True,
        "ci_possible": True,
        "delta_method": False,
        "footnotes": notes,
        "mu_hat": mu,
        "sd_hat": sd_hat,
    }


def _fit_uniform_analytic(x: np.ndarray, opts: Mapping[str, Any], ci_level: float) -> dict[str, Any]:
    lo = float(np.min(x))
    hi = float(np.max(x))
    span = hi - lo
    n = len(x)
    alpha = 1.0 - ci_level
    offset = alpha ** (-1.0 / (n - 1)) - 1.0
    rows = [
        {"par": "min", "parName": "a", "estimate": lo, "se": None, "lower": lo - offset * span, "upper": lo},
        {"par": "max", "parName": "b", "estimate": hi, "se": None, "lower": hi, "upper": hi + offset * span},
    ]
    return {
        "theta": [lo, hi],
        "param_names": ["min", "max"],
        "rows": rows,
        "fitted_dist": _scipy_cont_dist(stats.uniform(loc=lo, scale=span)),
        "converged": True,
        "se_possible": False,
        "ci_possible": True,
        "delta_method": False,
        "footnotes": [],
    }


def _fit_pareto_analytic(x: np.ndarray, opts: Mapping[str, Any], ci_level: float) -> dict[str, Any]:
    n = len(x)
    scale_hat = float(np.min(x))
    denom = float(np.sum(np.log(x / scale_hat)))
    if denom <= 1e-15:
        raise ValueError("Pareto MLE failed: observations are degenerate at the minimum.")
    shape_hat = n / denom
    rows = [
        {"par": "shape", "parName": "α", "estimate": shape_hat, "se": None, "lower": None, "upper": None},
        {"par": "scale", "parName": "β", "estimate": scale_hat, "se": None, "lower": None, "upper": None},
    ]
    return {
        "theta": [shape_hat, scale_hat],
        "param_names": ["shape", "scale"],
        "rows": rows,
        "fitted_dist": LDRuntimeDist(
            pdf=lambda arr: _exp_safe(pareto_logpdf(arr, shape_hat, scale_hat)),
            logpdf=lambda arr: pareto_logpdf(arr, shape_hat, scale_hat),
            cdf=lambda arr: pareto_cdf(arr, shape_hat, scale_hat),
            ppf=lambda p: pareto_ppf(p, shape_hat, scale_hat),
            rvs=lambda rng, sz: pareto_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=sz), shape_hat, scale_hat),
        ),
        "converged": True,
        "se_possible": False,
        "ci_possible": False,
        "delta_method": False,
        "footnotes": [],
    }


def _invgamma_r_dist(shape: float, rate: float) -> LDRuntimeDist:
    # Classic ldGammaInverse.R: dinvgamma(x, shape, rate) = dgamma(1/x, shape, rate)/x^2
    # which is scipy.stats.invgamma(a=shape, scale=rate)
    return _scipy_cont_dist(stats.invgamma(a=shape, scale=rate))


def _gamma_rate(o: Mapping[str, Any]) -> float:
    pm = str(o.get("parametrization", "scale"))
    sh = float(o["shape"])
    p2 = float(o["par2"])
    if pm == "scale":
        return 1.0 / p2
    if pm == "mean":
        return sh / p2
    return p2


def _wald_mu_lam(o: Mapping[str, Any]) -> tuple[float, float]:
    pm = str(o.get("parametrization", "mulambda"))
    p1, p2 = float(o["par1"]), float(o["par2"])
    if pm == "mulambda":
        return p1, p2
    if pm == "alphanu":
        return p1 / p2, p1 * p1
    if pm == "alphasigma":
        return p1, (p1 / p2) ** 2
    return 1.0 / p1, (1.0 / p2) ** 2


def _nbinom_mu(o: Mapping[str, Any]) -> float:
    if str(o.get("parametrization", "prob")) == "prob":
        p = float(o["par"])
        return float(o["size"]) * p / max(1.0 - p, 1e-12)
    return float(o["par"])


def _em_init_mix_norm_norm(x: np.ndarray) -> list[float]:
    q30, q70 = float(np.percentile(x, 30)), float(np.percentile(x, 70))
    sd = max(float(np.std(x, ddof=1)) * 0.6, 1e-3)
    pi, m1, s1, m2, s2 = 0.5, q30, sd, q70, sd
    for _ in range(25):
        p1 = pi * stats.norm.pdf(x, m1, s1)
        p2 = (1.0 - pi) * stats.norm.pdf(x, m2, s2)
        tot = np.maximum(p1 + p2, 1e-300)
        r = p1 / tot
        w1 = max(float(np.sum(r)), 1e-6)
        w2 = max(float(np.sum(1.0 - r)), 1e-6)
        pi = min(max(w1 / len(x), 0.05), 0.95)
        m1 = float(np.sum(r * x) / w1)
        m2 = float(np.sum((1.0 - r) * x) / w2)
        s1 = max(math.sqrt(float(np.sum(r * (x - m1) ** 2) / w1)), 1e-3)
        s2 = max(math.sqrt(float(np.sum((1.0 - r) * (x - m2) ** 2) / w2)), 1e-3)
    return [pi, m1, s1, m2, s2]


# ── Build Complete 40-Distribution Registry ──────────────────────────────────


def _build_ld_specs() -> dict[str, LDDistSpec]:
    specs: dict[str, LDDistSpec] = {}

    def _reg(s: LDDistSpec) -> None:
        specs[s.func_name] = s

    # 1. LDgaussianunivariate (Normal)
    _reg(
        LDDistSpec(
            func_name="LDgaussianunivariate",
            title="normal distribution",
            kind="continuous",
            fields=(
                LDFieldDef("parametrization", "parametrization", str, "sigma2"),
                LDFieldDef("mu", "mu", float, 0.0),
                LDFieldDef("var_value", "varValue", float, 1.0),
            ),
            is_normal=True,
            validate_opts=lambda o: (
                "Scale/variance/precision parameter must be strictly positive." if float(o["varValue"]) <= 0.0 else None
            ),
            make_dist=lambda o: _scipy_cont_dist(
                stats.norm(loc=float(o["mu"]), scale=_normal_sd(str(o["parametrization"]), float(o["varValue"])))
            ),
            pars_support_moments=lambda o: (
                [
                    "mean: μ ∈ ℝ",
                    {
                        "sigma2": "variance: σ² ∈ ℝ⁺",
                        "sigma": "standard deviation: σ ∈ ℝ⁺",
                        "tau": "precision: τ ∈ ℝ⁺",
                        "kappa": "square root of precision: κ ∈ ℝ⁺",
                    }.get(str(o["parametrization"]), "variance: σ² ∈ ℝ⁺"),
                ],
                "x ∈ ℝ",
                (
                    "μ",
                    {"sigma2": "σ²", "sigma": "σ²", "tau": "1/τ", "kappa": "1/κ²"}.get(
                        str(o["parametrization"]), "σ²"
                    ),
                ),
            ),
            formula_text=lambda o: "f(x; μ, σ) = (2πσ²)⁻¹/² exp(-(x - μ)² / (2σ²))",
            fit_mle=_fit_normal_analytic,
        )
    )

    # 2. LDnormalSkew (Skew normal)
    _reg(
        LDDistSpec(
            func_name="LDnormalSkew",
            title="skew normal distribution",
            kind="continuous",
            fields=(
                LDFieldDef("xi", "xi", float, 0.0),
                LDFieldDef("omega", "omega", float, 1.0),
                LDFieldDef("alpha", "alpha", float, 0.0),
            ),
            validate_opts=lambda o: "Scale ω must be strictly positive." if float(o["omega"]) <= 0.0 else None,
            make_dist=lambda o: _scipy_cont_dist(
                stats.skewnorm(a=float(o["alpha"]), loc=float(o["xi"]), scale=float(o["omega"]))
            ),
            pars_support_moments=lambda o: (
                ["location: ξ ∈ ℝ", "scale: ω ∈ ℝ⁺", "shape: α ∈ ℝ"],
                "x ∈ ℝ",
                ("ξ + ωδ√(2/π), δ = α/√(1+α²)", "ω²(1 - 2δ²/π)"),
            ),
            formula_text=lambda o: "f(x; ξ, ω, α) = (2/ω) φ((x - ξ)/ω) Φ(α(x - ξ)/ω)",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["xi", "omega", "alpha"],
                starts=[
                    [float(o["xi"]), float(o["omega"]), float(o["alpha"])],
                    [float(np.mean(x)), max(float(np.std(x, ddof=1)), 1e-3), 0.0],
                    [float(np.mean(x)) - 0.5 * float(np.std(x, ddof=1)), max(float(np.std(x, ddof=1)), 1e-3), 2.0],
                    [float(np.mean(x)) + 0.5 * float(np.std(x, ddof=1)), max(float(np.std(x, ddof=1)), 1e-3), -2.0],
                ],
                bounds=[(None, None), (1e-7, None), (None, None)],
                logpdf_vec=lambda arr, th: stats.skewnorm.logpdf(arr, a=th[2], loc=th[0], scale=th[1]),
                make_fitted_dist=lambda th: _scipy_cont_dist(stats.skewnorm(a=th[2], loc=th[0], scale=th[1])),
                transforms=[
                    ("xi", "ξ", lambda th: th[0]),
                    ("omega", "ω", lambda th: th[1]),
                    ("alpha", "α", lambda th: th[2]),
                ],
                ci_level=ci,
            ),
        )
    )

    # 3. LDnormalGeneralized (Generalized normal v1)
    _reg(
        LDDistSpec(
            func_name="LDnormalGeneralized",
            title="generalized normal distribution",
            kind="continuous",
            fields=(
                LDFieldDef("mu", "mu", float, 0.0),
                LDFieldDef("alpha", "alpha", float, 1.0),
                LDFieldDef("beta", "beta", float, 2.0),
            ),
            validate_opts=lambda o: (
                "Scale α and shape β must be strictly positive."
                if float(o["alpha"]) <= 0.0 or float(o["beta"]) <= 0.0
                else None
            ),
            make_dist=lambda o: _scipy_cont_dist(
                stats.gennorm(beta=float(o["beta"]), loc=float(o["mu"]), scale=float(o["alpha"]))
            ),
            pars_support_moments=lambda o: (
                ["location: μ ∈ ℝ", "scale: α ∈ ℝ⁺", "shape: β ∈ ℝ⁺"],
                "x ∈ ℝ",
                ("μ", "α² Γ(3/β) / Γ(1/β)"),
            ),
            formula_text=lambda o: "f(x; μ, α, β) = [β / (2α Γ(1/β))] exp(-|(x - μ)/α|^β)",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["mu", "alpha", "beta"],
                starts=[
                    [float(o["mu"]), float(o["alpha"]), float(o["beta"])],
                    [float(np.mean(x)), max(float(np.std(x, ddof=1)) * math.sqrt(2.0), 1e-3), 2.0],
                ],
                bounds=[(None, None), (1e-7, None), (1e-5, None)],
                logpdf_vec=lambda arr, th: stats.gennorm.logpdf(arr, beta=th[2], loc=th[0], scale=th[1]),
                make_fitted_dist=lambda th: _scipy_cont_dist(stats.gennorm(beta=th[2], loc=th[0], scale=th[1])),
                transforms=[
                    ("mu", "μ", lambda th: th[0]),
                    ("alpha", "α", lambda th: th[1]),
                    ("beta", "β", lambda th: th[2]),
                ],
                ci_level=ci,
            ),
        )
    )

    # 4. LDcauchy
    _reg(
        LDDistSpec(
            func_name="LDcauchy",
            title="Cauchy distribution",
            kind="continuous",
            fields=(
                LDFieldDef("mu", "mu", float, 0.0),
                LDFieldDef("sigma", "sigma", float, 1.0),
            ),
            default_min_x=-5.0,
            default_max_x=5.0,
            validate_opts=lambda o: "Scale σ must be strictly positive." if float(o["sigma"]) <= 0.0 else None,
            make_dist=lambda o: _scipy_cont_dist(stats.cauchy(loc=float(o["mu"]), scale=float(o["sigma"]))),
            pars_support_moments=lambda o: (
                ["location: μ ∈ ℝ", "scale: σ ∈ ℝ⁺"],
                "x ∈ ℝ",
                ("undefined", "undefined"),
            ),
            formula_text=lambda o: "f(x; μ, σ) = [πσ (1 + ((x - μ)/σ)²)]⁻¹",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["location", "scale"],
                starts=[
                    [float(o["mu"]), float(o["sigma"])],
                    [float(np.median(x)), max(float(np.percentile(x, 75) - np.percentile(x, 25)) / 2.0, 1e-3)],
                ],
                bounds=[(None, None), (1e-7, None)],
                logpdf_vec=lambda arr, th: stats.cauchy.logpdf(arr, loc=th[0], scale=th[1]),
                make_fitted_dist=lambda th: _scipy_cont_dist(stats.cauchy(loc=th[0], scale=th[1])),
                transforms=[("mu", "μ", lambda th: th[0]), ("sigma", "σ", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 5. LDtStudent
    _reg(
        LDDistSpec(
            func_name="LDtStudent",
            title="Student's t-distribution",
            kind="continuous",
            fields=(
                LDFieldDef("df", "df", float, 1.0),
                LDFieldDef("location", "location", float, 0.0),
                LDFieldDef("scale", "scale", float, 1.0),
            ),
            validate_opts=lambda o: (
                "Degrees of freedom and scale must be strictly positive."
                if float(o["df"]) <= 0.0 or float(o["scale"]) <= 0.0
                else None
            ),
            make_dist=lambda o: _scipy_cont_dist(
                stats.t(df=float(o["df"]), loc=float(o["location"]), scale=float(o["scale"]))
            ),
            pars_support_moments=lambda o: (
                ["degrees of freedom: df ∈ ℝ⁺", "location: μ ∈ ℝ", "scale: σ ∈ ℝ⁺"],
                "x ∈ ℝ",
                ("μ (if df > 1)", "σ² df / (df - 2) (if df > 2)"),
            ),
            formula_text=lambda o: "f(x; ν, μ, σ) = Γ((ν+1)/2) / [σ√(νπ) Γ(ν/2)] (1 + ((x - μ)/σ)² / ν)^(-(ν+1)/2)",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["df", "location", "scale"],
                starts=[
                    [float(o["df"]), float(o["location"]), float(o["scale"])],
                    [5.0, float(np.median(x)), max(float(np.std(x, ddof=1)), 1e-3)],
                    [20.0, float(np.mean(x)), max(float(np.std(x, ddof=1)), 1e-3)],
                ],
                bounds=[(1e-4, None), (None, None), (1e-7, None)],
                logpdf_vec=lambda arr, th: stats.t.logpdf(arr, df=th[0], loc=th[1], scale=th[2]),
                make_fitted_dist=lambda th: _scipy_cont_dist(stats.t(df=th[0], loc=th[1], scale=th[2])),
                transforms=[
                    ("df", "df", lambda th: th[0]),
                    ("location", "μ", lambda th: th[1]),
                    ("scale", "σ", lambda th: th[2]),
                ],
                ci_level=ci,
            ),
        )
    )

    # 6. LDtNoncentral
    _reg(
        LDDistSpec(
            func_name="LDtNoncentral",
            title="noncentral t-distribution",
            kind="continuous",
            fields=(
                LDFieldDef("df", "df", float, 1.0),
                LDFieldDef("ncp", "ncp", float, 0.0),
            ),
            validate_opts=lambda o: "Degrees of freedom df must be strictly positive." if float(o["df"]) <= 0.0 else None,
            make_dist=lambda o: _scipy_cont_dist(
                stats.t(df=float(o["df"])) if abs(float(o["ncp"])) < 1e-12 else stats.nct(df=float(o["df"]), nc=float(o["ncp"]))
            ),
            pars_support_moments=lambda o: (
                ["degrees of freedom: df ∈ ℝ⁺", "non-centrality: ncp ∈ ℝ"],
                "x ∈ ℝ",
                ("does not exist unless df > 1", "does not exist unless df > 2"),
            ),
            formula_text=lambda o: "f(x; df, ncp) — Noncentral Student's t density",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["df", "ncp"],
                starts=[[float(o["df"]), float(o["ncp"])], [5.0, float(np.mean(x))]],
                bounds=[(1e-4, None), (None, None)],
                logpdf_vec=lambda arr, th: (
                    stats.t.logpdf(arr, df=th[0]) if abs(th[1]) < 1e-12 else stats.nct.logpdf(arr, df=th[0], nc=th[1])
                ),
                make_fitted_dist=lambda th: _scipy_cont_dist(
                    stats.t(df=th[0]) if abs(th[1]) < 1e-12 else stats.nct(df=th[0], nc=th[1])
                ),
                transforms=[("df", "df", lambda th: th[0]), ("ncp", "ncp", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 7. LDtSkew
    _reg(
        LDDistSpec(
            func_name="LDtSkew",
            title="skew t-distribution",
            kind="continuous",
            fields=(
                LDFieldDef("xi", "xi", float, 0.0),
                LDFieldDef("omega", "omega", float, 1.0),
                LDFieldDef("alpha", "alpha", float, 0.0),
                LDFieldDef("df", "df", float, 1.0),
            ),
            validate_opts=lambda o: (
                "Scale ω and df must be strictly positive."
                if float(o["omega"]) <= 0.0 or float(o["df"]) <= 0.0
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(skewt_logpdf(arr, float(o["xi"]), float(o["omega"]), float(o["alpha"]), float(o["df"]))),
                logpdf=lambda arr: skewt_logpdf(arr, float(o["xi"]), float(o["omega"]), float(o["alpha"]), float(o["df"])),
                cdf=lambda arr: skewt_cdf(arr, float(o["xi"]), float(o["omega"]), float(o["alpha"]), float(o["df"])),
                ppf=lambda p: skewt_ppf(p, float(o["xi"]), float(o["omega"]), float(o["alpha"]), float(o["df"])),
                rvs=lambda rng, n: skewt_rvs(rng, n, float(o["xi"]), float(o["omega"]), float(o["alpha"]), float(o["df"])),
            ),
            pars_support_moments=lambda o: (
                ["location: ξ ∈ ℝ", "scale: ω ∈ ℝ⁺", "shape: α ∈ ℝ", "degrees of freedom: df ∈ ℝ⁺"],
                "x ∈ ℝ",
                ("see Azzalini & Capitanio (2003)", "see Azzalini & Capitanio (2003)"),
            ),
            formula_text=lambda o: "f(x; ξ, ω, α, ν) = (2/ω) t_ν(z) T_{ν+1}(α z √((ν+1)/(ν+z²)))",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["xi", "omega", "alpha", "nu"],
                starts=[
                    [float(o["xi"]), float(o["omega"]), float(o["alpha"]), float(o["df"])],
                    [float(np.median(x)), max(float(np.std(x, ddof=1)), 1e-3), 0.0, 5.0],
                ],
                bounds=[(None, None), (1e-7, None), (None, None), (1e-3, None)],
                logpdf_vec=lambda arr, th: skewt_logpdf(arr, th[0], th[1], th[2], th[3]),
                make_fitted_dist=lambda th: LDRuntimeDist(
                    pdf=lambda arr: _exp_safe(skewt_logpdf(arr, th[0], th[1], th[2], th[3])),
                    logpdf=lambda arr: skewt_logpdf(arr, th[0], th[1], th[2], th[3]),
                    cdf=lambda arr: skewt_cdf(arr, th[0], th[1], th[2], th[3]),
                    ppf=lambda p: skewt_ppf(p, th[0], th[1], th[2], th[3]),
                    rvs=lambda rng, n: skewt_rvs(rng, n, th[0], th[1], th[2], th[3]),
                ),
                transforms=[
                    ("xi", "ξ", lambda th: th[0]),
                    ("omega", "ω", lambda th: th[1]),
                    ("alpha", "α", lambda th: th[2]),
                    ("df", "df", lambda th: th[3]),
                ],
                ci_level=ci,
            ),
        )
    )

    # 8. LDtSkewedGeneralized
    _reg(
        LDDistSpec(
            func_name="LDtSkewedGeneralized",
            title="skewed generalized t-distribution",
            kind="continuous",
            fields=(
                LDFieldDef("mu", "mu", float, 0.0),
                LDFieldDef("sigma", "sigma", float, 1.0),
                LDFieldDef("lam", "lambda", float, 0.0),
                LDFieldDef("p", "p", float, 2.0),
                LDFieldDef("q", "q", float, 1.0),
            ),
            validate_opts=lambda o: (
                "Parameters require σ > 0, -1 < λ < 1, p > 0, q > 0."
                if float(o["sigma"]) <= 0.0
                or not (-1.0 < float(o["lambda"]) < 1.0)
                or float(o["p"]) <= 0.0
                or float(o["q"]) <= 0.0
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(sgt_logpdf(arr, float(o["mu"]), float(o["sigma"]), float(o["lambda"]), float(o["p"]), float(o["q"]))),
                logpdf=lambda arr: sgt_logpdf(arr, float(o["mu"]), float(o["sigma"]), float(o["lambda"]), float(o["p"]), float(o["q"])),
                cdf=lambda arr: sgt_cdf(arr, float(o["mu"]), float(o["sigma"]), float(o["lambda"]), float(o["p"]), float(o["q"])),
                ppf=lambda prob: sgt_ppf(prob, float(o["mu"]), float(o["sigma"]), float(o["lambda"]), float(o["p"]), float(o["q"])),
                rvs=lambda rng, n: sgt_ppf(
                    rng.uniform(1e-12, 1.0 - 1e-12, size=n),
                    float(o["mu"]),
                    float(o["sigma"]),
                    float(o["lambda"]),
                    float(o["p"]),
                    float(o["q"]),
                ),
            ),
            pars_support_moments=lambda o: (
                ["location: μ ∈ ℝ", "scale: σ ∈ ℝ⁺", "skewness: λ ∈ (-1, 1)", "kurtosis: p ∈ ℝ⁺", "kurtosis: q ∈ ℝ⁺"],
                "x ∈ ℝ",
                ("see Theodossiou (1998)", "see Theodossiou (1998)"),
            ),
            formula_text=lambda o: "f(x; μ, σ, λ, p, q) = p / [2σ q^(1/p) B(1/p, q) (1 + |x-μ|^p / (q σ^p (1 + λ sgn(x-μ))^p))^(1/p + q)]",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["mu", "sigma", "lambda", "pp", "qq"],
                starts=[
                    [float(o["mu"]), float(o["sigma"]), float(o["lambda"]), float(o["p"]), float(o["q"])],
                    [float(np.median(x)), max(float(np.std(x, ddof=1)), 1e-3), 0.0, 2.0, 2.0],
                ],
                bounds=[(None, None), (1e-6, None), (-0.99999, 0.99999), (1e-4, None), (1e-4, None)],
                logpdf_vec=lambda arr, th: sgt_logpdf(arr, th[0], th[1], th[2], th[3], th[4]),
                make_fitted_dist=lambda th: LDRuntimeDist(
                    pdf=lambda arr: _exp_safe(sgt_logpdf(arr, th[0], th[1], th[2], th[3], th[4])),
                    logpdf=lambda arr: sgt_logpdf(arr, th[0], th[1], th[2], th[3], th[4]),
                    cdf=lambda arr: sgt_cdf(arr, th[0], th[1], th[2], th[3], th[4]),
                    ppf=lambda prob: sgt_ppf(prob, th[0], th[1], th[2], th[3], th[4]),
                    rvs=lambda rng, n: sgt_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1], th[2], th[3], th[4]),
                ),
                transforms=[
                    ("mu", "μ", lambda th: th[0]),
                    ("sigma", "σ", lambda th: th[1]),
                    ("lambda", "λ", lambda th: th[2]),
                    ("pp", "p", lambda th: th[3]),
                    ("qq", "q", lambda th: th[4]),
                ],
                ci_level=ci,
            ),
        )
    )

    # 9. LDf
    _reg(
        LDDistSpec(
            func_name="LDf",
            title="F-distribution",
            kind="continuous",
            fields=(
                LDFieldDef("df1", "df1", float, 5.0),
                LDFieldDef("df2", "df2", float, 2.0),
                LDFieldDef("ncp", "ncp", float, 0.0),
            ),
            default_min_x=0.0,
            default_max_x=3.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=2.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Parameters require df1 > 0, df2 > 0, ncp ≥ 0."
                if float(o["df1"]) <= 0.0 or float(o["df2"]) <= 0.0 or float(o["ncp"]) < 0.0
                else None
            ),
            make_dist=lambda o: _scipy_cont_dist(
                stats.f(dfn=float(o["df1"]), dfd=float(o["df2"]))
                if float(o["ncp"]) <= 1e-12
                else stats.ncf(dfn=float(o["df1"]), dfd=float(o["df2"]), nc=float(o["ncp"]))
            ),
            pars_support_moments=lambda o: (
                ["degrees of freedom: df₁ ∈ ℝ⁺", "degrees of freedom: df₂ ∈ ℝ⁺", "non-centrality: ncp ≥ 0"],
                "x ∈ ℝ⁺",
                ("df₂ / (df₂ - 2) (for ncp = 0, df₂ > 2)", "2 df₂² (df₁ + df₂ - 2) / [df₁ (df₂ - 2)² (df₂ - 4)] (df₂ > 4)"),
            ),
            formula_text=lambda o: "f(x; df₁, df₂, ncp) — (Noncentral) F density",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["df1", "df2", "ncp"],
                starts=[[float(o["df1"]), float(o["df2"]), max(float(o["ncp"]), 0.0)], [5.0, 5.0, 0.1]],
                bounds=[(1e-4, None), (1e-4, None), (0.0, None)],
                logpdf_vec=lambda arr, th: (
                    stats.f.logpdf(arr, dfn=th[0], dfd=th[1])
                    if th[2] <= 1e-12
                    else stats.ncf.logpdf(arr, dfn=th[0], dfd=th[1], nc=th[2])
                ),
                make_fitted_dist=lambda th: _scipy_cont_dist(
                    stats.f(dfn=th[0], dfd=th[1]) if th[2] <= 1e-12 else stats.ncf(dfn=th[0], dfd=th[1], nc=th[2])
                ),
                transforms=[
                    ("df1", "df 1", lambda th: th[0]),
                    ("df2", "df 2", lambda th: th[1]),
                    ("ncp", "ncp", lambda th: th[2]),
                ],
                ci_level=ci,
            ),
        )
    )

    # 10. LDchisq
    _reg(
        LDDistSpec(
            func_name="LDchisq",
            title="chi-squared distribution",
            kind="continuous",
            fields=(
                LDFieldDef("df", "df", float, 5.0),
                LDFieldDef("ncp", "ncp", float, 0.0),
            ),
            default_min_x=0.0,
            default_max_x=15.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=2.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Parameters require k > 0 and λ ≥ 0." if float(o["df"]) <= 0.0 or float(o["ncp"]) < 0.0 else None
            ),
            make_dist=lambda o: _scipy_cont_dist(
                stats.chi2(df=float(o["df"]))
                if float(o["ncp"]) <= 1e-12
                else stats.ncx2(df=float(o["df"]), nc=float(o["ncp"]))
            ),
            pars_support_moments=lambda o: (
                ["degree of freedom: k ∈ ℝ⁺", "non-centrality: λ ∈ ℝ≥0"],
                "x ∈ ℝ⁺",
                ("k + λ", "2(k + 2λ)"),
            ),
            formula_text=lambda o: "f(x; k, λ) — (Noncentral) χ² density",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["df", "ncp"],
                starts=[[float(o["df"]), max(float(o["ncp"]), 0.0)], [max(float(np.mean(x)) * 0.8, 0.5), 0.1]],
                bounds=[(1e-4, None), (0.0, None)],
                logpdf_vec=lambda arr, th: (
                    stats.chi2.logpdf(arr, df=th[0]) if th[1] <= 1e-12 else stats.ncx2.logpdf(arr, df=th[0], nc=th[1])
                ),
                make_fitted_dist=lambda th: _scipy_cont_dist(
                    stats.chi2(df=th[0]) if th[1] <= 1e-12 else stats.ncx2(df=th[0], nc=th[1])
                ),
                transforms=[("df", "k", lambda th: th[0]), ("ncp", "λ", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 11. LDuniform
    _reg(
        LDDistSpec(
            func_name="LDuniform",
            title="uniform distribution",
            kind="continuous",
            fields=(
                LDFieldDef("lower_bound_par", "lowerBoundPar", float, 0.0),
                LDFieldDef("upper_bound_par", "upperBoundPar", float, 1.0),
            ),
            default_min_x=-0.5,
            default_max_x=1.5,
            default_hl_min=0.25,
            default_hl_max=0.75,
            default_lower_max=0.5,
            default_upper_min=0.5,
            validate_opts=lambda o: (
                "Lower bound a must be strictly less than upper bound b."
                if float(o["lowerBoundPar"]) >= float(o["upperBoundPar"])
                else None
            ),
            make_dist=lambda o: _scipy_cont_dist(
                stats.uniform(loc=float(o["lowerBoundPar"]), scale=float(o["upperBoundPar"]) - float(o["lowerBoundPar"]))
            ),
            pars_support_moments=lambda o: (
                ["lower bound: a ∈ ℝ", "upper bound: b ∈ ℝ (a < b)"],
                "x ∈ [a, b]",
                ("(a + b) / 2", "(b - a)² / 12"),
            ),
            formula_text=lambda o: "f(x; a, b) = 1 / (b - a) for a ≤ x ≤ b",
            fit_mle=_fit_uniform_analytic,
        )
    )

    # 12. LDbeta
    _reg(
        LDDistSpec(
            func_name="LDbeta",
            title="beta distribution",
            kind="continuous",
            fields=(
                LDFieldDef("alpha", "alpha", float, 1.0),
                LDFieldDef("beta", "beta", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=1.0,
            default_hl_min=0.0,
            default_hl_max=1.0,
            default_lower_max=0.5,
            default_upper_min=0.5,
            support_bounds=lambda o: (0.0, 1.0),
            validate_opts=lambda o: (
                "Shapes α and β must be strictly positive."
                if float(o["alpha"]) <= 0.0 or float(o["beta"]) <= 0.0
                else None
            ),
            make_dist=lambda o: _scipy_cont_dist(stats.beta(a=float(o["alpha"]), b=float(o["beta"]))),
            pars_support_moments=lambda o: (
                ["shape: α ∈ ℝ⁺", "shape: β ∈ ℝ⁺"],
                "x ∈ [0, 1]",
                ("α / (α + β)", "αβ / [(α + β)² (α + β + 1)]"),
            ),
            formula_text=lambda o: "f(x; α, β) = x^(α-1) (1 - x)^(β-1) / B(α, β)",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["shape1", "shape2"],
                starts=[[float(o["alpha"]), float(o["beta"])], [2.0, 2.0]],
                bounds=[(1e-6, None), (1e-6, None)],
                logpdf_vec=lambda arr, th: stats.beta.logpdf(arr, a=th[0], b=th[1]),
                make_fitted_dist=lambda th: _scipy_cont_dist(stats.beta(a=th[0], b=th[1])),
                transforms=[("alpha", "α", lambda th: th[0]), ("beta", "β", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 13. LDbetaStretched (lowerBoundPar and upperBoundPar fixed during MLE)
    _reg(
        LDDistSpec(
            func_name="LDbetaStretched",
            title="stretched beta distribution",
            kind="continuous",
            fields=(
                LDFieldDef("alpha", "alpha", float, 1.0),
                LDFieldDef("beta", "beta", float, 1.0),
                LDFieldDef("lower_bound_par", "lowerBoundPar", float, 0.0),
                LDFieldDef("upper_bound_par", "upperBoundPar", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=1.0,
            default_hl_min=0.0,
            default_hl_max=1.0,
            default_lower_max=0.5,
            default_upper_min=0.5,
            support_bounds=lambda o: (float(o["lowerBoundPar"]), float(o["upperBoundPar"])),
            validate_opts=lambda o: (
                "Parameters require α > 0, β > 0, and a < b."
                if float(o["alpha"]) <= 0.0
                or float(o["beta"]) <= 0.0
                or float(o["lowerBoundPar"]) >= float(o["upperBoundPar"])
                else None
            ),
            make_dist=lambda o: _scipy_cont_dist(
                stats.beta(
                    a=float(o["alpha"]),
                    b=float(o["beta"]),
                    loc=float(o["lowerBoundPar"]),
                    scale=float(o["upperBoundPar"]) - float(o["lowerBoundPar"]),
                )
            ),
            pars_support_moments=lambda o: (
                ["shape: α ∈ ℝ⁺", "shape: β ∈ ℝ⁺", "lower bound: a ∈ ℝ", "upper bound: b ∈ ℝ (a < b)"],
                "x ∈ [a, b]",
                ("a + (b - a) α / (α + β)", "(b - a)² αβ / [(α + β)² (α + β + 1)]"),
            ),
            formula_text=lambda o: "f(x; α, β, a, b) = [(x - a)/(b - a)]^(α-1) [(b - x)/(b - a)]^(β-1) / [(b - a) B(α, β)]",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["shape1", "shape2"],
                starts=[[float(o["alpha"]), float(o["beta"])], [2.0, 2.0]],
                bounds=[(1e-6, None), (1e-6, None)],
                logpdf_vec=lambda arr, th: stats.beta.logpdf(
                    arr,
                    a=th[0],
                    b=th[1],
                    loc=float(o["lowerBoundPar"]),
                    scale=float(o["upperBoundPar"]) - float(o["lowerBoundPar"]),
                ),
                make_fitted_dist=lambda th: _scipy_cont_dist(
                    stats.beta(
                        a=th[0],
                        b=th[1],
                        loc=float(o["lowerBoundPar"]),
                        scale=float(o["upperBoundPar"]) - float(o["lowerBoundPar"]),
                    )
                ),
                transforms=[("alpha", "α", lambda th: th[0]), ("beta", "β", lambda th: th[1])],
                ci_level=ci,
                footnotes=[
                    f"Lower bound a was fixed at {float(o['lowerBoundPar']):.4g} and upper bound b was fixed at {float(o['upperBoundPar']):.4g}."
                ],
            ),
        )
    )

    # 14. LDbetaPrime
    _reg(
        LDDistSpec(
            func_name="LDbetaPrime",
            title="beta prime distribution",
            kind="continuous",
            fields=(
                LDFieldDef("alpha", "alpha", float, 1.0),
                LDFieldDef("beta", "beta", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=3.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Shapes α and β must be strictly positive."
                if float(o["alpha"]) <= 0.0 or float(o["beta"]) <= 0.0
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(betaprime_logpdf(arr, float(o["alpha"]), float(o["beta"]))),
                logpdf=lambda arr: betaprime_logpdf(arr, float(o["alpha"]), float(o["beta"])),
                cdf=lambda arr: betaprime_cdf(arr, float(o["alpha"]), float(o["beta"])),
                ppf=lambda p: betaprime_ppf(p, float(o["alpha"]), float(o["beta"])),
                rvs=lambda rng, n: (lambda u: u / (1.0 - u))(rng.beta(float(o["alpha"]), float(o["beta"]), size=n)),
            ),
            pars_support_moments=lambda o: (
                ["shape: α ∈ ℝ⁺", "shape: β ∈ ℝ⁺"],
                "x ∈ ℝ⁺",
                ("α / (β - 1) if β > 1", "[α(α + β - 1)] / [(β - 2)(β - 1)²] if β > 2"),
            ),
            formula_text=lambda o: "f(x; α, β) = x^(α-1) (1 + x)^(-(α+β)) / B(α, β)",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["alpha", "beta"],
                starts=[[float(o["alpha"]), float(o["beta"])], [2.0, 2.0]],
                bounds=[(1e-6, None), (1e-6, None)],
                logpdf_vec=lambda arr, th: betaprime_logpdf(arr, th[0], th[1]),
                make_fitted_dist=lambda th: LDRuntimeDist(
                    pdf=lambda arr: _exp_safe(betaprime_logpdf(arr, th[0], th[1])),
                    logpdf=lambda arr: betaprime_logpdf(arr, th[0], th[1]),
                    cdf=lambda arr: betaprime_cdf(arr, th[0], th[1]),
                    ppf=lambda p: betaprime_ppf(p, th[0], th[1]),
                    rvs=lambda rng, n: (lambda u: u / (1.0 - u))(rng.beta(th[0], th[1], size=n)),
                ),
                transforms=[("alpha", "α", lambda th: th[0]), ("beta", "β", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 15. LDgamma
    def _fit_gamma_ld(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        pm = str(o.get("parametrization", "scale"))
        p1_lbl = "α" if pm == "rate" else "k"
        if pm == "scale":
            tr = [("shape", p1_lbl, lambda th: th[0]), ("scale", "θ", lambda th: 1.0 / th[1])]
        elif pm == "rate":
            tr = [("shape", p1_lbl, lambda th: th[0]), ("rate", "β", lambda th: th[1])]
        else:
            tr = [("shape", p1_lbl, lambda th: th[0]), ("mean", "μ", lambda th: th[0] / th[1])]
        return _generic_mle(
            x,
            param_names=["shape", "rate"],
            starts=[[float(o["shape"]), _gamma_rate(o)], [max(float(np.mean(x)) ** 2 / max(float(np.var(x)), 1e-4), 0.2), max(float(np.mean(x)) / max(float(np.var(x)), 1e-4), 0.1)]],
            bounds=[(1e-6, None), (1e-6, None)],
            logpdf_vec=lambda arr, th: stats.gamma.logpdf(arr, a=th[0], scale=1.0 / th[1]),
            make_fitted_dist=lambda th: _scipy_cont_dist(stats.gamma(a=th[0], scale=1.0 / th[1])),
            transforms=tr,
            ci_level=ci,
        )

    _reg(
        LDDistSpec(
            func_name="LDgamma",
            title="gamma distribution",
            kind="continuous",
            fields=(
                LDFieldDef("parametrization", "parametrization", str, "scale"),
                LDFieldDef("shape", "shape", float, 1.0),
                LDFieldDef("par2", "par2", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=3.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=1.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Shape and second parameter must be strictly positive."
                if float(o["shape"]) <= 0.0 or float(o["par2"]) <= 0.0
                else None
            ),
            make_dist=lambda o: _scipy_cont_dist(stats.gamma(a=float(o["shape"]), scale=1.0 / _gamma_rate(o))),
            pars_support_moments=lambda o: (
                [
                    "shape: α ∈ ℝ⁺" if str(o["parametrization"]) == "rate" else "shape: k ∈ ℝ⁺",
                    {"scale": "scale: θ ∈ ℝ⁺", "rate": "rate: β ∈ ℝ⁺", "mean": "mean: μ ∈ ℝ⁺"}[
                        str(o["parametrization"])
                    ],
                ],
                "x ∈ ℝ⁺",
                (
                    {"scale": "kθ", "rate": "αβ⁻¹", "mean": "μ"}[str(o["parametrization"])],
                    {"scale": "kθ²", "rate": "αβ⁻²", "mean": "μ²k⁻¹"}[str(o["parametrization"])],
                ),
            ),
            formula_text=lambda o: "f(x; α, β) = β^α x^(α-1) exp(-βx) / Γ(α)",
            fit_mle=_fit_gamma_ld,
        )
    )

    # 16. LDgammaInverse (follows Classic ldGammaInverse.R verbatim!)
    def _fit_invgamma_ld(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        pm = str(o.get("parametrization", "scale"))
        p1_lbl = "α" if pm == "rate" else "k"
        if pm == "scale":
            tr = [("shape", p1_lbl, lambda th: th[0]), ("scale", "θ", lambda th: 1.0 / th[1])]
        elif pm == "rate":
            tr = [("shape", p1_lbl, lambda th: th[0]), ("rate", "β", lambda th: th[1])]
        else:
            tr = [("shape", p1_lbl, lambda th: th[0]), ("mean", "μ", lambda th: th[0] / th[1])]
        inv_x = 1.0 / x
        m_inv = float(np.mean(inv_x))
        v_inv = max(float(np.var(inv_x)), 1e-4)
        return _generic_mle(
            x,
            param_names=["shape", "rate"],
            starts=[[float(o["shape"]), _gamma_rate(o)], [max(m_inv * m_inv / v_inv, 0.2), max(m_inv / v_inv, 0.1)]],
            bounds=[(1e-6, None), (1e-6, None)],
            logpdf_vec=lambda arr, th: stats.invgamma.logpdf(arr, a=th[0], scale=th[1]),
            make_fitted_dist=lambda th: _invgamma_r_dist(th[0], th[1]),
            transforms=tr,
            ci_level=ci,
        )

    _reg(
        LDDistSpec(
            func_name="LDgammaInverse",
            title="inverse gamma distribution",
            kind="continuous",
            fields=(
                LDFieldDef("parametrization", "parametrization", str, "scale"),
                LDFieldDef("shape", "shape", float, 1.0),
                LDFieldDef("par2", "par2", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=3.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=1.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Shape and second parameter must be strictly positive."
                if float(o["shape"]) <= 0.0 or float(o["par2"]) <= 0.0
                else None
            ),
            make_dist=lambda o: _invgamma_r_dist(float(o["shape"]), _gamma_rate(o)),
            pars_support_moments=lambda o: (
                [
                    "shape: α ∈ ℝ⁺" if str(o["parametrization"]) == "rate" else "shape: k ∈ ℝ⁺",
                    {"scale": "scale: θ ∈ ℝ⁺", "rate": "rate: β ∈ ℝ⁺", "mean": "mean: μ ∈ ℝ⁺"}[
                        str(o["parametrization"])
                    ],
                ],
                "x ∈ ℝ⁺",
                ("β / (α - 1) if α > 1", "β² / [(α - 1)² (α - 2)] if α > 2"),
            ),
            formula_text=lambda o: "f(x; α, β) = β^α x^(-α-1) exp(-β/x) / Γ(α)",
            fit_mle=_fit_invgamma_ld,
        )
    )

    # 17. LDexponential
    def _fit_exp_ld(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        pm = str(o.get("parametrization", "rate"))
        tr = [("rate", "λ", lambda th: th[0])] if pm == "rate" else [("scale", "β", lambda th: 1.0 / th[0])]
        rate0 = float(o["par"]) if pm == "rate" else 1.0 / float(o["par"])
        return _generic_mle(
            x,
            param_names=["rate"],
            starts=[[1.0 / max(float(np.mean(x)), 1e-8)], [rate0]],
            bounds=[(1e-8, None)],
            logpdf_vec=lambda arr, th: stats.expon.logpdf(arr, scale=1.0 / th[0]),
            make_fitted_dist=lambda th: _scipy_cont_dist(stats.expon(scale=1.0 / th[0])),
            transforms=tr,
            ci_level=ci,
        )

    _reg(
        LDDistSpec(
            func_name="LDexponential",
            title="exponential distribution",
            kind="continuous",
            fields=(
                LDFieldDef("parametrization", "parametrization", str, "rate"),
                LDFieldDef("par", "par", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=3.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=1.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: "Parameter must be strictly positive." if float(o["par"]) <= 0.0 else None,
            make_dist=lambda o: _scipy_cont_dist(
                stats.expon(scale=(float(o["par"]) if str(o["parametrization"]) == "scale" else 1.0 / float(o["par"])))
            ),
            pars_support_moments=lambda o: (
                ["scale: β ∈ ℝ⁺" if str(o["parametrization"]) == "scale" else "rate: λ ∈ ℝ⁺"],
                "x ∈ ℝ⁺",
                (
                    "β" if str(o["parametrization"]) == "scale" else "λ⁻¹",
                    "β²" if str(o["parametrization"]) == "scale" else "λ⁻²",
                ),
            ),
            formula_text=lambda o: "f(x; λ) = λ exp(-λx)",
            fit_mle=_fit_exp_ld,
        )
    )

    # 18. LDlaplace
    _reg(
        LDDistSpec(
            func_name="LDlaplace",
            title="Laplace distribution",
            kind="continuous",
            fields=(
                LDFieldDef("mu", "mu", float, 0.0),
                LDFieldDef("beta", "beta", float, 1.0),
            ),
            validate_opts=lambda o: "Scale β must be strictly positive." if float(o["beta"]) <= 0.0 else None,
            make_dist=lambda o: _scipy_cont_dist(stats.laplace(loc=float(o["mu"]), scale=float(o["beta"]))),
            pars_support_moments=lambda o: (
                ["location: μ ∈ ℝ", "scale: β ∈ ℝ⁺"],
                "x ∈ ℝ",
                ("μ", "2β²"),
            ),
            formula_text=lambda o: "f(x; μ, β) = (2β)⁻¹ exp(-|x - μ| / β)",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["mu", "beta"],
                starts=[[float(np.median(x)), max(float(np.mean(np.abs(x - np.median(x)))), 1e-4)], [float(o["mu"]), float(o["beta"])]],
                bounds=[(None, None), (1e-7, None)],
                logpdf_vec=lambda arr, th: stats.laplace.logpdf(arr, loc=th[0], scale=th[1]),
                make_fitted_dist=lambda th: _scipy_cont_dist(stats.laplace(loc=th[0], scale=th[1])),
                transforms=[("mu", "μ", lambda th: th[0]), ("beta", "β", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 19. LDlognormal
    _reg(
        LDDistSpec(
            func_name="LDlognormal",
            title="log-normal distribution",
            kind="continuous",
            fields=(
                LDFieldDef("mu", "mu", float, 0.0),
                LDFieldDef("sigma", "sigma", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=5.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=2.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: "Scale σ must be strictly positive." if float(o["sigma"]) <= 0.0 else None,
            make_dist=lambda o: _scipy_cont_dist(stats.lognorm(s=float(o["sigma"]), scale=math.exp(float(o["mu"])))),
            pars_support_moments=lambda o: (
                ["log-mean: μ ∈ ℝ", "log-sd: σ ∈ ℝ⁺"],
                "x ∈ ℝ⁺",
                ("exp(μ + σ²/2)", "(exp(σ²) - 1) exp(2μ + σ²)"),
            ),
            formula_text=lambda o: "f(x; μ, σ) = (xσ√(2π))⁻¹ exp(-(ln x - μ)² / (2σ²))",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["meanlog", "sdlog"],
                starts=[[float(np.mean(np.log(x))), max(float(np.std(np.log(x))), 1e-4)]],
                bounds=[(None, None), (1e-7, None)],
                logpdf_vec=lambda arr, th: stats.lognorm.logpdf(arr, s=th[1], scale=math.exp(th[0])),
                make_fitted_dist=lambda th: _scipy_cont_dist(stats.lognorm(s=th[1], scale=math.exp(th[0]))),
                transforms=[("meanlog", "μ", lambda th: th[0]), ("sdlog", "σ", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 20. LDlogistic
    _reg(
        LDDistSpec(
            func_name="LDlogistic",
            title="logistic distribution",
            kind="continuous",
            fields=(
                LDFieldDef("mu", "mu", float, 0.0),
                LDFieldDef("sigma", "sigma", float, 1.0),
            ),
            default_min_x=-5.0,
            default_max_x=5.0,
            validate_opts=lambda o: "Scale σ must be strictly positive." if float(o["sigma"]) <= 0.0 else None,
            make_dist=lambda o: _scipy_cont_dist(stats.logistic(loc=float(o["mu"]), scale=float(o["sigma"]))),
            pars_support_moments=lambda o: (
                ["location: μ ∈ ℝ", "scale: σ ∈ ℝ⁺"],
                "x ∈ ℝ",
                ("μ", "σ²π² / 3"),
            ),
            formula_text=lambda o: "f(x; μ, σ) = exp(-(x - μ)/σ) / [σ (1 + exp(-(x - μ)/σ))²]",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["location", "scale"],
                starts=[[float(np.median(x)), max(float(np.std(x, ddof=1)) * math.sqrt(3.0) / math.pi, 1e-3)], [float(o["mu"]), float(o["sigma"])]],
                bounds=[(None, None), (1e-7, None)],
                logpdf_vec=lambda arr, th: stats.logistic.logpdf(arr, loc=th[0], scale=th[1]),
                make_fitted_dist=lambda th: _scipy_cont_dist(stats.logistic(loc=th[0], scale=th[1])),
                transforms=[("location", "μ", lambda th: th[0]), ("scale", "σ", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 21. LDlogLogistic
    def _ll_ab(o: Mapping[str, Any]) -> tuple[float, float]:
        if str(o.get("parametrization", "musigma")) == "musigma":
            return math.exp(float(o["par1"])), 1.0 / float(o["par2"])
        return float(o["par1"]), float(o["par2"])

    def _fit_loglogis_ld(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        pm = str(o.get("parametrization", "musigma"))
        tr = (
            [("mu", "μ", lambda th: math.log(th[0])), ("sigma", "σ", lambda th: 1.0 / th[1])]
            if pm == "musigma"
            else [("alpha", "α", lambda th: th[0]), ("beta", "β", lambda th: th[1])]
        )
        lx = np.log(x)
        a0 = math.exp(float(np.median(lx)))
        b0 = max(math.pi / (max(float(np.std(lx)), 1e-3) * math.sqrt(3.0)), 0.1)
        return _generic_mle(
            x,
            param_names=["alpha", "beta"],
            starts=[[a0, b0], list(_ll_ab(o))],
            bounds=[(1e-7, None), (1e-6, None)],
            logpdf_vec=lambda arr, th: loglogistic_logpdf(arr, th[0], th[1]),
            make_fitted_dist=lambda th: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(loglogistic_logpdf(arr, th[0], th[1])),
                logpdf=lambda arr: loglogistic_logpdf(arr, th[0], th[1]),
                cdf=lambda arr: loglogistic_cdf(arr, th[0], th[1]),
                ppf=lambda p: loglogistic_ppf(p, th[0], th[1]),
                rvs=lambda rng, n: loglogistic_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1]),
            ),
            transforms=tr,
            ci_level=ci,
        )

    _reg(
        LDDistSpec(
            func_name="LDlogLogistic",
            title="log-logistic distribution",
            kind="continuous",
            fields=(
                LDFieldDef("parametrization", "parametrization", str, "musigma"),
                LDFieldDef("par1", "par1", float, 0.0),
                LDFieldDef("par2", "par2", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=3.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=1.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Parameters invalid (σ > 0 for μ, σ; α > 0, β > 0 for α, β)."
                if float(o["par2"]) <= 0.0 or (str(o["parametrization"]) != "musigma" and float(o["par1"]) <= 0.0)
                else None
            ),
            make_dist=lambda o: (lambda a, b: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(loglogistic_logpdf(arr, a, b)),
                logpdf=lambda arr: loglogistic_logpdf(arr, a, b),
                cdf=lambda arr: loglogistic_cdf(arr, a, b),
                ppf=lambda p: loglogistic_ppf(p, a, b),
                rvs=lambda rng, n: loglogistic_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), a, b),
            ))(*_ll_ab(o)),
            pars_support_moments=lambda o: (
                ["log-location: μ ∈ ℝ", "log-scale: σ ∈ ℝ⁺"]
                if str(o["parametrization"]) == "musigma"
                else ["scale: α ∈ ℝ⁺", "shape: β ∈ ℝ⁺"],
                "x ∈ ℝ⁺",
                ("α(π/β)/sin(π/β) if β > 1", "α²[2(π/β)/sin(2π/β) - ((π/β)/sin(π/β))²] if β > 2"),
            ),
            formula_text=lambda o: "f(x; α, β) = (β/α)(x/α)^(β-1) / (1 + (x/α)^β)²",
            fit_mle=_fit_loglogis_ld,
        )
    )

    # 22. LDpareto
    _reg(
        LDDistSpec(
            func_name="LDpareto",
            title="Pareto distribution",
            kind="continuous",
            fields=(
                LDFieldDef("shape", "shape", float, 1.0),
                LDFieldDef("scale", "scale", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=3.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=1.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Shape α and scale β must be strictly positive."
                if float(o["shape"]) <= 0.0 or float(o["scale"]) <= 0.0
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(pareto_logpdf(arr, float(o["shape"]), float(o["scale"]))),
                logpdf=lambda arr: pareto_logpdf(arr, float(o["shape"]), float(o["scale"])),
                cdf=lambda arr: pareto_cdf(arr, float(o["shape"]), float(o["scale"])),
                ppf=lambda p: pareto_ppf(p, float(o["shape"]), float(o["scale"])),
                rvs=lambda rng, n: pareto_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), float(o["shape"]), float(o["scale"])),
            ),
            pars_support_moments=lambda o: (
                ["shape: α ∈ ℝ⁺", "scale: β ∈ ℝ⁺"],
                "x ≥ β",
                ("αβ / (α - 1) if α > 1", "αβ² / [(α - 1)² (α - 2)] if α > 2"),
            ),
            formula_text=lambda o: "f(x; α, β) = α β^α / x^(α+1) for x ≥ β",
            fit_mle=_fit_pareto_analytic,
        )
    )

    # 23. LDamoroso
    def _fit_amoroso_ld(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        pos_theta = float(o["theta"]) >= 0.0
        xmin, xmax = float(np.min(x)), float(np.max(x))
        sd = max(float(np.std(x, ddof=1)), 1e-3)
        if pos_theta:
            bounds = [(xmin - 50.0 * sd, xmin - 1e-7 * max(1.0, abs(xmin))), (1e-6, None), (1e-5, None), (1e-5, None)]
            s1 = [xmin - 0.1 * sd, sd, 2.0, 1.0]
            note = "Scale parameter θ is assumed positive."
        else:
            bounds = [(xmax + 1e-7 * max(1.0, abs(xmax)), xmax + 50.0 * sd), (None, -1e-6), (1e-5, None), (1e-5, None)]
            s1 = [xmax + 0.1 * sd, -sd, 2.0, 1.0]
            note = "Scale parameter θ is assumed negative."
        return _generic_mle(
            x,
            param_names=["a", "theta", "alpha", "beta"],
            starts=[[float(o["a"]), float(o["theta"]), float(o["alpha"]), float(o["beta"])], s1],
            bounds=bounds,
            logpdf_vec=lambda arr, th: amoroso_logpdf(arr, th[0], th[1], th[2], th[3]),
            make_fitted_dist=lambda th: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(amoroso_logpdf(arr, th[0], th[1], th[2], th[3])),
                logpdf=lambda arr: amoroso_logpdf(arr, th[0], th[1], th[2], th[3]),
                cdf=lambda arr: amoroso_cdf(arr, th[0], th[1], th[2], th[3]),
                ppf=lambda p: amoroso_ppf(p, th[0], th[1], th[2], th[3]),
                rvs=lambda rng, n: amoroso_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1], th[2], th[3]),
            ),
            transforms=[
                ("a", "a", lambda th: th[0]),
                ("theta", "θ", lambda th: th[1]),
                ("alpha", "α", lambda th: th[2]),
                ("beta", "β", lambda th: th[3]),
            ],
            ci_level=ci,
            footnotes=[note],
        )

    _reg(
        LDDistSpec(
            func_name="LDamoroso",
            title="Amoroso distribution",
            kind="continuous",
            fields=(
                LDFieldDef("a", "a", float, 0.0),
                LDFieldDef("theta", "theta", float, 1.0),
                LDFieldDef("alpha", "alpha", float, 1.0),
                LDFieldDef("beta", "beta", float, 1.0),
            ),
            validate_opts=lambda o: (
                "Parameters require θ ≠ 0, α > 0, β > 0."
                if float(o["theta"]) == 0.0 or float(o["alpha"]) <= 0.0 or float(o["beta"]) <= 0.0
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(amoroso_logpdf(arr, float(o["a"]), float(o["theta"]), float(o["alpha"]), float(o["beta"]))),
                logpdf=lambda arr: amoroso_logpdf(arr, float(o["a"]), float(o["theta"]), float(o["alpha"]), float(o["beta"])),
                cdf=lambda arr: amoroso_cdf(arr, float(o["a"]), float(o["theta"]), float(o["alpha"]), float(o["beta"])),
                ppf=lambda p: amoroso_ppf(p, float(o["a"]), float(o["theta"]), float(o["alpha"]), float(o["beta"])),
                rvs=lambda rng, n: amoroso_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), float(o["a"]), float(o["theta"]), float(o["alpha"]), float(o["beta"])),
            ),
            pars_support_moments=lambda o: (
                ["location: a ∈ ℝ", "scale: θ ∈ ℝ \\ {0}", "shape: α ∈ ℝ⁺", "shape: β ∈ ℝ⁺"],
                "x > a if θ > 0; x < a if θ < 0",
                ("a + θ Γ(α + 1/β)/Γ(α)", "θ² [Γ(α + 2/β)/Γ(α) - (Γ(α + 1/β)/Γ(α))²]"),
            ),
            formula_text=lambda o: "f(x; a, θ, α, β) = [|β/θ| / Γ(α)] ((x - a)/θ)^(αβ - 1) exp(-((x - a)/θ)^β)",
            fit_mle=_fit_amoroso_ld,
        )
    )

    # 24. LDfrechet
    _reg(
        LDDistSpec(
            func_name="LDfrechet",
            title="Fréchet distribution",
            kind="continuous",
            fields=(
                LDFieldDef("shape", "shape", float, 1.0),
                LDFieldDef("location", "location", float, 0.0),
                LDFieldDef("scale", "scale", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=5.0,
            default_hl_min=1.0,
            default_hl_max=3.0,
            default_lower_max=1.0,
            default_upper_min=1.0,
            validate_opts=lambda o: (
                "Shape α and scale σ must be strictly positive."
                if float(o["shape"]) <= 0.0 or float(o["scale"]) <= 0.0
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(frechet_logpdf(arr, float(o["shape"]), float(o["scale"]), float(o["location"]))),
                logpdf=lambda arr: frechet_logpdf(arr, float(o["shape"]), float(o["scale"]), float(o["location"])),
                cdf=lambda arr: frechet_cdf(arr, float(o["shape"]), float(o["scale"]), float(o["location"])),
                ppf=lambda p: frechet_ppf(p, float(o["shape"]), float(o["scale"]), float(o["location"])),
                rvs=lambda rng, n: frechet_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), float(o["shape"]), float(o["scale"]), float(o["location"])),
            ),
            pars_support_moments=lambda o: (
                ["shape: α ∈ ℝ⁺", "location: μ ∈ ℝ", "scale: σ ∈ ℝ⁺"],
                "x > μ",
                ("μ + σ Γ(1 - 1/α) if α > 1", "σ² [Γ(1 - 2/α) - Γ(1 - 1/α)²] if α > 2"),
            ),
            formula_text=lambda o: "f(x; α, μ, σ) = (α/σ) ((x - μ)/σ)^(-1-α) exp(-((x - μ)/σ)^(-α))",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["shape", "location", "scale"],
                starts=[
                    [float(o["shape"]), float(o["location"]), float(o["scale"])],
                    [2.0, float(np.min(x)) - 0.2 * max(float(np.std(x, ddof=1)), 1e-3), max(float(np.std(x, ddof=1)), 1e-3)],
                ],
                bounds=[(1e-5, None), (float(np.min(x)) - 100.0 * max(float(np.ptp(x)), 1.0), float(np.min(x)) - 1e-7), (1e-6, None)],
                logpdf_vec=lambda arr, th: frechet_logpdf(arr, th[0], th[2], th[1]),
                make_fitted_dist=lambda th: LDRuntimeDist(
                    pdf=lambda arr: _exp_safe(frechet_logpdf(arr, th[0], th[2], th[1])),
                    logpdf=lambda arr: frechet_logpdf(arr, th[0], th[2], th[1]),
                    cdf=lambda arr: frechet_cdf(arr, th[0], th[2], th[1]),
                    ppf=lambda p: frechet_ppf(p, th[0], th[2], th[1]),
                    rvs=lambda rng, n: frechet_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[2], th[1]),
                ),
                transforms=[
                    ("shape", "α", lambda th: th[0]),
                    ("location", "μ", lambda th: th[1]),
                    ("scale", "σ", lambda th: th[2]),
                ],
                ci_level=ci,
            ),
        )
    )

    # 25. LDgumbel
    _reg(
        LDDistSpec(
            func_name="LDgumbel",
            title="Gumbel distribution",
            kind="continuous",
            fields=(
                LDFieldDef("mu", "mu", float, 0.0),
                LDFieldDef("beta", "beta", float, 1.0),
            ),
            default_min_x=-2.0,
            default_max_x=5.0,
            validate_opts=lambda o: "Scale β must be strictly positive." if float(o["beta"]) <= 0.0 else None,
            make_dist=lambda o: _scipy_cont_dist(stats.gumbel_r(loc=float(o["mu"]), scale=float(o["beta"]))),
            pars_support_moments=lambda o: (
                ["location: μ ∈ ℝ", "scale: β ∈ ℝ⁺"],
                "x ∈ ℝ",
                ("μ + βγ", "π²β² / 6"),
            ),
            formula_text=lambda o: "f(x; μ, β) = β⁻¹ exp(-((x - μ)/β + exp(-(x - μ)/β)))",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["mu", "beta"],
                starts=[
                    [float(np.mean(x)) - 0.5772156649 * max(float(np.std(x, ddof=1)) * math.sqrt(6.0) / math.pi, 1e-3), max(float(np.std(x, ddof=1)) * math.sqrt(6.0) / math.pi, 1e-3)],
                    [float(o["mu"]), float(o["beta"])],
                ],
                bounds=[(None, None), (1e-7, None)],
                logpdf_vec=lambda arr, th: stats.gumbel_r.logpdf(arr, loc=th[0], scale=th[1]),
                make_fitted_dist=lambda th: _scipy_cont_dist(stats.gumbel_r(loc=th[0], scale=th[1])),
                transforms=[("location", "μ", lambda th: th[0]), ("scale", "β", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 26. LDgompertz
    _reg(
        LDDistSpec(
            func_name="LDgompertz",
            title="Gompertz distribution",
            kind="continuous",
            fields=(
                LDFieldDef("shape", "shape", float, 1.0),
                LDFieldDef("scale", "scale", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=3.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=1.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Shape η and scale b must be strictly positive."
                if float(o["shape"]) <= 0.0 or float(o["scale"]) <= 0.0
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(gompertz_logpdf(arr, float(o["shape"]), float(o["scale"]))),
                logpdf=lambda arr: gompertz_logpdf(arr, float(o["shape"]), float(o["scale"])),
                cdf=lambda arr: gompertz_cdf(arr, float(o["shape"]), float(o["scale"])),
                ppf=lambda p: gompertz_ppf(p, float(o["shape"]), float(o["scale"])),
                rvs=lambda rng, n: gompertz_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), float(o["shape"]), float(o["scale"])),
            ),
            pars_support_moments=lambda o: (
                ["shape: η ∈ ℝ⁺", "scale: b ∈ ℝ⁺"],
                "x ∈ ℝ⁺",
                ("b⁻¹ exp(η) E₁(η)", "see Gompertz variance"),
            ),
            formula_text=lambda o: "f(x; η, b) = b η exp(η + bx - η exp(bx))",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["shape", "scale"],
                starts=[[float(o["shape"]), float(o["scale"])], [1.0, 1.0 / max(float(np.mean(x)), 1e-3)]],
                bounds=[(1e-6, None), (1e-6, None)],
                logpdf_vec=lambda arr, th: gompertz_logpdf(arr, th[0], th[1]),
                make_fitted_dist=lambda th: LDRuntimeDist(
                    pdf=lambda arr: _exp_safe(gompertz_logpdf(arr, th[0], th[1])),
                    logpdf=lambda arr: gompertz_logpdf(arr, th[0], th[1]),
                    cdf=lambda arr: gompertz_cdf(arr, th[0], th[1]),
                    ppf=lambda p: gompertz_ppf(p, th[0], th[1]),
                    rvs=lambda rng, n: gompertz_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1]),
                ),
                transforms=[("shape", "η", lambda th: th[0]), ("scale", "b", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 27. LDtriangular
    def _fit_tri_ld(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        xmin, xmax = float(np.min(x)), float(np.max(x))
        span = max(xmax - xmin, 1e-3)
        return _generic_mle(
            x,
            param_names=["a", "b", "c"],
            starts=[
                [xmin - 0.05 * span, xmax + 0.05 * span, float(np.median(x))],
                [float(o["a"]), float(o["b"]), float(o["c"])],
            ],
            bounds=[(xmin - 10.0 * span, xmin - 1e-7 * span), (xmax + 1e-7 * span, xmax + 10.0 * span), (xmin, xmax)],
            logpdf_vec=lambda arr, th: triangular_logpdf(arr, th[0], th[1], th[2]),
            make_fitted_dist=lambda th: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(triangular_logpdf(arr, th[0], th[1], th[2])),
                logpdf=lambda arr: triangular_logpdf(arr, th[0], th[1], th[2]),
                cdf=lambda arr: triangular_cdf(arr, th[0], th[1], th[2]),
                ppf=lambda p: triangular_ppf(p, th[0], th[1], th[2]),
                rvs=lambda rng, n: triangular_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1], th[2]),
            ),
            transforms=[("a", "a", lambda th: th[0]), ("b", "b", lambda th: th[1]), ("c", "c", lambda th: th[2])],
            ci_level=ci,
        )

    _reg(
        LDDistSpec(
            func_name="LDtriangular",
            title="triangular distribution",
            kind="continuous",
            fields=(
                LDFieldDef("a", "a", float, -1.0),
                LDFieldDef("b", "b", float, 1.0),
                LDFieldDef("c", "c", float, 0.0),
            ),
            default_min_x=-1.0,
            default_max_x=1.0,
            validate_opts=lambda o: (
                "Parameters must satisfy a < b and a ≤ c ≤ b."
                if not (float(o["a"]) < float(o["b"]) and float(o["a"]) <= float(o["c"]) <= float(o["b"]))
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(triangular_logpdf(arr, float(o["a"]), float(o["b"]), float(o["c"]))),
                logpdf=lambda arr: triangular_logpdf(arr, float(o["a"]), float(o["b"]), float(o["c"])),
                cdf=lambda arr: triangular_cdf(arr, float(o["a"]), float(o["b"]), float(o["c"])),
                ppf=lambda p: triangular_ppf(p, float(o["a"]), float(o["b"]), float(o["c"])),
                rvs=lambda rng, n: triangular_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), float(o["a"]), float(o["b"]), float(o["c"])),
            ),
            pars_support_moments=lambda o: (
                ["minimum: a ∈ ℝ", "maximum: b ∈ ℝ", "mode: c ∈ [a, b]"],
                "x ∈ [a, b]",
                ("(a + b + c) / 3", "(a² + b² + c² - ab - ac - bc) / 18"),
            ),
            formula_text=lambda o: "f(x; a, b, c) = 2(x - a)/[(b - a)(c - a)] for a ≤ x ≤ c; 2(b - x)/[(b - a)(b - c)] for c < x ≤ b",
            fit_mle=_fit_tri_ld,
        )
    )

    # 28. LDwald
    def _fit_wald_ld(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        pm = str(o.get("parametrization", "mulambda"))
        if pm == "mulambda":
            tr = [("mu", "μ", lambda th: th[0]), ("lambda", "λ", lambda th: th[1])]
            notes: list[str] = []
        elif pm == "alphanu":
            tr = [("alpha", "α", lambda th: math.sqrt(th[1])), ("nu", "ν", lambda th: math.sqrt(th[1]) / th[0])]
            notes = ["Parameter σ was fixed to 1."]
        elif pm == "alphasigma":
            tr = [("alpha", "α", lambda th: th[0]), ("sigma", "σ", lambda th: th[0] / math.sqrt(th[1]))]
            notes = ["Parameter ν was fixed to 1."]
        else:
            tr = [("nu", "ν", lambda th: 1.0 / th[0]), ("sigma", "σ", lambda th: 1.0 / math.sqrt(th[1]))]
            notes = ["Parameter α was fixed to 1."]
        mu0 = float(np.mean(x))
        lam0 = 1.0 / max(float(np.mean(((x - mu0) ** 2) / (mu0 * mu0 * x))), 1e-6)
        return _generic_mle(
            x,
            param_names=["mu", "lambda"],
            starts=[[mu0, lam0], list(_wald_mu_lam(o))],
            bounds=[(1e-7, None), (1e-7, None)],
            logpdf_vec=lambda arr, th: wald_logpdf(arr, th[0], th[1]),
            make_fitted_dist=lambda th: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(wald_logpdf(arr, th[0], th[1])),
                logpdf=lambda arr: wald_logpdf(arr, th[0], th[1]),
                cdf=lambda arr: wald_cdf(arr, th[0], th[1]),
                ppf=lambda p: wald_ppf(p, th[0], th[1]),
                rvs=lambda rng, n: wald_rvs(rng, n, th[0], th[1]),
            ),
            transforms=tr,
            ci_level=ci,
            footnotes=notes,
        )

    _reg(
        LDDistSpec(
            func_name="LDwald",
            title="Wald distribution",
            kind="continuous",
            fields=(
                LDFieldDef("parametrization", "parametrization", str, "mulambda"),
                LDFieldDef("par1", "par1", float, 1.0),
                LDFieldDef("par2", "par2", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=3.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=1.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Both parameters must be strictly positive."
                if float(o["par1"]) <= 0.0 or float(o["par2"]) <= 0.0
                else None
            ),
            make_dist=lambda o: (lambda mu, lam: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(wald_logpdf(arr, mu, lam)),
                logpdf=lambda arr: wald_logpdf(arr, mu, lam),
                cdf=lambda arr: wald_cdf(arr, mu, lam),
                ppf=lambda p: wald_ppf(p, mu, lam),
                rvs=lambda rng, n: wald_rvs(rng, n, mu, lam),
            ))(*_wald_mu_lam(o)),
            pars_support_moments=lambda o: (
                [
                    {"mulambda": "mean: μ ∈ ℝ⁺", "nusigma": "drift rate: ν ∈ ℝ⁺"}.get(str(o["parametrization"]), "threshold: α ∈ ℝ⁺"),
                    {"mulambda": "shape: λ ∈ ℝ⁺", "alphanu": "drift rate: ν ∈ ℝ⁺"}.get(str(o["parametrization"]), "noise: σ ∈ ℝ⁺"),
                ],
                "x ∈ ℝ⁺",
                (
                    {"mulambda": "μ", "alphanu": "α/ν", "alphasigma": "α", "nusigma": "1/ν"}[str(o["parametrization"])],
                    {"mulambda": "μ³/λ", "alphanu": "α/ν³", "alphasigma": "ασ²", "nusigma": "σ²/ν³"}[str(o["parametrization"])],
                ),
            ),
            formula_text=lambda o: "f(x; μ, λ) = √(λ / (2πx³)) exp(-λ(x - μ)² / (2μ²x))",
            fit_mle=_fit_wald_ld,
        )
    )

    # 29. LDweibull
    _reg(
        LDDistSpec(
            func_name="LDweibull",
            title="Weibull distribution",
            kind="continuous",
            fields=(
                LDFieldDef("shape", "shape", float, 1.0),
                LDFieldDef("scale", "scale", float, 1.0),
            ),
            default_min_x=0.0,
            default_max_x=3.0,
            default_hl_min=1.0,
            default_hl_max=2.0,
            default_lower_max=1.0,
            default_upper_min=1.0,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Shape k and scale λ must be strictly positive."
                if float(o["shape"]) <= 0.0 or float(o["scale"]) <= 0.0
                else None
            ),
            make_dist=lambda o: _scipy_cont_dist(stats.weibull_min(c=float(o["shape"]), scale=float(o["scale"]))),
            pars_support_moments=lambda o: (
                ["shape: k ∈ ℝ⁺", "scale: λ ∈ ℝ⁺"],
                "x ∈ ℝ⁺",
                ("λ Γ(1 + 1/k)", "λ² [Γ(1 + 2/k) - Γ(1 + 1/k)²]"),
            ),
            formula_text=lambda o: "f(x; k, λ) = (k/λ)(x/λ)^(k-1) exp(-(x/λ)^k)",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["shape", "scale"],
                starts=[[float(o["shape"]), float(o["scale"])], [1.5, float(np.mean(x))]],
                bounds=[(1e-6, None), (1e-7, None)],
                logpdf_vec=lambda arr, th: stats.weibull_min.logpdf(arr, c=th[0], scale=th[1]),
                make_fitted_dist=lambda th: _scipy_cont_dist(stats.weibull_min(c=th[0], scale=th[1])),
                transforms=[("shape", "k", lambda th: th[0]), ("scale", "λ", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 30. LDmixtureNormalNormal
    _reg(
        LDDistSpec(
            func_name="LDmixtureNormalNormal",
            title="mixture of two normal distributions",
            kind="continuous",
            fields=(
                LDFieldDef("pi", "pi", float, 0.5),
                LDFieldDef("mu1", "mu1", float, -3.0),
                LDFieldDef("sigma1", "sigma1", float, 1.0),
                LDFieldDef("mu2", "mu2", float, 3.0),
                LDFieldDef("sigma2", "sigma2", float, 1.0),
            ),
            default_min_x=-5.0,
            default_max_x=5.0,
            default_hl_min=0.0,
            default_hl_max=3.0,
            validate_opts=lambda o: (
                "Parameters require 0 ≤ π ≤ 1, σ₁ > 0, σ₂ > 0."
                if not (0.0 <= float(o["pi"]) <= 1.0) or float(o["sigma1"]) <= 0.0 or float(o["sigma2"]) <= 0.0
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(mix_norm_norm_logpdf(arr, float(o["pi"]), float(o["mu1"]), float(o["sigma1"]), float(o["mu2"]), float(o["sigma2"]))),
                logpdf=lambda arr: mix_norm_norm_logpdf(arr, float(o["pi"]), float(o["mu1"]), float(o["sigma1"]), float(o["mu2"]), float(o["sigma2"])),
                cdf=lambda arr: mix_norm_norm_cdf(arr, float(o["pi"]), float(o["mu1"]), float(o["sigma1"]), float(o["mu2"]), float(o["sigma2"])),
                ppf=lambda p: mix_norm_norm_ppf(p, float(o["pi"]), float(o["mu1"]), float(o["sigma1"]), float(o["mu2"]), float(o["sigma2"])),
                rvs=lambda rng, n: np.where(
                    rng.random(n) < float(o["pi"]),
                    rng.normal(float(o["mu1"]), float(o["sigma1"]), size=n),
                    rng.normal(float(o["mu2"]), float(o["sigma2"]), size=n),
                ),
            ),
            pars_support_moments=lambda o: (
                ["weight: π ∈ [0, 1]", "means: μ₁, μ₂ ∈ ℝ", "std. deviations: σ₁, σ₂ ∈ ℝ⁺"],
                "x ∈ ℝ",
                ("πμ₁ + (1 - π)μ₂", "π(σ₁² + μ₁²) + (1 - π)(σ₂² + μ₂²) - [πμ₁ + (1 - π)μ₂]²"),
            ),
            formula_text=lambda o: "f(x; π, μ₁, σ₁, μ₂, σ₂) = π N(x; μ₁, σ₁²) + (1 - π) N(x; μ₂, σ₂²)",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["pi", "mu1", "sigma1", "mu2", "sigma2"],
                starts=[
                    [float(o["pi"]), float(o["mu1"]), float(o["sigma1"]), float(o["mu2"]), float(o["sigma2"])],
                    _em_init_mix_norm_norm(x),
                ],
                bounds=[(1e-5, 1.0 - 1e-5), (None, None), (1e-5, None), (None, None), (1e-5, None)],
                logpdf_vec=lambda arr, th: mix_norm_norm_logpdf(arr, th[0], th[1], th[2], th[3], th[4]),
                make_fitted_dist=lambda th: LDRuntimeDist(
                    pdf=lambda arr: _exp_safe(mix_norm_norm_logpdf(arr, th[0], th[1], th[2], th[3], th[4])),
                    logpdf=lambda arr: mix_norm_norm_logpdf(arr, th[0], th[1], th[2], th[3], th[4]),
                    cdf=lambda arr: mix_norm_norm_cdf(arr, th[0], th[1], th[2], th[3], th[4]),
                    ppf=lambda p: mix_norm_norm_ppf(p, th[0], th[1], th[2], th[3], th[4]),
                    rvs=lambda rng, n: np.where(
                        rng.random(n) < th[0], rng.normal(th[1], th[2], size=n), rng.normal(th[3], th[4], size=n)
                    ),
                ),
                transforms=[
                    ("pi", "π", lambda th: th[0]),
                    ("mu1", "μ₁", lambda th: th[1]),
                    ("sigma1", "σ₁", lambda th: th[2]),
                    ("mu2", "μ₂", lambda th: th[3]),
                    ("sigma2", "σ₂", lambda th: th[4]),
                ],
                ci_level=ci,
            ),
        )
    )

    # 31. LDmixtureNormalUniform (lowerBoundPar and upperBoundPar fixed during MLE)
    _reg(
        LDDistSpec(
            func_name="LDmixtureNormalUniform",
            title="mixture of normal and uniform distributions",
            kind="continuous",
            fields=(
                LDFieldDef("pi", "pi", float, 0.5),
                LDFieldDef("mu", "mu", float, 0.0),
                LDFieldDef("sigma", "sigma", float, 1.0),
                LDFieldDef("lower_bound_par", "lowerBoundPar", float, -10.0),
                LDFieldDef("upper_bound_par", "upperBoundPar", float, 10.0),
            ),
            default_min_x=-5.0,
            default_max_x=5.0,
            default_hl_min=0.0,
            default_hl_max=3.0,
            validate_opts=lambda o: (
                "Parameters require 0 ≤ π ≤ 1, σ > 0, and a < b."
                if not (0.0 <= float(o["pi"]) <= 1.0)
                or float(o["sigma"]) <= 0.0
                or float(o["lowerBoundPar"]) >= float(o["upperBoundPar"])
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(mix_norm_unif_logpdf(arr, float(o["pi"]), float(o["mu"]), float(o["sigma"]), float(o["lowerBoundPar"]), float(o["upperBoundPar"]))),
                logpdf=lambda arr: mix_norm_unif_logpdf(arr, float(o["pi"]), float(o["mu"]), float(o["sigma"]), float(o["lowerBoundPar"]), float(o["upperBoundPar"])),
                cdf=lambda arr: mix_norm_unif_cdf(arr, float(o["pi"]), float(o["mu"]), float(o["sigma"]), float(o["lowerBoundPar"]), float(o["upperBoundPar"])),
                ppf=lambda p: mix_norm_unif_ppf(p, float(o["pi"]), float(o["mu"]), float(o["sigma"]), float(o["lowerBoundPar"]), float(o["upperBoundPar"])),
                rvs=lambda rng, n: np.where(
                    rng.random(n) < float(o["pi"]),
                    rng.normal(float(o["mu"]), float(o["sigma"]), size=n),
                    rng.uniform(float(o["lowerBoundPar"]), float(o["upperBoundPar"]), size=n),
                ),
            ),
            pars_support_moments=lambda o: (
                ["weight: π ∈ [0, 1]", "mean: μ ∈ ℝ", "std. deviation: σ ∈ ℝ⁺", "uniform bounds: a < b"],
                "x ∈ ℝ",
                ("πμ + (1 - π)(a + b)/2", "π(σ² + μ²) + (1 - π)((b - a)²/12 + ((a + b)/2)²) - E(X)²"),
            ),
            formula_text=lambda o: "f(x; π, μ, σ, a, b) = π N(x; μ, σ²) + (1 - π) U(x; a, b)",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["pi", "mu", "sigma"],
                starts=[
                    [float(o["pi"]), float(o["mu"]), float(o["sigma"])],
                    [0.7, float(np.median(x)), max(float(np.std(x, ddof=1)) * 0.5, 1e-3)],
                ],
                bounds=[(1e-5, 1.0 - 1e-5), (None, None), (1e-5, None)],
                logpdf_vec=lambda arr, th: mix_norm_unif_logpdf(
                    arr, th[0], th[1], th[2], float(o["lowerBoundPar"]), float(o["upperBoundPar"])
                ),
                make_fitted_dist=lambda th: LDRuntimeDist(
                    pdf=lambda arr: _exp_safe(mix_norm_unif_logpdf(arr, th[0], th[1], th[2], float(o["lowerBoundPar"]), float(o["upperBoundPar"]))),
                    logpdf=lambda arr: mix_norm_unif_logpdf(arr, th[0], th[1], th[2], float(o["lowerBoundPar"]), float(o["upperBoundPar"])),
                    cdf=lambda arr: mix_norm_unif_cdf(arr, th[0], th[1], th[2], float(o["lowerBoundPar"]), float(o["upperBoundPar"])),
                    ppf=lambda p: mix_norm_unif_ppf(p, th[0], th[1], th[2], float(o["lowerBoundPar"]), float(o["upperBoundPar"])),
                    rvs=lambda rng, n: np.where(
                        rng.random(n) < th[0],
                        rng.normal(th[1], th[2], size=n),
                        rng.uniform(float(o["lowerBoundPar"]), float(o["upperBoundPar"]), size=n),
                    ),
                ),
                transforms=[
                    ("pi", "π", lambda th: th[0]),
                    ("mu", "μ", lambda th: th[1]),
                    ("sigma", "σ", lambda th: th[2]),
                ],
                ci_level=ci,
                footnotes=[
                    f"Parameter a was fixed at value {float(o['lowerBoundPar']):.4g}, parameter b was fixed at value {float(o['upperBoundPar']):.4g}."
                ],
            ),
        )
    )

    # ── 9 Discrete Distributions ──

    # 32. LDbernoulli (factor / binary nominal)
    def _fit_bernoulli(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        # x contains 0/1 codes corresponding to level 0 and level 1
        n = len(x)
        p1 = float(np.mean(x))
        p0 = 1.0 - p1
        se = math.sqrt(max(p1 * p0 / float(n), 0.0))
        z = float(stats.norm.ppf(0.5 + 0.5 * ci))
        levels = o.get("_factor_levels", ["0", "1"])
        rows = [
            {"par": "prob0", "parName": f"p ({levels[0]})", "estimate": p0, "se": se, "lower": p0 - z * se, "upper": p0 + z * se},
            {"par": "prob1", "parName": f"p ({levels[1]})", "estimate": p1, "se": se, "lower": p1 - z * se, "upper": p1 + z * se},
        ]
        return {
            "theta": [p1],
            "param_names": ["prob"],
            "rows": rows,
            "fitted_dist": _scipy_disc_dist(stats.binom(n=1, p=p1)),
            "converged": True,
            "se_possible": True,
            "ci_possible": True,
            "delta_method": True,
            "footnotes": [],
        }

    _reg(
        LDDistSpec(
            func_name="LDbernoulli",
            title="Bernoulli distribution",
            kind="factor",
            sim_column_type="nominal",
            fields=(LDFieldDef("prob", "prob", float, 0.5),),
            default_min_x=0.0,
            default_max_x=1.0,
            default_hl_min=0,
            default_hl_max=1,
            support_bounds=lambda o: (0.0, 1.0),
            validate_opts=lambda o: "Probability p must be in [0, 1]." if not (0.0 <= float(o["prob"]) <= 1.0) else None,
            make_dist=lambda o: _scipy_disc_dist(stats.binom(n=1, p=float(o["prob"]))),
            pars_support_moments=lambda o: (
                ["probability of success: p ∈ [0, 1]"],
                "x ∈ {0, 1}",
                ("p", "p(1 - p)"),
            ),
            formula_text=lambda o: "P(X = x; p) = p^x (1 - p)^(1 - x)",
            fit_mle=_fit_bernoulli,
        )
    )

    # 33. LDbinomial
    def _fit_binomial(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        size = int(o["size"])
        n = len(x)
        total = n * size
        p_hat = min(max(float(np.sum(x)) / float(total), 0.0), 1.0) if total > 0 else 0.0
        se = math.sqrt(max(p_hat * (1.0 - p_hat) / float(total), 0.0)) if total > 0 else None
        z = float(stats.norm.ppf(0.5 + 0.5 * ci))
        lo = p_hat - z * se if se is not None else None
        hi = p_hat + z * se if se is not None else None
        return {
            "theta": [p_hat],
            "param_names": ["prob"],
            "rows": [{"par": "prob", "parName": "p", "estimate": p_hat, "se": se, "lower": lo, "upper": hi}],
            "fitted_dist": _scipy_disc_dist(stats.binom(n=size, p=p_hat)),
            "converged": True,
            "se_possible": True,
            "ci_possible": True,
            "delta_method": True,
            "footnotes": [f"Parameter n was fixed at value {size}."],
        }

    _reg(
        LDDistSpec(
            func_name="LDbinomial",
            title="binomial distribution",
            kind="discrete",
            fields=(
                LDFieldDef("prob", "prob", float, 0.5),
                LDFieldDef("size", "size", int, 10),
            ),
            default_min_x=0.0,
            default_max_x=10.0,
            default_hl_min=0,
            default_hl_max=10,
            support_bounds=lambda o: (0.0, float(int(o["size"]))),
            validate_opts=lambda o: (
                "Parameters require 0 ≤ p ≤ 1 and n ≥ 0."
                if not (0.0 <= float(o["prob"]) <= 1.0) or int(o["size"]) < 0
                else None
            ),
            make_dist=lambda o: _scipy_disc_dist(stats.binom(n=int(o["size"]), p=float(o["prob"]))),
            pars_support_moments=lambda o: (
                ["probability of success: p ∈ [0, 1]", "number of trials: n ∈ ℤ, n ≥ 0"],
                "x ∈ {0, 1, ..., n}",
                ("np", "np(1 - p)"),
            ),
            formula_text=lambda o: "P(X = x; n, p) = C(n, x) p^x (1 - p)^(n - x)",
            fit_mle=_fit_binomial,
        )
    )

    # 34. LDbetaBinomial
    _reg(
        LDDistSpec(
            func_name="LDbetaBinomial",
            title="beta-binomial distribution",
            kind="discrete",
            fields=(
                LDFieldDef("alpha", "alpha", float, 1.0),
                LDFieldDef("beta", "beta", float, 1.0),
                LDFieldDef("size", "size", int, 10),
            ),
            default_min_x=0.0,
            default_max_x=10.0,
            default_hl_min=0,
            default_hl_max=10,
            support_bounds=lambda o: (0.0, float(int(o["size"]))),
            validate_opts=lambda o: (
                "Parameters require α > 0, β > 0, and n ≥ 0."
                if float(o["alpha"]) <= 0.0 or float(o["beta"]) <= 0.0 or int(o["size"]) < 0
                else None
            ),
            make_dist=lambda o: _scipy_disc_dist(stats.betabinom(n=int(o["size"]), a=float(o["alpha"]), b=float(o["beta"]))),
            pars_support_moments=lambda o: (
                ["shape: α ∈ ℝ⁺", "shape: β ∈ ℝ⁺", "number of trials: n ∈ ℤ, n ≥ 0"],
                "x ∈ {0, 1, ..., n}",
                ("nα / (α + β)", "nαβ(α + β + n) / [(α + β)² (α + β + 1)]"),
            ),
            formula_text=lambda o: "P(X = x; n, α, β) = C(n, x) B(x + α, n - x + β) / B(α, β)",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["alpha", "beta"],
                starts=[[float(o["alpha"]), float(o["beta"])], [2.0, 2.0]],
                bounds=[(1e-5, None), (1e-5, None)],
                logpdf_vec=lambda arr, th: stats.betabinom.logpmf(arr, n=int(o["size"]), a=th[0], b=th[1]),
                make_fitted_dist=lambda th: _scipy_disc_dist(stats.betabinom(n=int(o["size"]), a=th[0], b=th[1])),
                transforms=[("alpha", "α", lambda th: th[0]), ("beta", "β", lambda th: th[1])],
                ci_level=ci,
                footnotes=[f"Parameter n was fixed at value {int(o['size'])}."],
            ),
        )
    )

    # 35. LDpoisson
    _reg(
        LDDistSpec(
            func_name="LDpoisson",
            title="Poisson distribution",
            kind="discrete",
            fields=(LDFieldDef("lam", "lambda", float, 1.0),),
            default_min_x=0.0,
            default_max_x=5.0,
            default_hl_min=0,
            default_hl_max=5,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: "Rate λ must be strictly positive." if float(o["lambda"]) <= 0.0 else None,
            make_dist=lambda o: _scipy_disc_dist(stats.poisson(mu=float(o["lambda"]))),
            pars_support_moments=lambda o: (
                ["rate: λ ∈ ℝ⁺"],
                "x ∈ {0, 1, 2, ...}",
                ("λ", "λ"),
            ),
            formula_text=lambda o: "P(X = x; λ) = λ^x exp(-λ) / x!",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["lambda"],
                starts=[[max(float(np.mean(x)), 1e-6)]],
                bounds=[(1e-7, None)],
                logpdf_vec=lambda arr, th: stats.poisson.logpmf(arr, mu=th[0]),
                make_fitted_dist=lambda th: _scipy_disc_dist(stats.poisson(mu=th[0])),
                transforms=[("lambda", "λ", lambda th: th[0])],
                ci_level=ci,
            ),
        )
    )

    # 36. LDnegbinomial
    def _fit_nbinom_ld(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        pm = str(o.get("parametrization", "prob"))
        tr = (
            [("size", "k", lambda th: th[0]), ("prob", "p", lambda th: th[0] / (th[0] + th[1]))]
            if pm == "prob"
            else [("size", "φ", lambda th: th[0]), ("mu", "μ", lambda th: th[1])]
        )
        m = max(float(np.mean(x)), 1e-4)
        v = float(np.var(x, ddof=1))
        sz0 = max((m * m) / max(v - m, 1e-3), 0.2) if v > m else 5.0
        return _generic_mle(
            x,
            param_names=["size", "mu"],
            starts=[[float(o["size"]), max(_nbinom_mu(o), 1e-4)], [sz0, m]],
            bounds=[(1e-5, None), (1e-6, None)],
            logpdf_vec=lambda arr, th: stats.nbinom.logpmf(arr, n=th[0], p=th[0] / (th[0] + th[1])),
            make_fitted_dist=lambda th: _scipy_disc_dist(stats.nbinom(n=th[0], p=th[0] / (th[0] + th[1]))),
            transforms=tr,
            ci_level=ci,
        )

    _reg(
        LDDistSpec(
            func_name="LDnegbinomial",
            title="negative binomial distribution",
            kind="discrete",
            fields=(
                LDFieldDef("parametrization", "parametrization", str, "prob"),
                LDFieldDef("size", "size", float, 1.0),
                LDFieldDef("par", "par", float, 0.5),
            ),
            default_min_x=0.0,
            default_max_x=5.0,
            default_hl_min=0,
            default_hl_max=5,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Parameters require size > 0 and valid probability/mean."
                if float(o["size"]) <= 0.0
                or float(o["par"]) <= 0.0
                or (str(o["parametrization"]) == "prob" and float(o["par"]) >= 1.0)
                else None
            ),
            make_dist=lambda o: (lambda sz, mu: _scipy_disc_dist(stats.nbinom(n=sz, p=sz / (sz + mu))))(
                float(o["size"]), _nbinom_mu(o)
            ),
            pars_support_moments=lambda o: (
                ["number of successes: k ∈ ℝ⁺", "probability of success: p ∈ (0, 1)"]
                if str(o["parametrization"]) == "prob"
                else ["dispersion: φ ∈ ℝ⁺", "mean: μ ∈ ℝ⁺"],
                "x ∈ {0, 1, 2, ...}",
                (
                    "pk / (1 - p)" if str(o["parametrization"]) == "prob" else "μ",
                    "pk / (1 - p)²" if str(o["parametrization"]) == "prob" else "μ + μ²/φ",
                ),
            ),
            formula_text=lambda o: "P(X = x; φ, μ) = Γ(x + φ) / [Γ(φ) x!] (φ/(φ+μ))^φ (μ/(φ+μ))^x",
            fit_mle=_fit_nbinom_ld,
        )
    )

    # 37. LDpoissonZeroInflated
    _reg(
        LDDistSpec(
            func_name="LDpoissonZeroInflated",
            title="zero-inflated Poisson distribution",
            kind="discrete",
            fields=(
                LDFieldDef("prob", "prob", float, 0.25),
                LDFieldDef("lam", "lambda", float, 3.0),
            ),
            default_min_x=0.0,
            default_max_x=5.0,
            default_hl_min=0,
            default_hl_max=5,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Parameters require 0 ≤ π ≤ 1 and λ > 0."
                if not (0.0 <= float(o["prob"]) <= 1.0) or float(o["lambda"]) <= 0.0
                else None
            ),
            make_dist=lambda o: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(zip_logpmf(arr, float(o["prob"]), float(o["lambda"]))),
                logpdf=lambda arr: zip_logpmf(arr, float(o["prob"]), float(o["lambda"])),
                cdf=lambda arr: zip_cdf(arr, float(o["prob"]), float(o["lambda"])),
                ppf=lambda p: zip_ppf(p, float(o["prob"]), float(o["lambda"])),
                rvs=lambda rng, n: np.where(rng.random(n) < float(o["prob"]), 0, rng.poisson(float(o["lambda"]), size=n)),
            ),
            pars_support_moments=lambda o: (
                ["zero-inflation probability: π ∈ [0, 1]", "rate: λ ∈ ℝ⁺"],
                "x ∈ {0, 1, 2, ...}",
                ("(1 - π)λ", "λ(1 - π)(1 + πλ)"),
            ),
            formula_text=lambda o: "P(X = 0) = π + (1 - π)e^(-λ); P(X = x) = (1 - π)λ^x e^(-λ)/x! for x ≥ 1",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["prob", "lambda"],
                starts=[
                    [float(o["prob"]), float(o["lambda"])],
                    [min(max(float(np.mean(x == 0)) * 0.5, 0.05), 0.9), max(float(np.mean(x[x > 0])) if np.any(x > 0) else 1.0, 0.2)],
                ],
                bounds=[(1e-6, 1.0 - 1e-6), (1e-6, None)],
                logpdf_vec=lambda arr, th: zip_logpmf(arr, th[0], th[1]),
                make_fitted_dist=lambda th: LDRuntimeDist(
                    pdf=lambda arr: _exp_safe(zip_logpmf(arr, th[0], th[1])),
                    logpdf=lambda arr: zip_logpmf(arr, th[0], th[1]),
                    cdf=lambda arr: zip_cdf(arr, th[0], th[1]),
                    ppf=lambda p: zip_ppf(p, th[0], th[1]),
                    rvs=lambda rng, n: np.where(rng.random(n) < th[0], 0, rng.poisson(th[1], size=n)),
                ),
                transforms=[("prob", "π", lambda th: th[0]), ("lambda", "λ", lambda th: th[1])],
                ci_level=ci,
            ),
        )
    )

    # 38. LDnegbinomialZeroInflated
    def _fit_zinb_ld(x: np.ndarray, o: Mapping[str, Any], ci: float) -> dict[str, Any]:
        pm = str(o.get("parametrization", "prob"))
        tr = (
            [("pi", "π", lambda th: th[0]), ("size", "k", lambda th: th[1]), ("prob", "p", lambda th: th[1] / (th[1] + th[2]))]
            if pm == "prob"
            else [("pi", "π", lambda th: th[0]), ("size", "φ", lambda th: th[1]), ("mu", "μ", lambda th: th[2])]
        )
        pos_x = x[x > 0]
        m = max(float(np.mean(pos_x)) if len(pos_x) > 0 else 1.0, 0.2)
        return _generic_mle(
            x,
            param_names=["pi", "size", "mu"],
            starts=[
                [float(o["pi"]), float(o["size"]), max(_nbinom_mu(o), 1e-3)],
                [min(max(float(np.mean(x == 0)) * 0.5, 0.05), 0.9), 2.0, m],
            ],
            bounds=[(1e-6, 1.0 - 1e-6), (1e-5, None), (1e-6, None)],
            logpdf_vec=lambda arr, th: zinb_logpmf(arr, th[0], th[1], th[2]),
            make_fitted_dist=lambda th: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(zinb_logpmf(arr, th[0], th[1], th[2])),
                logpdf=lambda arr: zinb_logpmf(arr, th[0], th[1], th[2]),
                cdf=lambda arr: zinb_cdf(arr, th[0], th[1], th[2]),
                ppf=lambda p: zinb_ppf(p, th[0], th[1], th[2]),
                rvs=lambda rng, n: np.where(
                    rng.random(n) < th[0], 0, stats.nbinom.rvs(n=th[1], p=th[1] / (th[1] + th[2]), size=n, random_state=rng)
                ),
            ),
            transforms=tr,
            ci_level=ci,
        )

    _reg(
        LDDistSpec(
            func_name="LDnegbinomialZeroInflated",
            title="zero-inflated negative binomial distribution",
            kind="discrete",
            fields=(
                LDFieldDef("parametrization", "parametrization", str, "prob"),
                LDFieldDef("pi", "pi", float, 0.25),
                LDFieldDef("size", "size", float, 5.0),
                LDFieldDef("par", "par", float, 0.5),
            ),
            default_min_x=0.0,
            default_max_x=10.0,
            default_hl_min=0,
            default_hl_max=5,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: (
                "Parameters require 0 ≤ π ≤ 1, size > 0, and valid probability/mean."
                if not (0.0 <= float(o["pi"]) <= 1.0)
                or float(o["size"]) <= 0.0
                or float(o["par"]) <= 0.0
                or (str(o["parametrization"]) == "prob" and float(o["par"]) >= 1.0)
                else None
            ),
            make_dist=lambda o: (lambda pi, sz, mu: LDRuntimeDist(
                pdf=lambda arr: _exp_safe(zinb_logpmf(arr, pi, sz, mu)),
                logpdf=lambda arr: zinb_logpmf(arr, pi, sz, mu),
                cdf=lambda arr: zinb_cdf(arr, pi, sz, mu),
                ppf=lambda p: zinb_ppf(p, pi, sz, mu),
                rvs=lambda rng, n: np.where(
                    rng.random(n) < pi, 0, stats.nbinom.rvs(n=sz, p=sz / (sz + mu), size=n, random_state=rng)
                ),
            ))(float(o["pi"]), float(o["size"]), _nbinom_mu(o)),
            pars_support_moments=lambda o: (
                ["zero-inflation: π ∈ [0, 1]", "dispersion/successes: φ ∈ ℝ⁺", "mean/prob"],
                "x ∈ {0, 1, 2, ...}",
                ("(1 - π)μ", "(1 - π)μ (1 + πμ + μ/φ)"),
            ),
            formula_text=lambda o: "P(X = 0) = π + (1 - π)NB(0); P(X = x) = (1 - π)NB(x) for x ≥ 1",
            fit_mle=_fit_zinb_ld,
        )
    )

    # 39. LDgeometric (R support {0, 1, 2, ...}: P(X=k) = p (1-p)^k)
    _reg(
        LDDistSpec(
            func_name="LDgeometric",
            title="geometric distribution",
            kind="discrete",
            fields=(LDFieldDef("prob", "prob", float, 0.5),),
            default_min_x=0.0,
            default_max_x=5.0,
            default_hl_min=0,
            default_hl_max=5,
            support_bounds=lambda o: (0.0, math.inf),
            validate_opts=lambda o: "Probability p must be in (0, 1]." if not (0.0 < float(o["prob"]) <= 1.0) else None,
            make_dist=lambda o: _scipy_disc_dist(stats.geom(p=float(o["prob"]), loc=-1)),
            pars_support_moments=lambda o: (
                ["probability of success: p ∈ (0, 1]"],
                "x ∈ {0, 1, 2, ...}",
                ("(1 - p) / p", "(1 - p) / p²"),
            ),
            formula_text=lambda o: "P(X = x; p) = p (1 - p)^x for x ∈ {0, 1, 2, ...}",
            fit_mle=lambda x, o, ci: _generic_mle(
                x,
                param_names=["prob"],
                starts=[[1.0 / (1.0 + float(np.mean(x)))]],
                bounds=[(1e-7, 1.0 - 1e-9)],
                logpdf_vec=lambda arr, th: stats.geom.logpmf(arr, p=th[0], loc=-1),
                make_fitted_dist=lambda th: _scipy_disc_dist(stats.geom(p=th[0], loc=-1)),
                transforms=[("prob", "p", lambda th: th[0])],
                ci_level=ci,
            ),
        )
    )

    # 40. LDhypergeometric (no MLE/AssessFit in Classic JASP)
    _reg(
        LDDistSpec(
            func_name="LDhypergeometric",
            title="hypergeometric distribution",
            kind="discrete",
            sim_column_type="ordinal",
            has_mle=False,
            fields=(
                LDFieldDef("size", "size", int, 10),
                LDFieldDef("success", "success", int, 5),
                LDFieldDef("draws", "draws", int, 5),
            ),
            default_min_x=0.0,
            default_max_x=5.0,
            default_hl_min=0,
            default_hl_max=5,
            support_bounds=lambda o: (0.0, float(int(o["size"]))),
            validate_opts=lambda o: (
                "Parameters require N ≥ 0, 0 ≤ K ≤ N, and 0 ≤ n ≤ N."
                if int(o["size"]) < 0
                or not (0 <= int(o["success"]) <= int(o["size"]))
                or not (0 <= int(o["draws"]) <= int(o["size"]))
                else None
            ),
            make_dist=lambda o: _scipy_disc_dist(
                stats.hypergeom(M=int(o["size"]), n=int(o["success"]), N=int(o["draws"]))
            ),
            pars_support_moments=lambda o: (
                [
                    "population size: N ∈ {0, 1, 2, ...}",
                    "number of success states: K ∈ {0, 1, ..., N}",
                    "number of draws: n ∈ {0, 1, ..., N}",
                ],
                "x ∈ {max(0, n + K - N), ..., min(n, K)}",
                ("n × K / N", "n × (K/N) × ((N - K)/N) × (N - n) / (N - 1)"),
            ),
            formula_text=lambda o: "P(X = x; N, K, n) = C(K, x) C(N - K, n - x) / C(N, n)",
        )
    )

    return specs


LD_SPECS: dict[str, LDDistSpec] = _build_ld_specs()

__all__ = ["LD_SPECS", "LDDistSpec", "LDFieldDef", "LDRuntimeDist"]
