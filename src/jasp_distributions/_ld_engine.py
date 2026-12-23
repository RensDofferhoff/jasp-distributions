"""Shared execution engine and Pydantic option factory for all 40 `LD*` distribution analyses."""

from __future__ import annotations

import math
from typing import Any, Literal, Mapping

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator
from scipy import stats

import jasp

from ._common import (
    ad_norm_test,
    build_discrete_empirical_bar_chart,
    build_ecdf_cdf_chart,
    build_empirical_hist_chart,
    build_factor_bar_chart,
    build_hist_density_chart,
    build_pp_chart,
    build_qq_chart,
    build_theoretical_cdf_chart,
    build_theoretical_cmf_chart,
    build_theoretical_pdf_chart,
    build_theoretical_pmf_chart,
    build_theoretical_qf_chart,
    chi_square_discrete_test,
    coerce_int_seed,
    coerce_single_str,
    composite_ad_test,
    composite_cvm_test,
    cvm_norm_test,
    extract_factor_column,
    extract_numeric_column,
    ks_test_from_cdf,
    lilliefors_test,
    normalize_ci_level,
    r_quantile,
    shapiro_francia_test,
    shapiro_wilk_test,
    unwrap_qml,
)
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
from ._ld_specs import LD_SPECS, LDDistSpec, LDRuntimeDist, _exp_safe, _scipy_cont_dist, _scipy_disc_dist


# ── Base Pydantic Options Model ──────────────────────────────────────────────


class LDCommonOptions(BaseModel):
    """Common QML options shared across all 40 `LD*` distribution forms."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # Show Distribution display toggles
    explanatory_text: bool = Field(default=False, alias="explanatoryText")
    pars_support_moments: bool = Field(default=False, alias="parsSupportMoments")
    formulas: bool = False
    plot_pdf: bool = Field(default=True, alias="plotPDF")
    plot_cdf: bool = Field(default=False, alias="plotCDF")
    plot_qf: bool = Field(default=False, alias="plotQF")
    plot_pmf: bool = Field(default=True, alias="plotPMF")
    plot_cmf: bool = Field(default=False, alias="plotCMF")

    # LDOptions / highlight controls
    min_x: float = -3.0
    max_x: float = 3.0
    highlight_density: bool = Field(default=False, alias="highlightDensity")
    highlight_probability: bool = Field(default=False, alias="highlightProbability")
    highlight_type: Literal["minmax", "lower", "upper"] = Field(default="minmax", alias="highlightType")
    min: float = 0.0
    max: float = 1.0
    lower_max: float = 0.0
    upper_min: float = 0.0

    # LDGenerateDisplayData
    new_variable_name: str = Field(default="", alias="newVariableName")
    sample_size: int = Field(default=100, ge=0, alias="sampleSize")
    simulate_now: bool = Field(default=False, alias="simulateNow")
    simulate_now_button: Any = Field(default=None, alias="simulateNowButton")
    variable: str = ""
    summary: bool = True
    moments: bool = False
    moments_up_to: int = Field(default=2, ge=1, le=50, alias="momentsUpTo")
    histogram: bool = False
    histogram_bins: int = Field(default=30, ge=1, le=10_000, alias="histogramBins")
    ecdf: bool = False

    # LDEstimateParameters
    method_mle: bool = Field(default=False, alias="methodMLE")
    output_estimates: bool = Field(default=True, alias="outputEstimates")
    bias_corrected: bool = Field(default=False, alias="biasCorrected")
    output_se: bool = Field(default=False, alias="outputSE")
    ci_interval: bool = Field(default=False, alias="ciInterval")
    ci_interval_interval: float = Field(default=0.95, gt=0.0, lt=1.0, alias="ciIntervalInterval")

    # LDAssessFit
    est_pdf: bool = Field(default=False, alias="estPDF")
    est_pmf: bool = Field(default=False, alias="estPMF")
    qqplot: bool = False
    qq_plot_ci: bool = Field(default=False, alias="qqPlotCi")
    qq_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="qqPlotCiLevel")
    est_cdf: bool = Field(default=False, alias="estCDF")
    ppplot: bool = False
    pp_plot_ci: bool = Field(default=False, alias="ppPlotCi")
    pp_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="ppPlotCiLevel")
    kolmogorov_smirnov: bool = Field(default=False, alias="kolmogorovSmirnov")
    cramer_von_misses: bool = Field(default=False, alias="cramerVonMisses")
    anderson_darling: bool = Field(default=False, alias="andersonDarling")
    lillienfors: bool = False
    shapiro_wilk: bool = Field(default=False, alias="shapiroWilk")
    shapiro_francia: bool = Field(default=False, alias="shapiroFrancia")
    chi_square: bool = Field(default=False, alias="chiSquare")

    plot_width: int = Field(default=520, ge=200, le=2000, alias="plotWidth")
    plot_height: int = Field(default=300, ge=150, le=1600, alias="plotHeight")
    seed: int = 1

    @model_validator(mode="before")
    @classmethod
    def _unwrap_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        for k in (
            "ciIntervalInterval",
            "ci_interval_interval",
            "qqPlotCiLevel",
            "qq_plot_ci_level",
            "ppPlotCiLevel",
            "pp_plot_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out

    @field_validator("variable", "new_variable_name", mode="before")
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("seed", mode="before")
    @classmethod
    def _v_seed(cls, v: Any) -> int:
        return coerce_int_seed(v, default=1)

    @field_validator("histogram_bins", mode="before")
    @classmethod
    def _v_bins(cls, v: Any) -> int:
        val = unwrap_qml(v)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return max(1, min(10_000, int(round(float(val)))))
        return 30


def build_options_model(spec: LDDistSpec) -> type[LDCommonOptions]:
    """Create a dedicated Pydantic Options class for `spec` with exact defaults & QML aliases."""
    field_defs: dict[str, Any] = {
        "min_x": (float, Field(default=spec.default_min_x)),
        "max_x": (float, Field(default=spec.default_max_x)),
        "min": (float, Field(default=float(spec.default_hl_min))),
        "max": (float, Field(default=float(spec.default_hl_max))),
        "lower_max": (float, Field(default=spec.default_lower_max)),
        "upper_min": (float, Field(default=spec.default_upper_min)),
    }
    for fd in spec.fields:
        if fd.alias != fd.py_name:
            field_defs[fd.py_name] = (fd.annotation, Field(default=fd.default, alias=fd.alias))
        else:
            field_defs[fd.py_name] = (fd.annotation, Field(default=fd.default))
    return create_model(f"{spec.func_name}Options", __base__=LDCommonOptions, **field_defs)


# ── Fitted Distribution Reconstruction (Pure, Pickle-Safe CAS Separation) ───


def _reconstruct_fitted_dist(func_name: str, theta: list[float], opts: Mapping[str, Any]) -> LDRuntimeDist:
    th = theta
    if func_name == "LDgaussianunivariate":
        return _scipy_cont_dist(stats.norm(loc=th[0], scale=th[1]))
    if func_name == "LDnormalSkew":
        return _scipy_cont_dist(stats.skewnorm(a=th[2], loc=th[0], scale=th[1]))
    if func_name == "LDnormalGeneralized":
        return _scipy_cont_dist(stats.gennorm(beta=th[2], loc=th[0], scale=th[1]))
    if func_name == "LDcauchy":
        return _scipy_cont_dist(stats.cauchy(loc=th[0], scale=th[1]))
    if func_name == "LDtStudent":
        return _scipy_cont_dist(stats.t(df=th[0], loc=th[1], scale=th[2]))
    if func_name == "LDtNoncentral":
        return _scipy_cont_dist(stats.t(df=th[0]) if abs(th[1]) < 1e-12 else stats.nct(df=th[0], nc=th[1]))
    if func_name == "LDtSkew":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(skewt_logpdf(arr, th[0], th[1], th[2], th[3])),
            logpdf=lambda arr: skewt_logpdf(arr, th[0], th[1], th[2], th[3]),
            cdf=lambda arr: skewt_cdf(arr, th[0], th[1], th[2], th[3]),
            ppf=lambda p: skewt_ppf(p, th[0], th[1], th[2], th[3]),
            rvs=lambda rng, n: skewt_rvs(rng, n, th[0], th[1], th[2], th[3]),
        )
    if func_name == "LDtSkewedGeneralized":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(sgt_logpdf(arr, th[0], th[1], th[2], th[3], th[4])),
            logpdf=lambda arr: sgt_logpdf(arr, th[0], th[1], th[2], th[3], th[4]),
            cdf=lambda arr: sgt_cdf(arr, th[0], th[1], th[2], th[3], th[4]),
            ppf=lambda p: sgt_ppf(p, th[0], th[1], th[2], th[3], th[4]),
            rvs=lambda rng, n: sgt_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1], th[2], th[3], th[4]),
        )
    if func_name == "LDf":
        return _scipy_cont_dist(
            stats.f(dfn=th[0], dfd=th[1]) if th[2] <= 1e-12 else stats.ncf(dfn=th[0], dfd=th[1], nc=th[2])
        )
    if func_name == "LDchisq":
        return _scipy_cont_dist(stats.chi2(df=th[0]) if th[1] <= 1e-12 else stats.ncx2(df=th[0], nc=th[1]))
    if func_name == "LDuniform":
        return _scipy_cont_dist(stats.uniform(loc=th[0], scale=max(th[1] - th[0], 1e-12)))
    if func_name == "LDbeta":
        return _scipy_cont_dist(stats.beta(a=th[0], b=th[1]))
    if func_name == "LDbetaStretched":
        lo, hi = float(opts["lowerBoundPar"]), float(opts["upperBoundPar"])
        return _scipy_cont_dist(stats.beta(a=th[0], b=th[1], loc=lo, scale=hi - lo))
    if func_name == "LDbetaPrime":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(betaprime_logpdf(arr, th[0], th[1])),
            logpdf=lambda arr: betaprime_logpdf(arr, th[0], th[1]),
            cdf=lambda arr: betaprime_cdf(arr, th[0], th[1]),
            ppf=lambda p: betaprime_ppf(p, th[0], th[1]),
            rvs=lambda rng, n: (lambda u: u / (1.0 - u))(rng.beta(th[0], th[1], size=n)),
        )
    if func_name == "LDgamma":
        return _scipy_cont_dist(stats.gamma(a=th[0], scale=1.0 / th[1]))
    if func_name == "LDgammaInverse":
        return _scipy_cont_dist(stats.invgamma(a=th[0], scale=th[1]))
    if func_name == "LDexponential":
        return _scipy_cont_dist(stats.expon(scale=1.0 / th[0]))
    if func_name == "LDlaplace":
        return _scipy_cont_dist(stats.laplace(loc=th[0], scale=th[1]))
    if func_name == "LDlognormal":
        return _scipy_cont_dist(stats.lognorm(s=th[1], scale=math.exp(th[0])))
    if func_name == "LDlogistic":
        return _scipy_cont_dist(stats.logistic(loc=th[0], scale=th[1]))
    if func_name == "LDlogLogistic":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(loglogistic_logpdf(arr, th[0], th[1])),
            logpdf=lambda arr: loglogistic_logpdf(arr, th[0], th[1]),
            cdf=lambda arr: loglogistic_cdf(arr, th[0], th[1]),
            ppf=lambda p: loglogistic_ppf(p, th[0], th[1]),
            rvs=lambda rng, n: loglogistic_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1]),
        )
    if func_name == "LDpareto":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(pareto_logpdf(arr, th[0], th[1])),
            logpdf=lambda arr: pareto_logpdf(arr, th[0], th[1]),
            cdf=lambda arr: pareto_cdf(arr, th[0], th[1]),
            ppf=lambda p: pareto_ppf(p, th[0], th[1]),
            rvs=lambda rng, n: pareto_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1]),
        )
    if func_name == "LDamoroso":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(amoroso_logpdf(arr, th[0], th[1], th[2], th[3])),
            logpdf=lambda arr: amoroso_logpdf(arr, th[0], th[1], th[2], th[3]),
            cdf=lambda arr: amoroso_cdf(arr, th[0], th[1], th[2], th[3]),
            ppf=lambda p: amoroso_ppf(p, th[0], th[1], th[2], th[3]),
            rvs=lambda rng, n: amoroso_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1], th[2], th[3]),
        )
    if func_name == "LDfrechet":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(frechet_logpdf(arr, th[0], th[2], th[1])),
            logpdf=lambda arr: frechet_logpdf(arr, th[0], th[2], th[1]),
            cdf=lambda arr: frechet_cdf(arr, th[0], th[2], th[1]),
            ppf=lambda p: frechet_ppf(p, th[0], th[2], th[1]),
            rvs=lambda rng, n: frechet_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[2], th[1]),
        )
    if func_name == "LDgumbel":
        return _scipy_cont_dist(stats.gumbel_r(loc=th[0], scale=th[1]))
    if func_name == "LDgompertz":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(gompertz_logpdf(arr, th[0], th[1])),
            logpdf=lambda arr: gompertz_logpdf(arr, th[0], th[1]),
            cdf=lambda arr: gompertz_cdf(arr, th[0], th[1]),
            ppf=lambda p: gompertz_ppf(p, th[0], th[1]),
            rvs=lambda rng, n: gompertz_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1]),
        )
    if func_name == "LDtriangular":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(triangular_logpdf(arr, th[0], th[1], th[2])),
            logpdf=lambda arr: triangular_logpdf(arr, th[0], th[1], th[2]),
            cdf=lambda arr: triangular_cdf(arr, th[0], th[1], th[2]),
            ppf=lambda p: triangular_ppf(p, th[0], th[1], th[2]),
            rvs=lambda rng, n: triangular_ppf(rng.uniform(1e-12, 1.0 - 1e-12, size=n), th[0], th[1], th[2]),
        )
    if func_name == "LDwald":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(wald_logpdf(arr, th[0], th[1])),
            logpdf=lambda arr: wald_logpdf(arr, th[0], th[1]),
            cdf=lambda arr: wald_cdf(arr, th[0], th[1]),
            ppf=lambda p: wald_ppf(p, th[0], th[1]),
            rvs=lambda rng, n: wald_rvs(rng, n, th[0], th[1]),
        )
    if func_name == "LDweibull":
        return _scipy_cont_dist(stats.weibull_min(c=th[0], scale=th[1]))
    if func_name == "LDmixtureNormalNormal":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(mix_norm_norm_logpdf(arr, th[0], th[1], th[2], th[3], th[4])),
            logpdf=lambda arr: mix_norm_norm_logpdf(arr, th[0], th[1], th[2], th[3], th[4]),
            cdf=lambda arr: mix_norm_norm_cdf(arr, th[0], th[1], th[2], th[3], th[4]),
            ppf=lambda p: mix_norm_norm_ppf(p, th[0], th[1], th[2], th[3], th[4]),
            rvs=lambda rng, n: np.where(rng.random(n) < th[0], rng.normal(th[1], th[2], size=n), rng.normal(th[3], th[4], size=n)),
        )
    if func_name == "LDmixtureNormalUniform":
        lo, hi = float(opts["lowerBoundPar"]), float(opts["upperBoundPar"])
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(mix_norm_unif_logpdf(arr, th[0], th[1], th[2], lo, hi)),
            logpdf=lambda arr: mix_norm_unif_logpdf(arr, th[0], th[1], th[2], lo, hi),
            cdf=lambda arr: mix_norm_unif_cdf(arr, th[0], th[1], th[2], lo, hi),
            ppf=lambda p: mix_norm_unif_ppf(p, th[0], th[1], th[2], lo, hi),
            rvs=lambda rng, n: np.where(rng.random(n) < th[0], rng.normal(th[1], th[2], size=n), rng.uniform(lo, hi, size=n)),
        )
    if func_name == "LDbernoulli":
        return _scipy_disc_dist(stats.binom(n=1, p=th[0]))
    if func_name == "LDbinomial":
        return _scipy_disc_dist(stats.binom(n=int(opts["size"]), p=th[0]))
    if func_name == "LDbetaBinomial":
        return _scipy_disc_dist(stats.betabinom(n=int(opts["size"]), a=th[0], b=th[1]))
    if func_name == "LDpoisson":
        return _scipy_disc_dist(stats.poisson(mu=th[0]))
    if func_name == "LDnegbinomial":
        return _scipy_disc_dist(stats.nbinom(n=th[0], p=th[0] / (th[0] + th[1])))
    if func_name == "LDpoissonZeroInflated":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(zip_logpmf(arr, th[0], th[1])),
            logpdf=lambda arr: zip_logpmf(arr, th[0], th[1]),
            cdf=lambda arr: zip_cdf(arr, th[0], th[1]),
            ppf=lambda p: zip_ppf(p, th[0], th[1]),
            rvs=lambda rng, n: np.where(rng.random(n) < th[0], 0, rng.poisson(th[1], size=n)),
        )
    if func_name == "LDnegbinomialZeroInflated":
        return LDRuntimeDist(
            pdf=lambda arr: _exp_safe(zinb_logpmf(arr, th[0], th[1], th[2])),
            logpdf=lambda arr: zinb_logpmf(arr, th[0], th[1], th[2]),
            cdf=lambda arr: zinb_cdf(arr, th[0], th[1], th[2]),
            ppf=lambda p: zinb_ppf(p, th[0], th[1], th[2]),
            rvs=lambda rng, n: np.where(
                rng.random(n) < th[0], 0, stats.nbinom.rvs(n=th[1], p=th[1] / (th[1] + th[2]), size=n, random_state=rng)
            ),
        )
    if func_name == "LDgeometric":
        return _scipy_disc_dist(stats.geom(p=th[0], loc=-1))
    raise ValueError(f"Unsupported fitted distribution reconstruction for {func_name!r}")


# ── Cached Compute Steps (Strictly Pure Pickle-Safe Inputs & Outputs) ────────


@jasp.step(cache="auto")
def _step_ld_summary_and_moments(values: np.ndarray, moments_up_to: int) -> dict[str, Any]:
    n = int(len(values))
    mean = float(np.mean(values))
    var = float(np.var(values, ddof=1)) if n > 1 else math.nan
    sd = float(np.std(values, ddof=1)) if n > 1 else math.nan
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    q25, med, q75 = r_quantile(values, [0.25, 0.5, 0.75], qtype=7).tolist()

    moments_rows: list[dict[str, Any]] = []
    centered = values - mean
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, moments_up_to + 1):
            raw_m = float(np.mean(values**k))
            cen_m = mean if k == 1 else float(np.mean(centered**k))
            moments_rows.append({"moment": k, "raw": raw_m, "central": cen_m})

    return {
        "n": n,
        "mean": mean,
        "var": var,
        "sd": sd,
        "min": vmin,
        "quantile25": float(q25),
        "median": float(med),
        "quantile75": float(q75),
        "max": vmax,
        "moments": moments_rows,
    }


@jasp.step(cache="auto")
def _step_ld_mle_fit(
    func_name: str,
    values: np.ndarray,
    fit_opts_items: tuple[tuple[str, Any], ...],
    ci_level: float,
) -> dict[str, Any]:
    """Run MLE fitting for one `LD*` distribution (cached by data + distribution params + CI level)."""
    spec = LD_SPECS[func_name]
    if spec.fit_mle is None:
        return {"ok": False, "error": "Parameter estimation is not supported for this distribution."}
    opts_dict = dict(fit_opts_items)
    try:
        res = spec.fit_mle(values, opts_dict, ci_level)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    # Strip unpickleable closure `fitted_dist` before returning to CAS!
    return {
        "ok": True,
        "theta": list(res["theta"]),
        "param_names": list(res["param_names"]),
        "rows": list(res["rows"]),
        "converged": bool(res["converged"]),
        "se_possible": bool(res["se_possible"]),
        "ci_possible": bool(res["ci_possible"]),
        "delta_method": bool(res.get("delta_method", True)),
        "footnotes": list(res.get("footnotes", [])),
        "mu_hat": res.get("mu_hat"),
        "sd_hat": res.get("sd_hat"),
    }


@jasp.step(cache="auto")
def _step_ld_fit_tests(
    func_name: str,
    values: np.ndarray,
    theta_tuple: tuple[float, ...],
    fixed_opts_items: tuple[tuple[str, Any], ...],
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Compute all relevant GoF statistics for a fitted `LD*` distribution."""
    spec = LD_SPECS[func_name]
    opts_dict = dict(fixed_opts_items)
    dist = _reconstruct_fitted_dist(func_name, list(theta_tuple), opts_dict)
    n = len(values)

    if spec.kind == "discrete":
        return {"chiSquare": chi_square_discrete_test(values, dist.pdf)}

    if spec.kind == "factor":
        return {}

    ks_res = ks_test_from_cdf(values, dist.cdf)
    if spec.is_normal:
        mu_hat, sd_hat = float(theta_tuple[0]), float(theta_tuple[1])
        return {
            "kolmogorovSmirnov": ks_res,
            "cramerVonMisses": cvm_norm_test(values, mu_est=mu_hat, sd_est=sd_hat),
            "andersonDarling": ad_norm_test(values, mu_est=mu_hat, sd_est=sd_hat),
            "lillienfors": lilliefors_test(values) if n >= 5 else (None, None),
            "shapiroWilk": shapiro_wilk_test(values) if 3 <= n <= 5000 else (None, None),
            "shapiroFrancia": shapiro_francia_test(values) if 5 <= n <= 5000 else (None, None),
        }

    return {
        "kolmogorovSmirnov": ks_res,
        "cramerVonMisses": composite_cvm_test(values, dist.cdf, seed=seed),
        "andersonDarling": composite_ad_test(values, dist.cdf, seed=seed),
    }


# ── Shared Execution Runner ──────────────────────────────────────────────────


def _extract_param_dict(spec: LDDistSpec, opts: LDCommonOptions) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for fd in spec.fields:
        d[fd.alias] = getattr(opts, fd.py_name)
    d["biasCorrected"] = opts.bias_corrected
    return d


def _any_assess_fit(opts: LDCommonOptions) -> bool:
    return any(
        [
            opts.kolmogorov_smirnov,
            opts.cramer_von_misses,
            opts.anderson_darling,
            opts.lillienfors,
            opts.shapiro_wilk,
            opts.shapiro_francia,
            opts.chi_square,
            opts.est_pdf,
            opts.est_pmf,
            opts.est_cdf,
            opts.qqplot,
            opts.ppplot,
        ]
    )


def run_ld_analysis(spec: LDDistSpec, data: jasp.Dataset | None, opts: LDCommonOptions) -> jasp.Report:
    report = jasp.Report()
    pdict = _extract_param_dict(spec, opts)

    val_err = spec.validate_opts(pdict)
    if val_err is not None:
        report.callout("invalid_params", val_err, level="warning", title="Invalid Parameters")
        return report

    dist = spec.make_dist(pdict)

    # 1. Show Distribution: Intro, Pars/Support/Moments, Theoretical Plots, Formulas
    if opts.explanatory_text:
        report.text(
            "intro_text",
            (
                f"### Demonstration of the {spec.title}\n\n"
                f"Explore the theoretical {spec.title}, its probability function and cumulative distribution function, "
                f"generate simulated observations, estimate parameters via maximum likelihood, and assess goodness of fit."
            ),
            title=f"Demonstration of the {spec.title}",
        )

    if opts.pars_support_moments:
        pars_list, support_str, (exp_str, var_str) = spec.pars_support_moments(pdict)
        pars_md = "\n".join(f"- {p}" for p in pars_list)
        report.text(
            "pars_support_moments",
            (
                f"**Parameters**\n{pars_md}\n\n"
                f"**Support**\n- {support_str}\n\n"
                f"**Moments**\n- E(X) = {exp_str}\n- Var(X) = {var_str}"
            ),
            title="Parameters, Support, and Moments",
        )

    if spec.kind == "continuous":
        if opts.plot_pdf:
            report.plot(
                "plots/pdf",
                title="Density Plot",
                spec_or_chart=build_theoretical_pdf_chart(
                    dist.pdf,
                    dist.cdf,
                    min_x=opts.min_x,
                    max_x=opts.max_x,
                    highlight_density=opts.highlight_density,
                    highlight_probability=opts.highlight_probability,
                    highlight_type=opts.highlight_type,
                    hl_min=opts.min,
                    hl_max=opts.max,
                    lower_max=opts.lower_max,
                    upper_min=opts.upper_min,
                    width=opts.plot_width,
                    height=opts.plot_height,
                ),
                width=opts.plot_width,
                height=opts.plot_height,
            )
        if opts.plot_cdf:
            report.plot(
                "plots/cdf",
                title="Cumulative Probability Plot",
                spec_or_chart=build_theoretical_cdf_chart(
                    dist.pdf,
                    dist.cdf,
                    min_x=opts.min_x,
                    max_x=opts.max_x,
                    highlight_density=opts.highlight_density,
                    highlight_probability=opts.highlight_probability,
                    highlight_type=opts.highlight_type,
                    hl_min=opts.min,
                    hl_max=opts.max,
                    lower_max=opts.lower_max,
                    upper_min=opts.upper_min,
                    width=opts.plot_width,
                    height=opts.plot_height,
                ),
                width=opts.plot_width,
                height=opts.plot_height,
            )
        if opts.plot_qf:
            report.plot(
                "plots/qf",
                title="Quantile Plot",
                spec_or_chart=build_theoretical_qf_chart(
                    dist.cdf,
                    dist.ppf,
                    min_x=opts.min_x,
                    max_x=opts.max_x,
                    width=opts.plot_width,
                    height=opts.plot_height,
                ),
                width=opts.plot_width,
                height=opts.plot_height,
            )
    else:
        lo_x = 0.0 if spec.kind == "factor" else opts.min_x
        hi_x = 1.0 if spec.kind == "factor" else opts.max_x
        if opts.plot_pmf:
            report.plot(
                "plots/pmf",
                title="Probability Mass Plot",
                spec_or_chart=build_theoretical_pmf_chart(
                    dist.pdf,
                    min_x=lo_x,
                    max_x=hi_x,
                    highlight_density=opts.highlight_density if spec.kind != "factor" else False,
                    highlight_probability=opts.highlight_probability if spec.kind != "factor" else False,
                    hl_min=int(round(opts.min)),
                    hl_max=int(round(opts.max)),
                    width=opts.plot_width,
                    height=opts.plot_height,
                ),
                width=opts.plot_width,
                height=opts.plot_height,
            )
        if opts.plot_cmf:
            report.plot(
                "plots/cmf",
                title="Cumulative Probability Plot",
                spec_or_chart=build_theoretical_cmf_chart(
                    dist.cdf,
                    min_x=lo_x,
                    max_x=hi_x,
                    highlight_density=opts.highlight_density if spec.kind != "factor" else False,
                    highlight_probability=opts.highlight_probability if spec.kind != "factor" else False,
                    hl_min=int(round(opts.min)),
                    hl_max=int(round(opts.max)),
                    width=opts.plot_width,
                    height=opts.plot_height,
                ),
                width=opts.plot_width,
                height=opts.plot_height,
            )

    if opts.formulas and (
        (spec.kind == "continuous" and (opts.plot_pdf or opts.plot_cdf or opts.plot_qf))
        or (spec.kind != "continuous" and (opts.plot_pmf or opts.plot_cmf))
    ):
        ftxt = spec.formula_text(pdict)
        if ftxt:
            report.text("formula_text", f"**Formula**\n\n{ftxt}", title="Formula")

    # 2. Generate Simulated Data (column into active dataset, or new live workspace dataset when 0-input/0-row)
    if opts.new_variable_name:
        rng = np.random.default_rng(opts.seed + (1000 if opts.simulate_now else 0))
        if data is not None and data.num_rows > 0:
            n_gen = min(max(1, opts.sample_size), data.base_rows) if opts.sample_size > 0 else data.base_rows
            draws = dist.rvs(rng, n_gen)
            if spec.kind != "continuous":
                draws = np.round(draws).astype(np.int64)
            rids = list(range(n_gen)) if n_gen != data.base_rows else None
            report.output_column(
                "simulated_sample",
                name=opts.new_variable_name,
                values=draws,
                target=data,
                column_type=spec.sim_column_type,  # type: ignore[arg-type]
                row_ids=rids,
                description=f"Simulated sample from {spec.title}",
            )
        else:
            n_gen = max(1, int(opts.sample_size)) if opts.sample_size > 0 else 100
            draws = dist.rvs(rng, n_gen)
            if spec.kind != "continuous":
                draws = np.round(draws).astype(np.int64)
            col_name = opts.new_variable_name.strip() or "sample"
            report.output_dataset(
                "simulated_sample_dataset",
                title=f"{spec.title} ({col_name})",
                data=pl.DataFrame({col_name: draws}),
                description=f"Simulated {n_gen}-row sample from {spec.title} (seed={opts.seed}).",
                column_types={col_name: spec.sim_column_type},  # type: ignore[dict-item]
                commit="manual",
            )

    # 3. Variable-Input Mode (Descriptives, Empirical Plots, MLE, Fit Assessment)
    if not opts.variable or data is None:
        return report

    if opts.variable not in data.columns:
        report.callout(
            "missing_variable",
            f"Selected variable '{jasp.decode(opts.variable)}' was not found in the active dataset.",
            level="warning",
            title="Missing Variable",
        )
        return report

    # 3A. Factor / Bernoulli Variable
    if spec.kind == "factor":
        codes, levels, row_ids, var_label = extract_factor_column(data, opts.variable)
        n = len(codes)
        if n < 2 or len(levels) != 2:
            report.callout(
                "factor_error",
                f"Variable '{var_label}' must have at least 2 observations and exactly 2 factor levels (found {len(levels)}).",
                level="error",
                title="Invalid Factor Variable",
            )
            return report

        counts = [int(np.sum(codes == i)) for i in range(len(levels))]
        ov_rep = jasp.Report()
        if opts.summary:
            rows_f: list[dict[str, Any]] = [
                {"level": lv, "freq": c, "rel_freq": c / float(n)}
                for lv, c in zip(levels, counts)
            ]
            rows_f.append({"level": "Total", "freq": n, "rel_freq": None})
            ov_rep.table(
                "overview/summary",
                title="Descriptives",
                columns=[
                    jasp.TableColumn(key="level", label="", type="string"),
                    jasp.TableColumn(key="freq", label="n", type="int"),
                    jasp.TableColumn(key="rel_freq", label="Rel. Frequency", type="number"),
                ],
                rows=rows_f,
            )
        if opts.histogram:
            ov_rep.plot(
                "overview/bar_plot",
                title="Bar plot",
                spec_or_chart=build_factor_bar_chart(levels, counts, var_label),
                width=460,
                height=300,
            )
        ov_nodes = ov_rep.to_document().nodes
        if ov_nodes:
            report.section("overview", f"Overview — {var_label}", ov_nodes)

        if opts.method_mle or _any_assess_fit(opts):
            fit_opts_items = tuple(sorted((k, v) for k, v in pdict.items())) + (("_factor_levels", tuple(levels)),)
            mle = _step_ld_mle_fit(spec.func_name, codes.astype(np.float64), fit_opts_items, opts.ci_interval_interval)
            if not mle.get("ok"):
                report.callout("mle_error", str(mle.get("error", "MLE failed.")), level="error", title="Maximum likelihood")
                return report
            mle_rep = jasp.Report()
            _emit_ld_estimates_table(mle_rep, mle, opts, section_prefix="mle")
            if opts.est_pmf or opts.est_cdf or opts.qqplot or opts.ppplot:
                fitted_dist = _reconstruct_fitted_dist(spec.func_name, mle["theta"], pdict)
                fit_rep = jasp.Report()
                _emit_ld_fit_plots(fit_rep, codes.astype(np.float64), row_ids, var_label, fitted_dist, spec, opts)
                fit_nodes = fit_rep.to_document().nodes
                if fit_nodes:
                    mle_rep.section("mle/fit_assessment", "Fit Assessment", fit_nodes)
            mle_nodes = mle_rep.to_document().nodes
            if mle_nodes:
                report.section("mle", "Maximum likelihood", mle_nodes)
        return report

    # 3B. Continuous & Discrete Numeric Variable
    values, row_ids, var_label, has_inf = extract_numeric_column(data, opts.variable)
    n = len(values)
    if has_inf:
        report.callout(
            "infinite_values",
            f"Variable '{var_label}' contains infinite values.",
            level="error",
            title="Infinite Values",
        )
        return report

    min_n_required = 1 if spec.func_name == "LDhypergeometric" else 2
    if n < min_n_required:
        report.callout(
            "insufficient_data",
            f"Variable '{var_label}' has too few finite observations (n = {n}).",
            level="error",
            title="Insufficient Data",
        )
        return report

    if spec.kind == "discrete":
        if not np.all(np.abs(values - np.round(values)) < 1e-9):
            report.callout(
                "non_integer_data",
                f"Variable '{var_label}' must be discrete (integer-valued).",
                level="error",
                title="Non-Integer Values",
            )
            return report

    # Descriptives & Empirical Plots Section
    summary = _step_ld_summary_and_moments(values, opts.moments_up_to)
    ov_rep = jasp.Report()
    if opts.summary:
        ov_rep.table(
            "overview/summary",
            title="Descriptives",
            columns=[
                jasp.TableColumn(key="variable", label="Variable", type="string"),
                jasp.TableColumn(key="sampleSize", label="n", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="var", label="Variance", type="number"),
                jasp.TableColumn(key="sd", label="Std. deviation", type="number"),
                jasp.TableColumn(key="min", label="Minimum", type="number"),
                jasp.TableColumn(key="quantile25", label="25% Quantile", type="number"),
                jasp.TableColumn(key="median", label="Median", type="number"),
                jasp.TableColumn(key="quantile75", label="75% Quantile", type="number"),
                jasp.TableColumn(key="max", label="Maximum", type="number"),
            ],
            rows=[
                {
                    "variable": var_label,
                    "sampleSize": summary["n"],
                    "mean": summary["mean"],
                    "var": summary["var"],
                    "sd": summary["sd"],
                    "min": summary["min"],
                    "quantile25": summary["quantile25"],
                    "median": summary["median"],
                    "quantile75": summary["quantile75"],
                    "max": summary["max"],
                }
            ],
        )
    if opts.moments:
        ov_rep.table(
            "overview/moments",
            title="Observed Moments",
            columns=[
                jasp.TableColumn(key="moment", label="Moment", type="int"),
                jasp.TableColumn(key="raw", label="Raw", type="number"),
                jasp.TableColumn(key="central", label="Central", type="number"),
            ],
            rows=summary["moments"],
        )
    if opts.histogram:
        if spec.kind == "discrete":
            ov_rep.plot(
                "overview/bar_plot",
                title="Bar plot",
                spec_or_chart=build_discrete_empirical_bar_chart(values, var_label),
                width=500,
                height=300,
            )
        else:
            ov_rep.plot(
                "overview/histogram",
                title="Histogram",
                spec_or_chart=build_empirical_hist_chart(values, var_label, n_bins=opts.histogram_bins),
                width=500,
                height=300,
            )
    if opts.ecdf:
        ov_rep.plot(
            "overview/ecdf",
            title="Empirical Cumulative Distribution",
            spec_or_chart=build_ecdf_cdf_chart(values, var_label),
            width=500,
            height=300,
        )
    ov_nodes = ov_rep.to_document().nodes
    if ov_nodes:
        report.section("overview", f"Overview — {var_label}", ov_nodes)

    # MLE & Fit Assessment Section
    if not spec.has_mle or not (opts.method_mle or _any_assess_fit(opts)):
        return report

    if float(np.ptp(values)) == 0.0:
        report.callout(
            "zero_variance",
            f"Variable '{var_label}' has zero variance; parameters cannot be estimated.",
            level="error",
            title="Maximum likelihood",
        )
        return report

    sup_lo, sup_hi = spec.support_bounds(pdict)
    vmin, vmax = float(np.min(values)), float(np.max(values))
    if vmin < sup_lo or vmax > sup_hi or (sup_lo == 0.0 and spec.kind == "continuous" and spec.func_name not in ("LDbeta", "LDuniform", "LDexponential", "LDgompertz") and vmin <= 0.0):
        report.callout(
            "support_error",
            f"Variable '{var_label}' has observations outside the support [{sup_lo}, {sup_hi}] of the {spec.title}.",
            level="error",
            title="Support Violation",
        )
        return report

    fit_opts_items = tuple(sorted((k, v) for k, v in pdict.items()))
    mle = _step_ld_mle_fit(spec.func_name, values, fit_opts_items, opts.ci_interval_interval)
    if not mle.get("ok"):
        report.callout(
            "mle_error",
            str(mle.get("error", "Estimation failed: optimization did not converge.")),
            level="error",
            title="Maximum likelihood",
        )
        return report

    fitted_dist = _reconstruct_fitted_dist(spec.func_name, mle["theta"], pdict)

    mle_rep = jasp.Report()
    _emit_ld_estimates_table(mle_rep, mle, opts, section_prefix="mle")

    # Fit Assessment (GoF statistics & fitted diagnostic plots)
    any_fit_stats = _has_active_fit_stats(spec, opts)
    any_fit_plots = bool(opts.est_pdf or opts.est_pmf or opts.qqplot or opts.est_cdf or opts.ppplot)
    if any_fit_stats or any_fit_plots:
        fit_rep = jasp.Report()
        if any_fit_stats:
            _emit_ld_fit_statistics_table(fit_rep, spec, values, mle, pdict, opts)
        if any_fit_plots:
            _emit_ld_fit_plots(fit_rep, values, row_ids, var_label, fitted_dist, spec, opts)
        fit_nodes = fit_rep.to_document().nodes
        if fit_nodes:
            mle_rep.section("mle/fit_assessment", "Fit Assessment", fit_nodes)

    mle_nodes = mle_rep.to_document().nodes
    if mle_nodes:
        report.section("mle", "Maximum likelihood", mle_nodes)

    return report


def _emit_ld_estimates_table(
    report: jasp.Report,
    mle: dict[str, Any],
    opts: LDCommonOptions,
    *,
    section_prefix: str,
) -> None:
    if not opts.output_estimates:
        return
    cols = [
        jasp.TableColumn(key="parName", label="Parameter", type="string"),
        jasp.TableColumn(key="estimate", label="Estimate", type="number"),
    ]
    footnotes: list[dict[str, Any]] = []
    for idx, txt in enumerate(mle.get("footnotes", [])):
        footnotes.append({"id": f"note_{idx}", "text": txt})

    se_ok = bool(mle.get("se_possible", True))
    ci_ok = bool(mle.get("ci_possible", True))

    if opts.output_se and se_ok:
        cols.append(jasp.TableColumn(key="se", label="SE", type="number"))
    elif opts.output_se:
        footnotes.append({"id": "no_se", "text": "Standard errors are unavailable with this method."})

    if opts.ci_interval and ci_ok:
        pct = f"{opts.ci_interval_interval * 100:g}% CI"
        cols.append(jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=pct))
        cols.append(jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=pct))
    elif opts.ci_interval:
        footnotes.append({"id": "no_ci", "text": "Confidence intervals are unavailable with this method."})

    if mle.get("delta_method"):
        if opts.ci_interval and ci_ok and opts.output_se and se_ok:
            footnotes.append({"id": "delta", "text": "Standard errors and confidence intervals were calculated using the delta method."})
        elif opts.output_se and se_ok:
            footnotes.append({"id": "delta", "text": "Standard errors were calculated using the delta method."})
        elif opts.ci_interval and ci_ok:
            footnotes.append({"id": "delta", "text": "Confidence intervals were calculated using the delta method."})

    if not mle.get("converged", True):
        footnotes.append({"id": "conv", "text": "The optimization did not converge cleanly; try adjusting the starting parameter values."})

    valid_keys = {c.key for c in cols}
    rows = [{k: v for k, v in r.items() if k in valid_keys} for r in mle["rows"]]
    report.table(
        f"{section_prefix}/estimated_parameters",
        title="Estimated Parameters",
        columns=cols,
        rows=rows,
        footnotes=footnotes,
    )


def _has_active_fit_stats(spec: LDDistSpec, opts: LDCommonOptions) -> bool:
    if spec.kind == "discrete":
        return bool(opts.chi_square)
    if spec.kind == "factor":
        return False
    base = bool(opts.kolmogorov_smirnov or opts.cramer_von_misses or opts.anderson_darling)
    if spec.is_normal:
        return base or bool(opts.lillienfors or opts.shapiro_wilk or opts.shapiro_francia)
    return base


def _emit_ld_fit_statistics_table(
    report: jasp.Report,
    spec: LDDistSpec,
    values: np.ndarray,
    mle: dict[str, Any],
    pdict: Mapping[str, Any],
    opts: LDCommonOptions,
) -> None:
    fixed_items = tuple(sorted((k, v) for k, v in pdict.items() if k in ("lowerBoundPar", "upperBoundPar", "size")))
    test_res = _step_ld_fit_tests(
        spec.func_name,
        values,
        tuple(float(v) for v in mle["theta"]),
        fixed_items,
        opts.seed,
    )
    n = len(values)
    requested: list[tuple[str, str, bool]] = []
    if spec.kind == "discrete":
        requested = [("chiSquare", "Chi-square", opts.chi_square)]
    else:
        requested = [
            ("kolmogorovSmirnov", "Kolmogorov-Smirnov", opts.kolmogorov_smirnov),
            ("cramerVonMisses", "Cramér-von Mises", opts.cramer_von_misses),
            ("andersonDarling", "Anderson-Darling", opts.anderson_darling),
        ]
        if spec.is_normal:
            requested.extend(
                [
                    ("lillienfors", "Lilliefors", opts.lillienfors),
                    ("shapiroWilk", "Shapiro-Wilk", opts.shapiro_wilk),
                    ("shapiroFrancia", "Shapiro-Francia", opts.shapiro_francia),
                ]
            )

    rows: list[dict[str, Any]] = []
    footnotes: list[dict[str, Any]] = []
    braun_rows: list[int] = []
    for tkey, tlabel, enabled in requested:
        if not enabled:
            continue
        row_idx = len(rows)
        stat_v, p_v = test_res.get(tkey, (math.nan, math.nan))
        rows.append({"test": tlabel, "statistic": stat_v, "p_value": p_v})
        if not spec.is_normal and tkey in ("cramerVonMisses", "andersonDarling"):
            braun_rows.append(row_idx)
        if spec.is_normal and tkey in ("shapiroWilk", "shapiroFrancia"):
            min_n = 3 if tkey == "shapiroWilk" else 5
            if n > 5000:
                footnotes.append(
                    {
                        "id": f"skip_{tkey}",
                        "text": f"Test not computed: the variable has more than 5000 observations (n = {n}).",
                        "target": {"row": row_idx, "col": "statistic"},
                    }
                )
            elif n < min_n:
                footnotes.append(
                    {
                        "id": f"skip_{tkey}",
                        "text": f"Test not computed: the variable has too few observations (n = {n}).",
                        "target": {"row": row_idx, "col": "statistic"},
                    }
                )

    if braun_rows:
        footnotes.append(
            {
                "id": "braun_note",
                "text": "Using Braun (1980) approximation which tends to be inaccurate for small sample sizes.",
            }
        )

    report.table(
        "mle/fit_assessment/fit_statistics",
        title="Fit Statistics",
        columns=[
            jasp.TableColumn(key="test", label="Test", type="string"),
            jasp.TableColumn(key="statistic", label="Statistic", type="number"),
            jasp.TableColumn(key="p_value", label="p", type="pvalue"),
        ],
        rows=rows,
        footnotes=footnotes,
    )


def _emit_ld_fit_plots(
    report: jasp.Report,
    values: np.ndarray,
    row_ids: np.ndarray,
    var_label: str,
    fitted_dist: LDRuntimeDist,
    spec: LDDistSpec,
    opts: LDCommonOptions,
) -> None:
    if spec.kind == "continuous" and opts.est_pdf:
        report.plot(
            "mle/fit_assessment/est_pdf",
            title="Histogram vs. Theoretical PDF",
            spec_or_chart=build_hist_density_chart(
                values,
                var_label,
                [("Theoretical PDF", fitted_dist.pdf)],
                width=opts.plot_width,
                height=opts.plot_height,
            ),
            width=opts.plot_width,
            height=opts.plot_height,
        )
    if spec.kind != "continuous" and opts.est_pmf:
        report.plot(
            "mle/fit_assessment/est_pmf",
            title="Histogram vs. Theoretical PMF",
            spec_or_chart=build_discrete_empirical_bar_chart(
                values,
                var_label,
                pmf_fn=fitted_dist.pdf,
                width=opts.plot_width,
                height=opts.plot_height,
            ),
            width=opts.plot_width,
            height=opts.plot_height,
        )
    if opts.qqplot:
        ci_lvl = opts.qq_plot_ci_level if (opts.qq_plot_ci and spec.kind == "continuous") else None
        report.plot(
            "mle/fit_assessment/qqplot",
            title="Q-Q plot",
            spec_or_chart=build_qq_chart(
                values,
                row_ids,
                fitted_dist.ppf,
                pdf_fn=fitted_dist.pdf if spec.kind == "continuous" else None,
                ci_level=ci_lvl,
                width=opts.plot_width,
                height=opts.plot_height,
            ),
            width=opts.plot_width,
            height=opts.plot_height,
        )
    if opts.est_cdf:
        report.plot(
            "mle/fit_assessment/est_cdf",
            title="Empirical vs. Theoretical CDF",
            spec_or_chart=build_ecdf_cdf_chart(
                values,
                var_label,
                [("Theoretical CDF", fitted_dist.cdf)],
                width=opts.plot_width,
                height=opts.plot_height,
            ),
            width=opts.plot_width,
            height=opts.plot_height,
        )
    if opts.ppplot:
        ci_lvl = opts.pp_plot_ci_level if (opts.pp_plot_ci and spec.kind == "continuous") else None
        report.plot(
            "mle/fit_assessment/ppplot",
            title="P-P plot",
            spec_or_chart=build_pp_chart(
                values,
                row_ids,
                fitted_dist.cdf,
                ci_level=ci_lvl,
                width=opts.plot_width,
                height=opts.plot_height,
            ),
            width=opts.plot_width,
            height=opts.plot_height,
        )


# ── Analysis Factory for All 40 LD* Distributions ────────────────────────────


def build_all_ld_analyses() -> tuple[dict[str, Any], dict[str, type[LDCommonOptions]]]:
    """Instantiate all 40 `@jasp.analysis` handlers and their Pydantic Options models."""
    analyses: dict[str, Any] = {}
    options_models: dict[str, type[LDCommonOptions]] = {}

    for func_name, spec in LD_SPECS.items():
        opt_cls = build_options_model(spec)
        options_models[func_name] = opt_cls

        def _make_handler(s: LDDistSpec, oc: type[LDCommonOptions]) -> Any:
            @jasp.analysis(s.func_name, options_model=oc)
            def _analysis_fn(data: jasp.Dataset | None, opts: Any) -> jasp.Report:
                return run_ld_analysis(s, data, opts)

            _analysis_fn.__name__ = s.func_name
            _analysis_fn.__doc__ = f"NEO JASP analysis for {s.title} ({s.func_name})."
            return _analysis_fn

        analyses[func_name] = _make_handler(spec, opt_cls)

    return analyses, options_models


LD_ANALYSES, LD_OPTIONS_MODELS = build_all_ld_analyses()

__all__ = [
    "LDCommonOptions",
    "LD_ANALYSES",
    "LD_OPTIONS_MODELS",
    "build_all_ld_analyses",
    "build_options_model",
    "run_ld_analysis",
]
