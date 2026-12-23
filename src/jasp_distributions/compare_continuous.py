"""Compare Continuous Distributions analysis (`compareContinuousDistributions`).

Implements MLE fitting across all 43 continuous `DistributionS7` families with arbitrary
free/fixed parameter masks, per-distribution `@jasp.step(cache="auto")` caching,
exact log-likelihood, AIC/BIC and Akaike/BIC weights, rankings, parameter estimates + SEs,
4-regime Goodness-of-Fit testing (simple, composite Braun 1980, normality-specific, and
parametric bootstrap with cancellation checks), and crisp theme-free Vega-Lite v6 plots.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp

from ._common import (
    ad_norm_test,
    ad_stat_from_u,
    build_ecdf_cdf_chart,
    build_hist_density_chart,
    build_pp_chart,
    build_qq_chart,
    coerce_int_seed,
    coerce_single_str,
    composite_ad_test,
    composite_cvm_test,
    cvm_norm_test,
    cvm_stat_from_u,
    extract_numeric_column,
    ks_stat_from_u,
    ks_test_from_cdf,
    lilliefors_test,
    normalize_ci_level,
    shapiro_francia_test,
    shapiro_wilk_test,
    simple_ad_test_from_u,
    simple_cvm_test_from_u,
    unwrap_qml,
)
from ._families import (
    CCD_SPECS,
    eval_cdf,
    eval_pdf,
    eval_ppf,
    eval_rvs,
    fit_continuous_mle,
    format_full_specification,
    resolve_parametrization,
)


# ── Options Model ────────────────────────────────────────────────────────────


class CompareContinuousDistributionsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    variable: str = ""
    distributions: list[dict[str, Any]] = Field(default_factory=list)

    comparison_table: bool = Field(default=True, alias="comparisonTable")
    comparison_table_order: bool = Field(default=True, alias="comparisonTableOrder")
    comparison_table_order_by: Literal["aic", "bic"] = Field(
        default="bic", alias="comparisonTableOrderBy"
    )
    full_distribution_specification: bool = Field(
        default=False, alias="fullDistributionSpecification"
    )

    output_limit: bool = Field(default=True, alias="outputLimit")
    output_limit_to: int = Field(default=1, ge=1, alias="outputLimitTo")

    parameter_estimates: bool = Field(default=True, alias="parameterEstimates")

    goodness_of_fit: bool = Field(default=False, alias="goodnessOfFit")
    goodness_of_fit_bootstrap: bool = Field(default=False, alias="goodnessOfFitBootstrap")
    goodness_of_fit_bootstrap_samples: int = Field(
        default=1000, ge=1, le=100_000, alias="goodnessOfFitBootstrapSamples"
    )

    empirical_plots: bool = Field(default=False, alias="empiricalPlots")
    empirical_plots_ci: bool = Field(default=False, alias="empiricalPlotsCi")
    empirical_plots_ci_level: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="empiricalPlotsCiLevel"
    )

    plot_width: int = Field(default=480, ge=200, le=2000, alias="plotWidth")
    plot_height: int = Field(default=320, ge=150, le=1600, alias="plotHeight")
    seed: int = 1

    @model_validator(mode="before")
    @classmethod
    def _unwrap_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        for k in ("empiricalPlotsCiLevel", "empirical_plots_ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out

    @field_validator("variable", mode="before")
    @classmethod
    def _v_variable(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("distributions", mode="before")
    @classmethod
    def _v_distributions(cls, v: Any) -> list[dict[str, Any]]:
        u = unwrap_qml(v)
        if not isinstance(u, list):
            return []
        return [item for item in u if isinstance(item, dict)]

    @field_validator("seed", mode="before")
    @classmethod
    def _v_seed(cls, v: Any) -> int:
        return coerce_int_seed(v, default=1)


# ── Specification Normalization (Strips UI-Only Metadata for CAS) ────────────


def _normalize_distribution_spec(
    raw: dict[str, Any],
) -> tuple[str, str, tuple[tuple[str, float, bool], ...]] | None:
    """Convert raw QML/dict distribution specification into a canonical UI-free CAS key tuple."""
    dist_id = coerce_single_str(raw.get("distribution", "")).strip()
    if not dist_id:
        return None
    if dist_id not in CCD_SPECS:
        return (dist_id, "", ())

    raw_param_mode = coerce_single_str(raw.get("parametrization", "")).strip()
    param_mode, pspecs = resolve_parametrization(dist_id, raw_param_mode)

    raw_params = unwrap_qml(raw.get("parameters", []))
    parsed_vals: dict[str, float] = {}
    parsed_fixed: dict[str, bool] = {}

    if isinstance(raw_params, list):
        for entry in raw_params:
            if not isinstance(entry, dict):
                continue
            # Qt QML nested ComponentsList sends row identifiers as 1-element lists, e.g. `["mu"]`.
            pname = coerce_single_str(entry.get("value", "")).strip()
            if not pname:
                continue
            if pname in entry:
                raw_v = unwrap_qml(entry[pname])
                if isinstance(raw_v, list):
                    raw_v = unwrap_qml(raw_v[0]) if raw_v else None
                try:
                    if raw_v is not None:
                        parsed_vals[pname] = float(raw_v)
                except (TypeError, ValueError):
                    pass
            raw_fix = unwrap_qml(entry.get("fixed", False))
            if isinstance(raw_fix, list):
                raw_fix = unwrap_qml(raw_fix[0]) if raw_fix else False
            parsed_fixed[pname] = bool(raw_fix)
    elif isinstance(raw_params, dict):
        for pname, pval in raw_params.items():
            if isinstance(pval, dict):
                if "value" in pval:
                    parsed_vals[pname] = float(pval["value"])
                parsed_fixed[pname] = bool(pval.get("fixed", False))
            else:
                try:
                    parsed_vals[pname] = float(pval)
                except (TypeError, ValueError):
                    pass

    # If the user supplied parameter names that uniquely identify a parametrization when
    # `parametrization` was left blank, infer it automatically.
    if not raw_param_mode and parsed_vals and len(CCD_SPECS[dist_id].parametrizations) > 1:
        val_keys = set(parsed_vals.keys())
        for cand_mode, cand_specs in CCD_SPECS[dist_id].parametrizations.items():
            if {ps.key for ps in cand_specs} == val_keys:
                param_mode = cand_mode
                pspecs = cand_specs
                break

    canonical_params: list[tuple[str, float, bool]] = []
    for ps in pspecs:
        val = parsed_vals.get(ps.key, ps.default)
        is_fixed = parsed_fixed.get(ps.key, False)
        canonical_params.append((ps.key, float(val), bool(is_fixed)))

    return (dist_id, param_mode, tuple(canonical_params))


# ── Granular Content-Addressed Compute Steps ─────────────────────────────────


@jasp.step(cache="auto")
def _step_fit_candidate_distribution(
    values: np.ndarray,
    dist_id: str,
    parametrization: str,
    param_specs: tuple[tuple[str, float, bool], ...],
) -> dict[str, Any]:
    """Fit one candidate continuous distribution via MLE (cached per distribution)."""
    if dist_id not in CCD_SPECS:
        return {
            "ok": False,
            "dist_id": dist_id,
            "error": f"Unknown distribution '{dist_id}'.",
        }
    init_params = {k: v for k, v, _ in param_specs}
    fixed_mask = {k: f for k, _, f in param_specs}
    try:
        fit = fit_continuous_mle(
            values,
            dist_id,
            parametrization,
            init_params=init_params,
            fixed_mask=fixed_mask,
            compute_se=True,
        )
    except Exception as exc:
        return {
            "ok": False,
            "dist_id": dist_id,
            "display_name": CCD_SPECS[dist_id].display_name,
            "error": str(exc),
        }
    return {
        "ok": True,
        "dist_id": fit.dist_id,
        "parametrization": fit.parametrization,
        "display_name": CCD_SPECS[fit.dist_id].display_name,
        "params": fit.params,
        "fixed": fit.fixed,
        "se": fit.se,
        "log_lik": fit.log_lik,
        "aic": fit.aic,
        "bic": fit.bic,
        "n_par": fit.n_par,
        "converged": fit.converged,
    }


@jasp.step(cache="auto")
def _step_gof_candidate_distribution(
    values: np.ndarray,
    dist_id: str,
    parametrization: str,
    fitted_params_items: tuple[tuple[str, float], ...],
    fixed_items: tuple[tuple[str, bool], ...],
    bootstrap: bool,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Compute Goodness-of-Fit tests for a single fitted continuous distribution."""
    params = dict(fitted_params_items)
    fixed = dict(fixed_items)
    n = len(values)
    n_free = sum(1 for is_fix in fixed.values() if not is_fix)

    cdf_fn = lambda arr: eval_cdf(dist_id, parametrization, params, arr)  # noqa: E731

    if bootstrap:
        u_obs = np.clip(cdf_fn(values), 0.0, 1.0)
        obs_ks = ks_stat_from_u(u_obs)
        obs_cvm = cvm_stat_from_u(u_obs)
        obs_ad = ad_stat_from_u(u_obs)

        rng = np.random.default_rng(seed)
        ks_ge = 0
        cvm_ge = 0
        ad_ge = 0
        valid = 0

        for b in range(bootstrap_samples):
            if (b & 15) == 0:
                jasp.check_cancelled()
            sample = eval_rvs(dist_id, parametrization, params, n, rng)
            if not np.all(np.isfinite(sample)):
                continue
            if n_free > 0:
                try:
                    bfit = fit_continuous_mle(
                        sample,
                        dist_id,
                        parametrization,
                        init_params=params,
                        fixed_mask=fixed,
                        compute_se=False,
                        max_restarts=2,
                    )
                    b_params = bfit.params
                except Exception:
                    continue
            else:
                b_params = params

            u_b = np.clip(eval_cdf(dist_id, parametrization, b_params, sample), 0.0, 1.0)
            if not np.all(np.isfinite(u_b)):
                continue
            valid += 1
            if ks_stat_from_u(u_b) >= obs_ks:
                ks_ge += 1
            if cvm_stat_from_u(u_b) >= obs_cvm:
                cvm_ge += 1
            if ad_stat_from_u(u_b) >= obs_ad:
                ad_ge += 1

        if valid == 0:
            rows = [
                {"test": "Kolmogorov-Smirnov", "statistic": obs_ks, "p_value": math.nan},
                {"test": "Cramér–von Mises", "statistic": obs_cvm, "p_value": math.nan},
                {"test": "Anderson-Darling", "statistic": obs_ad, "p_value": math.nan},
            ]
        else:
            rows = [
                {"test": "Kolmogorov-Smirnov", "statistic": obs_ks, "p_value": ks_ge / float(valid)},
                {"test": "Cramér–von Mises", "statistic": obs_cvm, "p_value": cvm_ge / float(valid)},
                {"test": "Anderson-Darling", "statistic": obs_ad, "p_value": ad_ge / float(valid)},
            ]
        return {
            "mode": "bootstrap",
            "valid_samples": valid,
            "rows": rows,
        }

    # Simple null hypothesis (0 free parameters)
    if n_free == 0:
        u_obs = np.clip(cdf_fn(values), 0.0, 1.0)
        ks_s, ks_p = ks_test_from_cdf(values, cdf_fn)
        cvm_s, cvm_p = simple_cvm_test_from_u(u_obs)
        ad_s, ad_p = simple_ad_test_from_u(u_obs)
        return {
            "mode": "simple",
            "rows": [
                {"test": "Kolmogorov-Smirnov", "statistic": ks_s, "p_value": ks_p},
                {"test": "Cramér–von Mises", "statistic": cvm_s, "p_value": cvm_p},
                {"test": "Anderson-Darling", "statistic": ad_s, "p_value": ad_p},
            ],
        }

    # Normal with both location and scale free -> normality-specific composite GoF tests
    if dist_id == "Normal" and n_free == 2:
        mu_hat = float(params["mu"])
        if parametrization == "sigma":
            sd_hat = float(params["sigma"])
        elif parametrization == "sigma2":
            sd_hat = math.sqrt(float(params["sigma2"]))
        else:
            sd_hat = 1.0 / math.sqrt(float(params["tau"]))
        lil_s, lil_p = lilliefors_test(values) if n >= 5 else (None, None)
        cvm_s, cvm_p = cvm_norm_test(values, mu_est=mu_hat, sd_est=sd_hat)
        ad_s, ad_p = ad_norm_test(values, mu_est=mu_hat, sd_est=sd_hat)
        sw_s, sw_p = shapiro_wilk_test(values) if 3 <= n <= 5000 else (None, None)
        sf_s, sf_p = shapiro_francia_test(values) if 5 <= n <= 5000 else (None, None)
        return {
            "mode": "normality",
            "n": n,
            "rows": [
                {"test": "Lilliefors", "statistic": lil_s, "p_value": lil_p},
                {"test": "Cramér–von Mises", "statistic": cvm_s, "p_value": cvm_p},
                {"test": "Anderson-Darling", "statistic": ad_s, "p_value": ad_p},
                {"test": "Shapiro-Wilk", "statistic": sw_s, "p_value": sw_p},
                {"test": "Shapiro-Francia", "statistic": sf_s, "p_value": sf_p},
            ],
        }

    # General composite null hypothesis -> Braun (1980) random-split CvM & AD
    cvm_s, cvm_p = composite_cvm_test(values, cdf_fn, seed=seed)
    ad_s, ad_p = composite_ad_test(values, cdf_fn, seed=seed)
    return {
        "mode": "composite_braun",
        "rows": [
            {"test": "Cramér–von Mises", "statistic": cvm_s, "p_value": cvm_p},
            {"test": "Anderson-Darling", "statistic": ad_s, "p_value": ad_p},
        ],
    }


# ── Helpers for IC Weights & Distribution Naming ─────────────────────────────


def _ic_weights(ics: list[float]) -> list[float]:
    arr = np.asarray(ics, dtype=np.float64)
    if len(arr) == 0:
        return []
    finite = np.isfinite(arr)
    if not np.any(finite):
        return [math.nan] * len(arr)
    min_ic = float(np.min(arr[finite]))
    delta = np.where(finite, arr - min_ic, math.inf)
    with np.errstate(under="ignore"):
        raw = np.where(delta < 1400.0, np.exp(-0.5 * delta), 0.0)
    total = float(np.sum(raw))
    if total <= 0.0 or not math.isfinite(total):
        return [math.nan] * len(arr)
    return (raw / total).tolist()


def _format_distribution_names(
    fits: list[dict[str, Any]],
    full_spec: bool,
) -> list[str]:
    if full_spec:
        return [
            format_full_specification(f["dist_id"], f["parametrization"], f["params"])
            for f in fits
        ]
    base_names = [str(f["display_name"]) for f in fits]
    counts: dict[str, int] = {}
    for nm in base_names:
        counts[nm] = counts.get(nm, 0) + 1
    seen: dict[str, int] = {}
    out: list[str] = []
    for nm in base_names:
        if counts[nm] > 1:
            seen[nm] = seen.get(nm, 0) + 1
            out.append(f"{nm} ({seen[nm]})")
        else:
            out.append(nm)
    return out


# ── Analysis Entry Point ─────────────────────────────────────────────────────


@jasp.analysis("compareContinuousDistributions", options_model=CompareContinuousDistributionsOptions)
def compare_continuous_distributions(
    data: jasp.Dataset,
    opts: CompareContinuousDistributionsOptions,
) -> jasp.Report:
    report = jasp.Report()

    comp_columns = [
        jasp.TableColumn(key="name", label="Distribution", type="string"),
        jasp.TableColumn(key="w_aic", label="AIC", type="number", overtitle="Weights"),
        jasp.TableColumn(key="w_bic", label="BIC", type="number", overtitle="Weights"),
        jasp.TableColumn(key="aic", label="AIC", type="number"),
        jasp.TableColumn(key="bic", label="BIC", type="number"),
        jasp.TableColumn(key="log_lik", label="Log. Lik", type="number"),
        jasp.TableColumn(key="n_par", label="df", type="int"),
    ]

    # Normalize candidate specifications (stripping empty QML rows)
    normalized_specs = [
        ns for raw in opts.distributions if (ns := _normalize_distribution_spec(raw)) is not None
    ]

    if not opts.variable or not normalized_specs:
        if opts.comparison_table:
            report.table(
                "comparison_table",
                title="Distribution comparison table",
                columns=comp_columns,
                rows=[],
            )
        return report

    if opts.variable not in data.columns:
        report.callout(
            "missing_variable",
            f"Selected variable '{jasp.decode(opts.variable)}' was not found in the active dataset.",
            level="warning",
            title="Missing Variable",
        )
        return report

    values, row_ids, var_label, has_inf = extract_numeric_column(data, opts.variable)
    n = len(values)
    if has_inf:
        report.callout(
            "infinite_values",
            f"Variable '{var_label}' contains infinite values, which cannot be used for distribution fitting.",
            level="error",
            title="Infinite Values",
        )
        return report

    if n < 2 or float(np.ptp(values)) == 0.0:
        report.callout(
            "insufficient_variance",
            f"Variable '{var_label}' requires at least 2 finite observations with non-zero variance.",
            level="error",
            title="Insufficient Variance",
        )
        return report

    # Fit each candidate distribution independently OUTSIDE `@jasp.step` so each
    # distribution gets its own content-addressed cache entry!
    fitted: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []
    for dist_id, param_mode, canonical_params in normalized_specs:
        jasp.check_cancelled()
        res = _step_fit_candidate_distribution(values, dist_id, param_mode, canonical_params)
        if res.get("ok"):
            fitted.append(res)
        else:
            failures.append((str(res.get("display_name", dist_id)), str(res.get("error", "Fitting failed."))))

    if failures:
        lines = [f"- **{name}**: {msg}" for name, msg in failures]
        report.callout(
            "fit_warnings",
            "Some candidate distributions could not be fitted to the data:\n\n" + "\n".join(lines),
            level="warning" if fitted else "error",
            title="Distribution Fitting Diagnostics",
        )

    if not fitted:
        if opts.comparison_table:
            report.table(
                "comparison_table",
                title=f"Distribution comparison table (n={n})",
                columns=comp_columns,
                rows=[],
            )
        return report

    # Compute AIC/BIC weights and ordering
    w_aic = _ic_weights([float(f["aic"]) for f in fitted])
    w_bic = _ic_weights([float(f["bic"]) for f in fitted])
    names = _format_distribution_names(fitted, opts.full_distribution_specification)

    order_indices = list(range(len(fitted)))
    if opts.comparison_table_order:
        key_weights = w_aic if opts.comparison_table_order_by == "aic" else w_bic
        order_indices.sort(
            key=lambda idx: -(key_weights[idx] if math.isfinite(key_weights[idx]) else -1.0)
        )

    ordered_fits = [fitted[i] for i in order_indices]
    ordered_names = [names[i] for i in order_indices]
    ordered_w_aic = [w_aic[i] for i in order_indices]
    ordered_w_bic = [w_bic[i] for i in order_indices]

    # 1. Main Comparison Table
    if opts.comparison_table:
        comp_rows = [
            {
                "name": nm,
                "w_aic": wa,
                "w_bic": wb,
                "aic": float(f["aic"]),
                "bic": float(f["bic"]),
                "log_lik": float(f["log_lik"]),
                "n_par": int(f["n_par"]),
            }
            for nm, wa, wb, f in zip(ordered_names, ordered_w_aic, ordered_w_bic, ordered_fits)
        ]
        comp_footnotes: list[dict[str, Any]] = []
        if opts.comparison_table_order:
            crit = "AIC" if opts.comparison_table_order_by == "aic" else "BIC"
            comp_footnotes.append(
                {
                    "id": "ordering_note",
                    "text": f"Distributions are ordered by {crit} weight (best-fitting model first).",
                }
            )
        report.table(
            "comparison_table",
            title=f"Distribution comparison table (n={n})",
            columns=comp_columns,
            rows=comp_rows,
            footnotes=comp_footnotes,
        )

    # 2. Multi-Distribution Comparison Overlay Plots (when >= 2 fitted & empiricalPlots requested)
    if opts.empirical_plots and len(ordered_fits) >= 2:
        n_overlay = min(len(ordered_fits), max(2, opts.output_limit_to) if opts.output_limit else 8)
        overlay_fits = ordered_fits[:n_overlay]
        overlay_names = ordered_names[:n_overlay]

        pdf_curves = [
            (
                nm,
                (
                    lambda arr, d=f["dist_id"], pm=f["parametrization"], ps=dict(f["params"]): eval_pdf(
                        d, pm, ps, arr
                    )
                ),
            )
            for nm, f in zip(overlay_names, overlay_fits)
        ]
        cdf_curves = [
            (
                nm,
                (
                    lambda arr, d=f["dist_id"], pm=f["parametrization"], ps=dict(f["params"]): eval_cdf(
                        d, pm, ps, arr
                    )
                ),
            )
            for nm, f in zip(overlay_names, overlay_fits)
        ]

        comp_plots = jasp.Report()
        comp_plots.plot(
            "comparison_plots/hist_density",
            title="Histogram vs. fitted densities",
            spec_or_chart=build_hist_density_chart(
                values,
                var_label,
                pdf_curves,
                width=opts.plot_width,
                height=opts.plot_height,
            ),
            width=opts.plot_width,
            height=opts.plot_height,
        )
        comp_plots.plot(
            "comparison_plots/ecdf_cdf",
            title="Empirical vs. fitted cumulative probabilities",
            spec_or_chart=build_ecdf_cdf_chart(
                values,
                var_label,
                cdf_curves,
                width=opts.plot_width,
                height=opts.plot_height,
            ),
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.section("comparison_plots", "Comparison plots", comp_plots.to_document().nodes)

    # 3. Per-Distribution Detailed Sections
    want_per_dist = opts.parameter_estimates or opts.goodness_of_fit or opts.empirical_plots
    if want_per_dist:
        n_show = (
            min(opts.output_limit_to, len(ordered_fits))
            if opts.output_limit
            else len(ordered_fits)
        )
        for rank_idx in range(n_show):
            f = ordered_fits[rank_idx]
            d_title = ordered_names[rank_idx]
            dist_id = str(f["dist_id"])
            param_mode = str(f["parametrization"])
            params = dict(f["params"])
            fixed = dict(f["fixed"])
            se_map = dict(f["se"])
            _, pspecs = resolve_parametrization(dist_id, param_mode)

            sec_id = f"dist_{rank_idx + 1}_{jasp.slug_node_id(dist_id)}"
            sec_rep = jasp.Report()

            # 3a. Parameter Estimates Table
            if opts.parameter_estimates:
                par_rows: list[dict[str, Any]] = []
                fixed_parts: list[str] = []
                for ps in pspecs:
                    if fixed.get(ps.key, False):
                        fixed_parts.append(f"{ps.label} = {params[ps.key]:.3g}")
                    else:
                        par_rows.append(
                            {
                                "key": ps.key,
                                "name": ps.name,
                                "label": ps.label,
                                "estimate": float(params[ps.key]),
                                "se": se_map.get(ps.key),
                            }
                        )
                par_footnotes: list[dict[str, Any]] = []
                if not par_rows:
                    par_footnotes.append(
                        {"id": "no_free_pars", "text": "Distribution has no parameters to estimate."}
                    )
                if fixed_parts:
                    par_footnotes.append(
                        {
                            "id": "fixed_pars",
                            "text": f"The following parameters were held constant: {', '.join(fixed_parts)}.",
                        }
                    )
                if not f.get("converged", True):
                    par_footnotes.append(
                        {
                            "id": "conv_warn",
                            "text": "The optimizer reported an incomplete convergence status; inspect estimates carefully.",
                        }
                    )
                sec_rep.table(
                    f"{sec_id}/parameter_estimates",
                    title="Parameter estimates",
                    columns=[
                        jasp.TableColumn(key="key", label="Key", type="string"),
                        jasp.TableColumn(key="name", label="Name", type="string"),
                        jasp.TableColumn(key="label", label="Label", type="string"),
                        jasp.TableColumn(key="estimate", label="Estimate", type="number"),
                        jasp.TableColumn(key="se", label="SE", type="number"),
                    ],
                    rows=par_rows,
                    footnotes=par_footnotes,
                )

            # 3b. Goodness of Fit Table
            if opts.goodness_of_fit:
                fitted_items = tuple((ps.key, float(params[ps.key])) for ps in pspecs)
                fixed_items = tuple((ps.key, bool(fixed.get(ps.key, False))) for ps in pspecs)
                gof = _step_gof_candidate_distribution(
                    values,
                    dist_id,
                    param_mode,
                    fitted_items,
                    fixed_items,
                    opts.goodness_of_fit_bootstrap,
                    opts.goodness_of_fit_bootstrap_samples if opts.goodness_of_fit_bootstrap else 0,
                    opts.seed,
                )
                gof_footnotes: list[dict[str, Any]] = []
                if gof["mode"] == "bootstrap":
                    gof_footnotes.append(
                        {
                            "id": "boot_samples",
                            "text": f"Based on {gof['valid_samples']} valid parametric bootstrap samples.",
                            "target": {"col": "p_value"},
                        }
                    )
                elif gof["mode"] == "composite_braun":
                    gof_footnotes.append(
                        {
                            "id": "braun_note",
                            "text": "Composite null hypothesis computed using Braun (1980) random-split approximation.",
                        }
                    )
                elif gof["mode"] == "normality" and (n > 5000 or n < 5):
                    gof_footnotes.append(
                        {
                            "id": "shapiro_limit",
                            "text": (
                                f"Shapiro tests are not computed when n > 5000 (n = {n})."
                                if n > 5000
                                else f"Some normality tests require larger sample sizes (n = {n})."
                            ),
                        }
                    )
                sec_rep.table(
                    f"{sec_id}/goodness_of_fit",
                    title="Goodness of fit",
                    columns=[
                        jasp.TableColumn(key="test", label="Test", type="string"),
                        jasp.TableColumn(key="statistic", label="Statistic", type="number"),
                        jasp.TableColumn(key="p_value", label="p", type="pvalue"),
                    ],
                    rows=gof["rows"],
                    footnotes=gof_footnotes,
                )

            # 3c. Per-Distribution Empirical Plots
            if opts.empirical_plots:
                pdf_fn = lambda arr, d=dist_id, pm=param_mode, ps=params: eval_pdf(d, pm, ps, arr)  # noqa: E731
                cdf_fn = lambda arr, d=dist_id, pm=param_mode, ps=params: eval_cdf(d, pm, ps, arr)  # noqa: E731
                ppf_fn = lambda arr, d=dist_id, pm=param_mode, ps=params: eval_ppf(d, pm, ps, arr)  # noqa: E731
                ci_lvl = opts.empirical_plots_ci_level if opts.empirical_plots_ci else None

                emp_rep = jasp.Report()
                emp_rep.plot(
                    f"{sec_id}/plots/hist",
                    title="Histogram vs. theoretical density",
                    spec_or_chart=build_hist_density_chart(
                        values,
                        var_label,
                        [(d_title, pdf_fn)],
                        width=opts.plot_width,
                        height=opts.plot_height,
                    ),
                    width=opts.plot_width,
                    height=opts.plot_height,
                )
                emp_rep.plot(
                    f"{sec_id}/plots/qq",
                    title="Q-Q plot",
                    spec_or_chart=build_qq_chart(
                        values,
                        row_ids,
                        ppf_fn,
                        pdf_fn=pdf_fn,
                        ci_level=ci_lvl,
                        width=opts.plot_width,
                        height=opts.plot_height,
                    ),
                    width=opts.plot_width,
                    height=opts.plot_height,
                )
                emp_rep.plot(
                    f"{sec_id}/plots/ecdf",
                    title="Empirical vs. theoretical cumulative probability",
                    spec_or_chart=build_ecdf_cdf_chart(
                        values,
                        var_label,
                        [("Theoretical CDF", cdf_fn)],
                        width=opts.plot_width,
                        height=opts.plot_height,
                    ),
                    width=opts.plot_width,
                    height=opts.plot_height,
                )
                emp_rep.plot(
                    f"{sec_id}/plots/pp",
                    title="P-P plot",
                    spec_or_chart=build_pp_chart(
                        values,
                        row_ids,
                        cdf_fn,
                        ci_level=ci_lvl,
                        width=opts.plot_width,
                        height=opts.plot_height,
                    ),
                    width=opts.plot_width,
                    height=opts.plot_height,
                )
                sec_rep.section(f"{sec_id}/empirical_plots", "Empirical plots", emp_rep.to_document().nodes)

            report.section(sec_id, d_title, sec_rep.to_document().nodes, collapsed_by_default=(rank_idx > 0))

    return report


__all__ = [
    "CompareContinuousDistributionsOptions",
    "compare_continuous_distributions",
]
