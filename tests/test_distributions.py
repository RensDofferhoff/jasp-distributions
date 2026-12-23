"""4-Layer verification test suite for `jasp-distributions` (`jaspDistributionsNeo`).

Layer 0: Static QML / manifest / options contract (`assert_valid_module(..., check_qml_options=True)`).
Layer 1: Numerical parity for `compareContinuousDistributions` (exact Classic `debug.csv` snapshot,
         all 43 `DistributionS7` families, multiple datasets & edge cases) and all 40 `LD*` analyses
         (31 Continuous + 9 Discrete, alternate parameterizations, GoF tests, output columns).
Layer 2: `LocalDiskCas` granular step caching (per-distribution CAS hits on `compareContinuousDistributions`
         and `LD*` analyses).
Layer 3: D11 `_end` encoded Unicode/special-char column names, integer `0`/`1` factors, QML `{value, types}`
         envelopes, and `assert_no_leaked_tokens(..., check_ids=True)`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
import jasp.testing as jt
from jasp_distributions import (
    MODULE,
    compare_continuous_distributions,
)
from jasp_distributions._families import (
    CCD_SPECS,
    eval_cdf,
    eval_logpdf,
    eval_pdf,
    eval_ppf,
    eval_rvs,
)
from jasp_distributions._ld_specs import LD_SPECS

REPO_ROOT = Path(__file__).resolve().parents[4]
DEBUG_CSV = REPO_ROOT / "Resources" / "Data Sets" / "debug.csv"


# ── Layer 0: Static Module & QML Contract ────────────────────────────────────


def test_layer0_valid_module_and_qml_options() -> None:
    warnings = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == [], f"Unexpected jasp-check warnings: {warnings}"
    assert len(MODULE.analyses) == 41
    assert "compareContinuousDistributions" in MODULE.analyses
    assert len(LD_SPECS) == 40


# ── Layer 1A: Compare Continuous Distributions (Priority #1) ─────────────────


def test_ccd_exact_classic_parity_cont_gamma() -> None:
    """Exact parity against Classic JASP snapshot on `debug.csv` `contGamma`."""
    assert DEBUG_CSV.is_file(), f"Missing debug.csv at {DEBUG_CSV}"
    df = pl.read_csv(DEBUG_CSV, null_values="NA").select(["contGamma"])

    opts = {
        "variable": {"value": "contGamma", "types": ["scale"]},
        "distributions": [
            {
                "value": "#",
                "distribution": "Normal",
                "parametrization": "sigma",
                "parameters": [
                    {"value": "mu", "mu": 0.0, "fixed": False},
                    {"value": "sigma", "sigma": 1.4, "fixed": True},
                ],
            },
            {
                "value": "#2",
                "distribution": "Gamma",
                "parametrization": "theta",
                "parameters": [
                    {"value": "alpha", "alpha": 2.0, "fixed": False},
                    {"value": "theta", "theta": 1.0, "fixed": False},
                ],
            },
            {"value": "#3", "distribution": "StandardNormal", "parametrization": ""},
            {
                "value": "#4",
                "distribution": "Exponential",
                "parametrization": "lambda",
                "parameters": [{"value": "lambda", "lambda": 1.0, "fixed": False}],
            },
        ],
        "comparisonTableOrderBy": "bic",
        "outputLimitTo": 2,
        "goodnessOfFit": True,
        "goodnessOfFitBootstrap": True,
        "goodnessOfFitBootstrapSamples": 40,
        "empiricalPlots": True,
        "empiricalPlotsCi": True,
        "empiricalPlotsCiLevel": 0.95,
    }
    res = jt.run(compare_continuous_distributions, df, opts)

    comp = res.table("comparison_table")
    assert comp.title == "Distribution comparison table (n=100)"
    names = [r["name"] for r in comp.rows]
    assert names == ["Gamma", "Exponential", "Normal", "Standard normal"]

    # Classic JASP exact snapshot values
    expected = [
        # (n_par, log_lik, aic, bic, w_aic, w_bic)
        (2, -160.781782, 325.563564, 330.773905, 0.9998956, 0.9996162),
        (1, -170.949325, 343.898650, 346.503820, 0.0001043618, 0.0003838181),
        (1, -184.847225, 371.694451, 374.299621, 9.610808e-11, 3.53463e-10),
        (0, -414.780384, 829.560769, 829.560769, 3.617031e-110, 4.893752e-109),
    ]
    for row, (n_par, ll, aic, bic, w_aic, w_bic) in zip(comp.rows, expected):
        assert row["n_par"] == n_par
        assert row["log_lik"] == pytest.approx(ll, abs=1e-4)
        assert row["aic"] == pytest.approx(aic, abs=1e-4)
        assert row["bic"] == pytest.approx(bic, abs=1e-4)
        assert row["w_aic"] == pytest.approx(w_aic, rel=1e-3, abs=1e-12)
        assert row["w_bic"] == pytest.approx(w_bic, rel=1e-3, abs=1e-12)

    # Top distribution (Gamma) parameter estimates + SEs
    gam_par = res.table("dist_1_Gamma/parameter_estimates")
    assert [r["key"] for r in gam_par.rows] == ["alpha", "theta"]
    assert gam_par.rows[0]["estimate"] == pytest.approx(1.90186627, rel=1e-5)
    assert gam_par.rows[1]["estimate"] == pytest.approx(1.06892941, rel=1e-5)
    assert gam_par.rows[0]["se"] > 0.0
    assert gam_par.rows[1]["se"] > 0.0

    # Gamma observed GOF statistics match Classic JASP snapshot
    gam_gof = res.table("dist_1_Gamma/goodness_of_fit")
    gof_map = {r["test"]: (r["statistic"], r["p_value"]) for r in gam_gof.rows}
    assert gof_map["Kolmogorov-Smirnov"][0] == pytest.approx(0.0516236, abs=1e-5)
    assert gof_map["Cramér–von Mises"][0] == pytest.approx(0.04502064, abs=1e-5)
    assert gof_map["Anderson-Darling"][0] == pytest.approx(0.3633734, abs=1e-4)
    for _, pval in gof_map.values():
        assert 0.0 <= pval <= 1.0

    # Comparison overlay plots & per-distribution empirical plots present
    assert "comparison_plots/hist_density" in res.node_ids
    assert "comparison_plots/ecdf_cdf" in res.node_ids
    for pid in (
        "dist_1_Gamma/plots/hist",
        "dist_1_Gamma/plots/qq",
        "dist_1_Gamma/plots/ecdf",
        "dist_1_Gamma/plots/pp",
    ):
        assert pid in res.node_ids
    assert res.plot("dist_1_Gamma/plots/qq").selectable is True
    assert res.plot("dist_1_Gamma/plots/pp").selectable is True


def test_ccd_normal_skewed_bounded_and_tricky_datasets() -> None:
    """Test compareContinuousDistributions across Normal, Skewed Positive, Bounded Beta, and Outlier/Mixed datasets."""
    rng = np.random.default_rng(2026)

    # 1. Gaussian dataset: Normal wins & uses normality-specific GoF tests
    x_norm = rng.normal(loc=5.0, scale=2.0, size=180)
    res_norm = jt.run(
        compare_continuous_distributions,
        {"x": x_norm},
        {
            "variable": "x",
            "distributions": [
                {"distribution": "Normal", "parametrization": "sigma"},
                {"distribution": "Laplace"},
                {"distribution": "Cauchy"},
                {"distribution": "Gumbel"},
                {"distribution": "Normal", "parametrization": "sigma2"},
            ],
            "goodnessOfFit": True,
            "fullDistributionSpecification": True,
            "outputLimit": False,
            "empiricalPlots": True,
        },
    )
    comp_n = res_norm.table("comparison_table")
    assert comp_n.rows[0]["name"].startswith("Normal(")
    gof_n = res_norm.table("dist_1_Normal/goodness_of_fit")
    assert [r["test"] for r in gof_n.rows] == [
        "Lilliefors",
        "Cramér–von Mises",
        "Anderson-Darling",
        "Shapiro-Wilk",
        "Shapiro-Francia",
    ]

    # 2. Positive skewed dataset (LogNormal): compare positive + shifted distributions
    x_ln = np.exp(rng.normal(0.5, 0.7, size=200))
    res_pos = jt.run(
        compare_continuous_distributions,
        {"y": x_ln},
        {
            "variable": "y",
            "distributions": [
                {"distribution": "LogNormal"},
                {"distribution": "Gamma", "parametrization": "lambda"},
                {"distribution": "Weibull"},
                {"distribution": "InverseGamma", "parametrization": "theta"},
                {"distribution": "Wald", "parametrization": "mu"},
                {"distribution": "LogLogistic", "parametrization": "alpha"},
                {"distribution": "Gompertz"},
                {"distribution": "ShiftedLogNormal"},
            ],
            "comparisonTableOrderBy": "aic",
            "goodnessOfFit": True,
            "outputLimitTo": 2,
        },
    )
    comp_p = res_pos.table("comparison_table")
    assert len(comp_p.rows) == 8
    assert comp_p.rows[0]["name"] in ("Log-normal", "Shifted Log-normal", "Log-logistic", "Inverse gamma", "Wald")
    # Composite Braun GoF has CvM & AD
    top_id = [nid for nid in res_pos.node_ids if nid.startswith("dist_1_") and nid.endswith("/goodness_of_fit")][0]
    assert [r["test"] for r in res_pos.table(top_id).rows] == ["Cramér–von Mises", "Anderson-Darling"]

    # 3. Bounded [0, 1] Beta dataset
    x_beta = rng.beta(2.5, 5.0, size=180)
    res_beta = jt.run(
        compare_continuous_distributions,
        {"u": x_beta},
        {
            "variable": "u",
            "distributions": [
                {"distribution": "Beta"},
                {"distribution": "Uniform"},
                {"distribution": "Triangular"},
                {"distribution": "StretchedBeta"},
            ],
            "outputLimitTo": 2,
            "empiricalPlots": True,
        },
    )
    comp_b = res_beta.table("comparison_table")
    assert comp_b.rows[0]["name"] in ("Beta", "Stretched beta")

    # 4. Tricky mixed-sign + heavy-outlier dataset: positive/unit distributions fail gracefully without aborting valid ones!
    x_tricky = np.concatenate([rng.normal(0.0, 1.0, size=90), np.array([-18.0, 22.0, -15.5, 19.5])])
    res_tricky = jt.run(
        compare_continuous_distributions,
        {"z": x_tricky},
        {
            "variable": "z",
            "distributions": [
                {"distribution": "Normal"},
                {"distribution": "StudentT"},
                {"distribution": "Cauchy"},
                {"distribution": "Gamma"},  # support violation (negative values)
                {"distribution": "Beta"},  # support violation (outside [0, 1])
                {"distribution": "ShiftedGamma"},  # valid via negative shift!
                {"distribution": "StandardNormal"},  # 0 free parameters -> simple GoF!
            ],
            "goodnessOfFit": True,
            "outputLimit": False,
        },
    )
    assert "fit_warnings" in res_tricky.node_ids
    comp_t = res_tricky.table("comparison_table")
    fitted_names = [r["name"] for r in comp_t.rows]
    assert "Student t" in fitted_names
    assert "Shifted Gamma" in fitted_names
    assert "Gamma" not in fitted_names
    assert "Beta" not in fitted_names
    # Heavy tails -> Student t beats Normal decisively
    t_bic = next(r["bic"] for r in comp_t.rows if r["name"] == "Student t")
    n_bic = next(r["bic"] for r in comp_t.rows if r["name"] == "Normal")
    assert t_bic < n_bic
    # StandardNormal uses simple-null 3-test GoF (KS, CvM, AD)
    sn_gof_id = [nid for nid in res_tricky.node_ids if "StandardNormal/goodness_of_fit" in nid][0]
    assert [r["test"] for r in res_tricky.table(sn_gof_id).rows] == [
        "Kolmogorov-Smirnov",
        "Cramér–von Mises",
        "Anderson-Darling",
    ]


def test_ccd_all_43_families_math_and_roundtrip() -> None:
    """Verify PDF/CDF/PPF consistency and RVS across all 43 DistributionS7 families."""
    rng = np.random.default_rng(77)
    ps = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    assert len(CCD_SPECS) == 43
    for dist_id, spec in CCD_SPECS.items():
        for pm, pspecs in spec.parametrizations.items():
            pars = {p.key: p.default for p in pspecs}
            qs = eval_ppf(dist_id, pm, pars, ps)
            assert np.all(np.isfinite(qs)), f"{dist_id}/{pm} non-finite ppf"
            cdf_back = eval_cdf(dist_id, pm, pars, qs)
            assert float(np.max(np.abs(cdf_back - ps))) < 1e-5, f"{dist_id}/{pm} CDF/PPF mismatch"
            lp = eval_logpdf(dist_id, pm, pars, qs)
            assert np.all(np.isfinite(lp)), f"{dist_id}/{pm} non-finite logpdf"
            sample = eval_rvs(dist_id, pm, pars, 30, rng)
            assert np.all(np.isfinite(sample)), f"{dist_id}/{pm} non-finite rvs"


def test_ccd_empty_and_duplicate_names() -> None:
    """Empty specs return skeleton comparison table; duplicate specs are numbered `(1)`, `(2)`."""
    rng = np.random.default_rng(11)
    df = {"x": rng.normal(0.0, 1.0, size=50)}
    res_empty = jt.run(compare_continuous_distributions, df, {"variable": "x", "distributions": [{"distribution": ""}]})
    assert res_empty.table("comparison_table").rows == []

    res_dup = jt.run(
        compare_continuous_distributions,
        df,
        {
            "variable": "x",
            "distributions": [
                {"distribution": "Normal", "parametrization": "sigma"},
                {
                    "distribution": "Normal",
                    "parametrization": "sigma",
                    "parameters": [{"value": "mu", "mu": 0.0, "fixed": True}, {"value": "sigma", "sigma": 1.0, "fixed": False}],
                },
            ],
            "comparisonTableOrder": False,
            "fullDistributionSpecification": False,
        },
    )
    assert [r["name"] for r in res_dup.table("comparison_table").rows] == ["Normal (1)", "Normal (2)"]


# ── Layer 1B: All 40 Individual LD* Distribution Analyses ────────────────────


@pytest.mark.parametrize("func_name", sorted(LD_SPECS.keys()))
def test_all_40_ld_distributions_end_to_end(func_name: str) -> None:
    """Verify theoretical plots, moments/text, simulation output column, descriptives, MLE, GoF, and fit plots for all 40 LD* analyses."""
    spec = LD_SPECS[func_name]
    rng = np.random.default_rng(1234)

    # 1. Theoretical mode (no data required, all display options & highlights on)
    theo_opts: dict[str, Any] = {
        "explanatoryText": True,
        "parsSupportMoments": True,
        "formulas": True,
        "highlightDensity": True,
        "highlightProbability": True,
    }
    if spec.kind == "continuous":
        theo_opts.update({"plotPDF": True, "plotCDF": True, "plotQF": True})
    else:
        theo_opts.update({"plotPMF": True, "plotCMF": True})
    res_theo = jt.run(MODULE.analyses[func_name], pl.DataFrame(), theo_opts)
    assert "intro_text" in res_theo.node_ids
    assert "pars_support_moments" in res_theo.node_ids
    if spec.kind == "continuous":
        assert "plots/pdf" in res_theo.node_ids
        assert "plots/cdf" in res_theo.node_ids
        assert "plots/qf" in res_theo.node_ids
    else:
        assert "plots/pmf" in res_theo.node_ids
        assert "plots/cmf" in res_theo.node_ids

    # 2. Generate realistic sample from default distribution & run full data + MLE + GoF + plots + output_column
    default_pdict = {fd.alias: fd.default for fd in spec.fields}
    dist = spec.make_dist(default_pdict)
    n_obs = 80
    if spec.kind == "factor":
        raw_vals = ["Yes" if v == 1 else "No" for v in dist.rvs(rng, n_obs).astype(int).tolist()]
        df = pl.DataFrame({"obs": raw_vals})
    else:
        arr = dist.rvs(rng, n_obs)
        # Ensure non-degenerate sample for discrete/extreme distributions
        if spec.kind == "discrete":
            arr = np.round(arr)
            if float(np.ptp(arr)) == 0.0:
                arr[0] = arr[0] + 1.0
        else:
            # Clamp extreme Cauchy/heavy-tail outliers to finite range for clean plotting
            arr = np.where(np.isfinite(arr), arr, 0.0)
        df = pl.DataFrame({"obs": arr})

    full_opts: dict[str, Any] = {
        "variable": "obs",
        "newVariableName": "sim_col",
        "sampleSize": n_obs,
        "simulateNow": True,
        "summary": True,
        "moments": spec.kind != "factor",
        "momentsUpTo": 3,
        "histogram": True,
        "ecdf": spec.kind != "factor",
        "methodMLE": spec.has_mle,
        "outputEstimates": True,
        "outputSE": True,
        "ciInterval": True,
        "ciIntervalInterval": 0.95,
        "estPDF": spec.kind == "continuous",
        "estPMF": spec.kind == "discrete" and spec.has_mle,
        "qqplot": spec.has_mle and spec.kind != "factor",
        "qqPlotCi": spec.kind == "continuous",
        "estCDF": spec.has_mle and spec.kind != "factor",
        "ppplot": spec.has_mle and spec.kind != "factor",
        "ppPlotCi": spec.kind == "continuous",
        "kolmogorovSmirnov": spec.kind == "continuous",
        "cramerVonMisses": spec.kind == "continuous",
        "andersonDarling": spec.kind == "continuous",
        "chiSquare": spec.kind == "discrete" and spec.has_mle,
    }
    if spec.is_normal:
        full_opts.update({"lillienfors": True, "shapiroWilk": True, "shapiroFrancia": True})

    res_full = jt.run(MODULE.analyses[func_name], df, full_opts)
    assert "overview/summary" in res_full.node_ids
    sim_series = res_full.output_column("simulated_sample")
    assert len(sim_series) == n_obs

    if spec.has_mle:
        assert "mle/estimated_parameters" in res_full.node_ids
        est_tbl = res_full.table("mle/estimated_parameters")
        assert len(est_tbl.rows) >= 1
        assert all(math.isfinite(r["estimate"]) for r in est_tbl.rows)


def test_ld_special_parameterizations_and_exact_checks() -> None:
    """Verify alternate parameterizations, analytic MLEs, SGT Classic dataset, and Shapiro n>5000 guard."""
    rng = np.random.default_rng(99)

    # 1. Normal: all 4 parameterizations + biasCorrected + Shapiro n > 5000 skip
    x_norm = rng.normal(2.5, 1.5, size=100)
    for pm, expected_scale in [
        ("sigma2", float(np.var(x_norm, ddof=1))),
        ("sigma", float(np.std(x_norm, ddof=1))),
        ("tau", 1.0 / float(np.var(x_norm, ddof=1))),
        ("kappa", 1.0 / float(np.std(x_norm, ddof=1))),
    ]:
        r = jt.run(
            MODULE.analyses["LDgaussianunivariate"],
            {"x": x_norm},
            {"variable": "x", "parametrization": pm, "biasCorrected": True, "methodMLE": True, "outputSE": True, "ciInterval": True},
        )
        rows = r.table("mle/estimated_parameters").rows
        assert rows[0]["estimate"] == pytest.approx(float(np.mean(x_norm)), rel=1e-12)
        assert rows[1]["estimate"] == pytest.approx(expected_scale, rel=1e-12)

    # Shapiro skip when n > 5000
    x_big = rng.normal(0.0, 1.0, size=5001)
    r_big = jt.run(
        MODULE.analyses["LDgaussianunivariate"],
        {"x": x_big},
        {"variable": "x", "shapiroWilk": True, "shapiroFrancia": True, "kolmogorovSmirnov": True},
    )
    fs = r_big.table("mle/fit_assessment/fit_statistics")
    sw_row = next(r for r in fs.rows if r["test"] == "Shapiro-Wilk")
    assert sw_row["statistic"] is None
    assert sw_row["p_value"] is None
    assert any("more than 5000" in fn.text for fn in fs.footnotes)

    # 2. Wald: all 4 parameterizations
    x_wald = eval_rvs("Wald", "mu", {"mu": 2.0, "lambda": 3.0}, 150, rng)
    for pm in ("mulambda", "alphanu", "alphasigma", "nusigma"):
        rw = jt.run(
            MODULE.analyses["LDwald"],
            {"x": x_wald},
            {"variable": "x", "parametrization": pm, "methodMLE": True, "outputSE": True, "ciInterval": True},
        )
        tbl = rw.table("mle/estimated_parameters")
        assert len(tbl.rows) == 2
        if pm != "mulambda":
            assert any("fixed to 1" in fn.text for fn in tbl.footnotes)

    # 3. Gamma & LogLogistic & NegBinomial alternate parameterizations
    x_gam = rng.gamma(3.0, 2.0, size=120)
    for pm in ("scale", "rate", "mean"):
        rg = jt.run(MODULE.analyses["LDgamma"], {"x": x_gam}, {"variable": "x", "parametrization": pm, "methodMLE": True})
        assert len(rg.table("mle/estimated_parameters").rows) == 2

    for pm, extra in [("musigma", {}), ("alphabeta", {"par1": 1.0})]:
        rll = jt.run(MODULE.analyses["LDlogLogistic"], {"x": x_gam}, {"variable": "x", "parametrization": pm, "methodMLE": True, **extra})
        assert len(rll.table("mle/estimated_parameters").rows) == 2

    x_nb = rng.negative_binomial(3, 0.4, size=120)
    for pm in ("prob", "mean"):
        rnb = jt.run(MODULE.analyses["LDnegbinomial"], {"x": x_nb}, {"variable": "x", "parametrization": pm, "methodMLE": True})
        assert len(rnb.table("mle/estimated_parameters").rows) == 2

    # 4. Bernoulli preserves non-alphabetical factor levels
    df_bern = pl.DataFrame({"outcome": pl.Series("outcome", ["Success", "Failure", "Success", "Success", "Failure"] * 10, dtype=pl.Enum(["Success", "Failure"]))})
    rb = jt.run(MODULE.analyses["LDbernoulli"], df_bern, {"variable": "outcome", "methodMLE": True, "histogram": True})
    desc_rows = rb.table("overview/summary").rows
    assert [desc_rows[0]["level"], desc_rows[1]["level"]] == ["Success", "Failure"]
    assert desc_rows[0]["freq"] == 30 and desc_rows[1]["freq"] == 20

    # 5. Discrete non-integer error handling
    r_err = jt.run(MODULE.analyses["LDpoisson"], {"x": [1.5, 2.3, 3.7]}, {"variable": "x", "methodMLE": True})
    assert "non_integer_data" in r_err.node_ids


# ── Layer 2: LocalDiskCas Granular Per-Distribution Step Caching ─────────────


def test_layer2_ccd_granular_cas_hits(tmp_path: Path) -> None:
    """Verify toggling display/plot options or adding a 4th distribution reuses cached fits for untouched distributions."""
    rng = np.random.default_rng(2025)
    df = pl.DataFrame({"x": rng.gamma(2.5, 1.5, size=120)})
    cas = jasp.LocalDiskCas(tmp_path / "cas")

    base_dists = [
        {"value": "#", "distribution": "Normal", "parametrization": "sigma"},
        {"value": "#2", "distribution": "Gamma", "parametrization": "theta"},
        {"value": "#3", "distribution": "Exponential", "parametrization": "lambda"},
    ]

    # Cold run: 3 distribution fits -> 3 misses, 0 hits
    r1 = jt.run(
        compare_continuous_distributions,
        df,
        {"variable": "x", "distributions": base_dists, "comparisonTableOrderBy": "bic", "empiricalPlots": False},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "run1",
    )
    assert r1.stats.misses_persisted == 3
    assert r1.stats.hits == 0

    # Warm run toggling display, ordering, full spec, outputLimitTo, and empiricalPlots -> 0 misses, 3 hits!
    r2 = jt.run(
        compare_continuous_distributions,
        df,
        {
            "variable": "x",
            "distributions": base_dists,
            "comparisonTableOrderBy": "aic",
            "fullDistributionSpecification": True,
            "outputLimitTo": 3,
            "empiricalPlots": True,
            "empiricalPlotsCi": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "run2",
    )
    assert r2.stats.misses_persisted == 0
    assert r2.stats.hits == 3

    # Reorder existing distributions + change UI `value` tags + add 1 new distribution (Weibull):
    # Untouched 3 distributions MUST hit CAS (3 hits), only Weibull computes (1 miss)!
    expanded_dists = [
        {"value": "#99", "distribution": "Exponential", "parametrization": "lambda"},
        {"value": "#100", "distribution": "Weibull"},
        {"value": "#101", "distribution": "Gamma", "parametrization": "theta"},
        {"value": "#102", "distribution": "Normal", "parametrization": "sigma"},
    ]
    r3 = jt.run(
        compare_continuous_distributions,
        df,
        {"variable": "x", "distributions": expanded_dists},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "run3",
    )
    assert r3.stats.hits == 3
    assert r3.stats.misses_persisted == 1


def test_layer2_ld_warm_cas_hits(tmp_path: Path) -> None:
    """Toggling SE/CI/plot flags on LDgamma hits cached summary and MLE steps."""
    rng = np.random.default_rng(7)
    df = pl.DataFrame({"x": rng.gamma(2.0, 1.0, size=100)})
    cas = jasp.LocalDiskCas(tmp_path / "cas_ld")

    r1 = jt.run(
        MODULE.analyses["LDgamma"],
        df,
        {"variable": "x", "methodMLE": True, "outputSE": False, "estPDF": False},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "ld1",
    )
    assert r1.stats.misses_persisted >= 2

    r2 = jt.run(
        MODULE.analyses["LDgamma"],
        df,
        {"variable": "x", "methodMLE": True, "outputSE": True, "ciInterval": True, "estPDF": True, "qqplot": True},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "ld2",
    )
    assert r2.stats.misses_persisted == 0
    assert r2.stats.hits >= 2


# ── Layer 3: D11 `_end` Encoded Columns & QML `{value, types}` Envelopes ────


def test_layer3_d11_encoded_columns_and_qml_envelopes() -> None:
    """Verify zero leaked D11 tokens (including node/footnote IDs) on Unicode/special-char column names and 0/1 factors."""
    rng = np.random.default_rng(314)
    df = pl.DataFrame(
        {
            "Score (A+B)": rng.gamma(3.0, 1.2, size=80),
            "측정 값 1": rng.poisson(2.5, size=80).astype(float),
            "contBinom": rng.integers(0, 2, size=80).astype(str),
        }
    )

    # 1. compareContinuousDistributions with D11 encoded column + QML envelope
    res_ccd = jt.run(
        compare_continuous_distributions,
        df,
        {
            "variable": {"value": "Score (A+B)", "types": ["scale"]},
            "distributions": [
                {"distribution": "Gamma", "parametrization": "theta"},
                {"distribution": "LogNormal"},
                {"distribution": "Normal"},
            ],
            "goodnessOfFit": True,
            "empiricalPlots": True,
            "empiricalPlotsCi": True,
            "outputLimitTo": 2,
        },
        encoded=True,
    )
    jt.assert_valid_document(res_ccd.document)
    jt.assert_no_leaked_tokens(res_ccd.document, check_ids=True)

    # 2. Continuous LD* with D11 encoded column
    res_ld_c = jt.run(
        MODULE.analyses["LDgaussianunivariate"],
        df,
        {
            "variable": {"value": "Score (A+B)", "types": ["scale"]},
            "methodMLE": True,
            "outputSE": True,
            "ciInterval": True,
            "estPDF": True,
            "qqplot": True,
            "estCDF": True,
            "ppplot": True,
            "kolmogorovSmirnov": True,
            "shapiroWilk": True,
            "histogram": True,
            "ecdf": True,
        },
        encoded=True,
    )
    jt.assert_valid_document(res_ld_c.document)
    jt.assert_no_leaked_tokens(res_ld_c.document, check_ids=True)
    assert res_ld_c.table("overview/summary").rows[0]["variable"] == "Score (A+B)"

    # 3. Discrete LD* with Korean Unicode column name
    res_ld_d = jt.run(
        MODULE.analyses["LDpoisson"],
        df,
        {
            "variable": {"value": "측정 값 1", "types": ["scale"]},
            "methodMLE": True,
            "chiSquare": True,
            "estPMF": True,
            "histogram": True,
        },
        encoded=True,
    )
    jt.assert_valid_document(res_ld_d.document)
    jt.assert_no_leaked_tokens(res_ld_d.document, check_ids=True)
    assert res_ld_d.table("overview/summary").rows[0]["variable"] == "측정 값 1"

    # 4. Bernoulli LD* with 0/1 factor column
    res_ld_b = jt.run(
        MODULE.analyses["LDbernoulli"],
        df,
        {
            "variable": {"value": "contBinom", "types": ["nominal"]},
            "methodMLE": True,
            "histogram": True,
        },
        encoded=True,
    )
    jt.assert_valid_document(res_ld_b.document)
    jt.assert_no_leaked_tokens(res_ld_b.document, check_ids=True)


def test_ccd_live_qml_nested_components_list_fixed_parameters():
    """Qt QML nested ComponentsList sends parameter `value` as 1-element list (`['mu']`)."""
    df = pl.read_csv(DEBUG_CSV)
    res = jt.run(
        MODULE.analyses["compareContinuousDistributions"],
        df,
        {
            "variable": "contNormal",
            "outputLimit": False,
            "distributions": [
                {"distribution": "StandardNormal", "value": ["#"], "parametrization": "", "parameters": []},
                {
                    "distribution": "Gumbel",
                    "value": ["#"],
                    "parametrization": "",
                    "parameters": [
                        {"value": ["mu"], "mu": 2.0, "fixed": True},
                        {"value": ["beta"], "beta": 311.0, "fixed": True},
                    ],
                },
                {
                    "distribution": "Gumbel",
                    "value": ["#"],
                    "parametrization": "",
                    "parameters": [
                        {"value": ["mu"], "mu": 2.0, "fixed": True},
                        {"value": ["beta"], "beta": 1.0, "fixed": False},
                    ],
                },
            ],
        },
    )
    jt.assert_valid_document(res.document)
    rows = {r["name"]: r for r in res.table("comparison_table").rows}
    assert rows["Standard normal"]["n_par"] == 0
    # Gumbel (1) has both parameters fixed -> df = 0 and much worse log-lik than free fit (-149.174)
    assert rows["Gumbel (1)"]["n_par"] == 0
    assert rows["Gumbel (1)"]["log_lik"] < -500.0
    # Gumbel (2) has 1 fixed + 1 free parameter -> df = 1
    assert rows["Gumbel (2)"]["n_par"] == 1
    assert rows["Gumbel (2)"]["log_lik"] < -155.0


def test_ld_generate_sample_without_active_dataset_emits_output_dataset():
    """With 0-input / empty dataset, LD* `newVariableName` creates a live workspace dataset via output_dataset()."""
    res = jt.run(
        MODULE.analyses["LDgaussianunivariate"],
        pl.DataFrame(),
        {
            "newVariableName": "sim_norm",
            "sampleSize": 75,
            "seed": 123,
            "plotPDF": False,
        },
    )
    jt.assert_valid_document(res.document)
    sim_df = res.output_dataset("simulated_sample_dataset")
    assert sim_df.height == 75
    assert sim_df.columns == ["sim_norm"]
    card = res.node("output_dataset/simulated_sample_dataset")
    assert isinstance(card, jasp.DatasetOutputNode)
    assert card.rows == 75 and card.cols == 1
