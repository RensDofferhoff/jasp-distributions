# jasp-distributions (`jaspDistributionsNeo`)

NEO JASP Python NG port of Classic JASP's `jaspDistributions` module, powered by `jasp-sdk`, `jasp-graphs`, `jasp-stats`, `numpy`, `scipy`, `polars`, and `altair`.

Includes all **41 analyses**:
- **Compare Continuous Distributions** (`compareContinuousDistributions`) across all 43 `DistributionS7` continuous families with free/fixed parameter MLE fitting, exact AIC/BIC + weights, rankings, parameter estimates + SEs, composite/simple/normality/bootstrap Goodness-of-Fit tests, and theme-free Vega-Lite v6 comparison & per-distribution plots.
- **31 Continuous Distribution explorers** (`LDgaussianunivariate`, `LDnormalSkew`, `LDnormalGeneralized`, `LDcauchy`, `LDtStudent`, `LDtNoncentral`, `LDtSkew`, `LDtSkewedGeneralized`, `LDf`, `LDchisq`, `LDuniform`, `LDbeta`, `LDbetaStretched`, `LDbetaPrime`, `LDgamma`, `LDgammaInverse`, `LDexponential`, `LDlaplace`, `LDlognormal`, `LDlogistic`, `LDlogLogistic`, `LDpareto`, `LDamoroso`, `LDfrechet`, `LDgumbel`, `LDgompertz`, `LDtriangular`, `LDwald`, `LDweibull`, `LDmixtureNormalNormal`, `LDmixtureNormalUniform`).
- **9 Discrete Distribution explorers** (`LDbernoulli`, `LDbinomial`, `LDbetaBinomial`, `LDpoisson`, `LDnegbinomial`, `LDpoissonZeroInflated`, `LDnegbinomialZeroInflated`, `LDgeometric`, `LDhypergeometric`).
