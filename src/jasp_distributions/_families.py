"""Mathematical core for all continuous (43 DistributionS7 + 2 mixtures) and discrete (9) families.

Provides exact log-PDF/PMF, PDF/PMF, CDF, PPF (quantile), RVS, parameter metadata,
support validation, analytic & robust multi-start MLE fitting (with arbitrary fixed
parameter masks and `jasp.check_cancelled()`), and observed-information Hessian SEs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import optimize, special, stats

import jasp

from ._common import compute_hessian_vcov

_EULER_GAMMA = 0.5772156649015329


# ── Low-Level Distribution Primitives (Vectorized, Numerically Safe) ─────────


def _as_f64(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _invert_monotone_cdf(
    p: np.ndarray,
    cdf_scalar: Callable[[float], float],
    lo_bound: float = -math.inf,
    hi_bound: float = math.inf,
    center: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    """Invert a strictly increasing continuous CDF via bracketed `brentq`."""
    p_arr = _as_f64(p)
    out = np.full(p_arr.shape, np.nan, dtype=np.float64)
    flat_p = p_arr.ravel()
    flat_out = out.ravel()
    s = max(abs(float(scale)), 1e-3)
    c = float(center) if math.isfinite(center) else 0.0

    for idx, prob in enumerate(flat_p.tolist()):
        if not math.isfinite(prob):
            continue
        if prob <= 0.0:
            flat_out[idx] = lo_bound
            continue
        if prob >= 1.0:
            flat_out[idx] = hi_bound
            continue
        # Bracket root
        a = c if math.isfinite(c) else 0.0
        if math.isfinite(lo_bound):
            a = max(a, lo_bound + 1e-12)
        if math.isfinite(hi_bound):
            a = min(a, hi_bound - 1e-12)
        fa = cdf_scalar(a) - prob
        if abs(fa) < 1e-13:
            flat_out[idx] = a
            continue
        if fa > 0.0:
            hi = a
            step = s
            lo = max(lo_bound, hi - step) if math.isfinite(lo_bound) else hi - step
            for _ in range(80):
                if cdf_scalar(lo) <= prob:
                    break
                if math.isfinite(lo_bound) and lo <= lo_bound:
                    break
                hi = lo
                step *= 2.0
                lo = max(lo_bound, hi - step) if math.isfinite(lo_bound) else hi - step
        else:
            lo = a
            step = s
            hi = min(hi_bound, lo + step) if math.isfinite(hi_bound) else lo + step
            for _ in range(80):
                if cdf_scalar(hi) >= prob:
                    break
                if math.isfinite(hi_bound) and hi >= hi_bound:
                    break
                lo = hi
                step *= 2.0
                hi = min(hi_bound, lo + step) if math.isfinite(hi_bound) else lo + step
        try:
            fl = cdf_scalar(lo) - prob
            fh = cdf_scalar(hi) - prob
            if fl == 0.0:
                flat_out[idx] = lo
            elif fh == 0.0:
                flat_out[idx] = hi
            elif fl * fh < 0.0:
                flat_out[idx] = float(optimize.brentq(lambda t: cdf_scalar(t) - prob, lo, hi, xtol=1e-11, rtol=1e-11))
            else:
                flat_out[idx] = lo if abs(fl) < abs(fh) else hi
        except Exception:
            flat_out[idx] = math.nan
    return out


# -- Skew-Cauchy (Azzalini; exact closed-form PDF, CDF, PPF, RVS) -------------


def skewcauchy_logpdf(x: np.ndarray, xi: float, omega: float, alpha: float) -> np.ndarray:
    arr = _as_f64(x)
    z = (arr - xi) / omega
    az = alpha * z
    r = np.sqrt(1.0 + (1.0 + alpha * alpha) * z * z)
    # Cancellation-free log(1 + az / r)
    pos = az >= 0.0
    log_factor = np.empty_like(z)
    log_factor[pos] = np.log1p(az[pos] / r[pos])
    # For az < 0: 1 + az/r = (1 + z^2) / (r * (r - az))
    log_factor[~pos] = np.log1p(z[~pos] ** 2) - np.log(r[~pos]) - np.log(r[~pos] - az[~pos])
    return -math.log(math.pi * omega) - np.log1p(z * z) + log_factor


def skewcauchy_cdf(x: np.ndarray, xi: float, omega: float, alpha: float) -> np.ndarray:
    z = (_as_f64(x) - xi) / omega
    delta = alpha / math.hypot(1.0, alpha)
    arg = np.clip(delta / np.sqrt(1.0 + z * z), -1.0, 1.0)
    return np.clip(0.5 + (np.arctan(z) - np.arcsin(arg)) / math.pi, 0.0, 1.0)


def skewcauchy_ppf(p: np.ndarray, xi: float, omega: float, alpha: float) -> np.ndarray:
    pa = _as_f64(p)
    delta = alpha / math.hypot(1.0, alpha)
    out = np.full_like(pa, np.nan)
    ok = (pa > 0.0) & (pa < 1.0)
    ang = math.pi * pa[ok]
    out[ok] = xi + omega * (delta - np.cos(ang)) / np.sin(ang)
    out[pa <= 0.0] = -math.inf
    out[pa >= 1.0] = math.inf
    return out


# -- Skew-t (Azzalini & Capitanio 2003, matching R `sn::dst/pst/qst/rst`) -----


def skewt_logpdf(x: np.ndarray, xi: float, omega: float, alpha: float, nu: float) -> np.ndarray:
    z = (_as_f64(x) - xi) / omega
    if abs(nu - 1.0) < 1e-10:
        return skewcauchy_logpdf(x, xi, omega, alpha)
    if nu > 1e5:
        return stats.skewnorm.logpdf(x, a=alpha, loc=xi, scale=omega)
    t_arg = alpha * z * np.sqrt((nu + 1.0) / (nu + z * z))
    return math.log(2.0) - math.log(omega) + stats.t.logpdf(z, df=nu) + stats.t.logcdf(t_arg, df=nu + 1.0)


_SKEWT_GL_X, _SKEWT_GL_W = np.polynomial.legendre.leggauss(64)
_SKEWT_GL_U = 0.5 * (_SKEWT_GL_X + 1.0)
_SKEWT_GL_S5 = _SKEWT_GL_U**3 * (10.0 - 15.0 * _SKEWT_GL_U + 6.0 * _SKEWT_GL_U**2)
_SKEWT_GL_W5 = 0.5 * _SKEWT_GL_W * (30.0 * (_SKEWT_GL_U**2) * ((1.0 - _SKEWT_GL_U) ** 2))


def _skewt_std_cdf_vec(z_arr: np.ndarray, alpha: float, nu: float) -> np.ndarray:
    """Vectorized standard skew-t CDF via exact t-PIT + 64-pt smoothstep Gauss-Legendre.

    Using v = T_nu(t) cancels t_nu(t) exactly so the integrand 2 * T_{nu+1}(alpha * sqrt(nu+1) * w(v))
    is bounded in [0, 2] for all nu > 0; 1 - w^2 = betaincinv(nu/2, 1/2, 2v) avoids cancellation near v = 0.
    """
    z = _as_f64(z_arr)
    shape = z.shape
    zf = z.ravel()
    out = np.full_like(zf, np.nan)
    out[np.isneginf(zf)] = 0.0
    out[np.isposinf(zf)] = 1.0
    fin = np.isfinite(zf)
    if not np.any(fin):
        return out.reshape(shape)
    zf_fin = zf[fin]
    # Symmetry: F(z; alpha, nu) = 1 - F(-z; -alpha, nu) so we only integrate over (-inf, z_eff] with z_eff <= 0.
    flip = zf_fin > 0.0
    z_eff = np.where(flip, -zf_fin, zf_fin)
    a_eff = np.where(flip, -alpha, alpha)
    v_max = stats.t.cdf(z_eff, df=nu)
    vals = np.zeros_like(v_max)
    pos_v = v_max > 0.0
    if np.any(pos_v):
        vm = v_max[pos_v]
        ae = a_eff[pos_v]
        # Chunk large arrays to keep memory bounded
        chunk = 1024
        n_pos = vm.size
        res_pos = np.empty(n_pos, dtype=np.float64)
        sqrt_nup1 = math.sqrt(nu + 1.0)
        half_nu = 0.5 * nu
        for start in range(0, n_pos, chunk):
            end = min(start + chunk, n_pos)
            vm_c = vm[start:end]
            ae_c = ae[start:end]
            two_v = np.clip(2.0 * vm_c[:, None] * _SKEWT_GL_S5[None, :], 0.0, 1.0)
            one_minus_w2 = special.betaincinv(half_nu, 0.5, two_v)
            w = -np.sqrt(np.maximum(0.0, 1.0 - one_minus_w2))
            arg = ae_c[:, None] * sqrt_nup1 * w
            integrand = 2.0 * stats.t.cdf(arg, df=nu + 1.0)
            res_pos[start:end] = vm_c * (integrand @ _SKEWT_GL_W5)
        vals[pos_v] = res_pos
    out[fin] = np.clip(np.where(flip, 1.0 - vals, vals), 0.0, 1.0)
    return out.reshape(shape)


def skewt_cdf(x: np.ndarray, xi: float, omega: float, alpha: float, nu: float) -> np.ndarray:
    z = (_as_f64(x) - xi) / omega
    if abs(alpha) < 1e-12:
        return stats.t.cdf(z, df=nu)
    if abs(nu - 1.0) < 1e-10:
        return skewcauchy_cdf(x, xi, omega, alpha)
    if nu > 1e5:
        return stats.skewnorm.cdf(x, a=alpha, loc=xi, scale=omega)
    return _skewt_std_cdf_vec(z, alpha, nu)


def skewt_ppf(p: np.ndarray, xi: float, omega: float, alpha: float, nu: float) -> np.ndarray:
    if abs(alpha) < 1e-12:
        return xi + omega * stats.t.ppf(p, df=nu)
    if abs(nu - 1.0) < 1e-10:
        return skewcauchy_ppf(p, xi, omega, alpha)
    if nu > 1e5:
        return stats.skewnorm.ppf(p, a=alpha, loc=xi, scale=omega)
    pa = _as_f64(p)
    shape = pa.shape
    pf = pa.ravel()
    out = np.full_like(pf, np.nan)
    out[pf <= 0.0] = -math.inf
    out[pf >= 1.0] = math.inf
    ok = (pf > 0.0) & (pf < 1.0)
    if not np.any(ok):
        return out.reshape(shape)
    po = pf[ok]
    # Universal exact bracket: since 0 <= f_ST(t) <= 2 t_nu(t), F(T_nu^-1(p/2)) <= p <= F(T_nu^-1((1+p)/2)).
    lo = stats.t.ppf(0.5 * po, df=nu)
    hi = stats.t.ppf(0.5 * (1.0 + po), df=nu)
    z = np.clip(stats.t.ppf(po, df=nu), lo, hi)
    active = np.ones(po.shape, dtype=bool)
    for _ in range(45):
        if not np.any(active):
            break
        za = z[active]
        pa_act = po[active]
        loa = lo[active]
        hia = hi[active]
        fa = _skewt_std_cdf_vec(za, alpha, nu)
        err = fa - pa_act
        loa = np.where(err < 0.0, za, loa)
        hia = np.where(err > 0.0, za, hia)
        done = (np.abs(err) <= 1e-12) | ((hia - loa) <= 1e-11 * (1.0 + np.abs(za)))
        lp = skewt_logpdf(za, 0.0, 1.0, alpha, nu)
        pdf = np.where(lp > -700.0, np.exp(lp), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            zn = za - err / pdf
        use_newton = np.isfinite(zn) & (pdf > 1e-300) & (zn > loa) & (zn < hia)
        z_next = np.where(use_newton, zn, 0.5 * (loa + hia))
        z_next = np.where(done, za, z_next)
        idx = np.flatnonzero(active)
        lo[idx] = loa
        hi[idx] = hia
        z[idx] = z_next
        active[idx[done]] = False
    out[ok] = xi + omega * z
    return out.reshape(shape)


def skewt_rvs(rng: np.random.Generator, size: int, xi: float, omega: float, alpha: float, nu: float) -> np.ndarray:
    delta = alpha / math.hypot(1.0, alpha)
    z0 = rng.standard_normal(size)
    z1 = rng.standard_normal(size)
    sn_draw = delta * np.abs(z0) + math.sqrt(max(0.0, 1.0 - delta * delta)) * z1
    w = rng.chisquare(df=nu, size=size) / nu
    return xi + omega * (sn_draw / np.sqrt(w))


# -- Skewed Generalized t (Theodossiou 1998, `sgt` mean.cent=F, var.adj=F) ----


def sgt_logpdf(
    x: np.ndarray, mu: float, sigma: float, lam: float, p: float, q: float
) -> np.ndarray:
    arr = _as_f64(x)
    diff = arr - mu
    out = np.full_like(arr, -math.inf)
    sgn = np.where(diff >= 0.0, 1.0, -1.0)
    denom = sigma * (1.0 + lam * sgn)
    valid = denom > 0.0
    if not np.any(valid):
        return out
    c_const = math.log(p) - math.log(2.0) - math.log(sigma) - (1.0 / p) * math.log(q) - float(special.betaln(1.0 / p, q))
    ratio = np.abs(diff[valid]) / denom[valid]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        term = np.power(ratio, p) / q
        log_term = np.where(term > 1e100, p * np.log(np.maximum(ratio, 1e-300)) - math.log(q), np.log1p(term))
    out[valid] = c_const - (1.0 / p + q) * log_term
    return out


def sgt_cdf(x: np.ndarray, mu: float, sigma: float, lam: float, p: float, q: float) -> np.ndarray:
    arr = _as_f64(x)
    diff = arr - mu
    out = np.empty_like(arr)
    pos = diff >= 0.0
    neg = ~pos

    a = 1.0 / p
    if np.any(pos):
        if 1.0 + lam <= 0.0:
            out[pos] = 1.0
        else:
            r = diff[pos] / (sigma * (1.0 + lam))
            with np.errstate(over="ignore", invalid="ignore"):
                rp = np.power(r, p)
                z = np.where(np.isinf(rp), 1.0, rp / (q + rp))
            out[pos] = 0.5 * (1.0 - lam) + 0.5 * (1.0 + lam) * special.betainc(a, q, z)

    if np.any(neg):
        if 1.0 - lam <= 0.0:
            out[neg] = 0.0
        else:
            r = (-diff[neg]) / (sigma * (1.0 - lam))
            with np.errstate(over="ignore", invalid="ignore"):
                rp = np.power(r, p)
                z = np.where(np.isinf(rp), 1.0, rp / (q + rp))
            out[neg] = 0.5 * (1.0 - lam) * (1.0 - special.betainc(a, q, z))

    return np.clip(out, 0.0, 1.0)


def sgt_ppf(prob: np.ndarray, mu: float, sigma: float, lam: float, p: float, q: float) -> np.ndarray:
    pa = _as_f64(prob)
    out = np.full_like(pa, np.nan)
    a = 1.0 / p
    split = 0.5 * (1.0 - lam)

    hi_mask = (pa >= split) & (pa < 1.0)
    lo_mask = (pa > 0.0) & (pa < split)

    if np.any(hi_mask):
        if 1.0 + lam <= 0.0:
            out[hi_mask] = mu
        else:
            w = np.clip((pa[hi_mask] - split) / (0.5 * (1.0 + lam)), 0.0, 1.0)
            z = special.betaincinv(a, q, w)
            z = np.clip(z, 0.0, 1.0 - 1e-16)
            out[hi_mask] = mu + sigma * (1.0 + lam) * np.power(q * z / (1.0 - z), 1.0 / p)

    if np.any(lo_mask):
        if 1.0 - lam <= 0.0:
            out[lo_mask] = mu
        else:
            w = np.clip(1.0 - pa[lo_mask] / split, 0.0, 1.0)
            z = special.betaincinv(a, q, w)
            z = np.clip(z, 0.0, 1.0 - 1e-16)
            out[lo_mask] = mu - sigma * (1.0 - lam) * np.power(q * z / (1.0 - z), 1.0 / p)

    out[pa <= 0.0] = -math.inf if lam < 1.0 else mu
    out[pa >= 1.0] = math.inf if lam > -1.0 else mu
    return out


# -- SHASH (Jones & Pewsey 2009 Sinh-Arcsinh) ---------------------------------


def shash_logpdf(
    x: np.ndarray, mu: float, sigma: float, epsilon: float, delta: float
) -> np.ndarray:
    z = (_as_f64(x) - mu) / sigma
    u = delta * np.arcsinh(z) - epsilon
    # Overflow-safe sinh / log(cosh)
    abs_u = np.abs(u)
    log_cosh = abs_u + np.log1p(np.exp(-2.0 * abs_u)) - math.log(2.0)
    with np.errstate(over="ignore"):
        s = np.sinh(u)
        s2 = s * s
    return (
        math.log(delta)
        - math.log(sigma)
        - 0.5 * math.log(2.0 * math.pi)
        + log_cosh
        - 0.5 * np.log1p(z * z)
        - 0.5 * s2
    )


def shash_cdf(x: np.ndarray, mu: float, sigma: float, epsilon: float, delta: float) -> np.ndarray:
    z = (_as_f64(x) - mu) / sigma
    with np.errstate(over="ignore"):
        s = np.sinh(delta * np.arcsinh(z) - epsilon)
    return stats.norm.cdf(s)


def shash_ppf(p: np.ndarray, mu: float, sigma: float, epsilon: float, delta: float) -> np.ndarray:
    zp = stats.norm.ppf(_as_f64(p))
    return mu + sigma * np.sinh((np.arcsinh(zp) + epsilon) / delta)


# -- Amoroso ------------------------------------------------------------------


def amoroso_logpdf(
    x: np.ndarray, a: float, theta: float, alpha: float, beta: float
) -> np.ndarray:
    arr = _as_f64(x)
    out = np.full_like(arr, -math.inf)
    if theta == 0.0 or alpha <= 0.0 or beta == 0.0:
        return out
    xi = (arr - a) / theta
    valid = xi > 0.0
    if not np.any(valid):
        return out
    xv = xi[valid]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        out[valid] = (
            -float(special.gammaln(alpha))
            + math.log(abs(beta / theta))
            + (alpha * beta - 1.0) * np.log(xv)
            - np.power(xv, beta)
        )
    return out


def amoroso_cdf(
    x: np.ndarray, a: float, theta: float, alpha: float, beta: float
) -> np.ndarray:
    arr = _as_f64(x)
    out = np.zeros_like(arr)
    if theta == 0.0 or alpha <= 0.0 or beta == 0.0:
        return out
    xi = (arr - a) / theta
    valid = xi > 0.0
    same_sign = (theta * beta) > 0.0
    if theta > 0.0:
        out[~valid] = 0.0
    else:
        out[~valid] = 1.0
    if np.any(valid):
        with np.errstate(over="ignore", invalid="ignore"):
            g_arg = np.power(xi[valid], beta)
        p_gam = stats.gamma.cdf(g_arg, a=alpha, scale=1.0)
        out[valid] = p_gam if same_sign else (1.0 - p_gam)
    return np.clip(out, 0.0, 1.0)


def amoroso_ppf(
    p: np.ndarray, a: float, theta: float, alpha: float, beta: float
) -> np.ndarray:
    pa = _as_f64(p)
    same_sign = (theta * beta) > 0.0
    eff_p = pa if same_sign else (1.0 - pa)
    g = stats.gamma.ppf(eff_p, a=alpha, scale=1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return a + theta * np.power(g, 1.0 / beta)


# -- Fréchet ------------------------------------------------------------------


def frechet_logpdf(x: np.ndarray, alpha: float, sigma: float, theta: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.full_like(arr, -math.inf)
    xi = (arr - theta) / sigma
    valid = xi > 0.0
    if np.any(valid):
        xv = xi[valid]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            out[valid] = math.log(alpha) - math.log(sigma) - (1.0 + alpha) * np.log(xv) - np.power(xv, -alpha)
    return out


def frechet_cdf(x: np.ndarray, alpha: float, sigma: float, theta: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.zeros_like(arr)
    xi = (arr - theta) / sigma
    valid = xi > 0.0
    if np.any(valid):
        with np.errstate(over="ignore", invalid="ignore"):
            out[valid] = np.exp(-np.power(xi[valid], -alpha))
    return np.clip(out, 0.0, 1.0)


def frechet_ppf(p: np.ndarray, alpha: float, sigma: float, theta: float) -> np.ndarray:
    pa = _as_f64(p)
    out = np.full_like(pa, np.nan)
    ok = (pa > 0.0) & (pa < 1.0)
    out[ok] = theta + sigma * np.power(-np.log(pa[ok]), -1.0 / alpha)
    out[pa <= 0.0] = theta
    out[pa >= 1.0] = math.inf
    return out


# -- Gompertz -----------------------------------------------------------------


def gompertz_logpdf(x: np.ndarray, eta: float, beta: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.full_like(arr, -math.inf)
    valid = arr >= 0.0
    if np.any(valid):
        bx = beta * arr[valid]
        with np.errstate(over="ignore"):
            exp_bx = np.where(bx > 700.0, math.inf, np.exp(bx))
            out[valid] = math.log(beta) + math.log(eta) + eta + bx - eta * exp_bx
    return out


def gompertz_cdf(x: np.ndarray, eta: float, beta: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.zeros_like(arr)
    valid = arr >= 0.0
    if np.any(valid):
        bx = beta * arr[valid]
        with np.errstate(over="ignore"):
            expm1 = np.where(bx > 700.0, math.inf, np.expm1(bx))
            out[valid] = -np.expm1(-eta * expm1)
    return np.clip(out, 0.0, 1.0)


def gompertz_ppf(p: np.ndarray, eta: float, beta: float) -> np.ndarray:
    pa = _as_f64(p)
    out = np.full_like(pa, np.nan)
    ok = (pa > 0.0) & (pa < 1.0)
    out[ok] = np.log1p(-np.log1p(-pa[ok]) / eta) / beta
    out[pa <= 0.0] = 0.0
    out[pa >= 1.0] = math.inf
    return out


# -- Pareto -------------------------------------------------------------------


def pareto_logpdf(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.full_like(arr, -math.inf)
    valid = arr >= beta
    if np.any(valid):
        out[valid] = math.log(alpha) + alpha * math.log(beta) - (alpha + 1.0) * np.log(arr[valid])
    return out


def pareto_cdf(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.zeros_like(arr)
    valid = arr >= beta
    if np.any(valid):
        out[valid] = 1.0 - np.power(beta / arr[valid], alpha)
    return np.clip(out, 0.0, 1.0)


def pareto_ppf(p: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    pa = _as_f64(p)
    out = np.full_like(pa, np.nan)
    ok = (pa >= 0.0) & (pa < 1.0)
    out[ok] = beta / np.power(1.0 - pa[ok], 1.0 / alpha)
    out[pa >= 1.0] = math.inf
    return out


# -- Triangular (exact closed-form PDF, CDF, PPF) -----------------------------


def triangular_logpdf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.full_like(arr, -math.inf)
    if not (a < b and a <= c <= b):
        return out
    ba = b - a
    left = (arr > a) & (arr < c)
    right = (arr > c) & (arr < b)
    at_c = arr == c
    if np.any(left) and c > a:
        out[left] = np.log(2.0 * (arr[left] - a) / (ba * (c - a)))
    if np.any(right) and b > c:
        out[right] = np.log(2.0 * (b - arr[right]) / (ba * (b - c)))
    if np.any(at_c):
        out[at_c] = math.log(2.0 / ba)
    return out


def triangular_cdf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.zeros_like(arr)
    ba = b - a
    left = (arr > a) & (arr <= c)
    right = (arr > c) & (arr < b)
    if np.any(left) and c > a:
        out[left] = ((arr[left] - a) ** 2) / (ba * (c - a))
    if np.any(right) and b > c:
        out[right] = 1.0 - ((b - arr[right]) ** 2) / (ba * (b - c))
    out[arr >= b] = 1.0
    return np.clip(out, 0.0, 1.0)


def triangular_ppf(p: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    pa = _as_f64(p)
    out = np.full_like(pa, np.nan)
    ba = b - a
    fc = (c - a) / ba
    lo = (pa >= 0.0) & (pa <= fc)
    hi = (pa > fc) & (pa <= 1.0)
    if np.any(lo):
        out[lo] = a + np.sqrt(np.maximum(0.0, pa[lo] * ba * (c - a)))
    if np.any(hi):
        out[hi] = b - np.sqrt(np.maximum(0.0, (1.0 - pa[hi]) * ba * (b - c)))
    out[pa < 0.0] = math.nan
    out[pa > 1.0] = math.nan
    return out


# -- Wald (Inverse Gaussian, overflow-safe CDF) -------------------------------


def wald_logpdf(x: np.ndarray, mu: float, lam: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.full_like(arr, -math.inf)
    valid = arr > 0.0
    if np.any(valid):
        xv = arr[valid]
        out[valid] = 0.5 * (math.log(lam) - math.log(2.0 * math.pi) - 3.0 * np.log(xv)) - lam * ((xv - mu) ** 2) / (
            2.0 * mu * mu * xv
        )
    return out


def wald_cdf(x: np.ndarray, mu: float, lam: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.zeros_like(arr)
    valid = arr > 0.0
    if np.any(valid):
        xv = arr[valid]
        lx = np.sqrt(lam / xv)
        xmu = xv / mu
        t1 = stats.norm.cdf(lx * (xmu - 1.0))
        log_t2 = (2.0 * lam / mu) + stats.norm.logcdf(-lx * (xmu + 1.0))
        t2 = np.where(log_t2 > -700.0, np.exp(np.minimum(log_t2, 0.0)), 0.0)
        out[valid] = t1 + t2
    return np.clip(out, 0.0, 1.0)


def wald_ppf(p: np.ndarray, mu: float, lam: float) -> np.ndarray:
    return stats.invgauss.ppf(_as_f64(p), mu=mu / lam, scale=lam)


def wald_rvs(rng: np.random.Generator, size: int, mu: float, lam: float) -> np.ndarray:
    v = rng.standard_normal(size)
    y = v * v
    x = mu + (mu * mu * y) / (2.0 * lam) - (mu / (2.0 * lam)) * np.sqrt(4.0 * mu * lam * y + mu * mu * y * y)
    u = rng.random(size)
    return np.where(u <= mu / (mu + x), x, (mu * mu) / x)


# -- Log-Logistic (Fisk) ------------------------------------------------------


def loglogistic_logpdf(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.full_like(arr, -math.inf)
    valid = arr > 0.0
    if np.any(valid):
        z = beta * (np.log(arr[valid]) - math.log(alpha))
        # log(beta/alpha) + (beta-1)*(log x - log alpha) - 2*log(1 + exp(z))
        # Using logaddexp(0, z) prevents overflow for large z!
        out[valid] = (
            math.log(beta)
            - math.log(alpha)
            + (beta - 1.0) * (np.log(arr[valid]) - math.log(alpha))
            - 2.0 * np.logaddexp(0.0, z)
        )
    return out


def loglogistic_cdf(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.zeros_like(arr)
    valid = arr > 0.0
    if np.any(valid):
        z = beta * (np.log(arr[valid]) - math.log(alpha))
        out[valid] = special.expit(z)
    return np.clip(out, 0.0, 1.0)


def loglogistic_ppf(p: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return np.exp(stats.logistic.ppf(_as_f64(p), loc=math.log(alpha), scale=1.0 / beta))


# -- Beta Prime ---------------------------------------------------------------


def betaprime_logpdf(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.full_like(arr, -math.inf)
    valid = arr > 0.0
    if np.any(valid):
        xv = arr[valid]
        out[valid] = (alpha - 1.0) * np.log(xv) - (alpha + beta) * np.log1p(xv) - float(special.betaln(alpha, beta))
    return out


def betaprime_cdf(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.zeros_like(arr)
    valid = arr > 0.0
    if np.any(valid):
        xv = arr[valid]
        out[valid] = stats.beta.cdf(xv / (1.0 + xv), alpha, beta)
    return np.clip(out, 0.0, 1.0)


def betaprime_ppf(p: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    u = stats.beta.ppf(_as_f64(p), alpha, beta)
    with np.errstate(divide="ignore"):
        return u / (1.0 - u)


# -- Mixture Normal-Normal & Mixture Normal-Uniform ---------------------------


def mix_norm_norm_logpdf(
    x: np.ndarray, pi: float, mu1: float, sigma1: float, mu2: float, sigma2: float
) -> np.ndarray:
    arr = _as_f64(x)
    lp1 = stats.norm.logpdf(arr, loc=mu1, scale=sigma1)
    lp2 = stats.norm.logpdf(arr, loc=mu2, scale=sigma2)
    if pi <= 0.0:
        return lp2
    if pi >= 1.0:
        return lp1
    return np.logaddexp(math.log(pi) + lp1, math.log(1.0 - pi) + lp2)


def mix_norm_norm_cdf(
    x: np.ndarray, pi: float, mu1: float, sigma1: float, mu2: float, sigma2: float
) -> np.ndarray:
    arr = _as_f64(x)
    return np.clip(
        pi * stats.norm.cdf(arr, loc=mu1, scale=sigma1) + (1.0 - pi) * stats.norm.cdf(arr, loc=mu2, scale=sigma2),
        0.0,
        1.0,
    )


def mix_norm_norm_ppf(
    p: np.ndarray, pi: float, mu1: float, sigma1: float, mu2: float, sigma2: float
) -> np.ndarray:
    center = pi * mu1 + (1.0 - pi) * mu2
    scale = max(sigma1, sigma2, abs(mu1 - mu2), 1.0)
    return _invert_monotone_cdf(
        p,
        lambda t: float(
            pi * stats.norm.cdf(t, loc=mu1, scale=sigma1)
            + (1.0 - pi) * stats.norm.cdf(t, loc=mu2, scale=sigma2)
        ),
        lo_bound=-math.inf,
        hi_bound=math.inf,
        center=center,
        scale=scale,
    )


def mix_norm_unif_logpdf(
    x: np.ndarray, pi: float, mu: float, sigma: float, lo: float, hi: float
) -> np.ndarray:
    arr = _as_f64(x)
    lp1 = stats.norm.logpdf(arr, loc=mu, scale=sigma)
    lp2 = np.where((arr >= lo) & (arr <= hi), -math.log(hi - lo), -math.inf)
    if pi <= 0.0:
        return lp2
    if pi >= 1.0:
        return lp1
    return np.logaddexp(math.log(pi) + lp1, math.log(1.0 - pi) + lp2)


def mix_norm_unif_cdf(
    x: np.ndarray, pi: float, mu: float, sigma: float, lo: float, hi: float
) -> np.ndarray:
    arr = _as_f64(x)
    u_cdf = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return np.clip(pi * stats.norm.cdf(arr, loc=mu, scale=sigma) + (1.0 - pi) * u_cdf, 0.0, 1.0)


def mix_norm_unif_ppf(
    p: np.ndarray, pi: float, mu: float, sigma: float, lo: float, hi: float
) -> np.ndarray:
    scale = max(sigma, hi - lo, 1.0)
    return _invert_monotone_cdf(
        p,
        lambda t: float(
            pi * stats.norm.cdf(t, loc=mu, scale=sigma)
            + (1.0 - pi) * max(0.0, min(1.0, (t - lo) / (hi - lo)))
        ),
        lo_bound=-math.inf,
        hi_bound=math.inf,
        center=mu,
        scale=scale,
    )


# -- Discrete Zero-Inflated & Beta-Binomial Helpers ---------------------------


def zip_logpmf(x: np.ndarray, prob: float, lam: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.full_like(arr, -math.inf)
    is_int = np.isfinite(arr) & (arr >= 0.0) & (np.floor(arr) == arr)
    if not np.any(is_int):
        return out
    k = arr[is_int]
    lp = stats.poisson.logpmf(k, mu=lam)
    if prob <= 0.0:
        out[is_int] = lp
    elif prob >= 1.0:
        out[is_int] = np.where(k == 0.0, 0.0, -math.inf)
    else:
        res = math.log(1.0 - prob) + lp
        zmask = k == 0.0
        res[zmask] = np.logaddexp(math.log(prob), res[zmask])
        out[is_int] = res
    return out


def zip_cdf(x: np.ndarray, prob: float, lam: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.zeros_like(arr)
    valid = arr >= 0.0
    if np.any(valid):
        out[valid] = prob + (1.0 - prob) * stats.poisson.cdf(np.floor(arr[valid]), mu=lam)
    return np.clip(out, 0.0, 1.0)


def zip_ppf(p: np.ndarray, prob: float, lam: float) -> np.ndarray:
    pa = _as_f64(p)
    out = np.zeros_like(pa)
    mask = pa > prob
    if np.any(mask) and prob < 1.0:
        eff = np.clip((pa[mask] - prob) / (1.0 - prob), 0.0, 1.0)
        out[mask] = stats.poisson.ppf(eff, mu=lam)
    out[pa < 0.0] = math.nan
    out[pa > 1.0] = math.nan
    return out


def zinb_logpmf(x: np.ndarray, pi: float, size: float, mu: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.full_like(arr, -math.inf)
    is_int = np.isfinite(arr) & (arr >= 0.0) & (np.floor(arr) == arr)
    if not np.any(is_int):
        return out
    k = arr[is_int]
    p_nb = size / (size + mu)
    lp = stats.nbinom.logpmf(k, n=size, p=p_nb)
    if pi <= 0.0:
        out[is_int] = lp
    elif pi >= 1.0:
        out[is_int] = np.where(k == 0.0, 0.0, -math.inf)
    else:
        res = math.log(1.0 - pi) + lp
        zmask = k == 0.0
        res[zmask] = np.logaddexp(math.log(pi), res[zmask])
        out[is_int] = res
    return out


def zinb_cdf(x: np.ndarray, pi: float, size: float, mu: float) -> np.ndarray:
    arr = _as_f64(x)
    out = np.zeros_like(arr)
    valid = arr >= 0.0
    if np.any(valid):
        p_nb = size / (size + mu)
        out[valid] = pi + (1.0 - pi) * stats.nbinom.cdf(np.floor(arr[valid]), n=size, p=p_nb)
    return np.clip(out, 0.0, 1.0)


def zinb_ppf(p: np.ndarray, pi: float, size: float, mu: float) -> np.ndarray:
    pa = _as_f64(p)
    out = np.zeros_like(pa)
    mask = pa > pi
    if np.any(mask) and pi < 1.0:
        eff = np.clip((pa[mask] - pi) / (1.0 - pi), 0.0, 1.0)
        p_nb = size / (size + mu)
        out[mask] = stats.nbinom.ppf(eff, n=size, p=p_nb)
    out[pa < 0.0] = math.nan
    out[pa > 1.0] = math.nan
    return out


# ── Continuous Distribution Specification Registry (All 43 DistributionS7) ──


@dataclass(frozen=True)
class ParamSpec:
    key: str
    name: str
    label: str
    default: float
    lower: float = -math.inf
    upper: float = math.inf
    strict_lower: bool = False
    strict_upper: bool = False


@dataclass(frozen=True)
class ContinuousDistSpec:
    dist_id: str
    display_name: str
    latex_symbol: str
    default_parametrization: str
    parametrizations: dict[str, tuple[ParamSpec, ...]]
    support_kind: str  # "real", "pos", "nonneg", "unit", "dynamic", "shifted_pos", "shifted_nonneg"


def _P(
    key: str,
    name: str,
    label: str,
    default: float,
    lower: float = -math.inf,
    upper: float = math.inf,
    *,
    strict_lower: bool = False,
    strict_upper: bool = False,
) -> ParamSpec:
    return ParamSpec(
        key=key,
        name=name,
        label=label,
        default=default,
        lower=lower,
        upper=upper,
        strict_lower=strict_lower,
        strict_upper=strict_upper,
    )


def _pos(key: str, name: str, label: str, default: float) -> ParamSpec:
    return _P(key, name, label, default, lower=0.0, strict_lower=True)


def _nonneg(key: str, name: str, label: str, default: float) -> ParamSpec:
    return _P(key, name, label, default, lower=0.0, strict_lower=False)


def _real(key: str, name: str, label: str, default: float) -> ParamSpec:
    return _P(key, name, label, default)


CCD_SPECS: dict[str, ContinuousDistSpec] = {
    # ── Unbounded ──
    "Normal": ContinuousDistSpec(
        dist_id="Normal",
        display_name="Normal",
        latex_symbol="Normal",
        default_parametrization="sigma",
        parametrizations={
            "sigma": (_real("mu", "mean", "μ", 0.0), _pos("sigma", "std. deviation", "σ", 1.0)),
            "sigma2": (_real("mu", "mean", "μ", 0.0), _pos("sigma2", "variance", "σ²", 1.0)),
            "tau": (_real("mu", "mean", "μ", 0.0), _pos("tau", "precision", "τ", 1.0)),
        },
        support_kind="real",
    ),
    "StandardNormal": ContinuousDistSpec(
        dist_id="StandardNormal",
        display_name="Standard normal",
        latex_symbol="Normal(0, 1)",
        default_parametrization="default",
        parametrizations={"default": ()},
        support_kind="real",
    ),
    "StandardT": ContinuousDistSpec(
        dist_id="StandardT",
        display_name="Standard t",
        latex_symbol="t",
        default_parametrization="default",
        parametrizations={"default": (_pos("nu", "df", "ν", 5.0),)},
        support_kind="real",
    ),
    "StudentT": ContinuousDistSpec(
        dist_id="StudentT",
        display_name="Student t",
        latex_symbol="StudentT",
        default_parametrization="default",
        parametrizations={
            "default": (
                _pos("nu", "df", "ν", 5.0),
                _real("mu", "location", "μ", 0.0),
                _pos("sigma", "scale", "σ", 1.0),
            )
        },
        support_kind="real",
    ),
    "NoncentralT": ContinuousDistSpec(
        dist_id="NoncentralT",
        display_name="Noncentral t",
        latex_symbol="NoncentralT",
        default_parametrization="default",
        parametrizations={
            "default": (_pos("nu", "df", "ν", 5.0), _real("kappa", "noncentrality", "κ", 0.0))
        },
        support_kind="real",
    ),
    "NoncentralStudentT": ContinuousDistSpec(
        dist_id="NoncentralStudentT",
        display_name="Noncentral Student t",
        latex_symbol="NoncentralStudentT",
        default_parametrization="default",
        parametrizations={
            "default": (
                _pos("nu", "df", "ν", 5.0),
                _real("kappa", "noncentrality", "κ", 0.0),
                _real("mu", "location", "μ", 0.0),
                _pos("sigma", "scale", "σ", 1.0),
            )
        },
        support_kind="real",
    ),
    "Cauchy": ContinuousDistSpec(
        dist_id="Cauchy",
        display_name="Cauchy",
        latex_symbol="Cauchy",
        default_parametrization="default",
        parametrizations={
            "default": (_real("mu", "location", "μ", 0.0), _pos("sigma", "scale", "σ", 1.0))
        },
        support_kind="real",
    ),
    "Gumbel": ContinuousDistSpec(
        dist_id="Gumbel",
        display_name="Gumbel",
        latex_symbol="Gumbel",
        default_parametrization="default",
        parametrizations={
            "default": (_real("mu", "location", "μ", 0.0), _pos("beta", "scale", "β", 1.0))
        },
        support_kind="real",
    ),
    "Laplace": ContinuousDistSpec(
        dist_id="Laplace",
        display_name="Laplace",
        latex_symbol="Laplace",
        default_parametrization="default",
        parametrizations={
            "default": (_real("mu", "location", "μ", 0.0), _pos("beta", "scale", "β", 1.0))
        },
        support_kind="real",
    ),
    "Logistic": ContinuousDistSpec(
        dist_id="Logistic",
        display_name="Logistic",
        latex_symbol="Logistic",
        default_parametrization="default",
        parametrizations={
            "default": (_real("mu", "location", "μ", 0.0), _pos("sigma", "scale", "σ", 1.0))
        },
        support_kind="real",
    ),
    "SkewedGeneralizedT": ContinuousDistSpec(
        dist_id="SkewedGeneralizedT",
        display_name="Skewed generalized t",
        latex_symbol="SGT",
        default_parametrization="default",
        parametrizations={
            "default": (
                _real("mu", "location", "μ", 0.0),
                _pos("sigma", "scale", "σ", 1.0),
                _P("lambda", "skew", "λ", 0.0, lower=-1.0, upper=1.0, strict_lower=True, strict_upper=True),
                _pos("p", "kurtosis", "p", 2.0),
                _pos("q", "kurtosis", "q", 2.0),
            )
        },
        support_kind="real",
    ),
    "SymmetricGeneralizedNormal": ContinuousDistSpec(
        dist_id="SymmetricGeneralizedNormal",
        display_name="Symmetric generalized normal",
        latex_symbol="GenNormal",
        default_parametrization="default",
        parametrizations={
            "default": (
                _real("mu", "location", "μ", 0.0),
                _pos("alpha", "scale", "α", 1.0),
                _pos("beta", "shape", "β", 2.0),
            )
        },
        support_kind="real",
    ),
    "SkewNormal": ContinuousDistSpec(
        dist_id="SkewNormal",
        display_name="Skew normal",
        latex_symbol="SkewNormal",
        default_parametrization="default",
        parametrizations={
            "default": (
                _real("xi", "location", "ξ", 0.0),
                _pos("omega", "scale", "ω", 1.0),
                _real("alpha", "slant", "α", 0.0),
            )
        },
        support_kind="real",
    ),
    "SkewCauchy": ContinuousDistSpec(
        dist_id="SkewCauchy",
        display_name="Skew Cauchy",
        latex_symbol="SkewCauchy",
        default_parametrization="default",
        parametrizations={
            "default": (
                _real("xi", "location", "ξ", 0.0),
                _pos("omega", "scale", "ω", 1.0),
                _real("alpha", "slant", "α", 0.0),
            )
        },
        support_kind="real",
    ),
    "SkewT": ContinuousDistSpec(
        dist_id="SkewT",
        display_name="Skew t",
        latex_symbol="SkewT",
        default_parametrization="default",
        parametrizations={
            "default": (
                _real("xi", "location", "ξ", 0.0),
                _pos("omega", "scale", "ω", 1.0),
                _real("alpha", "slant", "α", 0.0),
                _pos("nu", "df", "ν", 5.0),
            )
        },
        support_kind="real",
    ),
    "Shash": ContinuousDistSpec(
        dist_id="Shash",
        display_name="Sinh-arcsinh (SHASH)",
        latex_symbol="SHASH",
        default_parametrization="default",
        parametrizations={
            "default": (
                _real("mu", "location", "μ", 0.0),
                _pos("sigma", "scale", "σ", 1.0),
                _real("epsilon", "asymmetry", "ε", 0.0),
                _pos("delta", "tail weight", "δ", 1.0),
            )
        },
        support_kind="real",
    ),
    # ── Bounded — fixed support ──
    "Beta": ContinuousDistSpec(
        dist_id="Beta",
        display_name="Beta",
        latex_symbol="Beta",
        default_parametrization="default",
        parametrizations={
            "default": (_pos("alpha", "shape", "α", 2.0), _pos("beta", "shape", "β", 2.0))
        },
        support_kind="unit",
    ),
    "BetaPrime": ContinuousDistSpec(
        dist_id="BetaPrime",
        display_name="Beta prime",
        latex_symbol="BetaPrime",
        default_parametrization="default",
        parametrizations={
            "default": (_pos("alpha", "shape", "α", 2.0), _pos("beta", "shape", "β", 2.0))
        },
        support_kind="pos",
    ),
    "CentralF": ContinuousDistSpec(
        dist_id="CentralF",
        display_name="F",
        latex_symbol="F",
        default_parametrization="default",
        parametrizations={
            "default": (_pos("nu1", "df", "ν₁", 5.0), _pos("nu2", "df", "ν₂", 5.0))
        },
        support_kind="pos",
    ),
    "NoncentralF": ContinuousDistSpec(
        dist_id="NoncentralF",
        display_name="Noncentral F",
        latex_symbol="NoncentralF",
        default_parametrization="default",
        parametrizations={
            "default": (
                _pos("nu1", "df", "ν₁", 5.0),
                _pos("nu2", "df", "ν₂", 5.0),
                _nonneg("kappa", "noncentrality", "κ", 1.0),
            )
        },
        support_kind="pos",
    ),
    "ChiSquared": ContinuousDistSpec(
        dist_id="ChiSquared",
        display_name="Chi-squared",
        latex_symbol="χ²",
        default_parametrization="default",
        parametrizations={"default": (_pos("nu", "df", "ν", 5.0),)},
        support_kind="pos",
    ),
    "NoncentralChiSquared": ContinuousDistSpec(
        dist_id="NoncentralChiSquared",
        display_name="Noncentral chi-squared",
        latex_symbol="Noncentralχ²",
        default_parametrization="default",
        parametrizations={
            "default": (_pos("nu", "df", "ν", 5.0), _nonneg("kappa", "noncentrality", "κ", 1.0))
        },
        support_kind="pos",
    ),
    "Exponential": ContinuousDistSpec(
        dist_id="Exponential",
        display_name="Exponential",
        latex_symbol="Exponential",
        default_parametrization="lambda",
        parametrizations={
            "lambda": (_pos("lambda", "rate", "λ", 1.0),),
            "beta": (_pos("beta", "scale", "β", 1.0),),
        },
        support_kind="nonneg",
    ),
    "Gamma": ContinuousDistSpec(
        dist_id="Gamma",
        display_name="Gamma",
        latex_symbol="Gamma",
        default_parametrization="theta",
        parametrizations={
            "theta": (_pos("alpha", "shape", "α", 2.0), _pos("theta", "scale", "θ", 1.0)),
            "lambda": (_pos("alpha", "shape", "α", 2.0), _pos("lambda", "rate", "λ", 1.0)),
            "mu": (_pos("alpha", "shape", "α", 2.0), _pos("mu", "mean", "μ", 1.0)),
        },
        support_kind="pos",
    ),
    "InverseGamma": ContinuousDistSpec(
        dist_id="InverseGamma",
        display_name="Inverse gamma",
        latex_symbol="InverseGamma",
        default_parametrization="theta",
        parametrizations={
            "theta": (_pos("alpha", "shape", "α", 2.0), _pos("theta", "scale", "θ", 1.0)),
            "lambda": (_pos("alpha", "shape", "α", 2.0), _pos("lambda", "rate", "λ", 1.0)),
            "mu": (_P("alpha", "shape", "α", 2.0, lower=1.0, strict_lower=True), _pos("mu", "mean", "μ", 1.0)),
        },
        support_kind="pos",
    ),
    "Gompertz": ContinuousDistSpec(
        dist_id="Gompertz",
        display_name="Gompertz",
        latex_symbol="Gompertz",
        default_parametrization="default",
        parametrizations={
            "default": (_pos("eta", "shape", "η", 1.0), _pos("beta", "scale", "β", 1.0))
        },
        support_kind="nonneg",
    ),
    "LogLogistic": ContinuousDistSpec(
        dist_id="LogLogistic",
        display_name="Log-logistic",
        latex_symbol="LogLogistic",
        default_parametrization="mu",
        parametrizations={
            "mu": (_real("mu", "log location", "μ", 0.0), _pos("sigma", "log scale", "σ", 1.0)),
            "alpha": (_pos("alpha", "scale", "α", 1.0), _pos("beta", "shape", "β", 2.0)),
        },
        support_kind="pos",
    ),
    "LogNormal": ContinuousDistSpec(
        dist_id="LogNormal",
        display_name="Log-normal",
        latex_symbol="LogNormal",
        default_parametrization="default",
        parametrizations={
            "default": (
                _real("mu", "log mean", "μ", 0.0),
                _pos("sigma", "log std. deviation", "σ", 1.0),
            )
        },
        support_kind="pos",
    ),
    "Wald": ContinuousDistSpec(
        dist_id="Wald",
        display_name="Wald",
        latex_symbol="Wald",
        default_parametrization="mu",
        parametrizations={
            "mu": (_pos("mu", "mean", "μ", 1.0), _pos("lambda", "shape", "λ", 1.0)),
            "nu": (
                _pos("nu", "drift", "ν", 1.0),
                _pos("alpha", "threshold", "α", 1.0),
                _pos("sigma", "noise", "σ", 1.0),
            ),
        },
        support_kind="pos",
    ),
    "Weibull": ContinuousDistSpec(
        dist_id="Weibull",
        display_name="Weibull",
        latex_symbol="Weibull",
        default_parametrization="default",
        parametrizations={
            "default": (_pos("shape", "shape", "k", 2.0), _pos("scale", "scale", "λ", 1.0))
        },
        support_kind="pos",
    ),
    # ── Bounded — dynamic support ──
    "Amoroso": ContinuousDistSpec(
        dist_id="Amoroso",
        display_name="Amoroso",
        latex_symbol="Amoroso",
        default_parametrization="default",
        parametrizations={
            "default": (
                _real("a", "location", "a", 0.0),
                _real("theta", "scale", "θ", 1.0),
                _pos("alpha", "shape", "α", 2.0),
                _real("beta", "shape", "β", 1.0),
            )
        },
        support_kind="dynamic",
    ),
    "StretchedBeta": ContinuousDistSpec(
        dist_id="StretchedBeta",
        display_name="Stretched beta",
        latex_symbol="StretchedBeta",
        default_parametrization="default",
        parametrizations={
            "default": (
                _pos("alpha", "shape", "α", 2.0),
                _pos("beta", "shape", "β", 2.0),
                _real("min", "min", "min", 0.0),
                _real("max", "max", "max", 1.0),
            )
        },
        support_kind="dynamic",
    ),
    "Frechet": ContinuousDistSpec(
        dist_id="Frechet",
        display_name="Fréchet",
        latex_symbol="Fréchet",
        default_parametrization="default",
        parametrizations={
            "default": (
                _pos("alpha", "shape", "α", 2.0),
                _pos("sigma", "scale", "σ", 1.0),
                _real("theta", "location", "θ", 0.0),
            )
        },
        support_kind="dynamic",
    ),
    "Pareto": ContinuousDistSpec(
        dist_id="Pareto",
        display_name="Pareto",
        latex_symbol="Pareto",
        default_parametrization="default",
        parametrizations={
            "default": (_pos("alpha", "shape", "α", 2.0), _pos("beta", "scale", "β", 1.0))
        },
        support_kind="dynamic",
    ),
    "Triangular": ContinuousDistSpec(
        dist_id="Triangular",
        display_name="Triangular",
        latex_symbol="Triangular",
        default_parametrization="default",
        parametrizations={
            "default": (
                _real("a", "min", "a", 0.0),
                _real("b", "max", "b", 1.0),
                _real("c", "mode", "c", 0.5),
            )
        },
        support_kind="dynamic",
    ),
    "Uniform": ContinuousDistSpec(
        dist_id="Uniform",
        display_name="Uniform",
        latex_symbol="Uniform",
        default_parametrization="default",
        parametrizations={
            "default": (_real("min", "min", "a", 0.0), _real("max", "max", "b", 1.0))
        },
        support_kind="dynamic",
    ),
    # ── Shifted distributions ──
    "ShiftedExponential": ContinuousDistSpec(
        dist_id="ShiftedExponential",
        display_name="Shifted Exponential",
        latex_symbol="ShiftedExponential",
        default_parametrization="lambda",
        parametrizations={
            "lambda": (_pos("lambda", "rate", "λ", 1.0), _real("shift", "shift", "s", 0.0)),
            "beta": (_pos("beta", "scale", "β", 1.0), _real("shift", "shift", "s", 0.0)),
        },
        support_kind="shifted_nonneg",
    ),
    "ShiftedLogNormal": ContinuousDistSpec(
        dist_id="ShiftedLogNormal",
        display_name="Shifted Log-normal",
        latex_symbol="ShiftedLogNormal",
        default_parametrization="default",
        parametrizations={
            "default": (
                _real("mu", "log mean", "μ", 0.0),
                _pos("sigma", "log std. deviation", "σ", 1.0),
                _real("shift", "shift", "s", 0.0),
            )
        },
        support_kind="shifted_pos",
    ),
    "ShiftedGamma": ContinuousDistSpec(
        dist_id="ShiftedGamma",
        display_name="Shifted Gamma",
        latex_symbol="ShiftedGamma",
        default_parametrization="theta",
        parametrizations={
            "theta": (
                _pos("alpha", "shape", "α", 2.0),
                _pos("theta", "scale", "θ", 1.0),
                _real("shift", "shift", "s", 0.0),
            ),
            "lambda": (
                _pos("alpha", "shape", "α", 2.0),
                _pos("lambda", "rate", "λ", 1.0),
                _real("shift", "shift", "s", 0.0),
            ),
            "mu": (
                _pos("alpha", "shape", "α", 2.0),
                _pos("mu", "mean", "μ", 1.0),
                _real("shift", "shift", "s", 0.0),
            ),
        },
        support_kind="shifted_pos",
    ),
    "ShiftedInverseGamma": ContinuousDistSpec(
        dist_id="ShiftedInverseGamma",
        display_name="Shifted Inverse gamma",
        latex_symbol="ShiftedInverseGamma",
        default_parametrization="theta",
        parametrizations={
            "theta": (
                _pos("alpha", "shape", "α", 2.0),
                _pos("theta", "scale", "θ", 1.0),
                _real("shift", "shift", "s", 0.0),
            ),
            "lambda": (
                _pos("alpha", "shape", "α", 2.0),
                _pos("lambda", "rate", "λ", 1.0),
                _real("shift", "shift", "s", 0.0),
            ),
            "mu": (
                _P("alpha", "shape", "α", 2.0, lower=1.0, strict_lower=True),
                _pos("mu", "mean", "μ", 1.0),
                _real("shift", "shift", "s", 0.0),
            ),
        },
        support_kind="shifted_pos",
    ),
    "ShiftedLogLogistic": ContinuousDistSpec(
        dist_id="ShiftedLogLogistic",
        display_name="Shifted Log-logistic",
        latex_symbol="ShiftedLogLogistic",
        default_parametrization="mu",
        parametrizations={
            "mu": (
                _real("mu", "log location", "μ", 0.0),
                _pos("sigma", "log scale", "σ", 1.0),
                _real("shift", "shift", "s", 0.0),
            ),
            "alpha": (
                _pos("alpha", "scale", "α", 1.0),
                _pos("beta", "shape", "β", 2.0),
                _real("shift", "shift", "s", 0.0),
            ),
        },
        support_kind="shifted_pos",
    ),
    "ShiftedWald": ContinuousDistSpec(
        dist_id="ShiftedWald",
        display_name="Shifted Wald",
        latex_symbol="ShiftedWald",
        default_parametrization="mu",
        parametrizations={
            "mu": (
                _pos("mu", "mean", "μ", 1.0),
                _pos("lambda", "shape", "λ", 1.0),
                _real("shift", "shift", "s", 0.0),
            ),
            "nu": (
                _pos("nu", "drift", "ν", 1.0),
                _pos("alpha", "threshold", "α", 1.0),
                _pos("sigma", "noise", "σ", 1.0),
                _real("shift", "shift", "s", 0.0),
            ),
        },
        support_kind="shifted_pos",
    ),
    "ShiftedWeibull": ContinuousDistSpec(
        dist_id="ShiftedWeibull",
        display_name="Shifted Weibull",
        latex_symbol="ShiftedWeibull",
        default_parametrization="default",
        parametrizations={
            "default": (
                _pos("shape", "shape", "k", 2.0),
                _pos("scale", "scale", "λ", 1.0),
                _real("shift", "shift", "s", 0.0),
            )
        },
        support_kind="shifted_pos",
    ),
}

_SHIFTED_TO_BASE: dict[str, str] = {
    "ShiftedExponential": "Exponential",
    "ShiftedLogNormal": "LogNormal",
    "ShiftedGamma": "Gamma",
    "ShiftedInverseGamma": "InverseGamma",
    "ShiftedLogLogistic": "LogLogistic",
    "ShiftedWald": "Wald",
    "ShiftedWeibull": "Weibull",
}


def resolve_parametrization(dist_id: str, parametrization: str) -> tuple[str, tuple[ParamSpec, ...]]:
    """Resolve `parametrization` string (or empty/default) to canonical key + param specs."""
    if dist_id not in CCD_SPECS:
        raise ValueError(f"Unknown continuous distribution: {dist_id!r}")
    spec = CCD_SPECS[dist_id]
    p = parametrization if parametrization in spec.parametrizations else spec.default_parametrization
    return p, spec.parametrizations[p]


def validate_params(dist_id: str, parametrization: str, params: Mapping[str, float]) -> str | None:
    """Validate parameter values; return error string or `None` if valid."""
    _, pspecs = resolve_parametrization(dist_id, parametrization)
    for ps in pspecs:
        v = float(params[ps.key])
        if not math.isfinite(v):
            return f"Parameter '{ps.key}' must be finite."
        if ps.strict_lower and v <= ps.lower:
            return f"Parameter '{ps.key}' must be strictly greater than {ps.lower}."
        if not ps.strict_lower and v < ps.lower:
            return f"Parameter '{ps.key}' must be at least {ps.lower}."
        if ps.strict_upper and v >= ps.upper:
            return f"Parameter '{ps.key}' must be strictly less than {ps.upper}."
        if not ps.strict_upper and v > ps.upper:
            return f"Parameter '{ps.key}' must be at most {ps.upper}."

    if dist_id == "Amoroso":
        if abs(float(params["theta"])) < 1e-15 or abs(float(params["beta"])) < 1e-15:
            return "Amoroso parameters θ and β must be non-zero."
    elif dist_id in ("StretchedBeta", "Uniform"):
        if float(params["min"]) >= float(params["max"]):
            return "Lower bound 'min' must be strictly less than upper bound 'max'."
    elif dist_id == "Triangular":
        a, b, c = float(params["a"]), float(params["b"]), float(params["c"])
        if not (a < b and a <= c <= b):
            return "Triangular parameters must satisfy a < b and a ≤ c ≤ b."
    return None


def _base_eval_logpdf(dist_id: str, parametrization: str, params: Mapping[str, float], x: np.ndarray) -> np.ndarray:
    arr = _as_f64(x)
    if dist_id in _SHIFTED_TO_BASE:
        shift = float(params["shift"])
        base_params = {k: v for k, v in params.items() if k != "shift"}
        return _base_eval_logpdf(_SHIFTED_TO_BASE[dist_id], parametrization, base_params, arr - shift)

    if dist_id == "StandardNormal":
        return stats.norm.logpdf(arr, loc=0.0, scale=1.0)
    if dist_id == "Normal":
        mu = float(params["mu"])
        if parametrization == "sigma":
            sd = float(params["sigma"])
        elif parametrization == "sigma2":
            sd = math.sqrt(float(params["sigma2"]))
        else:
            sd = 1.0 / math.sqrt(float(params["tau"]))
        return stats.norm.logpdf(arr, loc=mu, scale=sd)
    if dist_id == "StandardT":
        return stats.t.logpdf(arr, df=float(params["nu"]))
    if dist_id == "StudentT":
        return stats.t.logpdf(arr, df=float(params["nu"]), loc=float(params["mu"]), scale=float(params["sigma"]))
    if dist_id == "NoncentralT":
        nu, kappa = float(params["nu"]), float(params["kappa"])
        if abs(kappa) < 1e-12:
            return stats.t.logpdf(arr, df=nu)
        return stats.nct.logpdf(arr, df=nu, nc=kappa)
    if dist_id == "NoncentralStudentT":
        nu, kappa, mu, sigma = float(params["nu"]), float(params["kappa"]), float(params["mu"]), float(params["sigma"])
        if abs(kappa) < 1e-12:
            return stats.t.logpdf(arr, df=nu, loc=mu, scale=sigma)
        return stats.nct.logpdf(arr, df=nu, nc=kappa, loc=mu, scale=sigma)
    if dist_id == "Cauchy":
        return stats.cauchy.logpdf(arr, loc=float(params["mu"]), scale=float(params["sigma"]))
    if dist_id == "Gumbel":
        return stats.gumbel_r.logpdf(arr, loc=float(params["mu"]), scale=float(params["beta"]))
    if dist_id == "Laplace":
        return stats.laplace.logpdf(arr, loc=float(params["mu"]), scale=float(params["beta"]))
    if dist_id == "Logistic":
        return stats.logistic.logpdf(arr, loc=float(params["mu"]), scale=float(params["sigma"]))
    if dist_id == "SkewedGeneralizedT":
        return sgt_logpdf(
            arr,
            float(params["mu"]),
            float(params["sigma"]),
            float(params["lambda"]),
            float(params["p"]),
            float(params["q"]),
        )
    if dist_id == "SymmetricGeneralizedNormal":
        return stats.gennorm.logpdf(arr, beta=float(params["beta"]), loc=float(params["mu"]), scale=float(params["alpha"]))
    if dist_id == "SkewNormal":
        return stats.skewnorm.logpdf(arr, a=float(params["alpha"]), loc=float(params["xi"]), scale=float(params["omega"]))
    if dist_id == "SkewCauchy":
        return skewcauchy_logpdf(arr, float(params["xi"]), float(params["omega"]), float(params["alpha"]))
    if dist_id == "SkewT":
        return skewt_logpdf(arr, float(params["xi"]), float(params["omega"]), float(params["alpha"]), float(params["nu"]))
    if dist_id == "Shash":
        return shash_logpdf(
            arr, float(params["mu"]), float(params["sigma"]), float(params["epsilon"]), float(params["delta"])
        )
    if dist_id == "Beta":
        out = np.full_like(arr, -math.inf)
        ok = (arr >= 0.0) & (arr <= 1.0)
        if np.any(ok):
            out[ok] = stats.beta.logpdf(arr[ok], a=float(params["alpha"]), b=float(params["beta"]))
        return out
    if dist_id == "BetaPrime":
        return betaprime_logpdf(arr, float(params["alpha"]), float(params["beta"]))
    if dist_id == "CentralF":
        out = np.full_like(arr, -math.inf)
        ok = arr > 0.0
        if np.any(ok):
            out[ok] = stats.f.logpdf(arr[ok], dfn=float(params["nu1"]), dfd=float(params["nu2"]))
        return out
    if dist_id == "NoncentralF":
        out = np.full_like(arr, -math.inf)
        ok = arr > 0.0
        if np.any(ok):
            nu1, nu2, kappa = float(params["nu1"]), float(params["nu2"]), float(params["kappa"])
            if kappa <= 1e-12:
                out[ok] = stats.f.logpdf(arr[ok], dfn=nu1, dfd=nu2)
            else:
                out[ok] = stats.ncf.logpdf(arr[ok], dfn=nu1, dfd=nu2, nc=kappa)
        return out
    if dist_id == "ChiSquared":
        out = np.full_like(arr, -math.inf)
        ok = arr > 0.0
        if np.any(ok):
            out[ok] = stats.chi2.logpdf(arr[ok], df=float(params["nu"]))
        return out
    if dist_id == "NoncentralChiSquared":
        out = np.full_like(arr, -math.inf)
        ok = arr > 0.0
        if np.any(ok):
            nu, kappa = float(params["nu"]), float(params["kappa"])
            if kappa <= 1e-12:
                out[ok] = stats.chi2.logpdf(arr[ok], df=nu)
            else:
                out[ok] = stats.ncx2.logpdf(arr[ok], df=nu, nc=kappa)
        return out
    if dist_id == "Exponential":
        scale = 1.0 / float(params["lambda"]) if parametrization == "lambda" else float(params["beta"])
        out = np.full_like(arr, -math.inf)
        ok = arr >= 0.0
        if np.any(ok):
            out[ok] = stats.expon.logpdf(arr[ok], scale=scale)
        return out
    if dist_id == "Gamma":
        alpha = float(params["alpha"])
        if parametrization == "theta":
            scale = float(params["theta"])
        elif parametrization == "lambda":
            scale = 1.0 / float(params["lambda"])
        else:
            scale = float(params["mu"]) / alpha
        out = np.full_like(arr, -math.inf)
        ok = arr > 0.0
        if np.any(ok):
            out[ok] = stats.gamma.logpdf(arr[ok], a=alpha, scale=scale)
        return out
    if dist_id == "InverseGamma":
        alpha = float(params["alpha"])
        if parametrization == "theta":
            scale = float(params["theta"])
        elif parametrization == "lambda":
            scale = 1.0 / float(params["lambda"])
        else:
            scale = float(params["mu"]) * (alpha - 1.0)
        out = np.full_like(arr, -math.inf)
        ok = arr > 0.0
        if np.any(ok):
            out[ok] = stats.invgamma.logpdf(arr[ok], a=alpha, scale=scale)
        return out
    if dist_id == "Gompertz":
        return gompertz_logpdf(arr, float(params["eta"]), float(params["beta"]))
    if dist_id == "LogLogistic":
        if parametrization == "mu":
            alpha = math.exp(float(params["mu"]))
            beta = 1.0 / float(params["sigma"])
        else:
            alpha = float(params["alpha"])
            beta = float(params["beta"])
        return loglogistic_logpdf(arr, alpha, beta)
    if dist_id == "LogNormal":
        out = np.full_like(arr, -math.inf)
        ok = arr > 0.0
        if np.any(ok):
            mu, sigma = float(params["mu"]), float(params["sigma"])
            lx = np.log(arr[ok])
            out[ok] = -lx - math.log(sigma) - 0.5 * math.log(2.0 * math.pi) - 0.5 * ((lx - mu) / sigma) ** 2
        return out
    if dist_id == "Wald":
        if parametrization == "mu":
            mu, lam = float(params["mu"]), float(params["lambda"])
        else:
            nu, alpha, sigma = float(params["nu"]), float(params["alpha"]), float(params["sigma"])
            mu = alpha / nu
            lam = (alpha / sigma) ** 2
        return wald_logpdf(arr, mu, lam)
    if dist_id == "Weibull":
        out = np.full_like(arr, -math.inf)
        ok = arr > 0.0
        if np.any(ok):
            k, lam = float(params["shape"]), float(params["scale"])
            z = arr[ok] / lam
            out[ok] = math.log(k) - math.log(lam) + (k - 1.0) * np.log(z) - np.power(z, k)
        return out
    if dist_id == "Amoroso":
        return amoroso_logpdf(
            arr, float(params["a"]), float(params["theta"]), float(params["alpha"]), float(params["beta"])
        )
    if dist_id == "StretchedBeta":
        lo, hi = float(params["min"]), float(params["max"])
        out = np.full_like(arr, -math.inf)
        ok = (arr >= lo) & (arr <= hi)
        if np.any(ok):
            out[ok] = stats.beta.logpdf((arr[ok] - lo) / (hi - lo), a=float(params["alpha"]), b=float(params["beta"])) - math.log(hi - lo)
        return out
    if dist_id == "Frechet":
        return frechet_logpdf(arr, float(params["alpha"]), float(params["sigma"]), float(params["theta"]))
    if dist_id == "Pareto":
        return pareto_logpdf(arr, float(params["alpha"]), float(params["beta"]))
    if dist_id == "Triangular":
        return triangular_logpdf(arr, float(params["a"]), float(params["b"]), float(params["c"]))
    if dist_id == "Uniform":
        lo, hi = float(params["min"]), float(params["max"])
        return np.where((arr >= lo) & (arr <= hi), -math.log(hi - lo), -math.inf)
    raise ValueError(f"Unsupported distribution: {dist_id!r}")


def eval_cdf(dist_id: str, parametrization: str, params: Mapping[str, float], x: np.ndarray) -> np.ndarray:
    arr = _as_f64(x)
    if dist_id in _SHIFTED_TO_BASE:
        shift = float(params["shift"])
        base_params = {k: v for k, v in params.items() if k != "shift"}
        return eval_cdf(_SHIFTED_TO_BASE[dist_id], parametrization, base_params, arr - shift)

    if dist_id == "StandardNormal":
        return stats.norm.cdf(arr, loc=0.0, scale=1.0)
    if dist_id == "Normal":
        mu = float(params["mu"])
        sd = (
            float(params["sigma"])
            if parametrization == "sigma"
            else (math.sqrt(float(params["sigma2"])) if parametrization == "sigma2" else 1.0 / math.sqrt(float(params["tau"])))
        )
        return stats.norm.cdf(arr, loc=mu, scale=sd)
    if dist_id == "StandardT":
        return stats.t.cdf(arr, df=float(params["nu"]))
    if dist_id == "StudentT":
        return stats.t.cdf(arr, df=float(params["nu"]), loc=float(params["mu"]), scale=float(params["sigma"]))
    if dist_id == "NoncentralT":
        nu, kappa = float(params["nu"]), float(params["kappa"])
        return stats.t.cdf(arr, df=nu) if abs(kappa) < 1e-12 else stats.nct.cdf(arr, df=nu, nc=kappa)
    if dist_id == "NoncentralStudentT":
        nu, kappa, mu, sigma = float(params["nu"]), float(params["kappa"]), float(params["mu"]), float(params["sigma"])
        if abs(kappa) < 1e-12:
            return stats.t.cdf(arr, df=nu, loc=mu, scale=sigma)
        return stats.nct.cdf(arr, df=nu, nc=kappa, loc=mu, scale=sigma)
    if dist_id == "Cauchy":
        return stats.cauchy.cdf(arr, loc=float(params["mu"]), scale=float(params["sigma"]))
    if dist_id == "Gumbel":
        return stats.gumbel_r.cdf(arr, loc=float(params["mu"]), scale=float(params["beta"]))
    if dist_id == "Laplace":
        return stats.laplace.cdf(arr, loc=float(params["mu"]), scale=float(params["beta"]))
    if dist_id == "Logistic":
        return stats.logistic.cdf(arr, loc=float(params["mu"]), scale=float(params["sigma"]))
    if dist_id == "SkewedGeneralizedT":
        return sgt_cdf(
            arr, float(params["mu"]), float(params["sigma"]), float(params["lambda"]), float(params["p"]), float(params["q"])
        )
    if dist_id == "SymmetricGeneralizedNormal":
        return stats.gennorm.cdf(arr, beta=float(params["beta"]), loc=float(params["mu"]), scale=float(params["alpha"]))
    if dist_id == "SkewNormal":
        return stats.skewnorm.cdf(arr, a=float(params["alpha"]), loc=float(params["xi"]), scale=float(params["omega"]))
    if dist_id == "SkewCauchy":
        return skewcauchy_cdf(arr, float(params["xi"]), float(params["omega"]), float(params["alpha"]))
    if dist_id == "SkewT":
        return skewt_cdf(arr, float(params["xi"]), float(params["omega"]), float(params["alpha"]), float(params["nu"]))
    if dist_id == "Shash":
        return shash_cdf(arr, float(params["mu"]), float(params["sigma"]), float(params["epsilon"]), float(params["delta"]))
    if dist_id == "Beta":
        return stats.beta.cdf(arr, a=float(params["alpha"]), b=float(params["beta"]))
    if dist_id == "BetaPrime":
        return betaprime_cdf(arr, float(params["alpha"]), float(params["beta"]))
    if dist_id == "CentralF":
        return stats.f.cdf(arr, dfn=float(params["nu1"]), dfd=float(params["nu2"]))
    if dist_id == "NoncentralF":
        nu1, nu2, kappa = float(params["nu1"]), float(params["nu2"]), float(params["kappa"])
        return stats.f.cdf(arr, dfn=nu1, dfd=nu2) if kappa <= 1e-12 else stats.ncf.cdf(arr, dfn=nu1, dfd=nu2, nc=kappa)
    if dist_id == "ChiSquared":
        return stats.chi2.cdf(arr, df=float(params["nu"]))
    if dist_id == "NoncentralChiSquared":
        nu, kappa = float(params["nu"]), float(params["kappa"])
        return stats.chi2.cdf(arr, df=nu) if kappa <= 1e-12 else stats.ncx2.cdf(arr, df=nu, nc=kappa)
    if dist_id == "Exponential":
        scale = 1.0 / float(params["lambda"]) if parametrization == "lambda" else float(params["beta"])
        return stats.expon.cdf(arr, scale=scale)
    if dist_id == "Gamma":
        alpha = float(params["alpha"])
        scale = (
            float(params["theta"])
            if parametrization == "theta"
            else (1.0 / float(params["lambda"]) if parametrization == "lambda" else float(params["mu"]) / alpha)
        )
        return stats.gamma.cdf(arr, a=alpha, scale=scale)
    if dist_id == "InverseGamma":
        alpha = float(params["alpha"])
        scale = (
            float(params["theta"])
            if parametrization == "theta"
            else (1.0 / float(params["lambda"]) if parametrization == "lambda" else float(params["mu"]) * (alpha - 1.0))
        )
        return stats.invgamma.cdf(arr, a=alpha, scale=scale)
    if dist_id == "Gompertz":
        return gompertz_cdf(arr, float(params["eta"]), float(params["beta"]))
    if dist_id == "LogLogistic":
        alpha = math.exp(float(params["mu"])) if parametrization == "mu" else float(params["alpha"])
        beta = (1.0 / float(params["sigma"])) if parametrization == "mu" else float(params["beta"])
        return loglogistic_cdf(arr, alpha, beta)
    if dist_id == "LogNormal":
        return stats.lognorm.cdf(arr, s=float(params["sigma"]), scale=math.exp(float(params["mu"])))
    if dist_id == "Wald":
        if parametrization == "mu":
            mu, lam = float(params["mu"]), float(params["lambda"])
        else:
            nu, alpha, sigma = float(params["nu"]), float(params["alpha"]), float(params["sigma"])
            mu, lam = alpha / nu, (alpha / sigma) ** 2
        return wald_cdf(arr, mu, lam)
    if dist_id == "Weibull":
        return stats.weibull_min.cdf(arr, c=float(params["shape"]), scale=float(params["scale"]))
    if dist_id == "Amoroso":
        return amoroso_cdf(
            arr, float(params["a"]), float(params["theta"]), float(params["alpha"]), float(params["beta"])
        )
    if dist_id == "StretchedBeta":
        lo, hi = float(params["min"]), float(params["max"])
        return stats.beta.cdf((arr - lo) / (hi - lo), a=float(params["alpha"]), b=float(params["beta"]))
    if dist_id == "Frechet":
        return frechet_cdf(arr, float(params["alpha"]), float(params["sigma"]), float(params["theta"]))
    if dist_id == "Pareto":
        return pareto_cdf(arr, float(params["alpha"]), float(params["beta"]))
    if dist_id == "Triangular":
        return triangular_cdf(arr, float(params["a"]), float(params["b"]), float(params["c"]))
    if dist_id == "Uniform":
        lo, hi = float(params["min"]), float(params["max"])
        return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    raise ValueError(f"Unsupported distribution: {dist_id!r}")


def eval_pdf(dist_id: str, parametrization: str, params: Mapping[str, float], x: np.ndarray) -> np.ndarray:
    lp = _base_eval_logpdf(dist_id, parametrization, params, x)
    with np.errstate(under="ignore", over="ignore"):
        return np.where(lp > -745.0, np.exp(lp), 0.0)


def eval_logpdf(dist_id: str, parametrization: str, params: Mapping[str, float], x: np.ndarray) -> np.ndarray:
    return _base_eval_logpdf(dist_id, parametrization, params, x)


def eval_ppf(dist_id: str, parametrization: str, params: Mapping[str, float], p: np.ndarray) -> np.ndarray:
    pa = _as_f64(p)
    if dist_id in _SHIFTED_TO_BASE:
        shift = float(params["shift"])
        base_params = {k: v for k, v in params.items() if k != "shift"}
        return shift + eval_ppf(_SHIFTED_TO_BASE[dist_id], parametrization, base_params, pa)

    if dist_id == "StandardNormal":
        return stats.norm.ppf(pa, loc=0.0, scale=1.0)
    if dist_id == "Normal":
        mu = float(params["mu"])
        sd = (
            float(params["sigma"])
            if parametrization == "sigma"
            else (math.sqrt(float(params["sigma2"])) if parametrization == "sigma2" else 1.0 / math.sqrt(float(params["tau"])))
        )
        return stats.norm.ppf(pa, loc=mu, scale=sd)
    if dist_id == "StandardT":
        return stats.t.ppf(pa, df=float(params["nu"]))
    if dist_id == "StudentT":
        return stats.t.ppf(pa, df=float(params["nu"]), loc=float(params["mu"]), scale=float(params["sigma"]))
    if dist_id == "NoncentralT":
        nu, kappa = float(params["nu"]), float(params["kappa"])
        return stats.t.ppf(pa, df=nu) if abs(kappa) < 1e-12 else stats.nct.ppf(pa, df=nu, nc=kappa)
    if dist_id == "NoncentralStudentT":
        nu, kappa, mu, sigma = float(params["nu"]), float(params["kappa"]), float(params["mu"]), float(params["sigma"])
        if abs(kappa) < 1e-12:
            return stats.t.ppf(pa, df=nu, loc=mu, scale=sigma)
        return stats.nct.ppf(pa, df=nu, nc=kappa, loc=mu, scale=sigma)
    if dist_id == "Cauchy":
        return stats.cauchy.ppf(pa, loc=float(params["mu"]), scale=float(params["sigma"]))
    if dist_id == "Gumbel":
        return stats.gumbel_r.ppf(pa, loc=float(params["mu"]), scale=float(params["beta"]))
    if dist_id == "Laplace":
        return stats.laplace.ppf(pa, loc=float(params["mu"]), scale=float(params["beta"]))
    if dist_id == "Logistic":
        return stats.logistic.ppf(pa, loc=float(params["mu"]), scale=float(params["sigma"]))
    if dist_id == "SkewedGeneralizedT":
        return sgt_ppf(
            pa, float(params["mu"]), float(params["sigma"]), float(params["lambda"]), float(params["p"]), float(params["q"])
        )
    if dist_id == "SymmetricGeneralizedNormal":
        return stats.gennorm.ppf(pa, beta=float(params["beta"]), loc=float(params["mu"]), scale=float(params["alpha"]))
    if dist_id == "SkewNormal":
        return stats.skewnorm.ppf(pa, a=float(params["alpha"]), loc=float(params["xi"]), scale=float(params["omega"]))
    if dist_id == "SkewCauchy":
        return skewcauchy_ppf(pa, float(params["xi"]), float(params["omega"]), float(params["alpha"]))
    if dist_id == "SkewT":
        return skewt_ppf(pa, float(params["xi"]), float(params["omega"]), float(params["alpha"]), float(params["nu"]))
    if dist_id == "Shash":
        return shash_ppf(pa, float(params["mu"]), float(params["sigma"]), float(params["epsilon"]), float(params["delta"]))
    if dist_id == "Beta":
        return stats.beta.ppf(pa, a=float(params["alpha"]), b=float(params["beta"]))
    if dist_id == "BetaPrime":
        return betaprime_ppf(pa, float(params["alpha"]), float(params["beta"]))
    if dist_id == "CentralF":
        return stats.f.ppf(pa, dfn=float(params["nu1"]), dfd=float(params["nu2"]))
    if dist_id == "NoncentralF":
        nu1, nu2, kappa = float(params["nu1"]), float(params["nu2"]), float(params["kappa"])
        return stats.f.ppf(pa, dfn=nu1, dfd=nu2) if kappa <= 1e-12 else stats.ncf.ppf(pa, dfn=nu1, dfd=nu2, nc=kappa)
    if dist_id == "ChiSquared":
        return stats.chi2.ppf(pa, df=float(params["nu"]))
    if dist_id == "NoncentralChiSquared":
        nu, kappa = float(params["nu"]), float(params["kappa"])
        return stats.chi2.ppf(pa, df=nu) if kappa <= 1e-12 else stats.ncx2.ppf(pa, df=nu, nc=kappa)
    if dist_id == "Exponential":
        scale = 1.0 / float(params["lambda"]) if parametrization == "lambda" else float(params["beta"])
        return stats.expon.ppf(pa, scale=scale)
    if dist_id == "Gamma":
        alpha = float(params["alpha"])
        scale = (
            float(params["theta"])
            if parametrization == "theta"
            else (1.0 / float(params["lambda"]) if parametrization == "lambda" else float(params["mu"]) / alpha)
        )
        return stats.gamma.ppf(pa, a=alpha, scale=scale)
    if dist_id == "InverseGamma":
        alpha = float(params["alpha"])
        scale = (
            float(params["theta"])
            if parametrization == "theta"
            else (1.0 / float(params["lambda"]) if parametrization == "lambda" else float(params["mu"]) * (alpha - 1.0))
        )
        return stats.invgamma.ppf(pa, a=alpha, scale=scale)
    if dist_id == "Gompertz":
        return gompertz_ppf(pa, float(params["eta"]), float(params["beta"]))
    if dist_id == "LogLogistic":
        alpha = math.exp(float(params["mu"])) if parametrization == "mu" else float(params["alpha"])
        beta = (1.0 / float(params["sigma"])) if parametrization == "mu" else float(params["beta"])
        return loglogistic_ppf(pa, alpha, beta)
    if dist_id == "LogNormal":
        return stats.lognorm.ppf(pa, s=float(params["sigma"]), scale=math.exp(float(params["mu"])))
    if dist_id == "Wald":
        if parametrization == "mu":
            mu, lam = float(params["mu"]), float(params["lambda"])
        else:
            nu, alpha, sigma = float(params["nu"]), float(params["alpha"]), float(params["sigma"])
            mu, lam = alpha / nu, (alpha / sigma) ** 2
        return wald_ppf(pa, mu, lam)
    if dist_id == "Weibull":
        return stats.weibull_min.ppf(pa, c=float(params["shape"]), scale=float(params["scale"]))
    if dist_id == "Amoroso":
        return amoroso_ppf(
            pa, float(params["a"]), float(params["theta"]), float(params["alpha"]), float(params["beta"])
        )
    if dist_id == "StretchedBeta":
        lo, hi = float(params["min"]), float(params["max"])
        return lo + (hi - lo) * stats.beta.ppf(pa, a=float(params["alpha"]), b=float(params["beta"]))
    if dist_id == "Frechet":
        return frechet_ppf(pa, float(params["alpha"]), float(params["sigma"]), float(params["theta"]))
    if dist_id == "Pareto":
        return pareto_ppf(pa, float(params["alpha"]), float(params["beta"]))
    if dist_id == "Triangular":
        return triangular_ppf(pa, float(params["a"]), float(params["b"]), float(params["c"]))
    if dist_id == "Uniform":
        lo, hi = float(params["min"]), float(params["max"])
        return lo + (hi - lo) * pa
    raise ValueError(f"Unsupported distribution: {dist_id!r}")


def eval_rvs(
    dist_id: str,
    parametrization: str,
    params: Mapping[str, float],
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fast vectorized random variate sampling for parametric bootstrap & data generation."""
    if dist_id in _SHIFTED_TO_BASE:
        shift = float(params["shift"])
        base_params = {k: v for k, v in params.items() if k != "shift"}
        return shift + eval_rvs(_SHIFTED_TO_BASE[dist_id], parametrization, base_params, size, rng)

    if dist_id == "SkewT":
        return skewt_rvs(rng, size, float(params["xi"]), float(params["omega"]), float(params["alpha"]), float(params["nu"]))
    if dist_id == "Wald":
        if parametrization == "mu":
            mu, lam = float(params["mu"]), float(params["lambda"])
        else:
            nu, alpha, sigma = float(params["nu"]), float(params["alpha"]), float(params["sigma"])
            mu, lam = alpha / nu, (alpha / sigma) ** 2
        return wald_rvs(rng, size, mu, lam)
    if dist_id == "SkewNormal":
        alpha = float(params["alpha"])
        delta = alpha / math.hypot(1.0, alpha)
        z0 = rng.standard_normal(size)
        z1 = rng.standard_normal(size)
        return float(params["xi"]) + float(params["omega"]) * (
            delta * np.abs(z0) + math.sqrt(max(0.0, 1.0 - delta * delta)) * z1
        )
    if dist_id == "StandardNormal":
        return rng.standard_normal(size)
    if dist_id == "Normal":
        mu = float(params["mu"])
        sd = (
            float(params["sigma"])
            if parametrization == "sigma"
            else (math.sqrt(float(params["sigma2"])) if parametrization == "sigma2" else 1.0 / math.sqrt(float(params["tau"])))
        )
        return rng.normal(mu, sd, size=size)
    if dist_id == "Gamma":
        alpha = float(params["alpha"])
        scale = (
            float(params["theta"])
            if parametrization == "theta"
            else (1.0 / float(params["lambda"]) if parametrization == "lambda" else float(params["mu"]) / alpha)
        )
        return rng.gamma(alpha, scale, size=size)
    if dist_id == "InverseGamma":
        alpha = float(params["alpha"])
        scale = (
            float(params["theta"])
            if parametrization == "theta"
            else (1.0 / float(params["lambda"]) if parametrization == "lambda" else float(params["mu"]) * (alpha - 1.0))
        )
        return scale / rng.gamma(alpha, 1.0, size=size)
    if dist_id == "Exponential":
        scale = 1.0 / float(params["lambda"]) if parametrization == "lambda" else float(params["beta"])
        return rng.exponential(scale, size=size)
    if dist_id == "LogNormal":
        return np.exp(rng.normal(float(params["mu"]), float(params["sigma"]), size=size))
    if dist_id == "Beta":
        return rng.beta(float(params["alpha"]), float(params["beta"]), size=size)
    if dist_id == "StretchedBeta":
        lo, hi = float(params["min"]), float(params["max"])
        return lo + (hi - lo) * rng.beta(float(params["alpha"]), float(params["beta"]), size=size)
    if dist_id == "Uniform":
        return rng.uniform(float(params["min"]), float(params["max"]), size=size)
    # Exact inverse-transform sampling for all other families
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=size)
    return eval_ppf(dist_id, parametrization, params, u)


# ── Support Validation & Analytic / Multi-Start MLE Fitting ──────────────────


def check_data_support(
    x: np.ndarray,
    dist_id: str,
    parametrization: str,
    fixed_params: Mapping[str, float],
) -> str | None:
    """Check whether observed data `x` satisfies the support constraints of `dist_id`."""
    spec = CCD_SPECS[dist_id]
    xmin = float(np.min(x))
    xmax = float(np.max(x))

    if spec.support_kind == "pos" and xmin <= 0.0:
        return f"{spec.display_name} requires strictly positive data (x > 0), but min(x) = {xmin:.4g}."
    if spec.support_kind == "nonneg" and xmin < 0.0:
        return f"{spec.display_name} requires non-negative data (x ≥ 0), but min(x) = {xmin:.4g}."
    if spec.support_kind == "unit" and (xmin < 0.0 or xmax > 1.0):
        return f"{spec.display_name} requires data in [0, 1], but observed range is [{xmin:.4g}, {xmax:.4g}]."
    if spec.support_kind == "shifted_pos" and "shift" in fixed_params:
        s = float(fixed_params["shift"])
        if xmin <= s:
            return f"{spec.display_name} with fixed shift = {s:.4g} requires x > {s:.4g}, but min(x) = {xmin:.4g}."
    if spec.support_kind == "shifted_nonneg" and "shift" in fixed_params:
        s = float(fixed_params["shift"])
        if xmin < s:
            return f"{spec.display_name} with fixed shift = {s:.4g} requires x ≥ {s:.4g}, but min(x) = {xmin:.4g}."
    if dist_id == "Pareto":
        if xmin <= 0.0:
            return f"Pareto requires strictly positive data (x > 0), but min(x) = {xmin:.4g}."
        if "beta" in fixed_params:
            b = float(fixed_params["beta"])
            if xmin < b:
                return f"Pareto with fixed scale β = {b:.4g} requires x ≥ {b:.4g}, but min(x) = {xmin:.4g}."
    if dist_id == "Frechet" and "theta" in fixed_params:
        th = float(fixed_params["theta"])
        if xmin <= th:
            return f"Fréchet with fixed location θ = {th:.4g} requires x > {th:.4g}, but min(x) = {xmin:.4g}."
    if dist_id == "Uniform":
        if "min" in fixed_params and xmin < float(fixed_params["min"]):
            return f"Uniform with fixed min = {fixed_params['min']:.4g} requires x ≥ min, but min(x) = {xmin:.4g}."
        if "max" in fixed_params and xmax > float(fixed_params["max"]):
            return f"Uniform with fixed max = {fixed_params['max']:.4g} requires x ≤ max, but max(x) = {xmax:.4g}."
    if dist_id == "StretchedBeta":
        if "min" in fixed_params and xmin < float(fixed_params["min"]):
            return f"Stretched beta with fixed min = {fixed_params['min']:.4g} requires x ≥ min, but min(x) = {xmin:.4g}."
        if "max" in fixed_params and xmax > float(fixed_params["max"]):
            return f"Stretched beta with fixed max = {fixed_params['max']:.4g} requires x ≤ max, but max(x) = {xmax:.4g}."
    if dist_id == "Triangular":
        if "a" in fixed_params and xmin < float(fixed_params["a"]):
            return f"Triangular with fixed a = {fixed_params['a']:.4g} requires x ≥ a, but min(x) = {xmin:.4g}."
        if "b" in fixed_params and xmax > float(fixed_params["b"]):
            return f"Triangular with fixed b = {fixed_params['b']:.4g} requires x ≤ b, but max(x) = {xmax:.4g}."
    if dist_id == "Amoroso" and "a" in fixed_params:
        a = float(fixed_params["a"])
        if "theta" in fixed_params:
            th = float(fixed_params["theta"])
            if th > 0 and xmin <= a:
                return f"Amoroso with fixed a = {a:.4g}, θ > 0 requires x > a, but min(x) = {xmin:.4g}."
            if th < 0 and xmax >= a:
                return f"Amoroso with fixed a = {a:.4g}, θ < 0 requires x < a, but max(x) = {xmax:.4g}."
        elif xmin <= a <= xmax:
            return f"Amoroso with fixed a = {a:.4g} requires all data strictly above or strictly below a, but observed range is [{xmin:.4g}, {xmax:.4g}]."
    return None


def _gamma_mle_positive(y: np.ndarray) -> tuple[float, float]:
    """Exact globally-optimal Gamma(shape=alpha, scale=theta) MLE on strictly positive `y`."""
    y_mean = float(np.mean(y))
    s = math.log(y_mean) - float(np.mean(np.log(y)))
    if s <= 1e-14:
        return 1e4, y_mean / 1e4
    # Minka / Choi-Wette approximation + Newton refinement to 1e-13
    alpha = (3.0 - s + math.sqrt((s - 3.0) ** 2 + 24.0 * s)) / (12.0 * s)
    alpha = max(alpha, 1e-6)
    for _ in range(30):
        g = math.log(alpha) - float(special.digamma(alpha)) - s
        dg = 1.0 / alpha - float(special.polygamma(1, alpha))
        if abs(dg) < 1e-18:
            break
        step = g / dg
        alpha_new = alpha - step
        if alpha_new <= 0.0:
            alpha = 0.5 * alpha
        else:
            alpha = alpha_new
        if abs(step) <= 1e-13 * max(1.0, alpha):
            break
    theta = y_mean / alpha
    return float(alpha), float(theta)


def _weibull_mle_positive(y: np.ndarray) -> tuple[float, float]:
    """Exact globally-optimal Weibull(shape=k, scale=lam) MLE on strictly positive `y`."""
    ly = np.log(y)
    mean_ly = float(np.mean(ly))
    sd_ly = float(np.std(ly))
    if sd_ly <= 1e-14:
        return 100.0, float(np.mean(y))
    k0 = max(0.05, math.pi / (math.sqrt(6.0) * sd_ly))

    def _score(k: float) -> float:
        zk = k * (ly - mean_ly)
        zk_shift = zk - np.max(zk)
        w = np.exp(zk_shift)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            return 0.0
        return 1.0 / k + mean_ly - float(np.sum(w * ly)) / w_sum

    lo = k0 * 0.1
    while _score(lo) < 0.0 and lo > 1e-6:
        lo *= 0.25
    hi = k0 * 4.0
    while _score(hi) > 0.0 and hi < 1e4:
        hi *= 2.0
    try:
        k_hat = float(optimize.brentq(_score, lo, hi, xtol=1e-12, rtol=1e-12))
    except Exception:
        k_hat = k0
    lam_hat = float(np.exp(mean_ly + (math.log(float(np.mean(np.exp(k_hat * (ly - mean_ly)))))) / k_hat))
    return k_hat, lam_hat


def _analytic_mle(
    x: np.ndarray,
    dist_id: str,
    parametrization: str,
    fixed_params: Mapping[str, float],
) -> dict[str, float] | None:
    """Return exact closed-form / 1D-exact MLE dict if available for `(dist_id, fixed_params)`."""
    n = len(x)
    if dist_id == "StandardNormal":
        return {}

    if dist_id == "Normal":
        mu = float(fixed_params["mu"]) if "mu" in fixed_params else float(np.mean(x))
        scale_key = parametrization  # "sigma", "sigma2", "tau"
        if scale_key in fixed_params:
            return {"mu": mu, scale_key: float(fixed_params[scale_key])}
        s2 = max(float(np.mean((x - mu) ** 2)), 1e-15)
        if scale_key == "sigma":
            return {"mu": mu, "sigma": math.sqrt(s2)}
        if scale_key == "sigma2":
            return {"mu": mu, "sigma2": s2}
        return {"mu": mu, "tau": 1.0 / s2}

    if dist_id == "Laplace":
        mu = float(fixed_params["mu"]) if "mu" in fixed_params else float(np.median(x))
        beta = float(fixed_params["beta"]) if "beta" in fixed_params else max(float(np.mean(np.abs(x - mu))), 1e-12)
        return {"mu": mu, "beta": beta}

    if dist_id == "Exponential":
        if fixed_params:
            return dict(fixed_params)
        m = max(float(np.mean(x)), 1e-15)
        return {"lambda": 1.0 / m} if parametrization == "lambda" else {"beta": m}

    if dist_id == "ShiftedExponential":
        s = float(fixed_params["shift"]) if "shift" in fixed_params else float(np.min(x))
        scale_key = "lambda" if parametrization == "lambda" else "beta"
        if scale_key in fixed_params:
            return {scale_key: float(fixed_params[scale_key]), "shift": s}
        m = max(float(np.mean(x - s)), 1e-12)
        return {scale_key: (1.0 / m if scale_key == "lambda" else m), "shift": s}

    if dist_id == "LogNormal":
        lx = np.log(x)
        mu = float(fixed_params["mu"]) if "mu" in fixed_params else float(np.mean(lx))
        sigma = float(fixed_params["sigma"]) if "sigma" in fixed_params else max(math.sqrt(float(np.mean((lx - mu) ** 2))), 1e-12)
        return {"mu": mu, "sigma": sigma}

    if dist_id == "Gamma" and not fixed_params:
        alpha, theta = _gamma_mle_positive(x)
        if parametrization == "theta":
            return {"alpha": alpha, "theta": theta}
        if parametrization == "lambda":
            return {"alpha": alpha, "lambda": 1.0 / theta}
        return {"alpha": alpha, "mu": alpha * theta}

    if dist_id == "Gamma" and "alpha" in fixed_params and len(fixed_params) == 1:
        alpha = float(fixed_params["alpha"])
        mean_x = float(np.mean(x))
        if parametrization == "theta":
            return {"alpha": alpha, "theta": mean_x / alpha}
        if parametrization == "lambda":
            return {"alpha": alpha, "lambda": alpha / mean_x}
        return {"alpha": alpha, "mu": mean_x}

    if dist_id == "InverseGamma" and not fixed_params:
        alpha, gam_scale = _gamma_mle_positive(1.0 / x)
        # 1/X ~ Gamma(alpha, scale=gam_scale) => rate = 1/gam_scale = InvGamma scale theta!
        theta = 1.0 / gam_scale
        if parametrization == "theta":
            return {"alpha": alpha, "theta": theta}
        if parametrization == "lambda":
            return {"alpha": alpha, "lambda": 1.0 / theta}
        if alpha > 1.0:
            return {"alpha": alpha, "mu": theta / (alpha - 1.0)}
        return None  # falls through to constrained optimizer enforcing alpha > 1

    if dist_id == "InverseGamma" and "alpha" in fixed_params and len(fixed_params) == 1:
        alpha = float(fixed_params["alpha"])
        inv_mean = float(np.mean(1.0 / x))
        theta = alpha / inv_mean
        if parametrization == "theta":
            return {"alpha": alpha, "theta": theta}
        if parametrization == "lambda":
            return {"alpha": alpha, "lambda": 1.0 / theta}
        if alpha > 1.0:
            return {"alpha": alpha, "mu": theta / (alpha - 1.0)}
        return None

    if dist_id == "Weibull" and not fixed_params:
        k, lam = _weibull_mle_positive(x)
        return {"shape": k, "scale": lam}

    if dist_id == "Weibull" and "shape" in fixed_params and len(fixed_params) == 1:
        k = float(fixed_params["shape"])
        lam = float(np.mean(np.power(x, k)) ** (1.0 / k))
        return {"shape": k, "scale": lam}

    if dist_id == "Wald" and parametrization == "mu":
        mu = float(fixed_params["mu"]) if "mu" in fixed_params else float(np.mean(x))
        if "lambda" in fixed_params:
            return {"mu": mu, "lambda": float(fixed_params["lambda"])}
        denom = float(np.mean(((x - mu) ** 2) / (mu * mu * x)))
        lam = 1.0 / max(denom, 1e-12)
        return {"mu": mu, "lambda": lam}

    if dist_id == "Pareto":
        beta = float(fixed_params["beta"]) if "beta" in fixed_params else float(np.min(x))
        if "alpha" in fixed_params:
            return {"alpha": float(fixed_params["alpha"]), "beta": beta}
        denom = float(np.sum(np.log(x / beta)))
        if denom <= 1e-15:
            return None
        return {"alpha": n / denom, "beta": beta}

    if dist_id == "Uniform":
        lo = float(fixed_params["min"]) if "min" in fixed_params else float(np.min(x))
        hi = float(fixed_params["max"]) if "max" in fixed_params else float(np.max(x))
        if lo < hi:
            return {"min": lo, "max": hi}
        return None

    return None


def _smart_initial_candidates(
    x: np.ndarray,
    dist_id: str,
    parametrization: str,
    user_init: Mapping[str, float],
    fixed_params: Mapping[str, float],
) -> list[dict[str, float]]:
    """Generate diverse, data-adaptive starting points inside the valid support."""
    xmin, xmax = float(np.min(x)), float(np.max(x))
    mean_x = float(np.mean(x))
    med_x = float(np.median(x))
    sd_x = max(float(np.std(x, ddof=1)) if len(x) > 1 else 1.0, 1e-4)
    iqr_x = max(float(np.percentile(x, 75) - np.percentile(x, 25)), 1e-4)
    span = max(xmax - xmin, 1e-4)

    cands: list[dict[str, float]] = [dict(user_init)]

    if dist_id in _SHIFTED_TO_BASE:
        base_id = _SHIFTED_TO_BASE[dist_id]
        for frac in (0.01, 0.1, 0.5):
            s = float(fixed_params["shift"]) if "shift" in fixed_params else (xmin - frac * sd_x)
            y = x - s
            if float(np.min(y)) <= 0.0:
                continue
            base_fixed = {k: v for k, v in fixed_params.items() if k != "shift"}
            base_user = {k: v for k, v in user_init.items() if k != "shift"}
            base_fit = _analytic_mle(y, base_id, parametrization, base_fixed)
            if base_fit is not None:
                c = dict(base_fit)
                c["shift"] = s
                cands.append(c)
            else:
                for bc in _smart_initial_candidates(y, base_id, parametrization, base_user, base_fixed)[:2]:
                    bc["shift"] = s
                    cands.append(bc)
        return cands

    if dist_id == "Normal":
        s2 = max(sd_x * sd_x, 1e-6)
        cands.append({"mu": mean_x, "sigma": sd_x, "sigma2": s2, "tau": 1.0 / s2})
    elif dist_id == "StandardT":
        cands.extend([{"nu": 2.0}, {"nu": 5.0}, {"nu": 20.0}])
    elif dist_id == "StudentT":
        cands.extend(
            [
                {"nu": 5.0, "mu": med_x, "sigma": max(iqr_x / 1.35, 1e-3)},
                {"nu": 20.0, "mu": mean_x, "sigma": sd_x},
                {"nu": 2.0, "mu": med_x, "sigma": max(iqr_x / 2.0, 1e-3)},
            ]
        )
    elif dist_id == "NoncentralT":
        cands.extend([{"nu": 5.0, "kappa": mean_x}, {"nu": 15.0, "kappa": med_x}])
    elif dist_id == "NoncentralStudentT":
        cands.extend(
            [
                {"nu": 5.0, "kappa": 0.0, "mu": med_x, "sigma": sd_x},
                {"nu": 10.0, "kappa": 0.5, "mu": mean_x - 0.5 * sd_x, "sigma": sd_x},
            ]
        )
    elif dist_id == "Cauchy":
        cands.extend([{"mu": med_x, "sigma": max(iqr_x / 2.0, 1e-3)}, {"mu": mean_x, "sigma": sd_x}])
    elif dist_id == "Gumbel":
        b0 = max(sd_x * math.sqrt(6.0) / math.pi, 1e-3)
        cands.append({"mu": mean_x - _EULER_GAMMA * b0, "beta": b0})
    elif dist_id == "Logistic":
        cands.append({"mu": med_x, "sigma": max(sd_x * math.sqrt(3.0) / math.pi, 1e-3)})
    elif dist_id == "SkewedGeneralizedT":
        cands.extend(
            [
                {"mu": med_x, "sigma": sd_x, "lambda": 0.0, "p": 2.0, "q": 5.0},
                {"mu": mean_x, "sigma": sd_x * 0.8, "lambda": 0.0, "p": 2.0, "q": 2.0},
            ]
        )
    elif dist_id == "SymmetricGeneralizedNormal":
        cands.extend(
            [
                {"mu": mean_x, "alpha": sd_x * math.sqrt(2.0), "beta": 2.0},
                {"mu": med_x, "alpha": max(float(np.mean(np.abs(x - med_x))), 1e-3), "beta": 1.0},
            ]
        )
    elif dist_id == "SkewNormal":
        skew = float(stats.skew(x)) if len(x) > 2 else 0.0
        a0 = 2.0 if skew > 0.2 else (-2.0 if skew < -0.2 else 0.0)
        cands.extend(
            [
                {"xi": mean_x, "omega": sd_x, "alpha": a0},
                {"xi": med_x, "omega": sd_x, "alpha": 0.0},
                {"xi": mean_x - 0.5 * sd_x, "omega": sd_x * 1.2, "alpha": 2.0},
                {"xi": mean_x + 0.5 * sd_x, "omega": sd_x * 1.2, "alpha": -2.0},
            ]
        )
    elif dist_id == "SkewCauchy":
        sc = max(iqr_x / 2.0, 1e-3)
        cands.extend([{"xi": med_x, "omega": sc, "alpha": 0.0}, {"xi": med_x, "omega": sc, "alpha": 1.0}])
    elif dist_id == "SkewT":
        cands.extend(
            [
                {"xi": med_x, "omega": sd_x, "alpha": 0.0, "nu": 5.0},
                {"xi": mean_x, "omega": sd_x, "alpha": 1.0, "nu": 10.0},
            ]
        )
    elif dist_id == "Shash":
        cands.extend(
            [
                {"mu": mean_x, "sigma": sd_x, "epsilon": 0.0, "delta": 1.0},
                {"mu": med_x, "sigma": max(iqr_x / 1.35, 1e-3), "epsilon": 0.0, "delta": 1.0},
            ]
        )
    elif dist_id == "Beta":
        m = min(max(mean_x, 1e-3), 1.0 - 1e-3)
        v = min(max(sd_x * sd_x, 1e-5), m * (1.0 - m) * 0.95)
        common = max(m * (1.0 - m) / v - 1.0, 0.2)
        cands.extend([{"alpha": max(m * common, 0.1), "beta": max((1.0 - m) * common, 0.1)}, {"alpha": 1.0, "beta": 1.0}])
    elif dist_id == "BetaPrime":
        u = np.clip(x / (1.0 + x), 1e-6, 1.0 - 1e-6)
        m = float(np.mean(u))
        v = max(float(np.var(u)), 1e-5)
        common = max(m * (1.0 - m) / v - 1.0, 0.5)
        cands.append({"alpha": max(m * common, 0.2), "beta": max((1.0 - m) * common, 0.2)})
    elif dist_id == "CentralF":
        cands.extend([{"nu1": 5.0, "nu2": 5.0}, {"nu1": 2.0, "nu2": 10.0}, {"nu1": 10.0, "nu2": 10.0}])
    elif dist_id == "NoncentralF":
        cands.extend([{"nu1": 5.0, "nu2": 5.0, "kappa": 0.5}, {"nu1": 5.0, "nu2": 10.0, "kappa": 2.0}])
    elif dist_id == "ChiSquared":
        cands.extend([{"nu": max(mean_x, 0.2)}, {"nu": max(med_x + 0.67, 0.2)}])
    elif dist_id == "NoncentralChiSquared":
        cands.extend(
            [
                {"nu": max(mean_x * 0.8, 0.5), "kappa": max(mean_x * 0.2, 0.1)},
                {"nu": max(mean_x, 0.5), "kappa": 0.01},
            ]
        )
    elif dist_id == "Gamma":
        a, th = _gamma_mle_positive(x)
        cands.append({"alpha": a, "theta": th, "lambda": 1.0 / th, "mu": a * th})
    elif dist_id == "InverseGamma":
        a, gs = _gamma_mle_positive(1.0 / x)
        th = 1.0 / gs
        a_mu = max(a, 1.2)
        cands.append({"alpha": a_mu if parametrization == "mu" else a, "theta": th, "lambda": 1.0 / th, "mu": th / max(a_mu - 1.0, 0.2)})
    elif dist_id == "Gompertz":
        cands.extend(
            [
                {"eta": 1.0, "beta": max(1.0 / max(mean_x, 1e-3), 1e-3)},
                {"eta": 0.2, "beta": max(1.0 / max(sd_x, 1e-3), 1e-3)},
                {"eta": 2.0, "beta": max(0.5 / max(mean_x, 1e-3), 1e-3)},
            ]
        )
    elif dist_id == "LogLogistic":
        lx = np.log(x)
        mu0 = float(np.median(lx))
        sig0 = max(float(np.std(lx)) * math.sqrt(3.0) / math.pi, 1e-3)
        cands.append({"mu": mu0, "sigma": sig0, "alpha": math.exp(mu0), "beta": 1.0 / sig0})
    elif dist_id == "Wald":
        m = max(mean_x, 1e-4)
        denom = max(float(np.mean(((x - m) ** 2) / (m * m * x))), 1e-6)
        lam = 1.0 / denom
        alpha0 = math.sqrt(lam)
        cands.append({"mu": m, "lambda": lam, "nu": alpha0 / m, "alpha": alpha0, "sigma": 1.0})
    elif dist_id == "Weibull":
        k, lam = _weibull_mle_positive(x)
        cands.append({"shape": k, "scale": lam})
    elif dist_id == "Amoroso":
        # Check positive theta default vs negative theta
        a0 = float(fixed_params["a"]) if "a" in fixed_params else (xmin - 0.1 * sd_x)
        th0 = float(fixed_params["theta"]) if "theta" in fixed_params else sd_x
        if th0 < 0.0 and "a" not in fixed_params:
            a0 = xmax + 0.1 * sd_x
        cands.extend(
            [
                {"a": a0, "theta": th0, "alpha": 2.0, "beta": 1.0},
                {"a": a0, "theta": (sd_x * 0.5 if th0 > 0 else -sd_x * 0.5), "alpha": 3.0, "beta": 1.5},
            ]
        )
    elif dist_id == "StretchedBeta":
        lo0 = float(fixed_params["min"]) if "min" in fixed_params else (xmin - 0.05 * span)
        hi0 = float(fixed_params["max"]) if "max" in fixed_params else (xmax + 0.05 * span)
        cands.extend(
            [
                {"alpha": 2.0, "beta": 2.0, "min": lo0, "max": hi0},
                {"alpha": 1.5, "beta": 1.5, "min": xmin - 0.15 * span, "max": xmax + 0.15 * span},
            ]
        )
    elif dist_id == "Frechet":
        th0 = float(fixed_params["theta"]) if "theta" in fixed_params else (xmin - 0.2 * sd_x)
        cands.extend(
            [
                {"alpha": 2.0, "sigma": max(med_x - th0, 1e-3), "theta": th0},
                {"alpha": 3.0, "sigma": sd_x, "theta": xmin - 0.5 * sd_x},
            ]
        )
    elif dist_id == "Triangular":
        lo0 = float(fixed_params["a"]) if "a" in fixed_params else (xmin - 0.05 * span)
        hi0 = float(fixed_params["b"]) if "b" in fixed_params else (xmax + 0.05 * span)
        c0 = float(fixed_params["c"]) if "c" in fixed_params else min(max(med_x, lo0 + 1e-4), hi0 - 1e-4)
        cands.extend(
            [
                {"a": lo0, "b": hi0, "c": c0},
                {"a": xmin - 0.1 * span, "b": xmax + 0.1 * span, "c": min(max(mean_x, xmin), xmax)},
            ]
        )
    return cands


@dataclass
class FitResult:
    dist_id: str
    parametrization: str
    params: dict[str, float]
    fixed: dict[str, bool]
    se: dict[str, float | None]
    log_lik: float
    aic: float
    bic: float
    n_par: int
    converged: bool
    message: str = ""


_BOUNDARY_CONSTRAINED_DISTS: frozenset[str] = frozenset(
    {
        "Triangular",
        "StretchedBeta",
        "Amoroso",
        "Frechet",
        *_SHIFTED_TO_BASE.keys(),
    }
)


def _clamp_to_bounds(val: float, lo: float | None, hi: float | None) -> float:
    """Clamp an initial parameter coordinate safely inside `[lo, hi]`."""
    if lo is not None and hi is not None:
        if lo >= hi:
            return lo
        margin = min(1e-4 * max(1.0, abs(lo), abs(hi)), 0.25 * (hi - lo))
        if val < lo:
            return lo + margin
        if val > hi:
            return hi - margin
        return val
    if lo is not None and val < lo:
        return lo + 1e-4 * max(1.0, abs(lo))
    if hi is not None and val > hi:
        return hi - 1e-4 * max(1.0, abs(hi))
    return val


def _build_free_bounds(
    x: np.ndarray,
    dist_id: str,
    pspecs: tuple[ParamSpec, ...],
    free_keys: list[str],
    user_init: Mapping[str, float],
    fixed_vals: Mapping[str, float] | None = None,
) -> list[tuple[float | None, float | None]]:
    xmin, xmax = float(np.min(x)), float(np.max(x))
    span = max(xmax - xmin, 1.0)
    eps = 1e-8 * max(1.0, abs(xmin), abs(xmax))
    bounds: list[tuple[float | None, float | None]] = []
    spec_map = {ps.key: ps for ps in pspecs}
    fixed = fixed_vals or {}

    for k in free_keys:
        ps = spec_map[k]
        lo: float | None = None if math.isinf(ps.lower) else (ps.lower + 1e-7 if ps.strict_lower else ps.lower)
        hi: float | None = None if math.isinf(ps.upper) else (ps.upper - 1e-7 if ps.strict_upper else ps.upper)

        if dist_id in _SHIFTED_TO_BASE and k == "shift":
            hi = xmin - eps
            lo = xmin - 100.0 * span
        elif dist_id == "Frechet" and k == "theta":
            hi = xmin - eps
            lo = xmin - 100.0 * span
        elif dist_id == "Amoroso":
            if "theta" in fixed:
                th_pos = float(fixed["theta"]) >= 0.0
            elif "a" in fixed:
                a_fix = float(fixed["a"])
                if a_fix <= xmin:
                    th_pos = True
                elif a_fix >= xmax:
                    th_pos = False
                else:
                    th_pos = float(user_init.get("theta", 1.0)) >= 0.0
            else:
                th_pos = float(user_init.get("theta", 1.0)) >= 0.0
            if k == "theta":
                if th_pos:
                    lo = 1e-7
                else:
                    hi = -1e-7
            elif k == "a":
                if th_pos:
                    hi = xmin - eps
                else:
                    lo = xmax + eps
            elif k == "beta":
                if float(user_init.get("beta", 1.0)) >= 0.0:
                    lo = 1e-5
                else:
                    hi = -1e-5
        elif dist_id == "StretchedBeta":
            if k == "min":
                hi = xmin - eps
                if "max" in fixed:
                    hi = min(hi, float(fixed["max"]) - eps)
                lo = min(xmin - 20.0 * span, hi - 20.0 * span)
            elif k == "max":
                lo = xmax + eps
                if "min" in fixed:
                    lo = max(lo, float(fixed["min"]) + eps)
                hi = max(xmax + 20.0 * span, lo + 20.0 * span)
        elif dist_id == "Triangular":
            if k == "a":
                hi = xmin - eps
                if "c" in fixed:
                    hi = min(hi, float(fixed["c"]))
                if "b" in fixed:
                    hi = min(hi, float(fixed["b"]) - eps)
                lo = min(xmin - 10.0 * span, hi - 10.0 * span)
            elif k == "b":
                lo = xmax + eps
                if "c" in fixed:
                    lo = max(lo, float(fixed["c"]))
                if "a" in fixed:
                    lo = max(lo, float(fixed["a"]) + eps)
                hi = max(xmax + 10.0 * span, lo + 10.0 * span)
            elif k == "c":
                # Mode MLE always lies in [xmin, xmax] (log-lik is strictly monotone in c outside [xmin, xmax]),
                # and keeping c inside [xmin, xmax] guarantees a < c < b everywhere in the box (no penalty wall).
                lo = xmin
                hi = xmax
                a_at_xmin = "a" in fixed and float(fixed["a"]) >= xmin
                b_at_xmax = "b" in fixed and float(fixed["b"]) <= xmax
                if a_at_xmin and not b_at_xmax:
                    hi = xmin
                elif b_at_xmax and not a_at_xmin:
                    lo = xmax
        elif dist_id == "Pareto" and k == "beta":
            hi = xmin
            lo = min(1e-8, 0.1 * xmin) if xmin > 0.0 else 1e-8
        elif dist_id == "Uniform":
            if k == "min":
                hi = xmin
                if "max" in fixed:
                    hi = min(hi, float(fixed["max"]) - eps)
            elif k == "max":
                lo = xmax
                if "min" in fixed:
                    lo = max(lo, float(fixed["min"]) + eps)
        bounds.append((lo, hi))
    return bounds


def fit_continuous_mle(
    x: np.ndarray,
    dist_id: str,
    parametrization: str = "",
    init_params: Mapping[str, float] | None = None,
    fixed_mask: Mapping[str, bool] | None = None,
    *,
    compute_se: bool = True,
    max_restarts: int = 5,
) -> FitResult:
    """Fit any of the 43 continuous `DistributionS7` distributions via MLE with arbitrary fixed params."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    param_key, pspecs = resolve_parametrization(dist_id, parametrization)

    params_init: dict[str, float] = {}
    fixed: dict[str, bool] = {}
    for ps in pspecs:
        params_init[ps.key] = float(init_params[ps.key]) if (init_params and ps.key in init_params) else ps.default
        fixed[ps.key] = bool(fixed_mask.get(ps.key, False)) if fixed_mask else False

    fixed_vals = {k: params_init[k] for k, is_fix in fixed.items() if is_fix}
    free_keys = [ps.key for ps in pspecs if not fixed[ps.key]]

    # Validate fixed parameter values and data support
    if fixed_vals:
        for ps in pspecs:
            if not fixed[ps.key]:
                continue
            v = fixed_vals[ps.key]
            if not math.isfinite(v):
                raise ValueError(f"Fixed parameter '{ps.key}' for {dist_id} must be finite.")
            if (ps.strict_lower and v <= ps.lower) or (not ps.strict_lower and v < ps.lower):
                raise ValueError(f"Fixed parameter '{ps.key}' = {v} violates lower bound ({ps.lower}).")
            if (ps.strict_upper and v >= ps.upper) or (not ps.strict_upper and v > ps.upper):
                raise ValueError(f"Fixed parameter '{ps.key}' = {v} violates upper bound ({ps.upper}).")

    sup_err = check_data_support(arr, dist_id, param_key, fixed_vals)
    if sup_err is not None:
        raise ValueError(sup_err)

    def _assemble(free_vec: np.ndarray) -> dict[str, float]:
        d = dict(fixed_vals)
        for k, v in zip(free_keys, free_vec.tolist()):
            d[k] = float(v)
        return d

    def _nll(free_vec: np.ndarray) -> float:
        d = _assemble(free_vec)
        if validate_params(dist_id, param_key, d) is not None:
            return 1e30
        lp = eval_logpdf(dist_id, param_key, d, arr)
        if not np.all(np.isfinite(lp)):
            return 1e30
        val = -float(np.sum(lp))
        return val if math.isfinite(val) else 1e30

    # Zero free parameters (e.g. StandardNormal or all parameters fixed)
    if not free_keys:
        verr = validate_params(dist_id, param_key, fixed_vals)
        if verr is not None:
            raise ValueError(verr)
        lp = eval_logpdf(dist_id, param_key, fixed_vals, arr)
        if not np.all(np.isfinite(lp)):
            raise ValueError(f"Log-likelihood is not finite for {CCD_SPECS[dist_id].display_name} with the fixed parameters.")
        ll = float(np.sum(lp))
        return FitResult(
            dist_id=dist_id,
            parametrization=param_key,
            params=dict(fixed_vals),
            fixed=fixed,
            se={},
            log_lik=ll,
            aic=-2.0 * ll,
            bic=-2.0 * ll,
            n_par=0,
            converged=True,
        )

    # 1. Try exact analytic / 1D-exact MLE first
    analytic = _analytic_mle(arr, dist_id, param_key, fixed_vals)
    best_params: dict[str, float] | None = None
    best_nll = math.inf
    converged = False

    if analytic is not None:
        cand_vec = np.array([analytic[k] for k in free_keys], dtype=np.float64)
        cand_nll = _nll(cand_vec)
        if math.isfinite(cand_nll) and cand_nll < 1e29:
            best_params = analytic
            best_nll = cand_nll
            converged = True

    bounds = _build_free_bounds(arr, dist_id, pspecs, free_keys, params_init, fixed_vals=fixed_vals)

    # 2. If not solved analytically, run robust multi-start optimization
    if best_params is None:
        # Special 1D profile MLE for ShiftedLogNormal when mu & sigma are free
        if dist_id == "ShiftedLogNormal" and not fixed.get("mu") and not fixed.get("sigma") and not fixed.get("shift"):
            xmin = float(np.min(arr))
            span = max(float(np.max(arr)) - xmin, 1.0)

            def _prof_nll(s: float) -> float:
                y = arr - s
                if np.any(y <= 0.0):
                    return 1e30
                ly = np.log(y)
                mu_s = float(np.mean(ly))
                sig_s = max(math.sqrt(float(np.mean((ly - mu_s) ** 2))), 1e-12)
                lp = -ly - math.log(sig_s) - 0.5 * math.log(2.0 * math.pi) - 0.5 * ((ly - mu_s) / sig_s) ** 2
                return -float(np.sum(lp))

            res1d = optimize.minimize_scalar(
                _prof_nll,
                bounds=(xmin - 50.0 * span, xmin - 1e-7 * span),
                method="bounded",
                options={"xatol": 1e-10},
            )
            if res1d.success and math.isfinite(float(res1d.fun)):
                s_hat = float(res1d.x)
                ly = np.log(arr - s_hat)
                mu_hat = float(np.mean(ly))
                sig_hat = max(math.sqrt(float(np.mean((ly - mu_hat) ** 2))), 1e-12)
                best_params = {"mu": mu_hat, "sigma": sig_hat, "shift": s_hat}
                best_nll = float(res1d.fun)
                converged = True

    if best_params is None:
        raw_cands = _smart_initial_candidates(arr, dist_id, param_key, params_init, fixed_vals)
        starts: list[np.ndarray] = []
        for c in raw_cands[:max_restarts]:
            vec = [
                _clamp_to_bounds(float(c.get(k, params_init[k])), bounds[idx][0], bounds[idx][1])
                for idx, k in enumerate(free_keys)
            ]
            starts.append(np.array(vec, dtype=np.float64))

        best_vec: np.ndarray | None = None
        for s_idx, x0 in enumerate(starts):
            jasp.check_cancelled()
            # Evaluate initial point; if invalid skip L-BFGS-B start unless fallback
            f0 = _nll(x0)
            if math.isfinite(f0) and f0 < best_nll and f0 < 1e29:
                best_nll = f0
                best_vec = x0.copy()
                best_params = _assemble(x0)
                converged = False
            if f0 >= 1e29 and s_idx > 0:
                continue
            try:
                res = optimize.minimize(
                    _nll,
                    x0,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 400},
                )
                fun_val = float(res.fun)
                nit = int(getattr(res, "nit", 0))
                moved = not np.allclose(res.x, x0, rtol=1e-7, atol=1e-9)
                near_penalty = (not math.isfinite(fun_val)) or (fun_val >= 1e28)
                genuinely_converged = bool(res.success) and nit > 1 and moved and not near_penalty
                if math.isfinite(fun_val) and fun_val < 1e29:
                    if fun_val < best_nll:
                        best_nll = fun_val
                        best_vec = res.x.copy()
                        best_params = _assemble(res.x)
                        converged = genuinely_converged
                    elif genuinely_converged and abs(fun_val - best_nll) <= 1e-12 * max(1.0, abs(best_nll)):
                        converged = True
            except Exception:
                pass

        # Derivative-free fallback / refinement when L-BFGS-B stalled (nit <= 1, negligible movement,
        # or non-convergence) or for boundary-constrained families that benefit from direct search.
        needs_df = best_params is None or not converged or dist_id in _BOUNDARY_CONSTRAINED_DISTS
        if needs_df:
            x0_df = best_vec.copy() if best_vec is not None else starts[0].copy()
            df_improved = False

            try:
                jasp.check_cancelled()
                res_nm = optimize.minimize(
                    _nll,
                    x0_df,
                    method="Nelder-Mead",
                    bounds=bounds,
                    options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 1500},
                )
                nm_fun = float(res_nm.fun)
                if math.isfinite(nm_fun) and nm_fun < 1e29:
                    if nm_fun < best_nll:
                        best_nll = nm_fun
                        best_vec = res_nm.x.copy()
                        best_params = _assemble(res_nm.x)
                        converged = bool(res_nm.success)
                        df_improved = True
                    elif (
                        not converged
                        and bool(res_nm.success)
                        and abs(nm_fun - best_nll) <= 1e-9 * max(1.0, abs(best_nll))
                    ):
                        converged = True
            except Exception:
                pass

            # Secondary Powell fallback if still unconverged or infeasible
            if best_params is None or not converged:
                x0_pw = best_vec.copy() if best_vec is not None else starts[0].copy()
                try:
                    jasp.check_cancelled()
                    res_pw = optimize.minimize(
                        _nll,
                        x0_pw,
                        method="Powell",
                        bounds=bounds,
                        options={"xtol": 1e-8, "ftol": 1e-10, "maxiter": 1500},
                    )
                    pw_fun = float(res_pw.fun)
                    if math.isfinite(pw_fun) and pw_fun < 1e29:
                        if pw_fun < best_nll:
                            best_nll = pw_fun
                            best_vec = res_pw.x.copy()
                            best_params = _assemble(res_pw.x)
                            converged = bool(res_pw.success)
                            df_improved = True
                        elif (
                            not converged
                            and bool(res_pw.success)
                            and abs(pw_fun - best_nll) <= 1e-9 * max(1.0, abs(best_nll))
                        ):
                            converged = True
                except Exception:
                    pass

            # Final L-BFGS-B polish whenever derivative-free found a strictly better solution
            if df_improved and best_vec is not None:
                try:
                    jasp.check_cancelled()
                    res_p = optimize.minimize(
                        _nll,
                        best_vec,
                        method="L-BFGS-B",
                        bounds=bounds,
                        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 250},
                    )
                    p_fun = float(res_p.fun)
                    if math.isfinite(p_fun) and p_fun <= best_nll and p_fun < 1e29:
                        best_nll = p_fun
                        best_vec = res_p.x.copy()
                        best_params = _assemble(res_p.x)
                        converged = True
                except Exception:
                    pass

    if best_params is None or not math.isfinite(best_nll) or best_nll >= 1e29:
        raise ValueError(
            f"MLE optimization did not converge for {CCD_SPECS[dist_id].display_name}. "
            "Try adjusting initial parameter values or removing this distribution."
        )

    ll = -best_nll
    n_par = len(free_keys)
    aic = -2.0 * ll + 2.0 * n_par
    bic = -2.0 * ll + math.log(n) * n_par

    se_map: dict[str, float | None] = {k: None for k in free_keys}
    if compute_se and dist_id not in ("Uniform", "Pareto", "ShiftedExponential"):
        theta_hat = np.array([best_params[k] for k in free_keys], dtype=np.float64)
        vcov = compute_hessian_vcov(_nll, theta_hat, bounds=bounds)
        if vcov is not None:
            for i, k in enumerate(free_keys):
                v_ii = float(vcov[i, i])
                se_map[k] = math.sqrt(v_ii) if (math.isfinite(v_ii) and v_ii >= 0.0) else None
    elif compute_se and dist_id == "Pareto" and "alpha" in se_map:
        se_map["alpha"] = best_params["alpha"] / math.sqrt(n)

    return FitResult(
        dist_id=dist_id,
        parametrization=param_key,
        params=best_params,
        fixed=fixed,
        se=se_map,
        log_lik=ll,
        aic=aic,
        bic=bic,
        n_par=n_par,
        converged=converged,
    )


def format_full_specification(dist_id: str, parametrization: str, params: Mapping[str, float]) -> str:
    """Format full distribution specification with parameter values (matching `fullDistributionSpecification`)."""
    spec = CCD_SPECS[dist_id]
    _, pspecs = resolve_parametrization(dist_id, parametrization)
    if not pspecs:
        return spec.latex_symbol
    parts = [f"{ps.label} = {params[ps.key]:.3g}" for ps in pspecs]
    return f"{spec.display_name}({', '.join(parts)})"


__all__ = [
    "CCD_SPECS",
    "ContinuousDistSpec",
    "FitResult",
    "ParamSpec",
    "amoroso_cdf",
    "amoroso_logpdf",
    "amoroso_ppf",
    "betaprime_cdf",
    "betaprime_logpdf",
    "betaprime_ppf",
    "check_data_support",
    "eval_cdf",
    "eval_logpdf",
    "eval_pdf",
    "eval_ppf",
    "eval_rvs",
    "fit_continuous_mle",
    "format_full_specification",
    "frechet_cdf",
    "frechet_logpdf",
    "frechet_ppf",
    "gompertz_cdf",
    "gompertz_logpdf",
    "gompertz_ppf",
    "loglogistic_cdf",
    "loglogistic_logpdf",
    "loglogistic_ppf",
    "mix_norm_norm_cdf",
    "mix_norm_norm_logpdf",
    "mix_norm_norm_ppf",
    "mix_norm_unif_cdf",
    "mix_norm_unif_logpdf",
    "mix_norm_unif_ppf",
    "pareto_cdf",
    "pareto_logpdf",
    "pareto_ppf",
    "resolve_parametrization",
    "sgt_cdf",
    "sgt_logpdf",
    "sgt_ppf",
    "shash_cdf",
    "shash_logpdf",
    "shash_ppf",
    "skewcauchy_cdf",
    "skewcauchy_logpdf",
    "skewcauchy_ppf",
    "skewt_cdf",
    "skewt_logpdf",
    "skewt_ppf",
    "skewt_rvs",
    "triangular_cdf",
    "triangular_logpdf",
    "triangular_ppf",
    "validate_params",
    "wald_cdf",
    "wald_logpdf",
    "wald_ppf",
    "wald_rvs",
    "zinb_cdf",
    "zinb_logpmf",
    "zinb_ppf",
    "zip_cdf",
    "zip_logpmf",
    "zip_ppf",
]
