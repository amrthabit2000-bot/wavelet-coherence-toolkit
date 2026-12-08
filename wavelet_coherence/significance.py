"""Monte Carlo significance for the global wavelet spectrum.

The analytic chi-square test of Torrence and Compo (1998) for the
time-averaged spectrum gives too many false positives for strongly
autocorrelated series. Here the 95 % level is taken from AR(1)
surrogates with the same length, the same lag-1 coefficient and the
same cone-of-influence rule as the data.
"""

import numpy as np

from .core import wave_bases, ar1nv, rednoise, _fft_module, fourier_factor

__all__ = ["batch_power", "gws_from_power", "gws_montecarlo", "familywise_minp"]


def _setup(n1, dt, pad, dj, s0, J1, mother, param=-1):
    if pad == 1:
        base2 = int(np.trunc(np.log(n1) / np.log(2) + 0.4999))
        n = 2 ** (base2 + 1)
    else:
        n = n1
    kk = np.arange(1, int(np.trunc(n / 2)) + 1) * ((2.0 * np.pi) / (n * dt))
    k = np.concatenate([[0.0], kk, -kk[int(np.trunc((n - 1) / 2)) - 1::-1]])
    scale = s0 * 2.0 ** (np.arange(J1 + 1) * dj)
    daughters = np.array([wave_bases(mother, k, s, param)[0] for s in scale])
    return n, daughters


def batch_power(Y, dt, pad=1, dj=1 / 12, s0=None, J1=None, mother="MORLET",
                param=-1, chunk=16):
    """Wavelet power of many series at once (rows of Y).

    Gives the same numbers as core.wavelet applied row by row.
    """
    Y = np.atleast_2d(np.asarray(Y, float))
    m, n1 = Y.shape
    s0 = 2 * dt if s0 is None else s0
    n, D = _setup(n1, dt, pad, dj, s0, J1, mother, param)
    fx, kw = _fft_module()
    out = np.empty((m, D.shape[0], n1))
    for i in range(0, m, chunk):
        X = Y[i:i + chunk] - Y[i:i + chunk].mean(axis=1, keepdims=True)
        if n > n1:
            X = np.concatenate([X, np.zeros((X.shape[0], n - n1))], axis=1)
        F = fx.fft(X, axis=1, **kw)
        W = fx.ifft(F[:, None, :] * D[None, :, :], axis=2, **kw)[:, :, :n1]
        out[i:i + chunk] = W.real ** 2 + W.imag ** 2
    return out


def gws_from_power(power, period, coi, coi_aware=True):
    """Global wavelet spectrum (time mean of power), optionally only
    over points outside the cone of influence."""
    if not coi_aware:
        return power.mean(axis=-1)
    mask = period[:, None] <= coi[None, :]
    cnt = mask.sum(axis=1)
    s = (power * mask).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def gws_montecarlo(y, dt, period, coi, pad=1, dj=1 / 12, s0=None, J1=None,
                   mother="MORLET", ar1=None, nsim=1000, siglvl=0.95,
                   coi_aware=True, rng=None, return_null=False, filled=None):
    """Significance level of the global wavelet spectrum from AR(1) surrogates.

    Each surrogate has the length of y and the lag-1 coefficient ar1
    (estimated from y if not given). Its global spectrum is divided by
    its own sample variance and multiplied by the variance of y, so the
    level is on the same scale as the global spectrum of y.

    filled : boolean array (one value per sample) marking values of y that
    were missing and filled by linear interpolation. The same samples are
    removed from every surrogate and filled in the same way, so the null
    distribution is computed exactly as the spectrum of the data.

    Returns the level per scale (same units as the global spectrum).
    """
    y = np.asarray(y, float)
    n = len(y)
    rng = np.random.default_rng() if rng is None else rng
    if filled is not None:
        filled = np.asarray(filled, bool)
        if filled.shape != y.shape:
            raise ValueError("filled must have one value per sample")
        if filled.all():
            raise ValueError("all values are marked as filled")
    if ar1 is None:
        ar1 = ar1nv(y, filled)[0]
    # the scale grid is taken from the period array, so it always matches the
    # spectrum being tested; s0, dj and J1, when given, must agree with it
    period = np.asarray(period, float)
    if period.ndim != 1 or period.size == 0 or not np.all(np.isfinite(period)) or np.any(period <= 0):
        bad = np.flatnonzero(~np.isfinite(period) | (period <= 0)) if period.ndim == 1 else []
        raise ValueError("period must be a 1-D array of finite positive values"
                         + (f" (bad index {int(bad[0])})" if len(bad) else ""))
    ff = fourier_factor(mother)
    s0_p = period[0] / ff
    if s0 is None:
        s0 = s0_p
    elif abs(s0 / s0_p - 1) > 1e-6:
        raise ValueError(f"s0 = {s0:g} does not match the periods given (s0 = {s0_p:g})")
    if len(period) > 1:
        dj_p = np.log2(period[1] / period[0])
        if abs(dj / dj_p - 1) > 1e-6:
            raise ValueError(f"dj = {dj:g} does not match the periods given (dj = {dj_p:g})")
    if J1 is None:
        J1 = len(period) - 1          # the scales of the given period array
    if len(period) != J1 + 1 or len(coi) != n:
        raise ValueError("period must have J1 + 1 values and coi one value per sample")
    grid = s0 * 2.0 ** (np.arange(J1 + 1) * dj) * ff
    if np.max(np.abs(period / grid - 1)) > 1e-6:
        k_bad = int(np.argmax(np.abs(period / grid - 1)))
        raise ValueError(f"period[{k_bad}] = {period[k_bad]:.6g} is not on the scale grid "
                         f"s0 * 2**(j * dj) (expected {grid[k_bad]:.6g})")
    sigma2 = np.var(y, ddof=1)
    S = np.array([rednoise(n, ar1, 1.0, rng) for _ in range(nsim)])
    if filled is not None and filled.any():
        idx = np.arange(n)
        for r in range(nsim):      # same gaps and the same linear filling as the data
            S[r, filled] = np.interp(idx[filled], idx[~filled], S[r, ~filled])
    # power of a block of surrogates at a time, reduced at once to its global
    # spectrum: the full (nsim, scales, time) power array is never stored
    G = np.empty((nsim, len(period)))
    for i in range(0, nsim, 16):
        P = batch_power(S[i:i + 16], dt, pad, dj, s0, J1, mother)
        G[i:i + 16] = gws_from_power(P, period, coi, coi_aware)
    G = G / np.var(S, axis=1, ddof=1)[:, None]
    # order statistic that matches the rank p-value p = (1 + #{G >= g}) / (nsim + 1):
    # g > level  <=>  p <= 1 - siglvl. An interpolated quantile lies below it and
    # makes the test liberal when nsim is small (9 % instead of 5 % at nsim = 20).
    k = int(np.floor((1 - siglvl) * (nsim + 1) + 1e-9))
    if k < 1:
        level = np.full(G.shape[1], np.inf)
    else:
        level = sigma2 * np.sort(G, axis=0)[nsim - k]
    if return_null:
        return level, sigma2 * G
    return level



def familywise_minp(null_gws, gws, alpha=0.05):
    """Per-scale Monte Carlo p-values and a family-wise significance test.

    null_gws : (nsim, nscale) global spectra of the AR(1) surrogates.
    gws      : global spectrum of the data.

    The per-scale p-value is (1 + number of surrogates >= data) / (nsim + 1).
    The family-wise test uses the maximum, over scales, of the standardized
    log spectrum. At each scale, log(spectrum) is centred and scaled by the
    mean and standard deviation of the surrogates. Each surrogate is
    standardized with the other surrogates only (leave one out), so the
    data and the surrogates are treated alike; otherwise the surrogate
    maxima are too small and the test is too liberal when nsim is small.
    The family-wise p-value of a scale is
    (1 + number of surrogate maxima >= its standardized value) / (nsim + 1),
    and the scale is family-wise significant if this p-value <= alpha, so
    pure AR(1) noise shows any significant scale with probability <= alpha
    for any nsim. With nsim + 1 < 1 / alpha no scale can be significant.
    Scales with no finite value in the null are left out.

    Returns (p_scale, critical_value, significant_familywise); the critical
    value is the standardized level a scale must exceed (inf if none can).
    """
    G = np.asarray(null_gws, float)
    g = np.asarray(gws, float)
    ok = np.isfinite(G).all(axis=0) & np.isfinite(g) & (g > 0) & (G > 0).all(axis=0)
    N = G.shape[0]
    p = np.full(g.shape, np.nan)
    p[ok] = (1 + (G[:, ok] >= g[ok][None, :]).sum(axis=0)) / (N + 1)
    sig = np.zeros(g.shape, bool)
    if N < 3 or not ok.any():
        return p, float("inf"), sig
    L = np.log(G[:, ok])
    S1, S2 = L.sum(axis=0), (L ** 2).sum(axis=0)
    mu = S1 / N
    sd = L.std(axis=0, ddof=1)
    # leave-one-out mean and standard deviation for each surrogate
    mu_i = (S1[None, :] - L) / (N - 1)
    var_i = (S2[None, :] - L ** 2 - (N - 1) * mu_i ** 2) / (N - 2)
    zmax = ((L - mu_i) / np.sqrt(np.maximum(var_i, 1e-300))).max(axis=1)
    zdat = (np.log(g[ok]) - mu) / sd
    m = int(np.floor(alpha * (N + 1) + 1e-9))   # largest count of maxima allowed above
    if m < 1:
        return p, float("inf"), sig
    crit = float(np.sort(zmax)[::-1][m - 1])    # m-th largest surrogate maximum
    sig[ok] = zdat > crit
    return p, crit, sig
