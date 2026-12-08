"""Core wavelet routines: continuous wavelet transform, significance levels,
global wavelet spectrum, cross-wavelet transform and wavelet coherence.

Python port of Torrence and Compo (1998) and Grinsted et al. (2004).
The numerical code is the same as in the analysis pipeline of
"Toward-Away Differences of Geomagnetic Activity over 1868-2026".
"""

import numpy as np
from scipy.signal import lfilter, convolve2d
from scipy.stats import chi2

__all__ = ["wavelet", "wave_bases", "wave_signif", "chisquare_inv", "ar1nv",
           "rednoise", "smoothwavelet", "wt", "global_spectrum", "xwt",
           "wtcsignif", "wtcsignif_reference", "wtc"]


def _fix(x):
    return int(np.trunc(x))


def wave_bases(mother, k, scale, param=-1):
    mother = mother.upper()
    n = len(k)
    if mother == "MORLET":
        k0 = 6.0 if param == -1 else param
        expnt = -((scale * k - k0) ** 2) / 2.0 * (k > 0.0)
        norm = np.sqrt(scale * k[1]) * (np.pi**-0.25) * np.sqrt(n)
        daughter = norm * np.exp(expnt) * (k > 0.0)
        fourier_factor = (4 * np.pi) / (k0 + np.sqrt(2 + k0**2))
        coi = fourier_factor / np.sqrt(2)
        dofmin = 2
    elif mother == "PAUL":
        m = 4.0 if param == -1 else param
        expnt = -(scale * k) * (k > 0.0)
        norm = (
            np.sqrt(scale * k[1])
            * (2**m / np.sqrt(m * np.prod(np.arange(2, 2 * m))))
            * np.sqrt(n)
        )
        daughter = norm * ((scale * k) ** m) * np.exp(expnt) * (k > 0.0)
        fourier_factor = 4 * np.pi / (2 * m + 1)
        coi = fourier_factor * np.sqrt(2)
        dofmin = 2
    elif mother == "DOG":
        from scipy.special import gamma

        m = 2.0 if param == -1 else param
        expnt = -((scale * k) ** 2) / 2.0
        norm = np.sqrt(scale * k[1] / gamma(m + 0.5)) * np.sqrt(n)
        daughter = -norm * (1j**m) * ((scale * k) ** m) * np.exp(expnt)
        fourier_factor = 2 * np.pi * np.sqrt(2.0 / (2 * m + 1))
        coi = fourier_factor / np.sqrt(2)
        dofmin = 1
    else:
        raise ValueError("Mother must be one of MORLET, PAUL, DOG")
    return daughter, fourier_factor, coi, dofmin


def fourier_factor(mother="MORLET", param=-1):
    """Ratio of Fourier period to wavelet scale (Torrence and Compo 1998, Table 1)."""
    mother = mother.upper()
    if mother == "MORLET":
        k0 = 6.0 if param == -1 else param
        return (4 * np.pi) / (k0 + np.sqrt(2 + k0**2))
    if mother == "PAUL":
        m = 4.0 if param == -1 else param
        return 4 * np.pi / (2 * m + 1)
    if mother == "DOG":
        m = 2.0 if param == -1 else param
        return 2 * np.pi * np.sqrt(2.0 / (2 * m + 1))
    raise ValueError("mother must be MORLET, PAUL or DOG")


def wavelet(Y, dt, pad=0, dj=-1, s0=-1, J1=-1, mother="MORLET", param=-1):
    Y = np.asarray(Y, float).ravel()
    n1 = len(Y)
    if s0 == -1:
        s0 = 2 * dt
    if dj == -1:
        dj = 0.25
    if J1 == -1:
        J1 = _fix((np.log(n1 * dt / s0) / np.log(2)) / dj)
    x = Y - Y.mean()
    if pad == 1:
        base2 = _fix(np.log(n1) / np.log(2) + 0.4999)
        x = np.concatenate([x, np.zeros(2 ** (base2 + 1) - n1)])
    n = len(x)
    kk = np.arange(1, _fix(n / 2) + 1) * ((2.0 * np.pi) / (n * dt))
    k = np.concatenate([[0.0], kk, -kk[_fix((n - 1) / 2) - 1 :: -1]])
    f = np.fft.fft(x)
    scale = s0 * 2.0 ** (np.arange(J1 + 1) * dj)
    wave = np.zeros((J1 + 1, n), complex)
    for a1 in range(J1 + 1):
        daughter, fourier_factor, coi, dofmin = wave_bases(mother, k, scale[a1], param)
        wave[a1, :] = np.fft.ifft(f * daughter)
    period = fourier_factor * scale
    left = np.arange(1, np.floor((n1 + 1) / 2 - 1) + 1)
    right = np.arange(1, np.floor(n1 / 2 - 1) + 1)[::-1]
    coi = coi * dt * np.concatenate([[1e-5], left, right, [1e-5]])
    return wave[:, :n1], period, scale, coi


def chisquare_inv(P, V):
    return chi2.ppf(P, V)


def wave_signif(
    Y, dt, scale, sigtest=0, lag1=0.0, siglvl=0.95, dof=-1, mother="MORLET", param=-1
):
    scale = np.asarray(scale, float)
    Y = np.atleast_1d(np.asarray(Y, float))
    variance = Y[0] if len(Y) == 1 else np.std(Y, ddof=1) ** 2
    J1 = len(scale) - 1
    dj = np.log(scale[1] / scale[0]) / np.log(2.0)
    mother = mother.upper()
    if mother == "MORLET":
        k0 = 6.0 if param == -1 else param
        fourier_factor = (4 * np.pi) / (k0 + np.sqrt(2 + k0**2))
        empir = [2.0, -1, -1, -1]
        if k0 == 6:
            empir[1:] = [0.776, 2.32, 0.60]
    elif mother == "PAUL":
        m = 4.0 if param == -1 else param
        fourier_factor = 4 * np.pi / (2 * m + 1)
        empir = [2.0, -1, -1, -1]
        if m == 4:
            empir[1:] = [1.132, 1.17, 1.5]
    elif mother == "DOG":
        m = 2.0 if param == -1 else param
        fourier_factor = 2 * np.pi * np.sqrt(2.0 / (2 * m + 1))
        empir = [1.0, -1, -1, -1]
        if m == 2:
            empir[1:] = [3.541, 1.43, 1.4]
        if m == 6:
            empir[1:] = [1.966, 1.37, 0.97]
    else:
        raise ValueError("mother must be MORLET, PAUL or DOG")
    if sigtest not in (0, 1, 2):
        raise ValueError("sigtest must be 0 (each point), 1 (time average) or 2 (scale average)")
    period = scale * fourier_factor
    dofmin, Cdelta, gamma_fac, dj0 = empir
    if sigtest == 1 and gamma_fac < 0:
        raise ValueError("the time-average test has no calibrated decorrelation factor for this "
                         "wavelet parameter (available: Morlet k0=6, Paul m=4, DOG m=2 or 6)")
    if sigtest == 2 and (Cdelta < 0 or dj0 < 0):
        raise ValueError("the scale-average test has no calibrated constants for this wavelet "
                         "parameter (available: Morlet k0=6, Paul m=4, DOG m=2 or 6)")
    freq = dt / period
    fft_theor = (1 - lag1**2) / (1 - 2 * lag1 * np.cos(freq * 2 * np.pi) + lag1**2)
    fft_theor = variance * fft_theor
    signif = fft_theor.copy()
    if sigtest == 0:
        d = dofmin
        signif = fft_theor * chisquare_inv(siglvl, d) / d
    elif sigtest == 1:
        d = np.asarray(dof, float)
        if d.size == 1:
            d = np.zeros(J1 + 1) + d
        d = np.where(d < 1, 1.0, d)
        d = dofmin * np.sqrt(1 + (d * dt / gamma_fac / scale) ** 2)
        d = np.where(d < dofmin, dofmin, d)
        signif = fft_theor * chisquare_inv(siglvl, d) / d
    elif sigtest == 2:
        s1, s2 = dof
        avg = np.where((scale >= s1) & (scale <= s2))[0]
        navg = len(avg)
        if navg == 0:
            raise ValueError(f"no scale lies between {s1:g} and {s2:g}")
        Savg = 1.0 / np.sum(1.0 / scale[avg])
        Smid = np.exp((np.log(s1) + np.log(s2)) / 2.0)
        d = (dofmin * navg * Savg / Smid) * np.sqrt(1 + (navg * dj / dj0) ** 2)
        fft_theor = Savg * np.sum(fft_theor[avg] / scale[avg])
        signif = (dj * dt / Cdelta / Savg) * fft_theor * chisquare_inv(siglvl, d) / d
    return signif, fft_theor


def _check_series(y, name="y", min_len=16):
    y = np.asarray(y, float)
    if y.ndim != 1:
        raise ValueError(f"{name}: a 1-D series is required")
    if len(y) < min_len:
        raise ValueError(f"{name}: at least {min_len} values are required, got {len(y)}")
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{name}: contains NaN or Inf; fill or remove gaps first")
    if np.var(y) == 0:
        raise ValueError(f"{name}: constant series (zero variance)")
    return y


def _check_ar1(g):
    if g is not None and not (-1 < g < 1):
        raise ValueError(f"lag-1 coefficient {g:.6g} is outside (-1, 1); the AR(1) red-noise "
                         "test cannot be used (the series is too smooth or has a trend)")


def ar1nv(x, filled=None):
    """Lag-1 autocorrelation and noise amplitude of an AR(1) process.

    filled : optional boolean array marking samples that were missing and
    filled by interpolation. They are left out: the mean and variance use
    the observed samples and the lag-1 covariance uses only pairs of
    neighbouring observed samples (interpolated segments are smooth and
    would bias the coefficient upwards). Without filled samples the result
    is the same as the estimator of Grinsted et al. (2004).
    """
    x = np.asarray(x, float).ravel()
    N = len(x)
    if filled is None or not np.any(filled):
        x = x - x.mean()
        c0 = x @ x / N
        c1 = x[:-1] @ x[1:] / (N - 1)
    else:
        ok = ~np.asarray(filled, bool).ravel()
        if ok.shape != x.shape:
            raise ValueError("filled must have one value per sample")
        x = x - x[ok].mean()
        pair = ok[:-1] & ok[1:]
        if ok.sum() < 3 or pair.sum() < 2:
            raise ValueError("too few observed samples to estimate the AR(1) coefficient")
        c0 = x[ok] @ x[ok] / ok.sum()
        c1 = x[:-1][pair] @ x[1:][pair] / pair.sum()
    g = c1 / c0
    return g, np.sqrt(max((1 - g**2) * c0, 0.0))  # 0 when |g| >= 1 (rejected later)


def rednoise(N, g, a=1.0, rng=None):
    if not np.isfinite(g) or abs(g) >= 1:
        raise ValueError(f"AR(1) coefficient {g:.5f} is outside (-1, 1); red-noise surrogates "
                         "cannot be generated (the series is too smooth or has a trend)")
    rng = np.random.default_rng() if rng is None else rng
    if g == 0:
        return rng.standard_normal(N) * a
    tau = int(np.ceil(-2 / np.log(abs(g))))
    if tau > 10000:
        # very persistent noise: start from the stationary distribution
        # instead of a long warm-up (which could need gigabytes of memory)
        e = rng.standard_normal(N) * a
        y0 = rng.standard_normal() * a / np.sqrt(1 - g * g)
        y, _ = lfilter([1.0], [1, -g], e[1:], zi=[g * y0])
        return np.concatenate([[y0], y])
    y = lfilter([1, 0], [1, -g], rng.standard_normal(tau + N) * a)
    return y[tau:]


def _smooth_npad(n):
    """FFT length for the time smoothing. Grinsted's code pads to the next
    power of two; when n is itself a power of two there is no padding at all
    and the Gaussian smoothing wraps the end of the record into its start.
    In that case the length is doubled. For any other n the result is the
    same as in Grinsted's code."""
    npad = int(2 ** np.ceil(np.log2(n)))
    return 2 * npad if npad == n else npad


def smoothwavelet(wave, dt, period, dj, scale):
    n = wave.shape[1]
    npad = _smooth_npad(n)
    kk = np.arange(1, _fix(npad / 2) + 1) * ((2.0 * np.pi) / npad)
    k = np.concatenate([[0.0], kk, -kk[_fix((npad - 1) / 2) - 1 :: -1]])
    k2 = k**2
    snorm = scale / dt
    twave = np.zeros(wave.shape, complex)
    for ii in range(wave.shape[0]):
        F = np.exp(-0.5 * (snorm[ii] ** 2) * k2)
        sm = np.fft.ifft(F * np.fft.fft(wave[ii, :], npad))
        twave[ii, :] = sm[:n]
    if np.isrealobj(wave):
        twave = twave.real
    dj0 = 0.6
    dj0steps = dj0 / (dj * 2)
    r = round_half_away(dj0steps)
    kernel = np.concatenate([[dj0steps % 1], np.ones(2 * r - 1), [dj0steps % 1]])
    kernel = kernel / (2 * r - 1 + 2 * (dj0steps % 1))
    return convolve2d(twave, kernel[:, None], mode="same")


def round_half_away(x):
    return int(np.floor(abs(x) + 0.5) * np.sign(x))


def wt(
    y,
    dt,
    pad=1,
    dj=1 / 12,
    s0=None,
    J1=None,
    max_scale=None,
    mother="MORLET",
    ar1=None,
    siglvl=0.95,
):
    y = _check_series(y)
    _check_ar1(ar1)
    n = len(y)
    s0 = 2 * dt if s0 is None else s0
    if J1 is None:
        if max_scale is None:
            max_scale = (n * 0.17) * 2 * dt
        J1 = round_half_away(np.log2(max_scale / s0) / dj)
    if ar1 is None:
        ar1 = ar1nv(y)[0]
        _check_ar1(ar1)
    sigma2 = np.var(y, ddof=1)
    wave, period, scale, coi = wavelet(y, dt, pad, dj, s0, J1, mother)
    power = np.abs(wave) ** 2
    signif, _ = wave_signif(1.0, dt, scale, 0, ar1, siglvl, -1, mother)
    sig95 = (power / sigma2) / signif[:, None]
    return dict(
        wave=wave,
        power=power,
        period=period,
        scale=scale,
        coi=coi,
        sig95=sig95,
        ar1=ar1,
        sigma2=sigma2,
        dj=dj,
        s0=s0,
        J1=J1,
    )


def global_spectrum(
    power,
    period,
    scale,
    coi,
    dt,
    sigma2,
    lag1,
    dj,
    mother="MORLET",
    coi_aware=False,
    siglvl=0.95,
):
    n = power.shape[1]
    if not coi_aware:
        gws = power.mean(axis=1)
        # number of samples minus the scale expressed in samples (scale / dt),
        # so the level does not depend on the time unit. The example script of
        # Torrence and Compo (1998) writes n - scale, which mixes samples and
        # time units and is correct only when dt = 1.
        dof = n - scale / dt
    else:
        mask = period[:, None] <= coi[None, :]
        cnt = mask.sum(axis=1)
        gws = np.where(cnt > 0, (power * mask).sum(axis=1) / np.maximum(cnt, 1), np.nan)
        dof = cnt.astype(float)
    gsig, _ = wave_signif(sigma2, dt, scale, 1, lag1, siglvl, dof, mother)
    return gws, gsig


def xwt(x, y, dt, pad=1, dj=1 / 12, s0=None, J1=None, max_scale=None, mother="MORLET",
        ar1=None, filled=None):
    """Cross-wavelet transform. ar1: [ar1_x, ar1_y]; if not given they are
    estimated, from the observed samples only when filled (a pair of gap
    masks) is given. With filled, sig95 is NaN in gap-filled columns."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    fx, fy = _check_filled_pair(filled, n)
    s0 = 2 * dt if s0 is None else s0
    if J1 is None:
        if max_scale is None:
            max_scale = (n * 0.17) * 2 * dt
        J1 = round_half_away(np.log2(max_scale / s0) / dj)
    if ar1 is None:
        ar1x, ar1y = ar1nv(x, fx)[0], ar1nv(y, fy)[0]
    else:
        ar1x, ar1y = ar1
    _check_ar1(ar1x)
    _check_ar1(ar1y)
    sx, sy = np.std(x, ddof=1), np.std(y, ddof=1)
    X, period, scale, coix = wavelet(x, dt, pad, dj, s0, J1, mother)
    Y, period, scale, coiy = wavelet(y, dt, pad, dj, s0, J1, mother)
    coi = np.minimum(coix, coiy)
    Wxy = X * np.conj(Y)
    Pkx = _ar1spectrum(ar1x, period / dt)
    Pky = _ar1spectrum(ar1y, period / dt)
    V = 2.0
    Zv = 3.9999
    signif = sx * sy * np.sqrt(Pkx * Pky) * Zv / V
    sig95 = np.abs(Wxy) / signif[:, None]
    if mother.upper() != "MORLET":
        # the significance level is only valid for the Morlet wavelet
        sig95 = np.full(Wxy.shape, np.nan)
    if fx is not None:
        sig95[:, fx | fy] = np.nan          # gap-filled samples are never significant
    return dict(Wxy=Wxy, period=period, scale=scale, coi=coi, sig95=sig95)


def _check_filled_pair(filled, n):
    """Validate an optional pair of gap masks (one boolean per sample)."""
    if filled is None:
        return None, None
    try:
        fx, fy = filled
    except (TypeError, ValueError):
        raise ValueError("filled must be a pair of boolean masks (series x, series y)")
    fx, fy = np.asarray(fx, bool), np.asarray(fy, bool)
    if fx.shape != (n,) or fy.shape != (n,):
        raise ValueError("each filled mask must have one value per sample")
    return fx, fy


def _ar1spectrum(ar1, period):
    freq = 1.0 / period
    return (1 - ar1**2) / np.abs(1 - ar1 * np.exp(-2j * np.pi * freq)) ** 2


def wtcsignif_reference(mccount, ar1, dt, n, pad, dj, s0, j1, mother="MORLET", rng=None,
                        length=None):
    rng = np.random.default_rng(12345) if rng is None else rng
    ms = s0 * (2 ** (j1 * dj)) / dt
    n = int(np.ceil(ms * 6)) if length is None else int(length)
    d1 = rednoise(n, ar1[0], 1, rng)
    W1, period, scale, coi = wavelet(d1, dt, pad, dj, s0, j1, mother)
    outsidecoi = period[:, None] <= coi[None, :]
    sinv = (1.0 / scale)[:, None]
    nbins = 1000
    wlc = np.zeros((len(scale), nbins))
    maxscale = np.max(np.where(outsidecoi.any(axis=1))[0]) + 1
    for _ in range(mccount):
        d1 = rednoise(n, ar1[0], 1, rng)
        d2 = rednoise(n, ar1[1], 1, rng)
        W1 = wavelet(d1, dt, pad, dj, s0, j1, mother)[0]
        W2 = wavelet(d2, dt, pad, dj, s0, j1, mother)[0]
        sWxy = smoothwavelet(sinv * (W1 * np.conj(W2)), dt, period, dj, scale)
        Rsq = np.abs(sWxy) ** 2 / (
            smoothwavelet(sinv * np.abs(W1) ** 2, dt, period, dj, scale)
            * smoothwavelet(sinv * np.abs(W2) ** 2, dt, period, dj, scale)
        )
        for s in range(maxscale):
            cd = Rsq[s, outsidecoi[s]]
            cd = np.clip(cd, 0, 1)
            idx = np.floor(cd * (nbins - 1)).astype(int)
            np.add.at(wlc[s], idx, 1)
    sig95 = np.full(len(scale), np.nan)
    rsqy_all = (np.arange(1, nbins + 1) - 0.5) / nbins
    for s in range(maxscale):
        idx = wlc[s] != 0
        if not idx.any():          # every usable point of this scale is in a gap
            continue
        pt = np.cumsum(wlc[s, idx])
        pt = (pt - 0.5) / pt[-1]
        sig95[s] = np.interp(0.95, pt, rsqy_all[idx])
    return np.column_stack([scale, sig95])


def wtc(
    x,
    y,
    dt,
    pad=1,
    dj=1 / 12,
    s0=None,
    J1=None,
    max_scale=None,
    mother="MORLET",
    mccount=300,
    ar1=None,
    rng=None,
    null_length=None,
    filled=None,
):
    """Wavelet coherence (Grinsted et al. 2004).

    null_length : None or "grinsted" (surrogates 6 times the largest scale
    long, as in the MATLAB code) or "data" (surrogates as long as x and y,
    calibrated at all periods); any other value is refused.
    filled : optional pair of boolean gap masks (x, y). They are used for the
    AR(1) estimates (observed samples only), sig95 is set to NaN in filled
    columns and, with null_length="data", every surrogate gets the same gaps.
    """
    if str(mother).upper() == "DOG":
        raise ValueError("wavelet coherence needs a complex wavelet (Morlet or Paul); with the "
                         "real DOG wavelet coherence falls to about R2*cos^2(phase lag), so "
                         "coherent series that are out of phase would look incoherent")
    x = _check_series(x, "x")
    y = _check_series(y, "y")
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    n = len(x)
    if null_length is not None and str(null_length).lower() not in ("data", "grinsted"):
        raise ValueError(f'null_length must be None, "grinsted" or "data" (got {null_length!r})')
    null_length = None if null_length is None else str(null_length).lower()
    fx, fy = _check_filled_pair(filled, n)
    s0 = 2 * dt if s0 is None else s0
    if J1 is None:
        if max_scale is None:
            max_scale = (n * 0.17) * 2 * dt
        J1 = round_half_away(np.log2(max_scale / s0) / dj)
    if ar1 is None:
        # from the observed samples only when gap masks are given
        ar1 = [ar1nv(x, fx)[0], ar1nv(y, fy)[0]]
    _check_ar1(ar1[0])
    _check_ar1(ar1[1])
    X, period, scale, coix = wavelet(x, dt, pad, dj, s0, J1, mother)
    Y, period, scale, coiy = wavelet(y, dt, pad, dj, s0, J1, mother)
    sinv = (1.0 / scale)[:, None]
    sX = smoothwavelet(sinv * np.abs(X) ** 2, dt, period, dj, scale)
    sY = smoothwavelet(sinv * np.abs(Y) ** 2, dt, period, dj, scale)
    coi = np.minimum(coix, coiy)
    Wxy = X * np.conj(Y)
    sWxy = smoothwavelet(sinv * Wxy, dt, period, dj, scale)
    Rsq = np.abs(sWxy) ** 2 / (sX * sY)
    out = dict(Rsq=Rsq, Wxy=Wxy, period=period, scale=scale, coi=coi, ar1=ar1)
    if mccount and mccount > 0:
        # null_length None: surrogate length of Grinsted et al. (2004);
        # "data": surrogates as long as x and y (see wtcsignif)
        length = n if null_length == "data" else None
        sig = wtcsignif(mccount, ar1, dt, 2 * n, pad, dj, s0, J1, mother, rng,
                        length=length, filled=(fx, fy) if (length and fx is not None) else None)
        out["sig95"] = Rsq / sig[:, 1][:, None]
        out["rsq95"] = sig[:, 1]
        if fx is not None:
            # gap-filled samples are never significant
            out["sig95"][:, fx | fy] = np.nan
    return out


# ---------------------------------------------------------------------------
# Faster Monte Carlo for the coherence significance level.
# Same algorithm and the same random numbers as wtcsignif_reference
# (Grinsted et al. 2004), computed for all scales and several surrogate pairs
# at once with multi-threaded FFTs.
# ---------------------------------------------------------------------------
def _fft_module():
    try:
        import scipy.fft as sfft
        return sfft, {"workers": -1}
    except ImportError:  # pragma: no cover
        return np.fft, {}


def _daughters(n1, dt, pad, dj, s0, J1, mother, param=-1):
    if pad == 1:
        base2 = _fix(np.log(n1) / np.log(2) + 0.4999)
        n = 2 ** (base2 + 1)
    else:
        n = n1
    kk = np.arange(1, _fix(n / 2) + 1) * ((2.0 * np.pi) / (n * dt))
    k = np.concatenate([[0.0], kk, -kk[_fix((n - 1) / 2) - 1::-1]])
    scale = s0 * 2.0 ** (np.arange(J1 + 1) * dj)
    D = []
    for s in scale:
        daughter, fourier_factor, coi, dofmin = wave_bases(mother, k, s, param)
        D.append(daughter)
    period = fourier_factor * scale
    left = np.arange(1, np.floor((n1 + 1) / 2 - 1) + 1)
    right = np.arange(1, np.floor(n1 / 2 - 1) + 1)[::-1]
    coi = coi * dt * np.concatenate([[1e-5], left, right, [1e-5]])
    return n, np.array(D), period, scale, coi


def _wavelet_batch(Y, n, D, fx, kw):
    """Wavelet transform of each row of Y: shape (batch, scales, time)."""
    m, n1 = Y.shape
    X = np.zeros((m, n))
    X[:, :n1] = Y - Y.mean(axis=1, keepdims=True)
    F = fx.fft(X, axis=1, **kw)
    return fx.ifft(F[:, None, :] * D[None, :, :], axis=2, **kw)[:, :, :n1]


def _smooth_batch(W, dt, dj, scale, fx, kw):
    """smoothwavelet applied to each (scales, time) slab of W."""
    n = W.shape[-1]
    npad = _smooth_npad(n)
    kk = np.arange(1, _fix(npad / 2) + 1) * ((2.0 * np.pi) / npad)
    k = np.concatenate([[0.0], kk, -kk[_fix((npad - 1) / 2) - 1::-1]])
    snorm = scale / dt
    Fk = np.exp(-0.5 * (snorm[:, None] ** 2) * (k[None, :] ** 2))
    T = fx.ifft(Fk[None] * fx.fft(W, npad, axis=-1, **kw), axis=-1, **kw)[..., :n]
    if np.isrealobj(W):
        T = T.real
    dj0 = 0.6
    dj0steps = dj0 / (dj * 2)
    r = round_half_away(dj0steps)
    kern = np.concatenate([[dj0steps % 1], np.ones(2 * r - 1), [dj0steps % 1]])
    kern = kern / (2 * r - 1 + 2 * (dj0steps % 1))
    # convolution along the scale axis with zero padding ('same' size)
    h = len(kern) // 2
    J = T.shape[1]
    P = np.zeros(T.shape[:1] + (J + 2 * h,) + T.shape[2:], T.dtype)
    P[:, h:h + J] = T
    out = np.zeros_like(T)
    for i, c in enumerate(kern[::-1]):
        out += c * P[:, i:i + J]
    return out


def wtcsignif(mccount, ar1, dt, n, pad, dj, s0, j1, mother="MORLET", rng=None, batch=2,
              threads=None, length=None, filled=None):
    """95 % significance level of wavelet coherence from AR(1) surrogate
    pairs (Grinsted et al. 2004). Returns an array [scale, level].

    The surrogates are drawn in the same order as in wtcsignif_reference,
    so both give the same result for the same random generator; batches of
    pairs are processed in parallel threads (threads=None uses up to 8).

    length : surrogate length in samples. None (default) uses the length of
    Grinsted et al. (2004), 6 times the largest scale, independent of the
    record; this level is somewhat liberal at periods above about n dt / 6.
    Give the record length to draw surrogates of the same length as the data
    (calibrated at all periods).
    filled : optional pair of boolean masks (one per series, record length)
    of gap-filled samples; needs length equal to the record length. Each
    surrogate gets the same gaps, filled by linear interpolation, and filled
    columns are left out of the null distribution, as they are masked in the
    data."""
    from concurrent.futures import ThreadPoolExecutor
    import os as _os
    rng = np.random.default_rng(12345) if rng is None else rng
    fx, _ = _fft_module()
    kw = {"workers": 1} if fx is not np.fft else {}
    ms = s0 * (2 ** (j1 * dj)) / dt
    n = int(np.ceil(ms * 6)) if length is None else int(length)
    rednoise(n, ar1[0], 1, rng)  # first draw, as in the reference code
    npad, D, period, scale, coi = _daughters(n, dt, pad, dj, s0, j1, mother)
    outsidecoi = period[:, None] <= coi[None, :]
    sinv = (1.0 / scale)[None, :, None]
    nbins = 1000
    nsc = len(scale)
    maxscale = np.max(np.where(outsidecoi.any(axis=1))[0]) + 1
    use = outsidecoi.copy()
    use[maxscale:] = False
    gx = gy = None
    if filled is not None:
        gx, gy = (np.asarray(f, bool) for f in filled)
        if gx.shape != (n,) or gy.shape != (n,):
            raise ValueError("filled masks must have the surrogate length (give length = record length)")
        use &= ~(gx | gy)[None, :]
        gx = gx if gx.any() else None
        gy = gy if gy.any() else None
    idx_n = np.arange(n)
    rows = np.broadcast_to(np.arange(nsc)[:, None], use.shape)[use]
    if threads is None:
        threads = max(1, min(8, (_os.cpu_count() or 2)))

    def counts(A, B):
        W1 = _wavelet_batch(A, npad, D, fx, kw)
        W2 = _wavelet_batch(B, npad, D, fx, kw)
        sWxy = _smooth_batch(sinv * (W1 * np.conj(W2)), dt, dj, scale, fx, kw)
        S1 = _smooth_batch(sinv * (W1.real ** 2 + W1.imag ** 2), dt, dj, scale, fx, kw)
        S2 = _smooth_batch(sinv * (W2.real ** 2 + W2.imag ** 2), dt, dj, scale, fx, kw)
        Rsq = (sWxy.real ** 2 + sWxy.imag ** 2) / (S1 * S2)
        w = np.zeros(nsc * nbins)
        for i in range(A.shape[0]):
            cd = np.clip(Rsq[i][use], 0, 1)
            w += np.bincount(rows * nbins + np.floor(cd * (nbins - 1)).astype(int),
                             minlength=nsc * nbins)
        return w

    wlc = np.zeros(nsc * nbins)
    chunk = batch * threads
    done = 0
    with ThreadPoolExecutor(max_workers=threads) as ex:
        while done < mccount:
            m = min(chunk, mccount - done)
            A = np.empty((m, n))
            B = np.empty((m, n))
            for i in range(m):
                A[i] = rednoise(n, ar1[0], 1, rng)
                B[i] = rednoise(n, ar1[1], 1, rng)
                if gx is not None:
                    A[i, gx] = np.interp(idx_n[gx], idx_n[~gx], A[i, ~gx])
                if gy is not None:
                    B[i, gy] = np.interp(idx_n[gy], idx_n[~gy], B[i, ~gy])
            parts = [(A[k:k + batch], B[k:k + batch]) for k in range(0, m, batch)]
            for w in ex.map(lambda ab: counts(*ab), parts):
                wlc += w
            done += m
    wlc = wlc.reshape(nsc, nbins)
    sig95 = np.full(nsc, np.nan)
    rsqy_all = (np.arange(1, nbins + 1) - 0.5) / nbins
    for s in range(maxscale):
        idx = wlc[s] != 0
        if not idx.any():          # every usable point of this scale is in a gap
            continue
        pt = np.cumsum(wlc[s, idx])
        pt = (pt - 0.5) / pt[-1]
        sig95[s] = np.interp(0.95, pt, rsqy_all[idx])
    return np.column_stack([scale, sig95])
