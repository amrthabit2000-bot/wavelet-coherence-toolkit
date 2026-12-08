"""Wavelet power spectrum, global wavelet spectrum, cross-wavelet transform
and wavelet coherence for evenly sampled time series.

Python port of Torrence and Compo (1998) and Grinsted et al. (2004), with a
Monte Carlo test for the global wavelet spectrum, phase statistics in
significant regions only, gap reporting and table output.
"""

from . import core
from .core import wavelet, wave_signif, ar1nv, rednoise, wt, global_spectrum, xwt, wtc
from .significance import gws_montecarlo, familywise_minp
from .analysis import (prepare_series, default_scales, gws_peaks, significant_intervals,
                       circular_stats, analyze_series, analyze_pair, save_tables)

__version__ = "1.0.0"

__all__ = ["core", "wavelet", "wave_signif", "ar1nv", "rednoise", "wt", "global_spectrum",
           "xwt", "wtc", "gws_montecarlo", "familywise_minp", "prepare_series",
           "default_scales", "gws_peaks", "significant_intervals", "circular_stats",
           "analyze_series", "analyze_pair", "save_tables", "__version__"]
