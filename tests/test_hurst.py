"""
Hurst and IC sanity checks on synthetic data — offline, no API keys used.

Regression guard: the uncorrected R/S slope scored pure noise at H ~ 0.65 and
labelled 100% of random series "Trending".
"""
import os

from dotenv import load_dotenv

# src.config refuses to import without keys. Load .env first so these placeholders
# never shadow the real keys when the whole suite runs in one process.
load_dotenv()
os.environ.setdefault("GROQ_API_KEY", "test")
os.environ.setdefault("LANGCHAIN_API_KEY", "test")
os.environ.setdefault("OPENAI_API_KEY", "test")

import numpy as np
import pytest

from src.tools.hurst import SHORT_LAGS, _expected_rs, _ic_with_pvalue, _rs_hurst

N_DAYS, N_SERIES = 250, 400
LAGS = range(2, 20)


def _fgn_factor(h: float) -> np.ndarray:
    """Cholesky factor of fractional Gaussian noise with known Hurst h."""
    k = np.arange(N_DAYS, dtype=float)
    cov = 0.5 * ((k + 1) ** (2 * h) - 2 * k ** (2 * h) + np.abs(k - 1) ** (2 * h))
    idx = np.arange(N_DAYS)
    return np.linalg.cholesky(cov[np.abs(idx[:, None] - idx[None])])


def _estimates(h: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(0)
    factor = _fgn_factor(h)
    return np.array(
        [_rs_hurst(factor @ rng.normal(size=N_DAYS), LAGS) for _ in range(N_SERIES)]
    )


def test_expected_rs_exact_values():
    # n=2 is exactly 1; n=3 is (sqrt(2) + 1/sqrt(2)) / (pi/2)
    assert _expected_rs(2) == pytest.approx(1.0)
    assert _expected_rs(3) == pytest.approx((2**0.5 + 0.5**0.5) * 2 / np.pi)


def test_random_walk_is_not_labelled_as_a_regime():
    h = _estimates()
    assert h.mean() == pytest.approx(0.5, abs=0.01)
    assert (h > 0.55).mean() < 0.08
    assert (h < 0.45).mean() < 0.08


def test_still_separates_real_regimes():
    trending, reverting = _estimates(0.7), _estimates(0.3)
    assert (trending > 0.55).mean() > 0.7
    assert (reverting < 0.45).mean() > 0.7


def test_rolling_window_is_unbiased():
    rng = np.random.default_rng(1)
    h = [_rs_hurst(rng.normal(size=126), SHORT_LAGS) for _ in range(N_SERIES)]
    assert np.mean(h) == pytest.approx(0.5, abs=0.01)


def test_degenerate_input_returns_nan():
    assert np.isnan(_rs_hurst(np.zeros(250), LAGS))
    assert np.isnan(_rs_hurst(np.array([]), LAGS))


def test_ic_on_noise_is_rarely_significant():
    # The naive Spearman p-value flagged ~30% of these
    rng = np.random.default_rng(2)
    p = []
    for _ in range(150):
        r = rng.normal(size=N_DAYS)
        days = range(20, N_DAYS - 5)
        signal = np.array([_rs_hurst(r[j - 20 : j], SHORT_LAGS) for j in days])
        forward = np.array([r[j : j + 5].sum() for j in days])
        p.append(_ic_with_pvalue(signal, forward)[1])
    assert (np.array(p) < 0.05).mean() < 0.11


def test_ic_detects_a_real_relation():
    rng = np.random.default_rng(3)
    signal = np.convolve(rng.normal(size=244), np.ones(20), "valid")
    ic, p = _ic_with_pvalue(signal, signal + rng.normal(size=len(signal)))
    assert ic > 0.8 and p < 0.05


def test_ic_needs_enough_data():
    assert np.isnan(_ic_with_pvalue(np.arange(50.0), np.arange(50.0))[1])
