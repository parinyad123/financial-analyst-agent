from functools import lru_cache
from math import exp, lgamma, pi, sqrt

import numpy as np
import yfinance as yf
from langchain_core.tools import tool
from langsmith import traceable
from scipy.stats import rankdata, spearmanr

from src.config import ls_client


# Lags for the short windows (126d rolling Hurst, 20d Hurst inside IC)
SHORT_LAGS = range(2, 10)

# 95% of early-vs-recent differences on pure noise (250 iid days, 126d window)
# are smaller than this, so anything below it is not evidence of a shift.
ROLLING_NOISE_BAND = 0.09


@lru_cache(maxsize=None)
def _expected_rs(n: int) -> float:
    """Expected R/S of n independent returns (Anis & Lloyd, 1976)."""
    scale = exp(lgamma((n - 1) / 2) - lgamma(n / 2)) / sqrt(pi)
    return scale * sum(sqrt((n - i) / i) for i in range(1, n))


def _rs_hurst(returns: np.ndarray, lags) -> float:
    """R/S Hurst exponent corrected for small-sample bias.

    On short segments the raw log(R/S) slope is ~0.65 even for independent
    returns, which labels every series "Trending". Dividing each R/S by its
    expected value under independence makes 0.5 mean "random walk" again.
    """
    x, y = [], []
    for lag in lags:
        n_seg = len(returns) // lag
        if n_seg == 0:
            continue
        seg = np.asarray(returns[: n_seg * lag]).reshape(n_seg, lag)
        std = seg.std(axis=1)
        valid = std > 0
        if not valid.any():
            continue
        cum = np.cumsum(seg - seg.mean(axis=1, keepdims=True), axis=1)
        rs = (cum.max(axis=1) - cum.min(axis=1))[valid] / std[valid]
        x.append(np.log(lag))
        y.append(np.log(rs.mean() / _expected_rs(lag)))
    if len(x) < 3:
        return float("nan")
    return 0.5 + float(np.polyfit(x, y, 1)[0])


def _ic_with_pvalue(
    signal: np.ndarray, forward: np.ndarray, min_shift: int = 25
) -> tuple[float, float]:
    """Spearman IC with a p-value that is valid for overlapping windows.

    Neighbouring days share most of their 20d signal and 5d forward return, so
    the textbook p-value (independent samples) calls noise significant ~30% of
    the time. Instead, compare the IC with those obtained after circularly
    shifting the signal by at least 20d + 5d: each series keeps its own
    autocorrelation, but any link between the two is broken.
    """
    n = len(signal)
    if n < 4 * min_shift:
        return float("nan"), float("nan")
    a, b = rankdata(signal), rankdata(forward)
    if a.std() == 0 or b.std() == 0:
        return float("nan"), float("nan")
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    ic = float(a @ b / n)
    null = np.array(
        [np.roll(a, s) @ b / n for s in range(min_shift, n - min_shift + 1)]
    )
    p = (1 + np.sum(np.abs(null) >= abs(ic))) / (1 + len(null))
    return ic, float(p)


@tool
def get_hurst_exponent(ticker: str) -> str:
    """Calculate Hurst exponent to detect market regime.
    Use when asked about trend/momentum, market regime, mean-reversion potential,
    or quantitative signal quality (IC, IR). Do NOT use for current price or
    fundamentals — those have dedicated tools."""
    return _calc_hurst_logic(ticker)


@traceable(
    name="calc_hurst_exponent",
    run_type="tool",
    tags=["quant", "regime-detection"],
    client=ls_client,
)
def _calc_hurst_logic(ticker: str) -> str:
    try:
        hist = yf.Ticker(ticker.upper()).history(period="1y")["Close"]
        returns = np.log(hist / hist.shift(1)).dropna().values

        hurst = _rs_hurst(returns, range(2, 20))

        if np.isnan(hurst):
            return f"Error: ข้อมูลราคาของ {ticker.upper()} ไม่พอคำนวณ Hurst"

        if hurst > 0.55:
            regime = "Trending — momentum strategies work"
        elif hurst < 0.45:
            regime = "Mean-Reverting — RSI/Bollinger strategies work"
        else:
            regime = "Random Walk — harder to predict"

        ic_str = ""
        try:
            hw, fd = 20, 5
            hs = [
                _rs_hurst(returns[j - hw : j], SHORT_LAGS)
                for j in range(hw, len(returns) - fd)
            ]
            fwd = [returns[j : j + fd].sum() for j in range(hw, len(returns) - fd)]
            hs_arr, fwd_arr = np.array(hs), np.array(fwd)
            mask = ~(np.isnan(hs_arr) | np.isnan(fwd_arr))
            ic, pv = _ic_with_pvalue(hs_arr[mask], fwd_arr[mask])
            if not np.isnan(ic):
                significant = pv < 0.05
                if not significant:
                    quality = "Not significant — indistinguishable from noise"
                elif abs(ic) >= 0.10:
                    quality = "Strong"
                else:
                    quality = "Usable" if abs(ic) >= 0.05 else "Weak"
                ic_str = f"\nIC Score (Hurst→5d): {ic:.4f} (p={pv:.3f}) [{quality}]"

                ic_monthly = []
                mstep = 21
                for s in range(0, len(hs_arr) - mstep, mstep):
                    sub = ~(
                        np.isnan(hs_arr[s : s + mstep])
                        | np.isnan(fwd_arr[s : s + mstep])
                    )
                    if sub.sum() >= 5:
                        ic_sub, _ = spearmanr(
                            hs_arr[s : s + mstep][sub], fwd_arr[s : s + mstep][sub]
                        )
                        if not np.isnan(ic_sub):
                            ic_monthly.append(ic_sub)
                if len(ic_monthly) >= 3:
                    ir = np.mean(ic_monthly) / (np.std(ic_monthly) + 1e-9)
                    # Consistency of an IC that is itself noise means nothing
                    if not significant:
                        ir_q = "Not meaningful — IC not significant"
                    elif abs(ir) >= 1.0:
                        ir_q = "Strong"
                    else:
                        ir_q = "Usable" if abs(ir) >= 0.5 else "Weak"
                    ic_str += f"\nIR (IC/month consistency): {ir:.3f} [{ir_q}]"
        except Exception:
            pass

        rolling_str = ""
        try:
            rw, rstep = 126, 5
            rh = [
                _rs_hurst(returns[i : i + rw], SHORT_LAGS)
                for i in range(0, len(returns) - rw, rstep)
            ]
            rh = [h for h in rh if not np.isnan(h)]
            if len(rh) >= 2:
                change = rh[-1] - rh[0]
                if abs(change) < ROLLING_NOISE_BAND:
                    trend = "Stable (change within noise)"
                elif change > 0:
                    trend = "Rising (more trending)"
                else:
                    trend = "Falling (more mean-reverting)"
                rolling_str = (
                    f"\nRolling Hurst (126d window, step 5d): "
                    f"early={rh[0]:.3f} → recent={rh[-1]:.3f} [{trend}]"
                )
        except Exception:
            pass

        return (
            f"Hurst Exponent ({ticker.upper()}, 1Y): {hurst:.4f}\n"
            f"Regime: {regime}"
            f"{rolling_str}"
            f"{ic_str}"
        )
    except Exception as e:
        return f"Error: {str(e)}"
