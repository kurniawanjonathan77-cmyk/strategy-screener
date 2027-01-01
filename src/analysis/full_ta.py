"""
Full Institutional Technical Analysis & Market Structure Engine (pure numpy/pandas)

Integrates indicators and price-action methodologies from:
- crypto-ta-analyzer (Wilder RSI, Ichimoku Cloud, Supertrend, Parabolic SAR, KAMA,
  MACD, KDJ/Stochastic, CCI, CMO, Aroon, OBV, MFI, VWAP, BB, ADX/DMI)
- technical-analysis (Volume Profile POC/VAH/VAL, Fibonacci Retracement & Golden Pocket,
  Swing S&R, Market Structure BOS/CHoCH, Wyckoff Spring/Upthrust, RSI/OBV Divergence,
  and statistically validated Candlestick Patterns).
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.strategies.base import round_price, safe_float


def _wilder(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(alpha=1.0 / period, adjust=False).mean()


def calc_wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = _wilder(gain, period)
    avg_loss = _wilder(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    r = 100.0 - (100.0 / (1.0 + rs))
    both_zero = (avg_gain.abs() < 1e-12) & (avg_loss.abs() < 1e-12)
    loss_zero = (avg_loss.abs() < 1e-12) & (avg_gain.abs() >= 1e-12)
    gain_zero = (avg_gain.abs() < 1e-12) & (avg_loss.abs() >= 1e-12)
    r = r.where(~loss_zero, 100.0).where(~gain_zero, 0.0).where(~both_zero, 50.0)
    return r.fillna(50.0)


def calc_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> Tuple[pd.Series, pd.Series]:
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    close = df["close"].values.astype(float)
    n = len(df)
    tr = np.maximum(
        high - low,
        np.maximum(
            np.abs(high - np.roll(close, 1)),
            np.abs(low - np.roll(close, 1)),
        ),
    )
    tr[0] = high[0] - low[0]
    atr = pd.Series(tr, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean().values

    hl2 = (high + low) / 2.0
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr

    final_upper = upper.copy()
    final_lower = lower.copy()
    direction = np.ones(n, dtype=int)
    st = np.zeros(n, dtype=float)

    for i in range(1, n):
        if upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1:
            direction[i] = -1 if close[i] < final_lower[i] else 1
        else:
            direction[i] = 1 if close[i] > final_upper[i] else -1

        st[i] = final_lower[i] if direction[i] == 1 else final_upper[i]

    st[0] = final_lower[0]
    return pd.Series(st, index=df.index), pd.Series(direction, index=df.index)


def calc_parabolic_sar(df: pd.DataFrame, af_step: float = 0.02, af_max: float = 0.2) -> Tuple[pd.Series, pd.Series]:
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    n = len(df)
    if n < 2:
        return pd.Series(l, index=df.index), pd.Series(np.ones(n, dtype=int), index=df.index)

    sar = np.zeros(n, dtype=float)
    trend = np.ones(n, dtype=int)
    uptrend = (h[1] + l[1]) >= (h[0] + l[0])
    af = af_step
    ep = h[0] if uptrend else l[0]
    sar[0] = l[0] if uptrend else h[0]
    trend[0] = 1 if uptrend else -1

    for i in range(1, n):
        prev_sar = sar[i - 1]
        cur_sar = prev_sar + af * (ep - prev_sar)
        if uptrend:
            cur_sar = min(cur_sar, l[i - 1], l[i - 2] if i >= 2 else l[i - 1])
            if l[i] < cur_sar:
                uptrend = False
                cur_sar = ep
                ep = l[i]
                af = af_step
            else:
                if h[i] > ep:
                    ep = h[i]
                    af = min(af + af_step, af_max)
        else:
            cur_sar = max(cur_sar, h[i - 1], h[i - 2] if i >= 2 else h[i - 1])
            if h[i] > cur_sar:
                uptrend = True
                cur_sar = ep
                ep = h[i]
                af = af_step
            else:
                if l[i] < ep:
                    ep = l[i]
                    af = min(af + af_step, af_max)

        sar[i] = cur_sar
        trend[i] = 1 if uptrend else -1

    return pd.Series(sar, index=df.index), pd.Series(trend, index=df.index)


def calc_kama(close: pd.Series, period: int = 20, fast: int = 2, slow: int = 30) -> pd.Series:
    change = (close - close.shift(period)).abs()
    vol = close.diff().abs().rolling(period, min_periods=period).sum()
    er = (change / vol.replace(0, np.nan)).fillna(0.0).values
    sc = (er * (2.0 / (fast + 1) - 2.0 / (slow + 1)) + 2.0 / (slow + 1)) ** 2
    c = close.values.astype(float)
    out = np.empty_like(c)
    out[0] = c[0]
    for i in range(1, len(c)):
        out[i] = out[i - 1] + sc[i] * (c[i] - out[i - 1])
    return pd.Series(out, index=close.index)


def calc_ichimoku(df: pd.DataFrame, tenkan: int = 10, kijun: int = 30, senkou_b: int = 60) -> Dict[str, pd.Series]:
    """Crypto-optimized Ichimoku Cloud (10 / 30 / 60)."""
    h, l = df["high"], df["low"]
    tenkan_sen = (h.rolling(tenkan).max() + l.rolling(tenkan).min()) / 2.0
    kijun_sen = (h.rolling(kijun).max() + l.rolling(kijun).min()) / 2.0
    # Use current (unshifted forward) spans as live cloud boundary at current bar (zero lookahead!)
    span_a = ((tenkan_sen + kijun_sen) / 2.0).shift(kijun)
    span_b = ((h.rolling(senkou_b).max() + l.rolling(senkou_b).min()) / 2.0).shift(kijun)
    return {
        "tenkan": tenkan_sen,
        "kijun": kijun_sen,
        "span_a": span_a,
        "span_b": span_b,
    }


def calc_kdj(df: pd.DataFrame, period: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    low_n = df["low"].rolling(period).min()
    high_n = df["high"].rolling(period).max()
    rsv = ((df["close"] - low_n) / (high_n - low_n).replace(0, np.nan) * 100.0).fillna(50.0)
    k = rsv.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    d = k.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    j = 3.0 * k - 2.0 * d
    return k, d, j


def calc_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    rmf = tp * df["volume"]
    pos = rmf.where(tp > tp.shift(1), 0.0).rolling(period).sum()
    neg = rmf.where(tp < tp.shift(1), 0.0).rolling(period).sum()
    mfr = pos / neg.replace(0, np.nan)
    out = 100.0 - (100.0 / (1.0 + mfr))
    out = out.where(neg > 1e-12, 100.0).where(pos > 1e-12, 0.0)
    return out.fillna(50.0)


def calc_cci(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    ma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: float(np.mean(np.abs(x - np.mean(x)))), raw=True)
    return ((tp - ma) / (0.015 * mad).replace(0, np.nan)).fillna(0.0)


def calc_cmo(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    su = delta.clip(lower=0.0).rolling(period).sum()
    sd = (-delta).clip(lower=0.0).rolling(period).sum()
    return (100.0 * (su - sd) / (su + sd).replace(0, np.nan)).fillna(0.0)


def calc_aroon(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series]:
    up = df["high"].rolling(period).apply(lambda x: (int(np.argmax(x)) + 1.0) / period * 100.0, raw=True)
    dn = df["low"].rolling(period).apply(lambda x: (int(np.argmin(x)) + 1.0) / period * 100.0, raw=True)
    return dn.fillna(50.0), up.fillna(50.0)


def calc_adx_dmi(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    up_move = h - h.shift(1)
    dn_move = l.shift(1) - l
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=df.index)
    atr = _wilder(tr, period).replace(0, np.nan)
    plus_di = (100.0 * _wilder(plus_dm, period) / atr).fillna(0.0)
    minus_di = (100.0 * _wilder(minus_dm, period) / atr).fillna(0.0)
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    adx = _wilder(dx, period).fillna(0.0)
    return adx, plus_di, minus_di


def calc_volume_profile(df: pd.DataFrame, lookback: int = 120, num_bins: int = 36) -> Dict[str, float]:
    """Compute Volume Profile POC, Value Area High (VAH), and Value Area Low (VAL)."""
    window = df.tail(lookback)
    if len(window) < 10:
        c = safe_float(df["close"].iloc[-1])
        return {"poc": c, "vah": c, "val": c}

    lo = float(window["low"].min())
    hi = float(window["high"].max())
    if hi <= lo:
        return {"poc": lo, "vah": hi, "val": lo}

    edges = np.linspace(lo, hi, num_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    vp = np.zeros(num_bins, dtype=float)

    tp = ((window["high"] + window["low"] + window["close"]) / 3.0).values
    vols = window["volume"].values.astype(float)
    bin_idx = np.clip(np.digitize(tp, edges) - 1, 0, num_bins - 1)
    np.add.at(vp, bin_idx, vols)

    total_vol = float(vp.sum())
    if total_vol <= 0:
        mid = (lo + hi) / 2.0
        return {"poc": mid, "vah": hi, "val": lo}

    poc_idx = int(np.argmax(vp))
    poc = float(centers[poc_idx])

    # Expand outward from POC until 70% of volume is captured
    sorted_idx = np.argsort(vp)[::-1]
    cum = np.cumsum(vp[sorted_idx])
    va_mask = cum <= total_vol * 0.70
    va_indices = sorted_idx[va_mask]
    if len(va_indices) == 0:
        va_indices = np.array([poc_idx])

    val = float(edges[int(va_indices.min())])
    vah = float(edges[int(va_indices.max()) + 1])
    return {"poc": round_price(poc), "vah": round_price(vah), "val": round_price(val)}


def calc_fibonacci_levels(df: pd.DataFrame, lookback: int = 80) -> Dict:
    """Compute swing Fibonacci retracement & Golden Pocket (0.500 - 0.618)."""
    w = df.tail(lookback)
    if len(w) < 20:
        return {"swing_high": 0.0, "swing_low": 0.0, "fib_382": 0.0, "fib_500": 0.0, "fib_618": 0.0, "in_golden_pocket": False, "zone": "mid"}

    hi_idx = w["high"].idxmax()
    lo_idx = w["low"].idxmin()
    sh = float(w["high"].loc[hi_idx])
    sl = float(w["low"].loc[lo_idx])
    rng = max(sh - sl, 1e-12)
    price = safe_float(w["close"].iloc[-1])

    # If swing high came AFTER swing low -> uptrend swing (retracing down from high)
    uptrend_swing = hi_idx >= lo_idx
    if uptrend_swing:
        f382 = sh - rng * 0.382
        f500 = sh - rng * 0.500
        f618 = sh - rng * 0.618
        f786 = sh - rng * 0.786
        in_gp = f618 * 0.995 <= price <= f500 * 1.005
    else:
        f382 = sl + rng * 0.382
        f500 = sl + rng * 0.500
        f618 = sl + rng * 0.618
        f786 = sl + rng * 0.786
        in_gp = f500 * 0.995 <= price <= f618 * 1.005

    pos_pct = (price - sl) / rng
    zone = "discount" if pos_pct <= 0.38 else "premium" if pos_pct >= 0.62 else "equilibrium"

    return {
        "swing_high": round_price(sh),
        "swing_low": round_price(sl),
        "swing_dir": "up" if uptrend_swing else "down",
        "fib_382": round_price(f382),
        "fib_500": round_price(f500),
        "fib_618": round_price(f618),
        "fib_786": round_price(f786),
        "in_golden_pocket": bool(in_gp),
        "zone": zone,
    }


def detect_structure_and_patterns(df: pd.DataFrame) -> Dict:
    """Detect Market Structure (BOS/CHoCH), Wyckoff Spring/Upthrust, Divergence & Candle Patterns."""
    if len(df) < 40:
        return {
            "structure": "neutral",
            "bos": "none",
            "wyckoff": "none",
            "divergence": "none",
            "candle_pattern": "none",
            "nearest_support": 0.0,
            "nearest_resistance": 0.0,
        }

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    price = safe_float(latest["close"])

    # Recent swing pivots (excluding last 2 bars to avoid self-referencing)
    prior = df.iloc[-32:-2]
    prev_high = float(prior["high"].max())
    prev_low = float(prior["low"].min())
    near_high = float(df["high"].iloc[-14:-1].max())
    near_low = float(df["low"].iloc[-14:-1].min())

    # Market structure BOS
    if price > near_high and safe_float(prev["close"]) <= near_high:
        bos = "bullish_bos"
    elif price < near_low and safe_float(prev["close"]) >= near_low:
        bos = "bearish_bos"
    else:
        bos = "none"

    # Higher-high / higher-low vs lower-high / lower-low check
    first_half = df.iloc[-40:-20]
    second_half = df.iloc[-20:]
    hh = float(second_half["high"].max()) > float(first_half["high"].max())
    hl = float(second_half["low"].min()) > float(first_half["low"].min())
    lh = float(second_half["high"].max()) < float(first_half["high"].max())
    ll = float(second_half["low"].min()) < float(first_half["low"].min())

    if hh and hl:
        structure = "uptrend (HH/HL)"
    elif lh and ll:
        structure = "downtrend (LH/LL)"
    elif hh and ll:
        structure = "expansion"
    else:
        structure = "consolidation"

    # Wyckoff Spring (liquidity sweep below prior low, closes back above!) & Upthrust
    low_now = safe_float(latest["low"])
    high_now = safe_float(latest["high"])
    if low_now < prev_low and price > prev_low and price > safe_float(latest["open"]):
        wyckoff = "spring_bull"
    elif high_now > prev_high and price < prev_high and price < safe_float(latest["open"]):
        wyckoff = "upthrust_bear"
    else:
        wyckoff = "none"

    # RSI & OBV Divergence over last 24 bars
    divergence = "none"
    if "rsi_wilder" in df.columns and len(df) >= 28:
        seg1 = df.iloc[-28:-12]
        seg2 = df.iloc[-12:]
        p_low1, p_low2 = float(seg1["low"].min()), float(seg2["low"].min())
        r_low1, r_low2 = float(seg1["rsi_wilder"].min()), float(seg2["rsi_wilder"].min())
        p_hi1, p_hi2 = float(seg1["high"].max()), float(seg2["high"].max())
        r_hi1, r_hi2 = float(seg1["rsi_wilder"].max()), float(seg2["rsi_wilder"].max())

        if p_low2 < p_low1 * 0.997 and r_low2 > r_low1 + 3.0:
            divergence = "bullish_rsi_div"
        elif p_hi2 > p_hi1 * 1.003 and r_hi2 < r_hi1 - 3.0:
            divergence = "bearish_rsi_div"

    # Validated Candlestick Patterns (Engulfing, Hammer / Pin Bar, Shooting Star)
    o, h, l, c = safe_float(latest["open"]), high_now, low_now, price
    po, pc = safe_float(prev["open"]), safe_float(prev["close"])
    body = abs(c - o)
    rng = max(h - l, 1e-12)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    candle_pattern = "none"
    if c > o and pc < po and c >= po and o <= pc and body / rng >= 0.55:
        candle_pattern = "bullish_engulfing"
    elif c < o and pc > po and c <= po and o >= pc and body / rng >= 0.55:
        candle_pattern = "bearish_engulfing"
    elif lower_wick >= body * 2.0 and upper_wick <= body * 0.6 and body / rng <= 0.35:
        candle_pattern = "hammer_pinbar"
    elif upper_wick >= body * 2.0 and lower_wick <= body * 0.6 and body / rng <= 0.35:
        candle_pattern = "shooting_star"

    return {
        "structure": structure,
        "bos": bos,
        "wyckoff": wyckoff,
        "divergence": divergence,
        "candle_pattern": candle_pattern,
        "nearest_support": round_price(near_low),
        "nearest_resistance": round_price(near_high),
    }


def compute_full_ta_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the complete 20+ institutional TA indicator suite causally to OHLCV."""
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]
    vol = out["volume"]

    # Trend stack
    for p in (9, 20, 50, 200):
        out[f"ema_{p}"] = close.ewm(span=p, adjust=False).mean()
    out["kama_20"] = calc_kama(close, 20)
    out["supertrend"], out["supertrend_dir"] = calc_supertrend(out, 10, 3.0)
    out["psar"], out["psar_dir"] = calc_parabolic_sar(out)
    ichi = calc_ichimoku(out)
    out["ichi_tenkan"] = ichi["tenkan"]
    out["ichi_kijun"] = ichi["kijun"]
    out["ichi_span_a"] = ichi["span_a"]
    out["ichi_span_b"] = ichi["span_b"]
    out["adx"], out["plus_di"], out["minus_di"] = calc_adx_dmi(out, 14)

    # Momentum stack
    out["rsi_wilder"] = calc_wilder_rsi(close, 14)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    out["kdj_k"], out["kdj_d"], out["kdj_j"] = calc_kdj(out, 9)
    out["cci_14"] = calc_cci(out, 14)
    out["cmo_14"] = calc_cmo(close, 14)
    out["aroon_down"], out["aroon_up"] = calc_aroon(out, 14)

    # Volume & flow stack
    sign = np.sign(close.diff().fillna(0.0))
    out["obv"] = (sign * vol).cumsum()
    out["obv_sma20"] = out["obv"].rolling(20).mean()
    out["mfi_14"] = calc_mfi(out, 14)
    tp = (high + low + close) / 3.0
    out["vwap_20"] = (tp * vol).rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)
    out["volume_sma_20"] = vol.rolling(20).mean()
    out["volume_ratio"] = (vol / out["volume_sma_20"].replace(0, np.nan)).fillna(1.0)

    # Volatility stack
    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    out["atr_14"] = _wilder(tr, 14)
    out["bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    out["bb_upper"] = out["bb_mid"] + 2.0 * bb_std
    out["bb_lower"] = out["bb_mid"] - 2.0 * bb_std
    out["bb_pct"] = (close - out["bb_lower"]) / (out["bb_upper"] - out["bb_lower"]).replace(0, np.nan)
    return out


def summarize_full_ta(df: pd.DataFrame, precomputed: bool = False) -> Dict:
    """
    Produce a complete, deterministic multi-category TA consensus summary (0-100 score)
    covering Trend, Momentum, Volume, Volume Profile (POC/VAH/VAL), Fibonacci, Structure,
    Wyckoff, Divergence, and Candlestick Patterns.
    """
    if df is None or len(df) < 65:
        return {"score": 50, "rating": "Neutral"}

    ta_df = df if (precomputed and "supertrend_dir" in df.columns) else compute_full_ta_indicators(df)
    last = ta_df.iloc[-1]
    price = safe_float(last["close"])

    # --- 1. TREND VOTES (-6 to +6) ---
    trend_votes = 0
    trend_max = 6
    ema20, ema50, ema200 = safe_float(last["ema_20"], price), safe_float(last["ema_50"], price), safe_float(last["ema_200"], price)
    trend_votes += 1 if (price > ema50 and ema20 > ema50) else -1 if (price < ema50 and ema20 < ema50) else 0
    trend_votes += 1 if price > ema200 else -1
    st_dir = int(safe_float(last["supertrend_dir"], 0))
    trend_votes += st_dir
    psar_dir = int(safe_float(last["psar_dir"], 0))
    trend_votes += psar_dir
    kama_val = safe_float(last["kama_20"], price)
    trend_votes += 1 if price > kama_val else -1

    span_a, span_b = safe_float(last["ichi_span_a"], price), safe_float(last["ichi_span_b"], price)
    cloud_top, cloud_bot = max(span_a, span_b), min(span_a, span_b)
    if price > cloud_top:
        ichi_state = "above_cloud"
        trend_votes += 1
    elif price < cloud_bot:
        ichi_state = "below_cloud"
        trend_votes -= 1
    else:
        ichi_state = "in_cloud"

    # --- 2. MOMENTUM VOTES (-6 to +6) ---
    mom_votes = 0
    mom_max = 6
    rsi_val = safe_float(last["rsi_wilder"], 50.0)
    mom_votes += 1 if 50 < rsi_val < 72 else -1 if 28 < rsi_val < 50 else (1 if rsi_val <= 28 else -1)
    macd_hist = safe_float(last["macd_hist"], 0.0)
    mom_votes += 1 if macd_hist > 0 else -1 if macd_hist < 0 else 0
    kdj_k, kdj_d, kdj_j = safe_float(last["kdj_k"], 50.0), safe_float(last["kdj_d"], 50.0), safe_float(last["kdj_j"], 50.0)
    mom_votes += 1 if (kdj_k > kdj_d or kdj_j < 15) else -1 if (kdj_k < kdj_d or kdj_j > 85) else 0
    cci_val = safe_float(last["cci_14"], 0.0)
    mom_votes += 1 if cci_val > 50 else -1 if cci_val < -50 else 0
    cmo_val = safe_float(last["cmo_14"], 0.0)
    mom_votes += 1 if cmo_val > 10 else -1 if cmo_val < -10 else 0
    aroon_up, aroon_dn = safe_float(last["aroon_up"], 50.0), safe_float(last["aroon_down"], 50.0)
    mom_votes += 1 if aroon_up > aroon_dn + 15 else -1 if aroon_dn > aroon_up + 15 else 0

    # --- 3. VOLUME VOTES (-3 to +3) ---
    vol_votes = 0
    vol_max = 3
    obv_above = safe_float(last["obv"], 0.0) > safe_float(last["obv_sma20"], 0.0)
    vol_votes += 1 if obv_above else -1
    mfi_val = safe_float(last["mfi_14"], 50.0)
    vol_votes += 1 if (mfi_val > 52 or mfi_val <= 20) else -1 if (mfi_val < 48 or mfi_val >= 80) else 0
    vwap_val = safe_float(last["vwap_20"], price)
    vol_votes += 1 if price > vwap_val else -1

    # --- 4. STRUCTURE, VOLUME PROFILE & FIBONACCI ---
    vp = calc_volume_profile(ta_df)
    fib = calc_fibonacci_levels(ta_df)
    struct = detect_structure_and_patterns(ta_df)

    struct_votes = 0
    struct_max = 3
    if "uptrend" in struct["structure"] or struct["bos"] == "bullish_bos":
        struct_votes += 1
    elif "downtrend" in struct["structure"] or struct["bos"] == "bearish_bos":
        struct_votes -= 1
    if struct["wyckoff"] == "spring_bull" or struct["divergence"] == "bullish_rsi_div" or struct["candle_pattern"] in ("bullish_engulfing", "hammer_pinbar"):
        struct_votes += 1
    elif struct["wyckoff"] == "upthrust_bear" or struct["divergence"] == "bearish_rsi_div" or struct["candle_pattern"] in ("bearish_engulfing", "shooting_star"):
        struct_votes -= 1
    if price > vp["poc"]:
        struct_votes += 1
    elif price < vp["poc"]:
        struct_votes -= 1

    def _to_100(v: int, m: int) -> int:
        return int(round(((v / max(1, m)) + 1.0) * 50.0))

    trend_score = _to_100(trend_votes, trend_max)
    mom_score = _to_100(mom_votes, mom_max)
    vol_score = _to_100(vol_votes, vol_max)
    struct_score = _to_100(struct_votes, struct_max)

    # Weighted 0-100 composite (Trend 35%, Structure 25%, Momentum 20%, Volume 20%)
    total_score = int(round(
        trend_score * 0.35 + struct_score * 0.25 + mom_score * 0.20 + vol_score * 0.20
    ))

    if total_score >= 72:
        rating = "Strong Buy"
    elif total_score >= 58:
        rating = "Buy"
    elif total_score <= 28:
        rating = "Strong Sell"
    elif total_score <= 42:
        rating = "Sell"
    else:
        rating = "Neutral"

    return {
        "score": total_score,
        "rating": rating,
        "category_scores": {
            "trend": trend_score,
            "momentum": mom_score,
            "volume": vol_score,
            "structure": struct_score,
        },
        "indicators": {
            "rsi_14": round(rsi_val, 1),
            "adx_14": round(safe_float(last["adx"], 0.0), 1),
            "supertrend": "bull" if st_dir > 0 else "bear",
            "psar": "bull" if psar_dir > 0 else "bear",
            "ichimoku": ichi_state,
            "kdj": f"{kdj_k:.0f}/{kdj_d:.0f}/{kdj_j:.0f}",
            "cci_14": round(cci_val, 0),
            "cmo_14": round(cmo_val, 1),
            "mfi_14": round(mfi_val, 1),
            "obv_bias": "bull" if obv_above else "bear",
            "aroon": f"{aroon_up:.0f}/{aroon_dn:.0f}",
            "vwap_bias": "above" if price >= vwap_val else "below",
        },
        "volume_profile": vp,
        "fibonacci": fib,
        "structure": struct,
    }
