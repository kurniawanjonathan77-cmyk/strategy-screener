"""Multi-Timeframe (MTF) Trend Analysis & Market Regime Classifier"""

from typing import Dict

import numpy as np
import pandas as pd

from src.data.binance import resample_ohlcv
from src.strategies.base import safe_float


def _classify_tf_trend(df: pd.DataFrame) -> Dict:
    """Classify trend direction on a given timeframe DataFrame using EMA 20/50 & RSI 14."""
    if df is None or len(df) < 25:
        return {"trend": "neutral", "rsi": 50.0, "ema_spread_pct": 0.0}

    close = df["close"]
    ema_fast = close.ewm(span=20, adjust=False).mean()
    ema_slow = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    c = safe_float(close.iloc[-1])
    ef = safe_float(ema_fast.iloc[-1], c)
    es = safe_float(ema_slow.iloc[-1], c)
    r = safe_float(rsi.iloc[-1], 50.0)
    spread_pct = ((ef - es) / es * 100.0) if es > 0 else 0.0

    if c > ef and ef > es and r >= 48:
        trend = "bullish"
    elif c < ef and ef < es and r <= 52:
        trend = "bearish"
    elif c > ef and spread_pct > 0.3:
        trend = "bullish"
    elif c < ef and spread_pct < -0.3:
        trend = "bearish"
    else:
        trend = "neutral"

    return {
        "trend": trend,
        "rsi": round(r, 1),
        "ema_spread_pct": round(spread_pct, 2),
    }


def analyze_mtf(df_1h: pd.DataFrame) -> Dict:
    """Derive 4h and 1d higher-timeframe context from 1h OHLCV with zero extra API calls."""
    df_4h = resample_ohlcv(df_1h, "4h")
    df_1d = resample_ohlcv(df_1h, "1D")

    tf_4h = _classify_tf_trend(df_4h)
    tf_1d = _classify_tf_trend(df_1d)

    # Combined HTF bias
    if tf_4h["trend"] == "bullish" and tf_1d["trend"] == "bullish":
        bias = "strong_bullish"
    elif tf_4h["trend"] == "bearish" and tf_1d["trend"] == "bearish":
        bias = "strong_bearish"
    elif tf_4h["trend"] == "bullish":
        bias = "bullish"
    elif tf_4h["trend"] == "bearish":
        bias = "bearish"
    else:
        bias = "neutral"

    return {
        "tf_4h": tf_4h["trend"],
        "tf_1d": tf_1d["trend"],
        "rsi_4h": tf_4h["rsi"],
        "rsi_1d": tf_1d["rsi"],
        "ema_spread_4h_pct": tf_4h["ema_spread_pct"],
        "bias": bias,
    }


def evaluate_mtf_alignment(direction: str, strategy_name: str, mtf: Dict) -> Dict:
    """Score how well a 1h signal aligns with 4h and 1d trends."""
    want = "bullish" if direction == "long" else "bearish"
    opposite = "bearish" if direction == "long" else "bullish"

    tf_4h = mtf.get("tf_4h", "neutral")
    tf_1d = mtf.get("tf_1d", "neutral")

    is_mean_reversion = "mean_reversion" in strategy_name

    if tf_4h == want and tf_1d == want:
        alignment = "aligned_all"
        adj = 0.08 if not is_mean_reversion else 0.04
    elif tf_4h == want:
        alignment = "aligned_4h"
        adj = 0.04 if not is_mean_reversion else 0.02
    elif tf_4h == opposite and tf_1d == opposite:
        alignment = "counter_trend"
        adj = -0.02 if is_mean_reversion else -0.08
    elif tf_4h == opposite:
        alignment = "counter_4h"
        adj = 0.0 if is_mean_reversion else -0.04
    else:
        alignment = "neutral"
        adj = 0.0

    return {
        **mtf,
        "alignment": alignment,
        "confidence_adj": round(adj, 3),
    }


def classify_market_regime(btc_df: pd.DataFrame) -> Dict:
    """Compute overall crypto market regime from BTCUSDT 1h OHLCV."""
    if btc_df is None or len(btc_df) < 50:
        return {
            "regime": "UNKNOWN",
            "btc_price": 0.0,
            "btc_24h_pct": 0.0,
            "btc_7d_pct": 0.0,
            "tf_4h": "neutral",
            "tf_1d": "neutral",
        }

    mtf = analyze_mtf(btc_df)
    close = btc_df["close"]
    price = safe_float(close.iloc[-1])
    p_24h = safe_float(close.iloc[-25], price) if len(close) > 25 else price
    p_7d = safe_float(close.iloc[-169], price) if len(close) > 169 else price
    chg_24h = ((price - p_24h) / p_24h * 100.0) if p_24h > 0 else 0.0
    chg_7d = ((price - p_7d) / p_7d * 100.0) if p_7d > 0 else 0.0

    bias = mtf["bias"]
    if bias == "strong_bullish":
        regime = "RISK-ON (BULL)"
    elif bias == "bullish":
        regime = "BULLISH"
    elif bias == "strong_bearish":
        regime = "RISK-OFF (BEAR)"
    elif bias == "bearish":
        regime = "BEARISH"
    else:
        regime = "SIDEWAYS / CHOP"

    return {
        "regime": regime,
        "btc_price": round(price, 2),
        "btc_24h_pct": round(chg_24h, 2),
        "btc_7d_pct": round(chg_7d, 2),
        "tf_4h": mtf["tf_4h"],
        "tf_1d": mtf["tf_1d"],
        "rsi_4h": mtf["rsi_4h"],
    }
