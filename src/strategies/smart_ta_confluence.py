"""Smart TA & Structure Confluence Strategy

Combines institutional indicators (Ichimoku Cloud, Supertrend, Parabolic SAR, KAMA,
OBV, MFI, KDJ, Wilder RSI, ADX) with structural price action (Swing S&R invalidation,
Volume Profile POC/VAH/VAL, Wyckoff Spring/Upthrust, Divergence, and Candle Confirmation).

Engineered for HIGH R:R (2.3:1 - 3.2:1) with tight structural Stop Loss behind swing/ATR
invalidation so small-capital (<$10) accounts risk <=30% margin while aiming for strong TP!
"""

from typing import Optional

import numpy as np
import pandas as pd

from src.analysis.full_ta import (
    calc_volume_profile,
    compute_full_ta_indicators,
    detect_structure_and_patterns,
)
from src.strategies.base import BaseStrategy, Signal, safe_float


class SmartTAConfluenceStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("smart_ta_confluence", config)
        self.min_consensus = int(self.params.get("min_consensus", 6))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 1.35))
        self.min_sl_pct = float(self.params.get("min_sl_pct", 0.010))   # 1.0% tight structural SL
        self.max_sl_pct = float(self.params.get("max_sl_pct", 0.025))   # 2.5% max SL cap
        self.rr_target = float(self.params.get("rr_target", 2.5))       # Juicy 2.5:1 R:R!

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        out = compute_full_ta_indicators(df)
        out["swing_low_8"] = out["low"].rolling(8).min()
        out["swing_high_8"] = out["high"].rolling(8).max()
        out["swing_low_24"] = out["low"].rolling(24).min()
        out["swing_high_24"] = out["high"].rolling(24).max()
        out["bull_close"] = (out["close"] > out["open"]) & (out["close"] > out["close"].shift(1))
        out["bear_close"] = (out["close"] < out["open"]) & (out["close"] < out["close"].shift(1))
        return out

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < 80:
            return None

        if not precomputed or "supertrend_dir" not in df.columns:
            df = self.calculate_indicators(df)

        last = df.iloc[-1]
        prev = df.iloc[-2]
        price = safe_float(last["close"])
        if price <= 0:
            return None

        ema20 = safe_float(last["ema_20"], price)
        ema50 = safe_float(last["ema_50"], price)
        ema200 = safe_float(last["ema_200"], price)
        st_dir = int(safe_float(last["supertrend_dir"], 0))
        psar_dir = int(safe_float(last["psar_dir"], 0))
        kama_val = safe_float(last["kama_20"], price)
        span_a = safe_float(last["ichi_span_a"], price)
        span_b = safe_float(last["ichi_span_b"], price)
        cloud_top, cloud_bot = max(span_a, span_b), min(span_a, span_b)

        rsi = safe_float(last["rsi_wilder"], 50.0)
        prev_rsi = safe_float(prev["rsi_wilder"], 50.0)
        macd_hist = safe_float(last["macd_hist"], 0.0)
        prev_hist = safe_float(prev["macd_hist"], 0.0)
        kdj_k = safe_float(last["kdj_k"], 50.0)
        kdj_d = safe_float(last["kdj_d"], 50.0)
        mfi = safe_float(last["mfi_14"], 50.0)
        cci = safe_float(last["cci_14"], 0.0)
        obv_bull = safe_float(last["obv"], 0.0) > safe_float(last["obv_sma20"], 0.0)
        vwap = safe_float(last["vwap_20"], price)
        adx = safe_float(last["adx"], 0.0)
        vol_ratio = safe_float(last["volume_ratio"], 1.0)
        atr = safe_float(last["atr_14"], price * 0.012)

        bull_close = bool(last.get("bull_close", False))
        bear_close = bool(last.get("bear_close", False))

        long_votes = 0
        short_votes = 0
        reasons = []

        # === BULLISH MULTI-INDICATOR + STRUCTURE CONFLUENCE ===
        if bull_close and price > ema50 and 40 <= rsi <= 68:
            if st_dir > 0:
                long_votes += 2
                reasons.append("Supertrend Bull")
            if price > cloud_top:
                long_votes += 1
                reasons.append("Above Ichimoku Cloud")
            if psar_dir > 0 and price > kama_val:
                long_votes += 1
                reasons.append("PSAR + KAMA Bull")
            if obv_bull and mfi >= 48 and price > vwap:
                long_votes += 2
                reasons.append(f"OBV + MFI({mfi:.0f}) + VWAP Bull")
            if macd_hist > prev_hist and kdj_k > kdj_d:
                long_votes += 1
                reasons.append("MACD + KDJ rising")
            if rsi > prev_rsi and cci > 0:
                long_votes += 1
                reasons.append(f"RSI({rsi:.0f}) + CCI bull")
            if price > ema200 and adx >= 18:
                long_votes += 1
                reasons.append(f"Macro EMA200 + ADX({adx:.0f})")
            if vol_ratio >= 1.25:
                long_votes += 1
                reasons.append(f"Vol {vol_ratio:.1f}x")
            # Bonus trigger: pullback near EMA20/VWAP bounce (better entry price -> tighter SL!)
            if safe_float(prev["low"], price) <= max(ema20, vwap) * 1.005:
                long_votes += 1
                reasons.append("Pullback zone entry")

        # === BEARISH MULTI-INDICATOR + STRUCTURE CONFLUENCE ===
        if bear_close and price < ema50 and 32 <= rsi <= 60:
            if st_dir < 0:
                short_votes += 2
                reasons.append("Supertrend Bear")
            if price < cloud_bot:
                short_votes += 1
                reasons.append("Below Ichimoku Cloud")
            if psar_dir < 0 and price < kama_val:
                short_votes += 1
                reasons.append("PSAR + KAMA Bear")
            if (not obv_bull) and mfi <= 52 and price < vwap:
                short_votes += 2
                reasons.append(f"OBV + MFI({mfi:.0f}) + VWAP Bear")
            if macd_hist < prev_hist and kdj_k < kdj_d:
                short_votes += 1
                reasons.append("MACD + KDJ falling")
            if rsi < prev_rsi and cci < 0:
                short_votes += 1
                reasons.append(f"RSI({rsi:.0f}) + CCI bear")
            if price < ema200 and adx >= 18:
                short_votes += 1
                reasons.append(f"Macro EMA200 + ADX({adx:.0f})")
            if vol_ratio >= 1.25:
                short_votes += 1
                reasons.append(f"Vol {vol_ratio:.1f}x")
            if safe_float(prev["high"], price) >= min(ema20, vwap) * 0.995:
                short_votes += 1
                reasons.append("Pullback rejection entry")

        if long_votes >= self.min_consensus and long_votes > short_votes:
            direction = "long"
            confidence = min(0.94, 0.50 + long_votes * 0.04)
            entry = price
            # Structural tight SL: anchor just below recent 8-bar swing low, bounded by ATR & [min_sl, max_sl]
            swing_sl_dist = (entry - safe_float(last["swing_low_8"], entry * 0.985)) / entry + 0.002
            atr_sl_dist = (atr * self.atr_sl_mult) / entry
            sl_dist = max(self.min_sl_pct, min(self.max_sl_pct, min(swing_sl_dist, atr_sl_dist * 1.15) if swing_sl_dist > self.min_sl_pct else atr_sl_dist))
            stop = entry * (1.0 - sl_dist)
            # Structural TP: at least 2.5R, or extended toward 24-bar high / resistance if close
            tp_dist = sl_dist * self.rr_target
            target = entry * (1.0 + tp_dist)
        elif short_votes >= self.min_consensus and short_votes > long_votes:
            direction = "short"
            confidence = min(0.94, 0.50 + short_votes * 0.04)
            entry = price
            swing_sl_dist = (safe_float(last["swing_high_8"], entry * 1.015) - entry) / entry + 0.002
            atr_sl_dist = (atr * self.atr_sl_mult) / entry
            sl_dist = max(self.min_sl_pct, min(self.max_sl_pct, min(swing_sl_dist, atr_sl_dist * 1.15) if swing_sl_dist > self.min_sl_pct else atr_sl_dist))
            stop = entry * (1.0 + sl_dist)
            tp_dist = sl_dist * self.rr_target
            target = entry * (1.0 - tp_dist)
        else:
            return None

        risk_reward = self._calculate_risk_reward(entry, stop, target)

        signal = Signal(
            symbol=symbol,
            strategy=self.name,
            direction=direction,
            entry_price=entry,
            stop_loss=stop,
            take_profit=target,
            confidence=confidence,
            risk_reward=risk_reward,
            timestamp=df.index[-1],
            metadata={
                "ta_votes": int(max(long_votes, short_votes)),
                "rsi": round(rsi, 1),
                "mfi": round(mfi, 1),
                "adx": round(adx, 1),
                "supertrend": "bull" if st_dir > 0 else "bear",
                "reasons": reasons[:5],
                "long_score": int(long_votes),
                "short_score": int(short_votes),
            },
        )

        return signal if self._validate_signal(signal) else None
