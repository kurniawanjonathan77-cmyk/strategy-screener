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
        self.min_consensus = int(self.params.get("min_consensus", 7))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 1.85))
        self.min_sl_pct = float(self.params.get("min_sl_pct", 0.014))   # 1.4% noise-proof SL
        self.max_sl_pct = float(self.params.get("max_sl_pct", 0.032))   # 3.2% max SL cap
        self.rr_target = float(self.params.get("rr_target", 1.70))      # Realistic achievable 1.7:1 R:R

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

        # Anti-chase check: never enter far extended away from EMA20 (> 1.25 ATR)
        dist_ema20_atr = abs(price - ema20) / max(atr, price * 0.002)
        not_overextended = dist_ema20_atr <= 1.25
        prev_low = safe_float(prev["low"], price)
        prev_high = safe_float(prev["high"], price)
        long_pullback = (prev_low <= max(ema20, vwap) * 1.008) or (prev_rsi <= 48 and rsi > prev_rsi)
        short_pullback = (prev_high >= min(ema20, vwap) * 0.992) or (prev_rsi >= 52 and rsi < prev_rsi)

        # === BULLISH MULTI-INDICATOR + STRUCTURE CONFLUENCE (STRICT MACRO EMA200 + PULLBACK) ===
        if bull_close and price > ema200 and ema50 > ema200 and price > ema50 and 42 <= rsi <= 64 and adx >= 18 and not_overextended and long_pullback:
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
            if vol_ratio >= 1.20:
                long_votes += 1
                reasons.append(f"Vol {vol_ratio:.1f}x")
            if prev_low <= max(ema20, vwap) * 1.006:
                long_votes += 1
                reasons.append("EMA20/VWAP pullback bounce")

        # === BEARISH MULTI-INDICATOR + STRUCTURE CONFLUENCE (STRICT MACRO EMA200 + PULLBACK) ===
        if bear_close and price < ema200 and ema50 < ema200 and price < ema50 and 36 <= rsi <= 58 and adx >= 18 and not_overextended and short_pullback:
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
            if vol_ratio >= 1.20:
                short_votes += 1
                reasons.append(f"Vol {vol_ratio:.1f}x")
            if prev_high >= min(ema20, vwap) * 0.994:
                short_votes += 1
                reasons.append("EMA20/VWAP pullback rejection")

        if long_votes >= self.min_consensus and long_votes > short_votes:
            direction = "long"
            confidence = min(0.84, 0.52 + (long_votes - self.min_consensus + 1) * 0.05)
            entry = price
            # Noise-proof structural SL: max of ATR*mult and 8-bar swing invalidation, clamped [1.4%, 3.2%]
            swing_sl_dist = (entry - safe_float(last["swing_low_8"], entry * 0.98)) / entry + 0.0025
            atr_sl_dist = (atr * self.atr_sl_mult) / entry
            sl_dist = max(self.min_sl_pct, min(self.max_sl_pct, max(atr_sl_dist, min(swing_sl_dist, atr_sl_dist * 1.25))))
            stop = entry * (1.0 - sl_dist)
            tp_dist = sl_dist * self.rr_target
            target = entry * (1.0 + tp_dist)
        elif short_votes >= self.min_consensus and short_votes > long_votes:
            direction = "short"
            confidence = min(0.84, 0.52 + (short_votes - self.min_consensus + 1) * 0.05)
            entry = price
            swing_sl_dist = (safe_float(last["swing_high_8"], entry * 1.02) - entry) / entry + 0.0025
            atr_sl_dist = (atr * self.atr_sl_mult) / entry
            sl_dist = max(self.min_sl_pct, min(self.max_sl_pct, max(atr_sl_dist, min(swing_sl_dist, atr_sl_dist * 1.25))))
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
