"""High-Leverage Sniper Strategy (15m Timeframe) - Tight ATR Stop Loss for 10x-50x+ Futures"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_float


class HighLevSniperStrategy(BaseStrategy):
    """
    15m precision scalp/sniper strategy engineered specifically for high leverage (10x-50x+):
    - Tight ATR-bounded Stop Loss (0.4% - 1.5%) so liquidation stays safely beyond SL.
    - Combines EMA 9/21/50 micro-trend, fast RSI-7 pullback/snap, rolling VWAP reclaim,
      and volume expansion confirmation.
    """

    def __init__(self, config: dict):
        super().__init__("high_lev_sniper", config)
        self.timeframe = self.params.get("timeframe", "15m")
        self.ema_fast = int(self.params.get("ema_fast", 9))
        self.ema_mid = int(self.params.get("ema_mid", 21))
        self.ema_slow = int(self.params.get("ema_slow", 50))
        self.rsi_period = int(self.params.get("rsi_period", 7))
        self.vwap_period = int(self.params.get("vwap_period", 24))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 1.25))
        self.min_sl_pct = float(self.params.get("min_sl_pct", 0.004))   # 0.4% min SL
        self.max_sl_pct = float(self.params.get("max_sl_pct", 0.015))   # 1.5% max SL (keeps 25x-50x viable)
        self.rr_target = float(self.params.get("rr_target", 2.4))

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)
        close = df["close"]

        df[f"ema_{self.ema_fast}"] = close.ewm(span=self.ema_fast, adjust=False).mean()
        df[f"ema_{self.ema_mid}"] = close.ewm(span=self.ema_mid, adjust=False).mean()
        df[f"ema_{self.ema_slow}"] = close.ewm(span=self.ema_slow, adjust=False).mean()

        # Fast RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(self.rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        df[f"rsi_{self.rsi_period}"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        # Rolling VWAP
        tp = (df["high"] + df["low"] + close) / 3.0
        vol_sum = df["volume"].rolling(self.vwap_period).sum().replace(0, np.nan)
        df["sniper_vwap"] = (tp * df["volume"]).rolling(self.vwap_period).sum() / vol_sum

        # ATR % of price for tight stop sizing
        df["atr_pct"] = (df["atr_14"] / close.replace(0, np.nan)).fillna(0.008)

        # Candle body strength
        rng = (df["high"] - df["low"]).replace(0, np.nan)
        df["candle_body_ratio"] = ((close - df["open"]).abs() / rng).fillna(0.0)
        df["bull_candle"] = close > df["open"]
        df["bear_candle"] = close < df["open"]

        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.ema_slow, self.vwap_period) + 15:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        price = safe_float(latest["close"])
        if price <= 0:
            return None

        ema_f = safe_float(latest.get(f"ema_{self.ema_fast}"), price)
        ema_m = safe_float(latest.get(f"ema_{self.ema_mid}"), price)
        ema_s = safe_float(latest.get(f"ema_{self.ema_slow}"), price)
        prev_close = safe_float(prev["close"], price)
        prev_low = safe_float(prev["low"], price)
        prev_high = safe_float(prev["high"], price)

        rsi = safe_float(latest.get(f"rsi_{self.rsi_period}"), 50.0)
        prev_rsi = safe_float(prev.get(f"rsi_{self.rsi_period}"), 50.0)
        vwap = safe_float(latest.get("sniper_vwap"), price)
        vol_ratio = safe_float(latest.get("volume_ratio"), 1.0)
        atr_pct = safe_float(latest.get("atr_pct"), 0.008)
        body_ratio = safe_float(latest.get("candle_body_ratio"), 0.0)
        bull_candle = bool(latest.get("bull_candle", False))
        bear_candle = bool(latest.get("bear_candle", False))

        long_score = 0
        short_score = 0
        reasons = []

        # 1. Micro-trend EMA alignment
        if ema_f > ema_m > ema_s and price > ema_m:
            long_score += 2
            reasons.append("15m EMA 9>21>50 bull stack")
        elif ema_f < ema_m < ema_s and price < ema_m:
            short_score += 2
            reasons.append("15m EMA 9<21<50 bear stack")

        # 2. Pullback bounce off EMA 21 or VWAP
        if prev_low <= ema_m * 1.003 and price > ema_f and bull_candle:
            long_score += 2
            reasons.append("EMA21 pullback bounce")
        elif prev_high >= ema_m * 0.997 and price < ema_f and bear_candle:
            short_score += 2
            reasons.append("EMA21 pullback rejection")

        # 3. VWAP reclaim / rejection
        if prev_close <= vwap and price > vwap and bull_candle:
            long_score += 2
            reasons.append("15m VWAP reclaim")
        elif prev_close >= vwap and price < vwap and bear_candle:
            short_score += 2
            reasons.append("15m VWAP breakdown")

        # 4. Fast RSI snap (oversold turning up / overbought turning down)
        if prev_rsi <= 30 and rsi > prev_rsi and rsi < 55:
            long_score += 2
            reasons.append(f"RSI7 snap up ({prev_rsi:.0f}->{rsi:.0f})")
        elif prev_rsi >= 70 and rsi < prev_rsi and rsi > 45:
            short_score += 2
            reasons.append(f"RSI7 snap down ({prev_rsi:.0f}->{rsi:.0f})")

        # 5. Volume & momentum candle confirmation
        if vol_ratio >= 1.5 and body_ratio >= 0.45:
            if bull_candle and long_score > short_score:
                long_score += 1
                reasons.append(f"Vol surge {vol_ratio:.1f}x")
            elif bear_candle and short_score > long_score:
                short_score += 1
                reasons.append(f"Vol surge {vol_ratio:.1f}x")

        # Require crisp high-conviction sniper trigger
        if long_score >= 4 and long_score > short_score:
            direction = "long"
            confidence = min(0.90, 0.50 + long_score * 0.06)
        elif short_score >= 4 and short_score > long_score:
            direction = "short"
            confidence = min(0.90, 0.50 + short_score * 0.06)
        else:
            return None

        # Tight ATR-derived stop loss (0.4% to 1.5%) engineered for high leverage
        sl_pct = max(self.min_sl_pct, min(self.max_sl_pct, atr_pct * self.atr_sl_mult))
        tp_pct = sl_pct * self.rr_target

        entry = price
        if direction == "long":
            stop = entry * (1.0 - sl_pct)
            target = entry * (1.0 + tp_pct)
        else:
            stop = entry * (1.0 + sl_pct)
            target = entry * (1.0 - tp_pct)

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
                "timeframe": self.timeframe,
                "sniper_mode": True,
                "sl_pct": round(sl_pct * 100.0, 2),
                "tp_pct": round(tp_pct * 100.0, 2),
                "atr_pct": round(atr_pct * 100.0, 2),
                "rsi": round(rsi, 1),
                "volume_ratio": round(vol_ratio, 2),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
