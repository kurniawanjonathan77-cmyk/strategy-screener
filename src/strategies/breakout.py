"""Breakout Strategy - Confirmed Candle-Close Donchian Breakout (Anti-Fakeout) + ATR Targets"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_bool, safe_float


class BreakoutStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("breakout", config)
        self.donchian_period = int(self.params.get("donchian_period", 20))
        self.volume_multiplier = float(self.params.get("volume_multiplier", 1.4))
        self.atr_period = int(self.params.get("atr_period", 14))
        self.atr_multiplier = float(self.params.get("atr_multiplier", 2.0))
        self.rr_target = float(self.params.get("rr_target", 1.55))
        self.high_col = f"donchian_high_{self.donchian_period}"
        self.low_col = f"donchian_low_{self.donchian_period}"

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)

        if self.high_col not in df.columns:
            df[self.high_col] = df["high"].rolling(self.donchian_period).max()
        if self.low_col not in df.columns:
            df[self.low_col] = df["low"].rolling(self.donchian_period).min()

        # Require candle CLOSE beyond channel (prevents wick fakeouts!)
        df["breakout_up"] = df["close"] > df[self.high_col].shift(1)
        df["breakout_down"] = df["close"] < df[self.low_col].shift(1)

        rng = (df["high"] - df["low"]).replace(0, np.nan)
        df["body_ratio"] = ((df["close"] - df["open"]).abs() / rng).fillna(0.0)
        df["volume_surge"] = df["volume_ratio"] >= self.volume_multiplier
        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.donchian_period, 50) + 10:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]

        price = safe_float(latest["close"])
        if price <= 0:
            return None

        breakout_up = safe_bool(latest.get("breakout_up", False))
        breakout_down = safe_bool(latest.get("breakout_down", False))
        volume_surge = safe_bool(latest.get("volume_surge", False))
        vol_ratio = safe_float(latest.get("volume_ratio", 1.0), 1.0)
        body_ratio = safe_float(latest.get("body_ratio", 0.0), 0.0)
        rsi = safe_float(latest.get("rsi_14", 50.0), 50.0)
        ema_50 = safe_float(latest.get("ema_50", price), price)
        atr = safe_float(latest.get("atr_14", price * 0.015), price * 0.015)

        long_score = 0
        short_score = 0
        reasons = []

        # Confirmed close breakout with trend & non-exhausted RSI
        if breakout_up and price > ema_50 and rsi <= 74 and body_ratio >= 0.45:
            long_score += 2
            reasons.append("Donchian close breakout up")
            if volume_surge:
                long_score += 2
                reasons.append(f"Volume surge ({vol_ratio:.1f}x)")
            if safe_float(latest.get("macd_hist", 0.0)) > 0:
                long_score += 1
                reasons.append("MACD bullish")

        if breakout_down and price < ema_50 and rsi >= 26 and body_ratio >= 0.45:
            short_score += 2
            reasons.append("Donchian close breakdown")
            if volume_surge:
                short_score += 2
                reasons.append(f"Volume surge ({vol_ratio:.1f}x)")
            if safe_float(latest.get("macd_hist", 0.0)) < 0:
                short_score += 1
                reasons.append("MACD bearish")

        if long_score >= 4 and long_score > short_score:
            direction = "long"
            confidence = min(0.88, 0.50 + long_score * 0.07)
            entry = price
            sl_dist = max(price * 0.018, min(price * 0.055, atr * self.atr_multiplier))
            stop = entry - sl_dist
            target = entry + sl_dist * self.rr_target
        elif short_score >= 4 and short_score > long_score:
            direction = "short"
            confidence = min(0.88, 0.50 + short_score * 0.07)
            entry = price
            sl_dist = max(price * 0.018, min(price * 0.055, atr * self.atr_multiplier))
            stop = entry + sl_dist
            target = entry - sl_dist * self.rr_target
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
                "donchian_high": round(safe_float(latest.get(self.high_col, 0.0)), 6),
                "donchian_low": round(safe_float(latest.get(self.low_col, 0.0)), 6),
                "breakout_up": bool(breakout_up),
                "breakout_down": bool(breakout_down),
                "volume_ratio": round(vol_ratio, 2),
                "rsi": round(rsi, 1),
                "atr": round(atr, 6),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
