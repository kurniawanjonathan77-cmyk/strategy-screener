"""Breakout Strategy - Donchian Channels, Volume Breakout"""

from typing import Optional

import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_bool, safe_float


class BreakoutStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("breakout", config)
        self.donchian_period = self.params.get("donchian_period", 20)
        self.volume_multiplier = self.params.get("volume_multiplier", 1.5)
        self.atr_period = self.params.get("atr_period", 14)
        self.atr_multiplier = self.params.get("atr_multiplier", 2.0)
        self.high_col = f"donchian_high_{self.donchian_period}"
        self.low_col = f"donchian_low_{self.donchian_period}"

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)

        if self.high_col not in df.columns:
            df[self.high_col] = df["high"].rolling(self.donchian_period).max()
        if self.low_col not in df.columns:
            df[self.low_col] = df["low"].rolling(self.donchian_period).min()

        df["breakout_up"] = df["high"] > df[self.high_col].shift(1)
        df["breakout_down"] = df["low"] < df[self.low_col].shift(1)

        close_safe = df["close"].replace(0, pd.NA)
        df["dist_from_high"] = (df[self.high_col] - df["close"]) / close_safe
        df["dist_from_low"] = (df["close"] - df[self.low_col]) / close_safe

        df["volume_surge"] = df["volume_ratio"] > self.volume_multiplier

        df["atr_stop_long"] = df["close"] - df["atr_14"] * self.atr_multiplier
        df["atr_stop_short"] = df["close"] + df["atr_14"] * self.atr_multiplier

        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < self.donchian_period + 10:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]

        current_price = safe_float(latest["close"])
        if current_price <= 0:
            return None

        breakout_up = safe_bool(latest.get("breakout_up", False))
        breakout_down = safe_bool(latest.get("breakout_down", False))
        volume_surge = safe_bool(latest.get("volume_surge", False))
        dist_from_high = safe_float(latest.get("dist_from_high", 1.0), 1.0)
        dist_from_low = safe_float(latest.get("dist_from_low", 1.0), 1.0)
        volume_ratio = safe_float(latest.get("volume_ratio", 1.0), 1.0)

        long_score = 0
        short_score = 0
        reasons = []

        if breakout_up and volume_surge:
            long_score += 3
            reasons.append("Donchian upper breakout + volume surge")
        elif breakout_up:
            long_score += 1
            reasons.append("Donchian upper breakout (low volume)")

        if breakout_down and volume_surge:
            short_score += 3
            reasons.append("Donchian lower breakout + volume surge")
        elif breakout_down:
            short_score += 1
            reasons.append("Donchian lower breakout (low volume)")

        if dist_from_high < 0.02 and not breakout_up:
            long_score += 1
            reasons.append(f"Near upper channel ({dist_from_high:.1%})")
        if dist_from_low < 0.02 and not breakout_down:
            short_score += 1
            reasons.append(f"Near lower channel ({dist_from_low:.1%})")

        if volume_ratio > 2.0:
            if long_score > short_score:
                long_score += 1
            elif short_score > long_score:
                short_score += 1
            reasons.append(f"Volume spike ({volume_ratio:.1f}x)")

        sma_50 = safe_float(latest.get("sma_50", current_price), current_price)
        if current_price > sma_50:
            long_score += 1
        else:
            short_score += 1

        if long_score >= 2 and long_score > short_score:
            direction = "long"
            confidence = min(0.85, 0.45 + long_score * 0.1)
            entry = current_price
            raw_stop = safe_float(latest.get("atr_stop_long", current_price * 0.94), current_price * 0.94)
            stop = raw_stop if 0 < raw_stop < entry * 0.995 else current_price * 0.94
            target = current_price * 1.15
        elif short_score >= 2 and short_score > long_score:
            direction = "short"
            confidence = min(0.85, 0.45 + short_score * 0.1)
            entry = current_price
            raw_stop = safe_float(latest.get("atr_stop_short", current_price * 1.06), current_price * 1.06)
            stop = raw_stop if raw_stop > entry * 1.005 else current_price * 1.06
            target = current_price * 0.85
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
                "volume_ratio": round(volume_ratio, 2),
                "dist_from_high": round(dist_from_high, 4),
                "dist_from_low": round(dist_from_low, 4),
                "atr": round(safe_float(latest.get("atr_14", 0.0)), 6),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
