"""Trend Following Strategy - EMA Trend + ADX + ATR Trailing"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_bool, safe_float


class TrendFollowingStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("trend_following", config)
        self.ema_trend = self.params.get("ema_trend", 200)
        self.ema_fast = self.params.get("ema_fast", 20)
        self.ema_slow = self.params.get("ema_slow", 50)
        self.adx_period = self.params.get("adx_period", 14)
        self.adx_threshold = self.params.get("adx_threshold", 25)
        self.atr_period = self.params.get("atr_period", 14)
        self.atr_multiplier = self.params.get("atr_multiplier", 2.5)

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)
        df = self._calculate_adx(df)

        trend_col = f"ema_{self.ema_trend}"
        fast_col = f"ema_{self.ema_fast}"
        slow_col = f"ema_{self.ema_slow}"
        df[trend_col] = df["close"].ewm(span=self.ema_trend, adjust=False).mean()
        df[fast_col] = df["close"].ewm(span=self.ema_fast, adjust=False).mean()
        df[slow_col] = df["close"].ewm(span=self.ema_slow, adjust=False).mean()

        df["trend_up"] = (df["close"] > df[trend_col]) & (df[fast_col] > df[slow_col])
        df["trend_down"] = (df["close"] < df[trend_col]) & (df[fast_col] < df[slow_col])

        df["pullback_long"] = (
            df["trend_up"] & (df["close"] < df[fast_col]) & (df["close"] > df[slow_col])
        )
        df["pullback_short"] = (
            df["trend_down"] & (df["close"] > df[fast_col]) & (df["close"] < df[slow_col])
        )

        df["trailing_stop_long"] = df["close"] - df["atr_14"] * self.atr_multiplier
        df["trailing_stop_short"] = df["close"] + df["atr_14"] * self.atr_multiplier

        return df

    def _calculate_adx(self, df: pd.DataFrame) -> pd.DataFrame:
        high = df["high"]
        low = df["low"]
        close = df["close"]

        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        up_move = high - high.shift()
        down_move = low.shift() - low

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        atr = tr.ewm(alpha=1.0 / self.adx_period, adjust=False).mean().replace(0, np.nan)
        plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / self.adx_period, adjust=False).mean() / atr
        minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / self.adx_period, adjust=False).mean() / atr

        di_sum = (plus_di + minus_di).replace(0, np.nan)
        dx = 100.0 * (plus_di - minus_di).abs() / di_sum
        adx = dx.ewm(alpha=1.0 / self.adx_period, adjust=False).mean()

        df["adx"] = adx.fillna(0.0)
        df["plus_di"] = plus_di.fillna(0.0)
        df["minus_di"] = minus_di.fillna(0.0)
        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.ema_trend, self.adx_period) + 20:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]
        prev = df.iloc[-2]

        current_price = safe_float(latest["close"])
        if current_price <= 0:
            return None

        adx = safe_float(latest.get("adx", 0.0))
        prev_adx = safe_float(prev.get("adx", 0.0))
        plus_di = safe_float(latest.get("plus_di", 0.0))
        minus_di = safe_float(latest.get("minus_di", 0.0))

        if adx < self.adx_threshold:
            return None

        trend_up = safe_bool(latest.get("trend_up", False))
        trend_down = safe_bool(latest.get("trend_down", False))
        pullback_long = safe_bool(latest.get("pullback_long", False))
        pullback_short = safe_bool(latest.get("pullback_short", False))

        long_score = 0
        short_score = 0
        reasons = []

        if trend_up and pullback_long and plus_di > minus_di:
            long_score += 3
            reasons.append(f"Uptrend pullback (ADX={adx:.0f})")

        if trend_down and pullback_short and minus_di > plus_di:
            short_score += 3
            reasons.append(f"Downtrend pullback (ADX={adx:.0f})")

        if trend_up and current_price > safe_float(prev["high"]) and plus_di > minus_di:
            long_score += 2
            reasons.append("Trend continuation breakout")
        if trend_down and current_price < safe_float(prev["low"]) and minus_di > plus_di:
            short_score += 2
            reasons.append("Downtrend continuation")

        if safe_float(latest.get("volume_ratio", 1.0), 1.0) > 1.2:
            if long_score > short_score:
                long_score += 1
            elif short_score > long_score:
                short_score += 1
            reasons.append("Volume confirmation")

        if adx > prev_adx:
            if long_score > short_score:
                long_score += 1
            elif short_score > long_score:
                short_score += 1
            reasons.append("ADX rising")

        if long_score >= 2 and long_score > short_score:
            direction = "long"
            confidence = min(0.85, 0.5 + long_score * 0.1)
            entry = current_price
            raw_stop = safe_float(latest.get("trailing_stop_long", current_price * 0.95), current_price * 0.95)
            stop = raw_stop if 0 < raw_stop < entry * 0.995 else current_price * 0.95
            target = current_price * 1.15
        elif short_score >= 2 and short_score > long_score:
            direction = "short"
            confidence = min(0.85, 0.5 + short_score * 0.1)
            entry = current_price
            raw_stop = safe_float(latest.get("trailing_stop_short", current_price * 1.05), current_price * 1.05)
            stop = raw_stop if raw_stop > entry * 1.005 else current_price * 1.05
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
                "adx": round(adx, 1),
                "plus_di": round(plus_di, 1),
                "minus_di": round(minus_di, 1),
                "trend_up": bool(trend_up),
                "trend_down": bool(trend_down),
                "pullback_long": bool(pullback_long),
                "pullback_short": bool(pullback_short),
                "ema_trend": round(safe_float(latest.get(f"ema_{self.ema_trend}", 0.0)), 6),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
