"""Trend Following Strategy - Confirmed Pullback Bounce + ADX + ATR-Scaled Realistic R:R"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_bool, safe_float


class TrendFollowingStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("trend_following", config)
        self.ema_trend = int(self.params.get("ema_trend", 200))
        self.ema_fast = int(self.params.get("ema_fast", 20))
        self.ema_slow = int(self.params.get("ema_slow", 50))
        self.adx_period = int(self.params.get("adx_period", 14))
        self.adx_threshold = float(self.params.get("adx_threshold", 22))
        self.atr_period = int(self.params.get("atr_period", 14))
        self.atr_multiplier = float(self.params.get("atr_multiplier", 2.0))
        self.rr_target = float(self.params.get("rr_target", 1.55))

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)
        df = self._calculate_adx(df)

        trend_col = f"ema_{self.ema_trend}"
        fast_col = f"ema_{self.ema_fast}"
        slow_col = f"ema_{self.ema_slow}"
        df[trend_col] = df["close"].ewm(span=self.ema_trend, adjust=False).mean()
        df[fast_col] = df["close"].ewm(span=self.ema_fast, adjust=False).mean()
        df[slow_col] = df["close"].ewm(span=self.ema_slow, adjust=False).mean()

        df["ema_slow_rising"] = df[slow_col] > df[slow_col].shift(5)
        df["ema_slow_falling"] = df[slow_col] < df[slow_col].shift(5)

        df["trend_up"] = (
            (df["close"] > df[trend_col])
            & (df[fast_col] > df[slow_col])
            & (df[slow_col] > df[trend_col])
            & df["ema_slow_rising"]
        )
        df["trend_down"] = (
            (df["close"] < df[trend_col])
            & (df[fast_col] < df[slow_col])
            & (df[slow_col] < df[trend_col])
            & df["ema_slow_falling"]
        )

        # Confirmed bounce off EMA20 pullback (prev dipped to EMA20, current closes strong above EMA20)
        df["pullback_bounce_long"] = (
            df["trend_up"]
            & (df["low"].shift(1) <= df[fast_col].shift(1) * 1.005)
            & (df["close"] > df[fast_col])
            & (df["close"] > df["open"])
            & (df["close"] > df["close"].shift(1))
        )
        df["pullback_bounce_short"] = (
            df["trend_down"]
            & (df["high"].shift(1) >= df[fast_col].shift(1) * 0.995)
            & (df["close"] < df[fast_col])
            & (df["close"] < df["open"])
            & (df["close"] < df["close"].shift(1))
        )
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

        price = safe_float(latest["close"])
        if price <= 0:
            return None

        adx = safe_float(latest.get("adx", 0.0))
        prev_adx = safe_float(prev.get("adx", 0.0))
        plus_di = safe_float(latest.get("plus_di", 0.0))
        minus_di = safe_float(latest.get("minus_di", 0.0))
        rsi = safe_float(latest.get("rsi_14", 50.0), 50.0)
        atr = safe_float(latest.get("atr_14", price * 0.015), price * 0.015)

        if adx < self.adx_threshold:
            return None

        trend_up = safe_bool(latest.get("trend_up", False))
        trend_down = safe_bool(latest.get("trend_down", False))
        bounce_long = safe_bool(latest.get("pullback_bounce_long", False))
        bounce_short = safe_bool(latest.get("pullback_bounce_short", False))

        long_score = 0
        short_score = 0
        reasons = []

        if trend_up and plus_di > minus_di and 42 <= rsi <= 68:
            if bounce_long:
                long_score += 3
                reasons.append(f"Confirmed EMA20 pullback bounce (ADX={adx:.0f})")
            elif price > safe_float(prev["high"]) and safe_float(latest.get("volume_ratio", 1.0)) >= 1.2:
                long_score += 2
                reasons.append(f"Uptrend breakout continuation (ADX={adx:.0f})")
            if adx > prev_adx:
                long_score += 1
                reasons.append("ADX rising")

        if trend_down and minus_di > plus_di and 32 <= rsi <= 58:
            if bounce_short:
                short_score += 3
                reasons.append(f"Confirmed EMA20 pullback rejection (ADX={adx:.0f})")
            elif price < safe_float(prev["low"]) and safe_float(latest.get("volume_ratio", 1.0)) >= 1.2:
                short_score += 2
                reasons.append(f"Downtrend continuation (ADX={adx:.0f})")
            if adx > prev_adx:
                short_score += 1
                reasons.append("ADX rising")

        if long_score >= 3 and long_score > short_score:
            direction = "long"
            confidence = min(0.88, 0.52 + long_score * 0.08)
            entry = price
            sl_dist = max(price * 0.018, min(price * 0.05, atr * self.atr_multiplier))
            stop = entry - sl_dist
            target = entry + sl_dist * self.rr_target
        elif short_score >= 3 and short_score > long_score:
            direction = "short"
            confidence = min(0.88, 0.52 + short_score * 0.08)
            entry = price
            sl_dist = max(price * 0.018, min(price * 0.05, atr * self.atr_multiplier))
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
                "adx": round(adx, 1),
                "plus_di": round(plus_di, 1),
                "minus_di": round(minus_di, 1),
                "trend_up": bool(trend_up),
                "trend_down": bool(trend_down),
                "ema_trend": round(safe_float(latest.get(f"ema_{self.ema_trend}", 0.0)), 6),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
