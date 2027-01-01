"""Momentum Strategy - MACD, EMA Crossover, ROC"""

from typing import Optional

import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_float


class MomentumStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("momentum", config)
        self.ema_fast = self.params.get("ema_fast", 12)
        self.ema_slow = self.params.get("ema_slow", 26)
        self.macd_signal = self.params.get("macd_signal", 9)
        self.roc_period = self.params.get("roc_period", 10)
        self.roc_threshold = self.params.get("roc_threshold", 0.02)

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)

        fast_col = f"ema_{self.ema_fast}"
        slow_col = f"ema_{self.ema_slow}"
        if fast_col not in df.columns:
            df[fast_col] = df["close"].ewm(span=self.ema_fast, adjust=False).mean()
        if slow_col not in df.columns:
            df[slow_col] = df["close"].ewm(span=self.ema_slow, adjust=False).mean()

        df["ema_cross"] = df[fast_col] - df[slow_col]
        df["ema_cross_prev"] = df["ema_cross"].shift(1)

        roc_col = f"roc_{self.roc_period}"
        if roc_col not in df.columns:
            df[roc_col] = df["close"].pct_change(self.roc_period)

        df["momentum_score"] = 0
        df.loc[df["close"] > df[fast_col], "momentum_score"] += 1
        df.loc[df["close"] > df[slow_col], "momentum_score"] += 1
        df.loc[df["macd"] > df["macd_signal"], "momentum_score"] += 1
        df.loc[df[roc_col] > 0, "momentum_score"] += 1
        df.loc[df["volume_ratio"] > 1.2, "momentum_score"] += 1

        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.ema_slow, self.roc_period) + 10:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]
        prev = df.iloc[-2]

        current_price = safe_float(latest["close"])
        if current_price <= 0:
            return None

        momentum_score = int(safe_float(latest.get("momentum_score", 0)))
        macd = safe_float(latest.get("macd", 0.0))
        macd_sig = safe_float(latest.get("macd_signal", 0.0))
        prev_macd = safe_float(prev.get("macd", 0.0))
        prev_macd_sig = safe_float(prev.get("macd_signal", 0.0))
        roc = safe_float(latest.get(f"roc_{self.roc_period}", 0.0))
        volume_ratio = safe_float(latest.get("volume_ratio", 1.0), 1.0)

        ema_cross = safe_float(latest.get("ema_cross", 0.0))
        ema_cross_prev = safe_float(prev.get("ema_cross", 0.0))
        bullish_cross = ema_cross_prev <= 0 and ema_cross > 0
        bearish_cross = ema_cross_prev >= 0 and ema_cross < 0

        macd_bullish = prev_macd <= prev_macd_sig and macd > macd_sig
        macd_bearish = prev_macd >= prev_macd_sig and macd < macd_sig

        long_score = 0
        short_score = 0
        reasons = []

        if bullish_cross:
            long_score += 2
            reasons.append("EMA bullish crossover")
        elif bearish_cross:
            short_score += 2
            reasons.append("EMA bearish crossover")

        if macd_bullish:
            long_score += 2
            reasons.append("MACD bullish crossover")
        elif macd_bearish:
            short_score += 2
            reasons.append("MACD bearish crossover")

        ema_fast_val = safe_float(latest.get(f"ema_{self.ema_fast}", current_price), current_price)
        if macd > macd_sig and current_price > ema_fast_val:
            long_score += 1
            reasons.append("MACD + EMA aligned bullish")
        elif macd < macd_sig and current_price < ema_fast_val:
            short_score += 1
            reasons.append("MACD + EMA aligned bearish")

        if roc > self.roc_threshold:
            long_score += 1
            reasons.append(f"ROC positive ({roc:.2%})")
        elif roc < -self.roc_threshold:
            short_score += 1
            reasons.append(f"ROC negative ({roc:.2%})")

        if volume_ratio > 1.5:
            if long_score > short_score:
                long_score += 1
            elif short_score > long_score:
                short_score += 1
            reasons.append(f"High volume ({volume_ratio:.1f}x)")

        if long_score >= 3 and long_score > short_score:
            direction = "long"
            confidence = min(0.9, 0.4 + long_score * 0.1)
            entry = current_price
            stop = current_price * 0.94
            target = current_price * 1.12
        elif short_score >= 3 and short_score > long_score:
            direction = "short"
            confidence = min(0.9, 0.4 + short_score * 0.1)
            entry = current_price
            stop = current_price * 1.06
            target = current_price * 0.88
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
                "momentum_score": momentum_score,
                "macd": round(macd, 6),
                "macd_signal": round(macd_sig, 6),
                "roc": round(roc, 4),
                "volume_ratio": round(volume_ratio, 2),
                "ema_cross": round(ema_cross, 6),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
