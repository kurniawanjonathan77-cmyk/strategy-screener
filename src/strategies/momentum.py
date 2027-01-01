"""Momentum Strategy - Trend-Aligned MACD + EMA + RSI Guard + ATR Targets"""

from typing import Optional

import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_float


class MomentumStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("momentum", config)
        self.ema_fast = int(self.params.get("ema_fast", 12))
        self.ema_slow = int(self.params.get("ema_slow", 26))
        self.macd_signal = int(self.params.get("macd_signal", 9))
        self.roc_period = int(self.params.get("roc_period", 10))
        self.roc_threshold = float(self.params.get("roc_threshold", 0.015))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 2.0))
        self.rr_target = float(self.params.get("rr_target", 1.5))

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

        df["macd_hist_rising"] = df["macd_hist"] > df["macd_hist"].shift(1)
        df["macd_hist_falling"] = df["macd_hist"] < df["macd_hist"].shift(1)
        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.ema_slow, self.roc_period, 50) + 10:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]
        prev = df.iloc[-2]

        price = safe_float(latest["close"])
        if price <= 0:
            return None

        macd = safe_float(latest.get("macd", 0.0))
        macd_sig = safe_float(latest.get("macd_signal", 0.0))
        prev_macd = safe_float(prev.get("macd", 0.0))
        prev_macd_sig = safe_float(prev.get("macd_signal", 0.0))
        roc = safe_float(latest.get(f"roc_{self.roc_period}", 0.0))
        vol_ratio = safe_float(latest.get("volume_ratio", 1.0), 1.0)
        rsi = safe_float(latest.get("rsi_14", 50.0), 50.0)
        ema_50 = safe_float(latest.get("ema_50", price), price)
        ema_fast = safe_float(latest.get(f"ema_{self.ema_fast}", price), price)
        atr = safe_float(latest.get("atr_14", price * 0.015), price * 0.015)

        ema_cross = safe_float(latest.get("ema_cross", 0.0))
        ema_cross_prev = safe_float(prev.get("ema_cross", 0.0))
        bullish_cross = ema_cross_prev <= 0 and ema_cross > 0
        bearish_cross = ema_cross_prev >= 0 and ema_cross < 0

        macd_bullish = prev_macd <= prev_macd_sig and macd > macd_sig
        macd_bearish = prev_macd >= prev_macd_sig and macd < macd_sig

        hist_rising = bool(latest.get("macd_hist_rising", False))
        hist_falling = bool(latest.get("macd_hist_falling", False))

        long_score = 0
        short_score = 0
        reasons = []

        # Trend-aligned bullish momentum with anti-overbought RSI guard
        if price > ema_50 and 45 <= rsi <= 68 and price > safe_float(latest["open"]):
            if bullish_cross:
                long_score += 2
                reasons.append("EMA bullish crossover")
            if macd_bullish:
                long_score += 2
                reasons.append("MACD bullish crossover")
            if macd > macd_sig and price > ema_fast and hist_rising:
                long_score += 1
                reasons.append("MACD + EMA50 bullish alignment")
            if roc > self.roc_threshold:
                long_score += 1
                reasons.append(f"ROC positive ({roc:.1%})")
            if vol_ratio >= 1.3:
                long_score += 1
                reasons.append(f"Volume {vol_ratio:.1f}x")

        # Trend-aligned bearish momentum with anti-oversold RSI guard
        if price < ema_50 and 32 <= rsi <= 55 and price < safe_float(latest["open"]):
            if bearish_cross:
                short_score += 2
                reasons.append("EMA bearish crossover")
            if macd_bearish:
                short_score += 2
                reasons.append("MACD bearish crossover")
            if macd < macd_sig and price < ema_fast and hist_falling:
                short_score += 1
                reasons.append("MACD + EMA50 bearish alignment")
            if roc < -self.roc_threshold:
                short_score += 1
                reasons.append(f"ROC negative ({roc:.1%})")
            if vol_ratio >= 1.3:
                short_score += 1
                reasons.append(f"Volume {vol_ratio:.1f}x")

        if long_score >= 4 and long_score > short_score:
            direction = "long"
            confidence = min(0.90, 0.50 + long_score * 0.07)
            entry = price
            sl_dist = max(price * 0.018, min(price * 0.055, atr * self.atr_sl_mult))
            stop = entry - sl_dist
            target = entry + sl_dist * self.rr_target
        elif short_score >= 4 and short_score > long_score:
            direction = "short"
            confidence = min(0.90, 0.50 + short_score * 0.07)
            entry = price
            sl_dist = max(price * 0.018, min(price * 0.055, atr * self.atr_sl_mult))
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
                "macd": round(macd, 6),
                "macd_signal": round(macd_sig, 6),
                "roc": round(roc, 4),
                "rsi": round(rsi, 1),
                "volume_ratio": round(vol_ratio, 2),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
