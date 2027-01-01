"""Volume Breakout Strategy - Trend-Aligned Institutional Volume Impulse + VWAP + ATR Targets"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_bool, safe_float


class VolumeBreakoutStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("volume_breakout", config)
        self.volume_lookback = int(self.params.get("volume_lookback", 20))
        self.volume_multiplier = float(self.params.get("volume_multiplier", 2.0))
        self.price_change_threshold = float(self.params.get("price_change_threshold", 0.015))
        self.vwap_period = int(self.params.get("vwap_period", 20))
        self.rsi_period = int(self.params.get("rsi_period", 14))
        self.rsi_max_entry = float(self.params.get("rsi_max_entry", 70))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 1.9))
        self.rr_target = float(self.params.get("rr_target", 1.55))

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)
        close = df["close"]

        df["volume_sma"] = df["volume"].rolling(self.volume_lookback).mean()
        df["volume_ratio"] = (df["volume"] / df["volume_sma"].replace(0, np.nan)).fillna(1.0)

        df["typical_price"] = (df["high"] + df["low"] + close) / 3.0
        df["vwap_num"] = (df["typical_price"] * df["volume"]).rolling(self.vwap_period).sum()
        df["vwap_den"] = df["volume"].rolling(self.vwap_period).sum().replace(0, np.nan)
        df["vwap"] = df["vwap_num"] / df["vwap_den"]
        df["vwap_distance"] = (close - df["vwap"]) / df["vwap"].replace(0, np.nan)

        df["price_change"] = close.pct_change()
        df["price_change_abs"] = df["price_change"].abs()

        df["volume_spike"] = df["volume_ratio"] >= self.volume_multiplier
        df["price_expansion"] = df["price_change_abs"] >= self.price_change_threshold

        rng = (df["high"] - df["low"]).replace(0, np.nan)
        body_ratio = (close - df["open"]).abs() / rng
        df["strong_bullish"] = (close > df["open"]) & (body_ratio >= 0.5)
        df["strong_bearish"] = (close < df["open"]) & (body_ratio >= 0.5)

        rsi_col = f"rsi_{self.rsi_period}"
        if rsi_col not in df.columns:
            delta = close.diff()
            gain = delta.where(delta > 0, 0.0).rolling(self.rsi_period).mean()
            loss = (-delta.where(delta < 0, 0.0)).rolling(self.rsi_period).mean()
            rs = gain / loss.replace(0, np.nan)
            df[rsi_col] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.volume_lookback, self.vwap_period, self.rsi_period, 50) + 10:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]

        price = safe_float(latest["close"])
        if price <= 0:
            return None

        vol_ratio = safe_float(latest.get("volume_ratio", 1.0), 1.0)
        price_change = safe_float(latest.get("price_change", 0.0))
        vwap_dist = safe_float(latest.get("vwap_distance", 0.0))
        rsi = safe_float(latest.get(f"rsi_{self.rsi_period}", 50.0), 50.0)
        ema_50 = safe_float(latest.get("ema_50", price), price)
        atr = safe_float(latest.get("atr_14", price * 0.015), price * 0.015)

        strong_bull = safe_bool(latest.get("strong_bullish", False))
        strong_bear = safe_bool(latest.get("strong_bearish", False))
        vol_spike = safe_bool(latest.get("volume_spike", False))
        price_exp = safe_bool(latest.get("price_expansion", False))

        long_score = 0
        short_score = 0
        reasons = []

        if strong_bull and price > ema_50 and rsi <= self.rsi_max_entry:
            if vol_spike and price_exp and price_change > 0:
                long_score += 3
                reasons.append(f"Vol impulse {vol_ratio:.1f}x (+{price_change:.1%})")
            if -0.005 <= vwap_dist <= 0.025 and price_change > 0:
                long_score += 2
                reasons.append("VWAP reclaim bullish")
            if safe_float(latest.get("macd_hist", 0.0)) > 0:
                long_score += 1
                reasons.append("MACD positive")

        if strong_bear and price < ema_50 and rsi >= (100 - self.rsi_max_entry):
            if vol_spike and price_exp and price_change < 0:
                short_score += 3
                reasons.append(f"Vol impulse {vol_ratio:.1f}x ({price_change:.1%})")
            if -0.025 <= vwap_dist <= 0.005 and price_change < 0:
                short_score += 2
                reasons.append("VWAP break bearish")
            if safe_float(latest.get("macd_hist", 0.0)) < 0:
                short_score += 1
                reasons.append("MACD negative")

        if long_score >= 4 and long_score > short_score:
            direction = "long"
            confidence = min(0.88, 0.50 + long_score * 0.07)
            entry = price
            sl_dist = max(price * 0.016, min(price * 0.05, atr * self.atr_sl_mult))
            stop = entry - sl_dist
            target = entry + sl_dist * self.rr_target
        elif short_score >= 4 and short_score > long_score:
            direction = "short"
            confidence = min(0.88, 0.50 + short_score * 0.07)
            entry = price
            sl_dist = max(price * 0.016, min(price * 0.05, atr * self.atr_sl_mult))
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
                "volume_ratio": round(vol_ratio, 2),
                "price_change": round(price_change, 4),
                "vwap_distance": round(vwap_dist, 4),
                "rsi": round(rsi, 1),
                "strong_bullish": bool(strong_bull),
                "strong_bearish": bool(strong_bear),
                "volume_spike": bool(vol_spike),
                "price_expansion": bool(price_exp),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
