"""Volatility Strategy - Keltner Channels, Squeeze, ATR"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_bool, safe_float


class VolatilityStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("volatility", config)
        self.keltner_period = self.params.get("keltner_period", 20)
        self.keltner_multiplier = self.params.get("keltner_multiplier", 2.0)
        self.atr_period = self.params.get("atr_period", 14)
        self.squeeze_threshold = self.params.get("squeeze_threshold", 0.05)

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)

        df["kc_mid"] = df["close"].ewm(span=self.keltner_period, adjust=False).mean()
        df["kc_upper"] = df["kc_mid"] + df["atr_14"] * self.keltner_multiplier
        df["kc_lower"] = df["kc_mid"] - df["atr_14"] * self.keltner_multiplier
        df["kc_width"] = (df["kc_upper"] - df["kc_lower"]) / df["kc_mid"].replace(0, np.nan)

        df["squeeze_on"] = (df["bb_upper"] < df["kc_upper"]) & (df["bb_lower"] > df["kc_lower"])
        df["squeeze_off"] = (~df["squeeze_on"]) & df["squeeze_on"].shift(1, fill_value=False)

        df["volatility_rank"] = df["kc_width"].rolling(252, min_periods=20).rank(pct=True)
        df["squeeze_momentum"] = df["close"].pct_change(5)

        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.keltner_period, self.atr_period) + 20:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]

        current_price = safe_float(latest["close"])
        if current_price <= 0:
            return None

        squeeze_on = safe_bool(latest.get("squeeze_on", False))
        squeeze_off = safe_bool(latest.get("squeeze_off", False))
        kc_width = safe_float(latest.get("kc_width", 0.0))
        volatility_rank = safe_float(latest.get("volatility_rank", 0.5), 0.5)
        momentum = safe_float(latest.get("squeeze_momentum", 0.0))
        kc_upper = safe_float(latest.get("kc_upper", current_price), current_price)
        kc_lower = safe_float(latest.get("kc_lower", current_price), current_price)
        kc_span = kc_upper - kc_lower
        kc_pct = (current_price - kc_lower) / kc_span if kc_span > 1e-12 else 0.5

        long_score = 0
        short_score = 0
        reasons = []

        if squeeze_off:
            if momentum > 0:
                long_score += 3
                reasons.append("Squeeze release bullish")
            elif momentum < 0:
                short_score += 3
                reasons.append("Squeeze release bearish")

        if squeeze_on and volatility_rank < 0.2:
            if momentum > 0.01:
                long_score += 2
                reasons.append("Low vol + positive momentum")
            elif momentum < -0.01:
                short_score += 2
                reasons.append("Low vol + negative momentum")

        if kc_pct < 0.1:
            long_score += 1
            reasons.append(f"Near KC lower ({kc_pct:.1%})")
        elif kc_pct > 0.9:
            short_score += 1
            reasons.append(f"Near KC upper ({kc_pct:.1%})")

        bb_width = safe_float(latest.get("bb_width", 0.0))
        if kc_width > 0 and bb_width < kc_width * 0.8:
            reasons.append("BB inside KC (compression)")
            if momentum > 0:
                long_score += 1
            else:
                short_score += 1

        if safe_float(latest.get("volume_ratio", 1.0), 1.0) > 1.5:
            if long_score > short_score:
                long_score += 1
            elif short_score > long_score:
                short_score += 1
            reasons.append("Volume confirmation")

        if long_score >= 2 and long_score > short_score:
            direction = "long"
            confidence = min(0.8, 0.4 + long_score * 0.12)
            entry = current_price
            stop = current_price * 0.96
            target = current_price * 1.10
        elif short_score >= 2 and short_score > long_score:
            direction = "short"
            confidence = min(0.8, 0.4 + short_score * 0.12)
            entry = current_price
            stop = current_price * 1.04
            target = current_price * 0.90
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
                "kc_upper": round(kc_upper, 6),
                "kc_lower": round(kc_lower, 6),
                "kc_pct": round(kc_pct, 3),
                "kc_width": round(kc_width, 4),
                "bb_width": round(bb_width, 4),
                "squeeze_on": bool(squeeze_on),
                "squeeze_off": bool(squeeze_off),
                "volatility_rank": round(volatility_rank, 3),
                "momentum": round(momentum, 4),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
