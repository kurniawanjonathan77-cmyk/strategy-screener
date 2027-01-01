"""Mean Reversion Scalp - Fast RSI + Wide BB for Quick Mean Reversion"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_bool, safe_float


class MeanReversionScalpStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("mean_reversion_scalp", config)
        self.bb_period = self.params.get("bb_period", 20)
        self.bb_std = self.params.get("bb_std", 2.5)
        self.rsi_period = self.params.get("rsi_period", 7)
        self.rsi_extreme_low = self.params.get("rsi_extreme_low", 20)
        self.rsi_extreme_high = self.params.get("rsi_extreme_high", 80)
        self.holding_periods = self.params.get("holding_periods", 12)

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)

        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0.0).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(self.rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        df[f"rsi_{self.rsi_period}"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        df["bb_mid"] = df["close"].rolling(self.bb_period).mean()
        bb_std_val = df["close"].rolling(self.bb_period).std()
        df["bb_upper"] = df["bb_mid"] + self.bb_std * bb_std_val
        df["bb_lower"] = df["bb_mid"] - self.bb_std * bb_std_val
        bb_span = (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)
        df["bb_width"] = bb_span / df["bb_mid"].replace(0, np.nan)
        df["bb_pct"] = (df["close"] - df["bb_lower"]) / bb_span

        df["kc_mid"] = df["close"].ewm(span=self.bb_period, adjust=False).mean()
        df["kc_upper"] = df["kc_mid"] + df["atr_14"] * 1.5
        df["kc_lower"] = df["kc_mid"] - df["atr_14"] * 1.5
        df["squeeze"] = (df["bb_upper"] < df["kc_upper"]) & (df["bb_lower"] > df["kc_lower"])

        df["rsi_oversold"] = df[f"rsi_{self.rsi_period}"] <= self.rsi_extreme_low
        df["rsi_overbought"] = df[f"rsi_{self.rsi_period}"] >= self.rsi_extreme_high
        df["bb_extreme_low"] = df["bb_pct"] <= 0.05
        df["bb_extreme_high"] = df["bb_pct"] >= 0.95

        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.bb_period, self.rsi_period) + 10:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]

        current_price = safe_float(latest["close"])
        if current_price <= 0:
            return None

        rsi = safe_float(latest.get(f"rsi_{self.rsi_period}", 50.0), 50.0)
        bb_pct = safe_float(latest.get("bb_pct", 0.5), 0.5)
        squeeze = safe_bool(latest.get("squeeze", False))

        rsi_oversold = safe_bool(latest.get("rsi_oversold", False))
        rsi_overbought = safe_bool(latest.get("rsi_overbought", False))
        bb_extreme_low = safe_bool(latest.get("bb_extreme_low", False))
        bb_extreme_high = safe_bool(latest.get("bb_extreme_high", False))

        long_score = 0
        short_score = 0
        reasons = []

        if rsi_oversold and bb_extreme_low:
            long_score += 3
            reasons.append(f"RSI {rsi:.0f} + BB extreme low")
        if rsi_overbought and bb_extreme_high:
            short_score += 3
            reasons.append(f"RSI {rsi:.0f} + BB extreme high")

        if rsi_oversold and not bb_extreme_low:
            long_score += 1
            reasons.append(f"RSI oversold ({rsi:.0f})")
        if rsi_overbought and not bb_extreme_high:
            short_score += 1
            reasons.append(f"RSI overbought ({rsi:.0f})")

        if bb_extreme_low and not rsi_oversold:
            long_score += 1
            reasons.append(f"BB lower extreme (pct={bb_pct:.2f})")
        if bb_extreme_high and not rsi_overbought:
            short_score += 1
            reasons.append(f"BB upper extreme (pct={bb_pct:.2f})")

        if squeeze:
            long_score = max(0, long_score - 1)
            short_score = max(0, short_score - 1)
            reasons.append("Squeeze - avoid")

        if safe_float(latest.get("volume_ratio", 1.0), 1.0) > 1.5:
            if long_score > short_score:
                long_score += 1
            elif short_score > long_score:
                short_score += 1
            reasons.append("Volume spike")

        if long_score >= 2 and long_score > short_score:
            direction = "long"
            confidence = min(0.75, 0.4 + long_score * 0.1)
            entry = current_price
            stop = current_price * 0.97
            target = safe_float(latest.get("bb_mid", current_price * 1.02), current_price * 1.02)
            if target <= entry or (target - entry) / max(entry - stop, 1e-12) < 1.2:
                target = entry + (entry - stop) * 1.5
        elif short_score >= 2 and short_score > long_score:
            direction = "short"
            confidence = min(0.75, 0.4 + short_score * 0.1)
            entry = current_price
            stop = current_price * 1.03
            target = safe_float(latest.get("bb_mid", current_price * 0.98), current_price * 0.98)
            if target >= entry or (entry - target) / max(stop - entry, 1e-12) < 1.2:
                target = entry - (stop - entry) * 1.5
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
                "rsi": round(rsi, 1),
                "bb_pct": round(bb_pct, 3),
                "bb_width": round(safe_float(latest.get("bb_width", 0.0)), 4),
                "squeeze": bool(squeeze),
                "rsi_oversold": bool(rsi_oversold),
                "rsi_overbought": bool(rsi_overbought),
                "bb_extreme_low": bool(bb_extreme_low),
                "bb_extreme_high": bool(bb_extreme_high),
                "holding_periods": int(self.holding_periods),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
