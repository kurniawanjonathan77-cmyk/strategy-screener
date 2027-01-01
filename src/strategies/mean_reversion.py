"""Mean Reversion Strategy - RSI, Bollinger Bands, Z-Score"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_float


class MeanReversionStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("mean_reversion", config)
        self.rsi_period = self.params.get("rsi_period", 14)
        self.rsi_oversold = self.params.get("rsi_oversold", 30)
        self.rsi_overbought = self.params.get("rsi_overbought", 70)
        self.bb_period = self.params.get("bb_period", 20)
        self.bb_std = self.params.get("bb_std", 2.0)
        self.zscore_period = self.params.get("zscore_period", 20)
        self.zscore_threshold = self.params.get("zscore_threshold", 2.0)

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)

        rsi_col = f"rsi_{self.rsi_period}"
        if rsi_col not in df.columns:
            delta = df["close"].diff()
            gain = delta.where(delta > 0, 0.0).rolling(self.rsi_period).mean()
            loss = (-delta.where(delta < 0, 0.0)).rolling(self.rsi_period).mean()
            rs = gain / loss.replace(0, np.nan)
            df[rsi_col] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        bb_mid = df["close"].rolling(self.bb_period).mean()
        bb_std_val = df["close"].rolling(self.bb_period).std()
        bb_upper = bb_mid + self.bb_std * bb_std_val
        bb_lower = bb_mid - self.bb_std * bb_std_val
        df["bb_pct"] = (df["close"] - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)

        z_col = f"zscore_{self.zscore_period}"
        if z_col not in df.columns:
            mean = df["close"].rolling(self.zscore_period).mean()
            std = df["close"].rolling(self.zscore_period).std().replace(0, np.nan)
            df[z_col] = (df["close"] - mean) / std

        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.rsi_period, self.bb_period, self.zscore_period) + 10:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]

        current_price = safe_float(latest["close"])
        if current_price <= 0:
            return None

        rsi = safe_float(latest.get(f"rsi_{self.rsi_period}", 50.0), 50.0)
        bb_pct = safe_float(latest.get("bb_pct", 0.5), 0.5)
        zscore = safe_float(latest.get(f"zscore_{self.zscore_period}", 0.0), 0.0)

        long_score = 0
        short_score = 0
        reasons = []

        if rsi <= self.rsi_oversold:
            long_score += 1
            reasons.append(f"RSI oversold ({rsi:.1f})")
        elif rsi >= self.rsi_overbought:
            short_score += 1
            reasons.append(f"RSI overbought ({rsi:.1f})")

        if bb_pct <= 0.05:
            long_score += 1
            reasons.append(f"BB lower band (pct={bb_pct:.2f})")
        elif bb_pct >= 0.95:
            short_score += 1
            reasons.append(f"BB upper band (pct={bb_pct:.2f})")

        if zscore <= -self.zscore_threshold:
            long_score += 1
            reasons.append(f"Z-score low ({zscore:.2f})")
        elif zscore >= self.zscore_threshold:
            short_score += 1
            reasons.append(f"Z-score high ({zscore:.2f})")

        if long_score >= 2 and long_score > short_score:
            direction = "long"
            confidence = min(0.9, 0.5 + long_score * 0.15)
            entry = current_price
            stop = current_price * 0.95
            target = current_price * 1.08
        elif short_score >= 2 and short_score > long_score:
            direction = "short"
            confidence = min(0.9, 0.5 + short_score * 0.15)
            entry = current_price
            stop = current_price * 1.05
            target = current_price * 0.92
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
                "zscore": round(zscore, 2),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
