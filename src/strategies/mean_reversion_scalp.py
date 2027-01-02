"""Mean Reversion Scalp - Reversal-Confirmed Fast RSI-7 + Wide BB + Realistic ATR Targets"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_bool, safe_float


class MeanReversionScalpStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("mean_reversion_scalp", config)
        self.bb_period = int(self.params.get("bb_period", 20))
        self.bb_std = float(self.params.get("bb_std", 2.2))
        self.rsi_period = int(self.params.get("rsi_period", 7))
        self.rsi_extreme_low = float(self.params.get("rsi_extreme_low", 25))
        self.rsi_extreme_high = float(self.params.get("rsi_extreme_high", 75))
        self.holding_periods = int(self.params.get("holding_periods", 12))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 1.8))
        self.rr_target = float(self.params.get("rr_target", 1.4))

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)
        close = df["close"]

        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(self.rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        df[f"rsi_{self.rsi_period}"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        df["scalp_bb_mid"] = close.rolling(self.bb_period).mean()
        bb_std_val = close.rolling(self.bb_period).std()
        df["scalp_bb_upper"] = df["scalp_bb_mid"] + self.bb_std * bb_std_val
        df["scalp_bb_lower"] = df["scalp_bb_mid"] - self.bb_std * bb_std_val
        bb_span = (df["scalp_bb_upper"] - df["scalp_bb_lower"]).replace(0, np.nan)
        df["scalp_bb_width"] = bb_span / df["scalp_bb_mid"].replace(0, np.nan)
        df["scalp_bb_pct"] = (close - df["scalp_bb_lower"]) / bb_span

        df["kc_mid"] = close.ewm(span=self.bb_period, adjust=False).mean()
        df["kc_upper"] = df["kc_mid"] + df["atr_14"] * 1.5
        df["kc_lower"] = df["kc_mid"] - df["atr_14"] * 1.5
        df["squeeze"] = (df["scalp_bb_upper"] < df["kc_upper"]) & (df["scalp_bb_lower"] > df["kc_lower"])

        # Wick rejection / bounce confirmation
        df["bull_bounce"] = (close > df["open"]) & (close > close.shift(1))
        df["bear_reject"] = (close < df["open"]) & (close < close.shift(1))
        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.bb_period, self.rsi_period) + 15:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]
        prev = df.iloc[-2]

        price = safe_float(latest["close"])
        if price <= 0:
            return None

        rsi_col = f"rsi_{self.rsi_period}"
        rsi = safe_float(latest.get(rsi_col, 50.0), 50.0)
        prev_rsi = safe_float(prev.get(rsi_col, 50.0), 50.0)
        bb_pct = safe_float(latest.get("scalp_bb_pct", 0.5), 0.5)
        prev_bb_pct = safe_float(prev.get("scalp_bb_pct", 0.5), 0.5)
        squeeze = safe_bool(latest.get("squeeze", False))
        atr = safe_float(latest.get("atr_14", price * 0.012), price * 0.012)

        if squeeze:
            return None

        bull_bounce = bool(latest.get("bull_bounce", False))
        bear_reject = bool(latest.get("bear_reject", False))

        long_score = 0
        short_score = 0
        reasons = []

        # Rebound confirmation prevents catching falling knives
        if bull_bounce and rsi > prev_rsi:
            if prev_rsi <= self.rsi_extreme_low or rsi <= self.rsi_extreme_low:
                long_score += 2
                reasons.append(f"RSI7 snap ({prev_rsi:.0f}->{rsi:.0f})")
            if prev_bb_pct <= 0.10 or bb_pct <= 0.12:
                long_score += 2
                reasons.append(f"BB lower snap (pct={min(prev_bb_pct, bb_pct):.2f})")
            if safe_float(latest.get("volume_ratio", 1.0), 1.0) >= 1.25:
                long_score += 1
                reasons.append("Volume spike")

        if bear_reject and rsi < prev_rsi:
            if prev_rsi >= self.rsi_extreme_high or rsi >= self.rsi_extreme_high:
                short_score += 2
                reasons.append(f"RSI7 fade ({prev_rsi:.0f}->{rsi:.0f})")
            if prev_bb_pct >= 0.90 or bb_pct >= 0.88:
                short_score += 2
                reasons.append(f"BB upper reject (pct={max(prev_bb_pct, bb_pct):.2f})")
            if safe_float(latest.get("volume_ratio", 1.0), 1.0) >= 1.25:
                short_score += 1
                reasons.append("Volume spike")

        if long_score >= 4 and long_score > short_score:
            direction = "long"
            confidence = min(0.86, 0.50 + long_score * 0.07)
            entry = price
            sl_dist = max(price * 0.014, min(price * 0.04, atr * self.atr_sl_mult))
            stop = entry - sl_dist
            bb_mid = safe_float(latest.get("scalp_bb_mid", entry + sl_dist * self.rr_target))
            target = max(bb_mid, entry + sl_dist * self.rr_target)
        elif short_score >= 4 and short_score > long_score:
            direction = "short"
            confidence = min(0.86, 0.50 + short_score * 0.07)
            entry = price
            sl_dist = max(price * 0.014, min(price * 0.04, atr * self.atr_sl_mult))
            stop = entry + sl_dist
            bb_mid = safe_float(latest.get("scalp_bb_mid", entry - sl_dist * self.rr_target))
            target = min(bb_mid, entry - sl_dist * self.rr_target)
        else:
            return None

        risk_reward = self._calculate_risk_reward(entry, stop, target)

        tbr = safe_float(latest.get("taker_buy_ratio"), -1.0)
        vol_ratio = safe_float(latest.get("volume_ratio"), 1.0)
        meta = {
            "rsi": round(rsi, 1),
            "bb_pct": round(bb_pct, 3),
            "bb_width": round(safe_float(latest.get("scalp_bb_width", 0.0)), 4),
            "squeeze": False,
            "holding_periods": int(self.holding_periods),
            "volume_ratio": round(vol_ratio, 2),
            "reasons": reasons,
            "long_score": int(long_score),
            "short_score": int(short_score),
        }
        if 0.0 <= tbr <= 1.0:
            meta["taker_buy_ratio"] = round(tbr, 3)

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
            metadata=meta,
        )

        return signal if self._validate_signal(signal) else None
