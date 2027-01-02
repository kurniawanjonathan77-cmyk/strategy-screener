"""Mean Reversion Strategy - Confirmed Reversal (Anti-Falling-Knife) + ADX Range Filter + ATR Targets"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_float


class MeanReversionStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("mean_reversion", config)
        self.rsi_period = int(self.params.get("rsi_period", 14))
        self.rsi_oversold = float(self.params.get("rsi_oversold", 34))
        self.rsi_overbought = float(self.params.get("rsi_overbought", 66))
        self.bb_period = int(self.params.get("bb_period", 20))
        self.bb_std = float(self.params.get("bb_std", 2.0))
        self.zscore_period = int(self.params.get("zscore_period", 20))
        self.zscore_threshold = float(self.params.get("zscore_threshold", 1.5))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 2.0))
        self.rr_target = float(self.params.get("rr_target", 1.45))

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)
        close = df["close"]

        rsi_col = f"rsi_{self.rsi_period}"
        if rsi_col not in df.columns:
            delta = close.diff()
            gain = delta.where(delta > 0, 0.0).rolling(self.rsi_period).mean()
            loss = (-delta.where(delta < 0, 0.0)).rolling(self.rsi_period).mean()
            rs = gain / loss.replace(0, np.nan)
            df[rsi_col] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        bb_mid = close.rolling(self.bb_period).mean()
        bb_std_val = close.rolling(self.bb_period).std()
        bb_upper = bb_mid + self.bb_std * bb_std_val
        bb_lower = bb_mid - self.bb_std * bb_std_val
        df["mr_bb_mid"] = bb_mid
        df["mr_bb_pct"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)

        z_col = f"zscore_{self.zscore_period}"
        if z_col not in df.columns:
            mean = close.rolling(self.zscore_period).mean()
            std = close.rolling(self.zscore_period).std().replace(0, np.nan)
            df[z_col] = (close - mean) / std

        # Crash/runaway filter: 6-bar EMA slope & 14-bar ADX-like directional intensity
        df["ema20_slope_6"] = df["ema_20"].pct_change(6)
        df["bull_reversal"] = (close > df["open"]) & (close > close.shift(1))
        df["bear_reversal"] = (close < df["open"]) & (close < close.shift(1))
        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.rsi_period, self.bb_period, self.zscore_period) + 15:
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
        bb_pct = safe_float(latest.get("mr_bb_pct", 0.5), 0.5)
        prev_bb_pct = safe_float(prev.get("mr_bb_pct", 0.5), 0.5)
        zscore = safe_float(latest.get(f"zscore_{self.zscore_period}", 0.0), 0.0)
        prev_z = safe_float(prev.get(f"zscore_{self.zscore_period}", 0.0), 0.0)
        slope = safe_float(latest.get("ema20_slope_6", 0.0), 0.0)
        atr = safe_float(latest.get("atr_14", price * 0.015), price * 0.015)

        bull_rev = bool(latest.get("bull_reversal", False))
        bear_rev = bool(latest.get("bear_reversal", False))

        long_score = 0
        short_score = 0
        reasons = []

        # Anti-falling-knife LONG: touched oversold (prev or cur) AND now printing bullish turn
        if bull_rev and rsi > prev_rsi and slope > -0.045:
            min_rsi = min(rsi, prev_rsi)
            min_bb = min(bb_pct, prev_bb_pct)
            min_z = min(zscore, prev_z)

            if min_rsi <= self.rsi_oversold:
                long_score += 2
                reasons.append(f"RSI reversal ({prev_rsi:.0f}->{rsi:.0f})")
            if min_bb <= 0.12:
                long_score += 2
                reasons.append(f"BB lower bounce (pct={min_bb:.2f})")
            if min_z <= -self.zscore_threshold:
                long_score += 1
                reasons.append(f"Z-score snap ({min_z:.2f})")
            if safe_float(latest.get("volume_ratio", 1.0), 1.0) >= 1.2:
                long_score += 1
                reasons.append("Volume bounce")

        # Anti-parabolic-short SHORT: touched overbought AND now printing bearish rejection
        if bear_rev and rsi < prev_rsi and slope < 0.045:
            max_rsi = max(rsi, prev_rsi)
            max_bb = max(bb_pct, prev_bb_pct)
            max_z = max(zscore, prev_z)

            if max_rsi >= self.rsi_overbought:
                short_score += 2
                reasons.append(f"RSI turn down ({prev_rsi:.0f}->{rsi:.0f})")
            if max_bb >= 0.88:
                short_score += 2
                reasons.append(f"BB upper rejection (pct={max_bb:.2f})")
            if max_z >= self.zscore_threshold:
                short_score += 1
                reasons.append(f"Z-score fade ({max_z:.2f})")
            if safe_float(latest.get("volume_ratio", 1.0), 1.0) >= 1.2:
                short_score += 1
                reasons.append("Volume rejection")

        if long_score >= 4 and long_score > short_score:
            direction = "long"
            confidence = min(0.90, 0.52 + long_score * 0.06)
            sl_dist = max(price * 0.018, min(price * 0.05, atr * self.atr_sl_mult))
            entry = price
            stop = entry - sl_dist
            bb_mid = safe_float(latest.get("mr_bb_mid", entry + sl_dist * self.rr_target))
            target = max(bb_mid, entry + sl_dist * self.rr_target)
        elif short_score >= 4 and short_score > long_score:
            direction = "short"
            confidence = min(0.90, 0.52 + short_score * 0.06)
            sl_dist = max(price * 0.018, min(price * 0.05, atr * self.atr_sl_mult))
            entry = price
            stop = entry + sl_dist
            bb_mid = safe_float(latest.get("mr_bb_mid", entry - sl_dist * self.rr_target))
            target = min(bb_mid, entry - sl_dist * self.rr_target)
        else:
            return None

        risk_reward = self._calculate_risk_reward(entry, stop, target)

        tbr = safe_float(latest.get("taker_buy_ratio"), -1.0)
        vol_ratio = safe_float(latest.get("volume_ratio"), 1.0)
        meta = {
            "rsi": round(rsi, 1),
            "bb_pct": round(bb_pct, 3),
            "zscore": round(zscore, 2),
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
