"""Volatility Strategy - Confirmed Squeeze Release + Trend & Volume Filter + ATR Targets"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_bool, safe_float


class VolatilityStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("volatility", config)
        self.keltner_period = int(self.params.get("keltner_period", 20))
        self.keltner_multiplier = float(self.params.get("keltner_multiplier", 2.0))
        self.atr_period = int(self.params.get("atr_period", 14))
        self.squeeze_threshold = float(self.params.get("squeeze_threshold", 0.05))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 1.9))
        self.rr_target = float(self.params.get("rr_target", 1.5))

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)

        df["kc_mid"] = df["close"].ewm(span=self.keltner_period, adjust=False).mean()
        df["kc_upper"] = df["kc_mid"] + df["atr_14"] * self.keltner_multiplier
        df["kc_lower"] = df["kc_mid"] - df["atr_14"] * self.keltner_multiplier
        df["kc_width"] = (df["kc_upper"] - df["kc_lower"]) / df["kc_mid"].replace(0, np.nan)

        df["squeeze_on"] = (df["bb_upper"] < df["kc_upper"]) & (df["bb_lower"] > df["kc_lower"])
        df["squeeze_off"] = (~df["squeeze_on"]) & df["squeeze_on"].shift(1, fill_value=False)
        df["recent_squeeze"] = df["squeeze_on"].rolling(4).max().fillna(0).astype(bool)

        df["volatility_rank"] = df["kc_width"].rolling(252, min_periods=20).rank(pct=True)
        df["squeeze_momentum"] = df["close"].pct_change(4)
        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.keltner_period, self.atr_period, 50) + 20:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)
        latest = df.iloc[-1]

        price = safe_float(latest["close"])
        if price <= 0:
            return None

        squeeze_on = safe_bool(latest.get("squeeze_on", False))
        squeeze_off = safe_bool(latest.get("squeeze_off", False))
        recent_squeeze = safe_bool(latest.get("recent_squeeze", False))
        kc_width = safe_float(latest.get("kc_width", 0.0))
        vol_rank = safe_float(latest.get("volatility_rank", 0.5), 0.5)
        momentum = safe_float(latest.get("squeeze_momentum", 0.0))
        macd_hist = safe_float(latest.get("macd_hist", 0.0))
        vol_ratio = safe_float(latest.get("volume_ratio", 1.0), 1.0)
        rsi = safe_float(latest.get("rsi_14", 50.0), 50.0)
        ema_50 = safe_float(latest.get("ema_50", price), price)
        atr = safe_float(latest.get("atr_14", price * 0.015), price * 0.015)

        kc_upper = safe_float(latest.get("kc_upper", price), price)
        kc_lower = safe_float(latest.get("kc_lower", price), price)
        kc_span = kc_upper - kc_lower
        kc_pct = (price - kc_lower) / kc_span if kc_span > 1e-12 else 0.5

        long_score = 0
        short_score = 0
        reasons = []

        # Require actual compression context + directional confirmation aligned with EMA50
        if (squeeze_off or (recent_squeeze and vol_rank < 0.35)) and price > safe_float(latest["open"]):
            if price > ema_50 and momentum > 0.005 and macd_hist > 0 and rsi <= 70:
                long_score += 3 if squeeze_off else 2
                reasons.append("Squeeze release bullish" if squeeze_off else "Post-compression expansion up")
                if vol_ratio >= 1.3:
                    long_score += 1
                    reasons.append(f"Volume confirm ({vol_ratio:.1f}x)")
                if kc_pct > 0.6:
                    long_score += 1
                    reasons.append("Upper KC push")

        if (squeeze_off or (recent_squeeze and vol_rank < 0.35)) and price < safe_float(latest["open"]):
            if price < ema_50 and momentum < -0.005 and macd_hist < 0 and rsi >= 30:
                short_score += 3 if squeeze_off else 2
                reasons.append("Squeeze release bearish" if squeeze_off else "Post-compression expansion down")
                if vol_ratio >= 1.3:
                    short_score += 1
                    reasons.append(f"Volume confirm ({vol_ratio:.1f}x)")
                if kc_pct < 0.4:
                    short_score += 1
                    reasons.append("Lower KC breakdown")

        if long_score >= 4 and long_score > short_score:
            direction = "long"
            confidence = min(0.86, 0.50 + long_score * 0.07)
            entry = price
            sl_dist = max(price * 0.016, min(price * 0.05, atr * self.atr_sl_mult))
            stop = entry - sl_dist
            target = entry + sl_dist * self.rr_target
        elif short_score >= 4 and short_score > long_score:
            direction = "short"
            confidence = min(0.86, 0.50 + short_score * 0.07)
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
                "kc_upper": round(kc_upper, 6),
                "kc_lower": round(kc_lower, 6),
                "kc_pct": round(kc_pct, 3),
                "kc_width": round(kc_width, 4),
                "bb_width": round(safe_float(latest.get("bb_width", 0.0)), 4),
                "squeeze_on": bool(squeeze_on),
                "squeeze_off": bool(squeeze_off),
                "volatility_rank": round(vol_rank, 3),
                "momentum": round(momentum, 4),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
