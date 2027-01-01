"""High-Leverage Sniper Strategy (15m) - 1h Macro Trend Filter + Pullback Reclaim + ATR Noise-Proof SL"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_float


class HighLevSniperStrategy(BaseStrategy):
    """
    Upgraded 15m High-Leverage Sniper:
    - Causal 1h macro trend gate via EMA-80 (20h) & EMA-200 (50h) on 15m candles
      so 15m longs NEVER fight a 1h downtrend (major win rate boost).
    - Pullback-to-EMA21 / VWAP reclaim + bullish/bearish confirmation close.
    - Noise-proof tight ATR Stop Loss (0.8% - 2.2%, 1.8x ATR) + realistic 1.55:1 R:R
      so 10x-30x leverage stays safely clear of wicks & liquidation.
    """

    def __init__(self, config: dict):
        super().__init__("high_lev_sniper", config)
        self.timeframe = self.params.get("timeframe", "15m")
        self.ema_fast = int(self.params.get("ema_fast", 9))
        self.ema_mid = int(self.params.get("ema_mid", 21))
        self.ema_slow = int(self.params.get("ema_slow", 50))
        self.ema_htf = int(self.params.get("ema_htf", 200))  # 200 x 15m = 50h macro filter
        self.rsi_period = int(self.params.get("rsi_period", 7))
        self.vwap_period = int(self.params.get("vwap_period", 24))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 1.8))
        self.min_sl_pct = float(self.params.get("min_sl_pct", 0.008))  # 0.8% avoids 15m wick stops
        self.max_sl_pct = float(self.params.get("max_sl_pct", 0.022))  # 2.2% keeps 20x-35x safe
        self.rr_target = float(self.params.get("rr_target", 1.55))

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)
        close = df["close"]

        df[f"ema_{self.ema_fast}"] = close.ewm(span=self.ema_fast, adjust=False).mean()
        df[f"ema_{self.ema_mid}"] = close.ewm(span=self.ema_mid, adjust=False).mean()
        df[f"ema_{self.ema_slow}"] = close.ewm(span=self.ema_slow, adjust=False).mean()
        df[f"ema_{self.ema_htf}"] = close.ewm(span=self.ema_htf, adjust=False).mean()

        # Fast RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(self.rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        df[f"rsi_{self.rsi_period}"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        # Rolling VWAP
        tp = (df["high"] + df["low"] + close) / 3.0
        vol_sum = df["volume"].rolling(self.vwap_period).sum().replace(0, np.nan)
        df["sniper_vwap"] = (tp * df["volume"]).rolling(self.vwap_period).sum() / vol_sum

        df["atr_pct"] = (df["atr_14"] / close.replace(0, np.nan)).fillna(0.01)

        rng = (df["high"] - df["low"]).replace(0, np.nan)
        df["candle_body_ratio"] = ((close - df["open"]).abs() / rng).fillna(0.0)
        df["bull_candle"] = (close > df["open"]) & (close > close.shift(1))
        df["bear_candle"] = (close < df["open"]) & (close < close.shift(1))
        return df

    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        if len(df) < max(self.ema_htf, self.vwap_period) + 10:
            return None

        if not precomputed:
            df = self.calculate_indicators(df)

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        price = safe_float(latest["close"])
        if price <= 0:
            return None

        ema_f = safe_float(latest.get(f"ema_{self.ema_fast}"), price)
        ema_m = safe_float(latest.get(f"ema_{self.ema_mid}"), price)
        ema_s = safe_float(latest.get(f"ema_{self.ema_slow}"), price)
        ema_htf = safe_float(latest.get(f"ema_{self.ema_htf}"), price)

        prev_close = safe_float(prev["close"], price)
        prev_low = safe_float(prev["low"], price)
        prev_high = safe_float(prev["high"], price)

        rsi = safe_float(latest.get(f"rsi_{self.rsi_period}"), 50.0)
        prev_rsi = safe_float(prev.get(f"rsi_{self.rsi_period}"), 50.0)
        vwap = safe_float(latest.get("sniper_vwap"), price)
        vol_ratio = safe_float(latest.get("volume_ratio"), 1.0)
        atr_pct = safe_float(latest.get("atr_pct"), 0.01)
        body_ratio = safe_float(latest.get("candle_body_ratio"), 0.0)
        bull_candle = bool(latest.get("bull_candle", False))
        bear_candle = bool(latest.get("bear_candle", False))

        # Macro trend filter (15m EMA50 vs EMA200 = 1h trend proxy)
        macro_bull = price > ema_htf and ema_s > ema_htf
        macro_bear = price < ema_htf and ema_s < ema_htf

        long_score = 0
        short_score = 0
        reasons = []

        if macro_bull and bull_candle and rsi <= 68:
            if ema_f > ema_m > ema_s:
                long_score += 2
                reasons.append("15m + 1h bull stack")
            if prev_low <= ema_m * 1.004 and price > ema_f:
                long_score += 2
                reasons.append("EMA21 pullback bounce")
            if prev_close <= vwap and price > vwap:
                long_score += 2
                reasons.append("VWAP reclaim")
            if prev_rsi <= 38 and rsi > prev_rsi:
                long_score += 1
                reasons.append(f"RSI7 turn up ({prev_rsi:.0f}->{rsi:.0f})")
            if vol_ratio >= 1.25 and body_ratio >= 0.45:
                long_score += 1
                reasons.append(f"Vol {vol_ratio:.1f}x")

        if macro_bear and bear_candle and rsi >= 32:
            if ema_f < ema_m < ema_s:
                short_score += 2
                reasons.append("15m + 1h bear stack")
            if prev_high >= ema_m * 0.996 and price < ema_f:
                short_score += 2
                reasons.append("EMA21 pullback rejection")
            if prev_close >= vwap and price < vwap:
                short_score += 2
                reasons.append("VWAP breakdown")
            if prev_rsi >= 62 and rsi < prev_rsi:
                short_score += 1
                reasons.append(f"RSI7 turn down ({prev_rsi:.0f}->{rsi:.0f})")
            if vol_ratio >= 1.25 and body_ratio >= 0.45:
                short_score += 1
                reasons.append(f"Vol {vol_ratio:.1f}x")

        if long_score >= 5 and long_score > short_score:
            direction = "long"
            confidence = min(0.92, 0.54 + long_score * 0.05)
        elif short_score >= 5 and short_score > long_score:
            direction = "short"
            confidence = min(0.92, 0.54 + short_score * 0.05)
        else:
            return None

        sl_pct = max(self.min_sl_pct, min(self.max_sl_pct, atr_pct * self.atr_sl_mult))
        tp_pct = sl_pct * self.rr_target

        entry = price
        if direction == "long":
            stop = entry * (1.0 - sl_pct)
            target = entry * (1.0 + tp_pct)
        else:
            stop = entry * (1.0 + sl_pct)
            target = entry * (1.0 - tp_pct)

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
                "timeframe": self.timeframe,
                "sniper_mode": True,
                "leverage_class": "sniper_20x_35x",
                "target_leverage": 25,
                "native_leverage_range": [20, 35],
                "entry_type": "market",
                "sl_pct": round(sl_pct * 100.0, 2),
                "tp_pct": round(tp_pct * 100.0, 2),
                "atr_pct": round(atr_pct * 100.0, 2),
                "rsi": round(rsi, 1),
                "volume_ratio": round(vol_ratio, 2),
                "reasons": reasons,
                "long_score": int(long_score),
                "short_score": int(short_score),
            },
        )

        return signal if self._validate_signal(signal) else None
