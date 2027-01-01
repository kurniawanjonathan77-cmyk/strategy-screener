"""50x Micro-Scalp Strategy (5m) - Liquidity Sweep & VWAP/EMA Micro-Pullback with 0.50%-0.95% Tight SL"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_float


class Scalp50xStrategy(BaseStrategy):
    """
    Leverage-native 50x strategy on 5m candles for top liquid perpetual pairs:
    - Macro intraday trend gate: 5m EMA-96 (8h) & EMA-200 (~16.7h) so 5m scalps never fight macro flow.
    - Microstructure entry triggers:
      1. Liquidity sweep & reclaim of recent 12-bar swing low/high with strong wick rejection, OR
      2. Pullback to 5m EMA-21 / Rolling VWAP (4h) + confirmation close + Fast RSI-7 turn + volume spike.
    - 50x-native Stop Loss: strictly 0.50% - 0.95% (anchored to 5m ATR or sweep wick).
      Since 50x isolated liquidation sits at ~1.50%-1.60%, SL ALWAYS triggers well before liquidation.
    """

    def __init__(self, config: dict):
        super().__init__("scalp_50x", config)
        self.timeframe = self.params.get("timeframe", "5m")
        self.ema_fast = int(self.params.get("ema_fast", 9))
        self.ema_mid = int(self.params.get("ema_mid", 21))
        self.ema_slow = int(self.params.get("ema_slow", 50))
        self.ema_htf = int(self.params.get("ema_htf", 200))
        self.rsi_period = int(self.params.get("rsi_period", 7))
        self.vwap_period = int(self.params.get("vwap_period", 48))  # 4h rolling VWAP on 5m
        self.sweep_lookback = int(self.params.get("sweep_lookback", 12))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 1.35))
        self.min_sl_pct = float(self.params.get("min_sl_pct", 0.0050))  # 0.50%
        self.max_sl_pct = float(self.params.get("max_sl_pct", 0.0095))  # 0.95% (well inside 50x liq ~1.50%)
        self.rr_target = float(self.params.get("rr_target", 2.2))

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)
        close = df["close"]

        df[f"ema_{self.ema_fast}"] = close.ewm(span=self.ema_fast, adjust=False).mean()
        df[f"ema_{self.ema_mid}"] = close.ewm(span=self.ema_mid, adjust=False).mean()
        df[f"ema_{self.ema_slow}"] = close.ewm(span=self.ema_slow, adjust=False).mean()
        df["ema_96"] = close.ewm(span=96, adjust=False).mean()
        df[f"ema_{self.ema_htf}"] = close.ewm(span=self.ema_htf, adjust=False).mean()

        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(self.rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        df[f"rsi_{self.rsi_period}"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        tp = (df["high"] + df["low"] + close) / 3.0
        vol_sum = df["volume"].rolling(self.vwap_period).sum().replace(0, np.nan)
        df["scalp_vwap"] = (tp * df["volume"]).rolling(self.vwap_period).sum() / vol_sum

        df["atr_pct"] = (df["atr_14"] / close.replace(0, np.nan)).fillna(0.005)

        # Prior swing extremes (shifted by 1 to avoid lookahead)
        df["prev_swing_low"] = df["low"].shift(1).rolling(self.sweep_lookback).min()
        df["prev_swing_high"] = df["high"].shift(1).rolling(self.sweep_lookback).max()

        rng = (df["high"] - df["low"]).replace(0, np.nan)
        body = (close - df["open"]).abs()
        lower_wick = (np.minimum(df["open"], close) - df["low"]).clip(lower=0.0)
        upper_wick = (df["high"] - np.maximum(df["open"], close)).clip(lower=0.0)

        df["body_ratio"] = (body / rng).fillna(0.0)
        df["lower_wick_ratio"] = (lower_wick / rng).fillna(0.0)
        df["upper_wick_ratio"] = (upper_wick / rng).fillna(0.0)
        df["bull_close"] = (close > df["open"]) & (close > close.shift(1))
        df["bear_close"] = (close < df["open"]) & (close < close.shift(1))
        return df

    def generate_signal(
        self,
        df: pd.DataFrame,
        symbol: str,
        precomputed: bool = False,
        live_scan: bool = False,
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

        low = safe_float(latest["low"], price)
        high = safe_float(latest["high"], price)
        ema_f = safe_float(latest.get(f"ema_{self.ema_fast}"), price)
        ema_m = safe_float(latest.get(f"ema_{self.ema_mid}"), price)
        ema_s = safe_float(latest.get(f"ema_{self.ema_slow}"), price)
        ema_96 = safe_float(latest.get("ema_96"), price)
        ema_htf = safe_float(latest.get(f"ema_{self.ema_htf}"), price)

        prev_close = safe_float(prev["close"], price)
        prev_low = safe_float(prev["low"], price)
        prev_high = safe_float(prev["high"], price)

        rsi = safe_float(latest.get(f"rsi_{self.rsi_period}"), 50.0)
        prev_rsi = safe_float(prev.get(f"rsi_{self.rsi_period}"), 50.0)
        vwap = safe_float(latest.get("scalp_vwap"), price)
        vol_ratio = safe_float(latest.get("volume_ratio"), 1.0)
        atr_pct = safe_float(latest.get("atr_pct"), 0.005)
        body_ratio = safe_float(latest.get("body_ratio"), 0.0)
        lower_wick = safe_float(latest.get("lower_wick_ratio"), 0.0)
        upper_wick = safe_float(latest.get("upper_wick_ratio"), 0.0)
        bull_close = bool(latest.get("bull_close", False))
        bear_close = bool(latest.get("bear_close", False))
        prev_sw_low = safe_float(latest.get("prev_swing_low"), low)
        prev_sw_high = safe_float(latest.get("prev_swing_high"), high)

        # Skip pairs whose 5m noise is too wild for a 50x stop loss (>1.1% single-candle ATR)
        if atr_pct > 0.011:
            return None

        macro_bull = price > ema_htf and ema_96 >= ema_htf * 0.998
        macro_bear = price < ema_htf and ema_96 <= ema_htf * 1.002

        long_score = 0
        short_score = 0
        long_reasons = []
        short_reasons = []
        sweep_sl_long = None
        sweep_sl_short = None

        if macro_bull and bull_close and rsi <= 68:
            if ema_f > ema_m and ema_m >= ema_s * 0.999:
                long_score += 2
                long_reasons.append("5m bull stack + 8h/16h uptrend")
            # Liquidity sweep below 12-bar low & reclaim
            if low < prev_sw_low and price > prev_sw_low and lower_wick >= 0.30:
                long_score += 3
                long_reasons.append("5m liquidity sweep & reclaim")
                sweep_sl_long = low * 0.9992
            # EMA21 micro-pullback
            if prev_low <= ema_m * 1.002 and price > ema_f:
                long_score += 2
                long_reasons.append("5m EMA21 micro-bounce")
            # VWAP reclaim
            if (prev_close <= vwap or prev_low <= vwap * 1.001) and price > vwap:
                long_score += 2
                long_reasons.append("4h VWAP reclaim")
            if prev_rsi <= 40 and rsi > prev_rsi:
                long_score += 1
                long_reasons.append(f"RSI7 turn up ({prev_rsi:.0f}->{rsi:.0f})")
            if vol_ratio >= 1.25 and (body_ratio >= 0.40 or lower_wick >= 0.35):
                long_score += 1
                long_reasons.append(f"5m Vol {vol_ratio:.1f}x")

        if macro_bear and bear_close and rsi >= 32:
            if ema_f < ema_m and ema_m <= ema_s * 1.001:
                short_score += 2
                short_reasons.append("5m bear stack + 8h/16h downtrend")
            if high > prev_sw_high and price < prev_sw_high and upper_wick >= 0.30:
                short_score += 3
                short_reasons.append("5m liquidity sweep rejection")
                sweep_sl_short = high * 1.0008
            if prev_high >= ema_m * 0.998 and price < ema_f:
                short_score += 2
                short_reasons.append("5m EMA21 micro-rejection")
            if (prev_close >= vwap or prev_high >= vwap * 0.999) and price < vwap:
                short_score += 2
                short_reasons.append("4h VWAP breakdown")
            if prev_rsi >= 60 and rsi < prev_rsi:
                short_score += 1
                short_reasons.append(f"RSI7 turn down ({prev_rsi:.0f}->{rsi:.0f})")
            if vol_ratio >= 1.25 and (body_ratio >= 0.40 or upper_wick >= 0.35):
                short_score += 1
                short_reasons.append(f"5m Vol {vol_ratio:.1f}x")

        entry_type = "market"
        limit_dist_pct = 0.0
        entry = price

        if long_score >= 5 and long_score > short_score:
            direction = "long"
            reasons = long_reasons
            confidence = min(0.92, 0.56 + long_score * 0.045)
        elif short_score >= 5 and short_score > long_score:
            direction = "short"
            reasons = short_reasons
            confidence = min(0.92, 0.56 + short_score * 0.045)
        elif live_scan and (macro_bull or macro_bear):
            # Live scan fallback: if no exact 5m market trigger closed on this bar,
            # provide a resting 5m pullback Limit Order at EMA21 / 4h VWAP / Swing S&R
            # so 50x setups stay actionable across 30-min scan intervals without chasing!
            direction = "long" if macro_bull else "short"
            levels = (
                [("5m EMA21", ema_m), ("4h VWAP", vwap), ("5m EMA50", ema_s), ("5m Swing Low", prev_sw_low)]
                if direction == "long"
                else [("5m EMA21", ema_m), ("4h VWAP", vwap), ("5m EMA50", ema_s), ("5m Swing High", prev_sw_high)]
            )
            valid = []
            for lbl, lvl in levels:
                if lvl <= 0:
                    continue
                if direction == "long" and lvl < price:
                    d = (price - lvl) / price
                    if 0.0015 <= d <= 0.012:
                        valid.append((lbl, lvl, d))
                elif direction == "short" and lvl > price:
                    d = (lvl - price) / price
                    if 0.0015 <= d <= 0.012:
                        valid.append((lbl, lvl, d))
            if not valid:
                return None
            # Pick closest strong pullback level (prefer confluence within 0.25%)
            best = min(valid, key=lambda x: x[2])
            peers = [x for x in valid if abs(x[1] - best[1]) / best[1] <= 0.0025]
            entry = float(np.mean([x[1] for x in peers]))
            limit_dist_pct = abs(entry - price) / price * 100.0
            entry_type = "limit"
            names = " + ".join(x[0] for x in peers[:2])
            reasons = [
                f"50x Limit pullback at {names} ({limit_dist_pct:.2f}% away)",
                f"5m + 8h/16h {direction} trend · ATR {atr_pct * 100:.2f}%",
            ]
            confidence = min(0.88, 0.58 + len(peers) * 0.06 + (0.04 if vol_ratio >= 1.15 else 0.0))
        else:
            return None

        # 50x-native tight SL (0.50% - 0.95%), anchored to sweep wick if valid
        atr_sl_pct = max(self.min_sl_pct, min(self.max_sl_pct, atr_pct * self.atr_sl_mult))
        sl_pct = atr_sl_pct

        if entry_type == "market":
            if direction == "long" and sweep_sl_long and sweep_sl_long < price:
                wick_dist = (price - sweep_sl_long) / price
                if self.min_sl_pct <= wick_dist <= self.max_sl_pct:
                    sl_pct = wick_dist
            elif direction == "short" and sweep_sl_short and sweep_sl_short > price:
                wick_dist = (sweep_sl_short - price) / price
                if self.min_sl_pct <= wick_dist <= self.max_sl_pct:
                    sl_pct = wick_dist

        tp_pct = sl_pct * self.rr_target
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
                "leverage_class": "scalp_50x",
                "target_leverage": 50,
                "native_leverage_range": [25, 50],
                "entry_type": entry_type,
                "current_market_price": round(price, 8),
                "limit_distance_pct": round(limit_dist_pct, 2),
                "sl_distance_pct": round(sl_pct * 100.0, 2),
                "tp_distance_pct": round(tp_pct * 100.0, 2),
                "fee_round_trip_override": 0.0006 if entry_type == "limit" else 0.0009,
                "rsi_7": round(rsi, 1),
                "volume_ratio": round(vol_ratio, 2),
                "reasons": reasons,
            },
        )
        return signal if self._validate_signal(signal) else None
