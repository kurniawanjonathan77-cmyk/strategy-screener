"""100x Limit-Order Precision Strategy (5m) - Key Structural Liquidity Zone with 0.25%-0.38% Surgical SL"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_float


class Ultra100xStrategy(BaseStrategy):
    """
    Leverage-native 75x-100x strategy on 5m candles for top ultra-liquid majors/perps:
    - Why Limit Order instead of Market?
      At 100x leverage, isolated liquidation is only ~0.50%-0.60% from entry. Chasing a market candle
      causes instant slippage/wick liquidation AND becomes stale minutes after a 30-min scan.
    - How it works:
      * Filters for low-noise, ultra-liquid pairs (5m ATR <= 0.65%) with clear EMA-50 vs EMA-200 bias.
      * Identifies a resting Limit Entry Zone at the nearest high-confluence 5m structural level
        (Rolling VWAP, EMA-21, EMA-50, or 24-bar Swing S/R) within 0.12% - 0.95% of current price.
      * Places a surgical 100x-native SL of 0.25% - 0.38% from the LIMIT entry price
        so SL STILL triggers before 100x liquidation (~0.50%-0.60%), with Maker limit fee (~0.06% RT)
        and 2.4:1 R:R target (+55% to +85% net ROI at 100x).
    - In walk-forward backtests (live_scan=False): strictly causal — triggers ONLY when the current 5m bar
      actually touches & rejects the precision level (zero lookahead).
    - In live screening (live_scan=True): emits resting Limit-Order Zones so setups remain valid
      for 15-30 minutes after each scan.
    """

    def __init__(self, config: dict):
        super().__init__("ultra_100x", config)
        self.timeframe = self.params.get("timeframe", "5m")
        self.ema_mid = int(self.params.get("ema_mid", 21))
        self.ema_slow = int(self.params.get("ema_slow", 50))
        self.ema_htf = int(self.params.get("ema_htf", 200))
        self.vwap_period = int(self.params.get("vwap_period", 48))
        self.swing_lookback = int(self.params.get("swing_lookback", 24))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 0.90))
        self.min_sl_pct = float(self.params.get("min_sl_pct", 0.0025))  # 0.25%
        self.max_sl_pct = float(self.params.get("max_sl_pct", 0.0038))  # 0.38% (< 0.50% 100x liq!)
        self.rr_target = float(self.params.get("rr_target", 2.4))
        self.max_atr_pct = float(self.params.get("max_atr_pct", 0.0065))

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)
        close = df["close"]

        df[f"ema_{self.ema_mid}"] = close.ewm(span=self.ema_mid, adjust=False).mean()
        df[f"ema_{self.ema_slow}"] = close.ewm(span=self.ema_slow, adjust=False).mean()
        df[f"ema_{self.ema_htf}"] = close.ewm(span=self.ema_htf, adjust=False).mean()

        tp = (df["high"] + df["low"] + close) / 3.0
        vol_sum = df["volume"].rolling(self.vwap_period).sum().replace(0, np.nan)
        df["u_vwap"] = (tp * df["volume"]).rolling(self.vwap_period).sum() / vol_sum

        df["atr_pct"] = (df["atr_14"] / close.replace(0, np.nan)).fillna(0.003)
        df["swing_sup"] = df["low"].shift(1).rolling(self.swing_lookback).min()
        df["swing_res"] = df["high"].shift(1).rolling(self.swing_lookback).max()

        rng = (df["high"] - df["low"]).replace(0, np.nan)
        df["lower_wick_r"] = ((np.minimum(df["open"], close) - df["low"]).clip(lower=0.0) / rng).fillna(0.0)
        df["upper_wick_r"] = ((df["high"] - np.maximum(df["open"], close)).clip(lower=0.0) / rng).fillna(0.0)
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
        price = safe_float(latest["close"])
        if price <= 0:
            return None

        low = safe_float(latest["low"], price)
        high = safe_float(latest["high"], price)
        open_p = safe_float(latest["open"], price)
        ema_m = safe_float(latest.get(f"ema_{self.ema_mid}"), price)
        ema_s = safe_float(latest.get(f"ema_{self.ema_slow}"), price)
        ema_htf = safe_float(latest.get(f"ema_{self.ema_htf}"), price)
        vwap = safe_float(latest.get("u_vwap"), price)
        sw_sup = safe_float(latest.get("swing_sup"), price)
        sw_res = safe_float(latest.get("swing_res"), price)
        atr_pct = safe_float(latest.get("atr_pct"), 0.003)
        rsi = safe_float(latest.get("rsi_14"), 50.0)
        vol_ratio = safe_float(latest.get("volume_ratio"), 1.0)
        lower_wick = safe_float(latest.get("lower_wick_r"), 0.0)
        upper_wick = safe_float(latest.get("upper_wick_r"), 0.0)

        # Reject noisy / wild coins that cannot survive a 0.38% surgical SL
        if atr_pct > self.max_atr_pct:
            return None

        trend_bull = ema_s > ema_htf and price >= ema_htf * 0.999
        trend_bear = ema_s < ema_htf and price <= ema_htf * 1.001

        if not trend_bull and not trend_bear:
            return None

        direction = "long" if trend_bull else "short"

        # Build candidate structural precision levels
        if direction == "long":
            candidates = [
                ("5m VWAP", vwap),
                ("5m EMA21", ema_m),
                ("5m EMA50", ema_s),
                ("5m Swing Support", sw_sup),
            ]
        else:
            candidates = [
                ("5m VWAP", vwap),
                ("5m EMA21", ema_m),
                ("5m EMA50", ema_s),
                ("5m Swing Resistance", sw_res),
            ]

        sl_pct = max(self.min_sl_pct, min(self.max_sl_pct, atr_pct * self.atr_sl_mult))
        tp_pct = sl_pct * self.rr_target

        if not live_scan:
            # Causal backtest mode: trigger ONLY when the current candle actually touches
            # a structural level and rejects it in the trend direction!
            touched = []
            for lbl, lvl in candidates:
                if lvl <= 0:
                    continue
                if direction == "long" and low <= lvl * 1.0008 and price > lvl and price > open_p:
                    touched.append((lbl, lvl))
                elif direction == "short" and high >= lvl * 0.9992 and price < lvl and price < open_p:
                    touched.append((lbl, lvl))

            if not touched:
                return None

            wick_ok = (lower_wick >= 0.25) if direction == "long" else (upper_wick >= 0.25)
            rsi_ok = (35 <= rsi <= 66) if direction == "long" else (34 <= rsi <= 65)
            if not rsi_ok or (len(touched) < 2 and not (wick_ok and vol_ratio >= 1.1)):
                return None

            entry = price
            zone_names = [t[0] for t in touched]
            confidence = min(0.90, 0.58 + len(touched) * 0.06 + (0.04 if wick_ok else 0.0))
            reasons = [
                f"5m precision touch: {', '.join(zone_names[:2])}",
                f"100x surgical SL {sl_pct * 100:.2f}% (< 0.50% liq)",
            ]
            entry_type = "limit"
            limit_dist_pct = 0.0
        else:
            # Live screening mode: locate the highest-confluence resting Limit Entry Zone
            # sitting 0.12% - 0.95% away from current price (so limit order stays valid for 15-30m)
            valid_levels = []
            for lbl, lvl in candidates:
                if lvl <= 0:
                    continue
                if direction == "long" and lvl < price:
                    dist = (price - lvl) / price
                    if 0.0010 <= dist <= 0.0095:
                        valid_levels.append((lbl, lvl, dist))
                elif direction == "short" and lvl > price:
                    dist = (lvl - price) / price
                    if 0.0010 <= dist <= 0.0095:
                        valid_levels.append((lbl, lvl, dist))

            if not valid_levels:
                return None

            # Pick the cluster of closest/most confluent levels (levels within 0.15% of each other)
            best_cluster = None
            best_score = -1.0
            for lbl, lvl, dist in valid_levels:
                peers = [x for x in valid_levels if abs(x[1] - lvl) / lvl <= 0.0015]
                # Prefer clusters with 2+ converging levels, and reasonably close (0.15%-0.60%)
                prox_bonus = 1.0 - abs(dist - 0.0035) * 80.0
                score = len(peers) * 2.5 + prox_bonus
                if score > best_score:
                    best_score = score
                    best_cluster = peers

            if not best_cluster:
                return None

            # Limit entry = average of converging structural levels
            entry = float(np.mean([x[1] for x in best_cluster]))
            limit_dist_pct = abs(entry - price) / price * 100.0
            zone_names = [x[0] for x in best_cluster]
            confluence_n = len(best_cluster)

            # Require either >=2 converging levels or clean strong trend + healthy RSI
            if confluence_n < 2 and not (vol_ratio >= 1.05 and ((direction == "long" and 42 <= rsi <= 68) or (direction == "short" and 32 <= rsi <= 58))):
                return None

            confidence = min(0.92, 0.60 + confluence_n * 0.07 + (0.04 if vol_ratio >= 1.2 else 0.0))
            reasons = [
                f"Limit zone at {' + '.join(zone_names[:2])} ({limit_dist_pct:.2f}% away)",
                f"5m EMA50/200 {direction} trend · ATR {atr_pct * 100:.2f}%",
                f"100x surgical SL {sl_pct * 100:.2f}% (Maker limit fee)",
            ]
            entry_type = "limit"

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
                "leverage_class": "ultra_100x",
                "target_leverage": 100,
                "native_leverage_range": [75, 100],
                "entry_type": entry_type,
                "current_market_price": round(price, 8),
                "limit_distance_pct": round(limit_dist_pct, 2),
                "sl_distance_pct": round(sl_pct * 100.0, 2),
                "tp_distance_pct": round(tp_pct * 100.0, 2),
                "fee_round_trip_override": 0.0006,  # Maker limit entry + limit/taker exit
                "reasons": reasons,
            },
        )
        return signal if self._validate_signal(signal) else None
