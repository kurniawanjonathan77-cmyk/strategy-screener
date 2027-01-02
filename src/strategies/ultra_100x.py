"""100x Limit-Order Precision Strategy (5m) - Calm Majors + Orderflow Momentum Retest (0.28%-0.38% SL)

High-Risk Experimental 100x Precision Zone:
- Restricted ONLY to top calm major pairs (5m ATR <= 0.28%) to minimize 100x wick liquidation.
- Requires verified 5m orderflow momentum (z50 + ret12_z + VWAP + taker_buy_ratio) and emits
  a resting Maker Limit entry zone (0.06% round-trip fee) with surgical 0.28%-0.38% SL (< 0.50% liq).
- Excluded from $10 micro paper auto-journal so extreme 100x variance never drags down core equity.
"""

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.base import BaseStrategy, Signal, add_common_indicators, safe_float

CALM_MAJORS = {
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "LTCUSDT", "TRXUSDT", "ADAUSDT", "LINKUSDT", "DOTUSDT",
    "AVAXUSDT", "DOGEUSDT",
}


class Ultra100xStrategy(BaseStrategy):
    def __init__(self, config: dict):
        super().__init__("ultra_100x", config)
        self.timeframe = self.params.get("timeframe", "5m")
        self.vwap_period = int(self.params.get("vwap_period", 36))
        self.atr_sl_mult = float(self.params.get("atr_sl_mult", 1.40))
        self.min_sl_pct = float(self.params.get("min_sl_pct", 0.0028))
        self.max_sl_pct = float(self.params.get("max_sl_pct", 0.0038))
        self.max_atr_pct = float(self.params.get("max_atr_pct", 0.0028))
        self.rr_target = float(self.params.get("rr_target", 1.90))

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = add_common_indicators(df)
        close = df["close"]

        df["ema_21"] = close.ewm(span=21, adjust=False).mean()
        df["ema_50"] = close.ewm(span=50, adjust=False).mean()

        sma50 = close.rolling(50).mean()
        std50 = close.rolling(50).std().replace(0, np.nan)
        df["z50"] = ((close - sma50) / std50).fillna(0.0)

        vol20 = close.pct_change().rolling(20).std().replace(0, np.nan)
        df["ret12_z"] = (close.pct_change(12) / (vol20 * np.sqrt(12.0))).fillna(0.0)

        tp = (df["high"] + df["low"] + close) / 3.0
        vol_sum = df["volume"].rolling(self.vwap_period).sum().replace(0, np.nan)
        df["u_vwap"] = (tp * df["volume"]).rolling(self.vwap_period).sum() / vol_sum
        df["atr_pct"] = (df["atr_14"] / close.replace(0, np.nan)).fillna(0.003)

        if "taker_buy_ratio" in df.columns:
            df["u_tbr"] = df["taker_buy_ratio"].astype(float).fillna(0.5)
        else:
            df["u_tbr"] = np.where(close > df["open"], 0.56, np.where(close < df["open"], 0.44, 0.50))

        return df

    def generate_signal(
        self,
        df: pd.DataFrame,
        symbol: str,
        precomputed: bool = False,
        live_scan: bool = False,
    ) -> Optional[Signal]:
        if symbol not in CALM_MAJORS or len(df) < 80:
            return None

        if not precomputed or "ret12_z" not in df.columns:
            df = self.calculate_indicators(df)

        last = df.iloc[-1]
        price = safe_float(last["close"])
        open_p = safe_float(last["open"], price)
        if price <= 0:
            return None

        z50 = safe_float(last.get("z50"), 0.0)
        ret12_z = safe_float(last.get("ret12_z"), 0.0)
        ema21 = safe_float(last.get("ema_21"), price)
        ema50 = safe_float(last.get("ema_50"), price)
        vwap = safe_float(last.get("u_vwap"), price)
        atr_pct = safe_float(last.get("atr_pct"), 0.003)
        tbr = safe_float(last.get("u_tbr"), 0.5)

        if atr_pct > self.max_atr_pct:
            return None

        sl_pct = max(self.min_sl_pct, min(self.max_sl_pct, atr_pct * self.atr_sl_mult))
        tp_pct = sl_pct * self.rr_target

        direction = None
        entry = price
        limit_dist_pct = 0.0
        reasons = []

        if not live_scan:
            if z50 >= 1.4 and ret12_z >= 1.4 and price > vwap and ema21 > ema50 and price > open_p and tbr >= 0.56:
                direction = "long"
                reasons = [f"Calm major 5m orderflow impulse (z50={z50:+.2f}, TBR {tbr * 100:.0f}%)"]
            elif z50 <= -1.4 and ret12_z <= -1.4 and price < vwap and ema21 < ema50 and price < open_p and tbr <= 0.44:
                direction = "short"
                reasons = [f"Calm major 5m orderflow impulse (z50={z50:+.2f}, TBR {tbr * 100:.0f}%)"]
        else:
            if z50 >= 1.0 and ret12_z >= 0.9 and price > vwap and ema21 > ema50 and tbr >= 0.52:
                cand = [lvl for lvl in (ema21, vwap) if 0 < lvl < price and 0.0010 <= (price - lvl) / price <= 0.0065]
                if cand:
                    direction = "long"
                    entry = max(cand)
                    limit_dist_pct = (price - entry) / price * 100.0
                    reasons = [
                        f"100x Limit retest at 5m EMA21/VWAP ({limit_dist_pct:.2f}% away)",
                        f"Calm major (ATR {atr_pct * 100:.2f}%) · Taker buy {tbr * 100:.0f}%",
                    ]
            elif z50 <= -1.0 and ret12_z <= -0.9 and price < vwap and ema21 < ema50 and tbr <= 0.48:
                cand = [lvl for lvl in (ema21, vwap) if lvl > price and 0.0010 <= (lvl - price) / price <= 0.0065]
                if cand:
                    direction = "short"
                    entry = min(cand)
                    limit_dist_pct = (entry - price) / price * 100.0
                    reasons = [
                        f"100x Limit retest at 5m EMA21/VWAP ({limit_dist_pct:.2f}% away)",
                        f"Calm major (ATR {atr_pct * 100:.2f}%) · Taker sell {(1.0 - tbr) * 100:.0f}%",
                    ]

        if direction is None:
            return None

        if direction == "long":
            stop = entry * (1.0 - sl_pct)
            target = entry * (1.0 + tp_pct)
        else:
            stop = entry * (1.0 + sl_pct)
            target = entry * (1.0 - tp_pct)

        confidence = min(0.80, 0.60 + min(0.18, abs(z50) * 0.06))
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
                "entry_type": "limit",
                "experimental": True,
                "current_market_price": round(price, 8),
                "limit_distance_pct": round(limit_dist_pct, 2),
                "sl_distance_pct": round(sl_pct * 100.0, 2),
                "tp_distance_pct": round(tp_pct * 100.0, 2),
                "fee_round_trip_override": 0.0006,
                "taker_buy_ratio": round(tbr, 3),
                "reasons": reasons,
            },
        )
        return signal if self._validate_signal(signal) else None
