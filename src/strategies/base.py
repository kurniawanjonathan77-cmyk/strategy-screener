"""Base Strategy Class & Common Technical Indicators"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.data.cache import sanitize_for_json


def round_price(price: float) -> float:
    """Adaptive rounding that preserves precision for low-priced altcoins/memecoins."""
    if price is None or not math.isfinite(price):
        return 0.0
    abs_p = abs(price)
    if abs_p >= 1000:
        return round(float(price), 2)
    if abs_p >= 1:
        return round(float(price), 4)
    if abs_p >= 0.01:
        return round(float(price), 6)
    return round(float(price), 8)


def safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def safe_bool(val: Any) -> bool:
    if val is None:
        return False
    try:
        if isinstance(val, (float, np.floating)) and math.isnan(val):
            return False
        return bool(val)
    except Exception:
        return False


@dataclass
class Signal:
    """Trading signal output"""

    symbol: str
    strategy: str
    direction: str  # "long", "short", "buy_both", "sell_both"
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float  # 0-1
    risk_reward: float
    timestamp: datetime
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        ts = self.timestamp.isoformat() if hasattr(self.timestamp, "isoformat") else str(self.timestamp)
        return {
            "symbol": str(self.symbol),
            "strategy": str(self.strategy),
            "direction": str(self.direction),
            "entry_price": round_price(safe_float(self.entry_price)),
            "stop_loss": round_price(safe_float(self.stop_loss)),
            "take_profit": round_price(safe_float(self.take_profit)),
            "confidence": round(safe_float(self.confidence), 3),
            "risk_reward": round(safe_float(self.risk_reward), 2),
            "timestamp": ts,
            "metadata": sanitize_for_json(self.metadata),
        }


@dataclass
class BacktestResult:
    """Backtest performance metrics"""

    strategy: str
    symbol: str
    total_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    expectancy: float
    sharpe_ratio: float
    max_drawdown: float
    total_return: float
    params: Dict


class BaseStrategy(ABC):
    """Abstract base class for all strategies"""

    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config.get("strategies", {}).get(name, {})
        self.params = self.config.get("params", {})
        self.enabled = self.config.get("enabled", True)
        self.weight = self.config.get("weight", 1.0)
        self.min_score = self.config.get("min_score", 0.5)

    @abstractmethod
    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add strategy-specific indicators to dataframe"""
        pass

    @abstractmethod
    def generate_signal(
        self, df: pd.DataFrame, symbol: str, precomputed: bool = False
    ) -> Optional[Signal]:
        """Generate trading signal from latest bar. If precomputed=True, indicators already exist on df."""
        pass

    def backtest(self, df: pd.DataFrame, symbol: str) -> Optional[BacktestResult]:
        """Run walk-forward backtest (implemented in backtest engine)"""
        return None

    def _calculate_risk_reward(self, entry: float, stop: float, target: float) -> float:
        risk = abs(entry - stop)
        reward = abs(target - entry)
        return reward / risk if risk > 1e-12 else 0.0

    def _validate_signal(self, signal: Signal) -> bool:
        """Basic signal validation"""
        if not math.isfinite(signal.entry_price) or signal.entry_price <= 0:
            return False
        if not math.isfinite(signal.stop_loss) or signal.stop_loss <= 0:
            return False
        if not math.isfinite(signal.take_profit) or signal.take_profit <= 0:
            return False
        if signal.confidence < self.min_score:
            return False
        if signal.risk_reward < 1.0:
            return False
        return True


def add_common_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add common causal technical indicators using pure pandas/numpy."""
    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Returns
    df["returns"] = close.pct_change()
    ratio = (close / close.shift(1)).replace([0, np.inf, -np.inf], np.nan)
    df["log_returns"] = np.log(ratio)

    # Moving averages
    for period in [9, 12, 20, 26, 50, 200]:
        df[f"sma_{period}"] = close.rolling(period).mean()
        df[f"ema_{period}"] = close.ewm(span=period, adjust=False).mean()

    # RSI 14 (Wilder-style / rolling safe against zero loss)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD
    ema_12 = df["ema_12"]
    ema_26 = df["ema_26"]
    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Bollinger Bands (20, 2)
    bb_period = 20
    bb_std = 2.0
    df["bb_mid"] = close.rolling(bb_period).mean()
    bb_std_val = close.rolling(bb_period).std()
    df["bb_upper"] = df["bb_mid"] + bb_std * bb_std_val
    df["bb_lower"] = df["bb_mid"] - bb_std * bb_std_val
    bb_span = (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)
    df["bb_width"] = bb_span / df["bb_mid"].replace(0, np.nan)
    df["bb_pct"] = (close - df["bb_lower"]) / bb_span

    # ATR 14
    high_low = high - low
    high_close = (high - close.shift()).abs()
    low_close = (low - close.shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()

    # Donchian Channels
    for period in [20, 50]:
        df[f"donchian_high_{period}"] = high.rolling(period).max()
        df[f"donchian_low_{period}"] = low.rolling(period).min()
        df[f"donchian_mid_{period}"] = (df[f"donchian_high_{period}"] + df[f"donchian_low_{period}"]) / 2.0

    # Volume indicators
    df["volume_sma_20"] = volume.rolling(20).mean()
    df["volume_ratio"] = (volume / df["volume_sma_20"].replace(0, np.nan)).fillna(1.0)

    # ROC (Rate of Change)
    for period in [5, 10, 20]:
        df[f"roc_{period}"] = close.pct_change(period)

    # Z-Score
    for period in [20, 50]:
        mean = close.rolling(period).mean()
        std = close.rolling(period).std().replace(0, np.nan)
        df[f"zscore_{period}"] = (close - mean) / std

    return df
