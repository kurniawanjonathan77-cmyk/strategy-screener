"""Strategy Package"""

from src.strategies.base import BaseStrategy, Signal, BacktestResult, add_common_indicators
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.momentum import MomentumStrategy
from src.strategies.breakout import BreakoutStrategy
from src.strategies.volatility import VolatilityStrategy
from src.strategies.trend_following import TrendFollowingStrategy
from src.strategies.volume_breakout import VolumeBreakoutStrategy
from src.strategies.mean_reversion_scalp import MeanReversionScalpStrategy
from src.strategies.high_lev_sniper import HighLevSniperStrategy
from src.strategies.smart_ta_confluence import SmartTAConfluenceStrategy

__all__ = [
    "BaseStrategy",
    "Signal",
    "BacktestResult",
    "add_common_indicators",
    "MeanReversionStrategy",
    "MomentumStrategy",
    "BreakoutStrategy",
    "VolatilityStrategy",
    "TrendFollowingStrategy",
    "VolumeBreakoutStrategy",
    "MeanReversionScalpStrategy",
    "HighLevSniperStrategy",
    "SmartTAConfluenceStrategy",
]
