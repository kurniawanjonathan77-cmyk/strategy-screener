"""Futures Analysis Module - Leverage, Liquidation, Margin, Live Funding Rates & Open Interest"""

from dataclasses import dataclass
from typing import Optional

from src.strategies.base import round_price


@dataclass
class FuturesMetrics:
    """Complete futures analysis metrics for a signal"""

    suggested_leverage: int
    max_safe_leverage: int

    liq_price_long: float
    liq_price_short: float
    liq_buffer_pct: float

    initial_margin_pct: float
    maintenance_margin_pct: float
    margin_required_usdt: float

    spot_return_at_tp: float
    spot_return_at_sl: float
    futures_return_at_tp: float
    futures_return_at_sl: float
    roe_at_tp: float
    roe_at_sl: float

    funding_rate_8h: float
    funding_rate_daily: float
    funding_cost_to_tp: float
    funding_source: str
    open_interest_usd: float

    max_drawdown_estimate: float
    liquidation_risk_score: float

    position_size_usdt: float
    margin_used_usdt: float
    available_margin_usdt: float


class FuturesCalculator:
    """Calculate futures risk, margin, liquidation, and live funding/OI metrics."""

    MAINTENANCE_MARGIN_RATES = {
        "default": 0.005,
        "BTCUSDT": 0.004,
        "ETHUSDT": 0.005,
        "SOLUSDT": 0.005,
    }

    FUNDING_RATE_ESTIMATES = {
        "BTCUSDT": 0.0001,
        "ETHUSDT": 0.0001,
        "default": 0.0002,
    }

    def __init__(self, config: dict = None):
        self.config = config or {}
        futures_cfg = self.config.get("futures", {})
        execution_cfg = self.config.get("execution", {})
        risk_cfg = self.config.get("risk", {})

        # Read from futures: section first, fallback to legacy execution:/risk:
        self.default_leverage = int(
            futures_cfg.get("default_leverage", execution_cfg.get("leverage", 1))
        )
        self.max_leverage = int(
            futures_cfg.get("max_leverage", risk_cfg.get("max_leverage", 5))
        )
        self.liq_buffer = float(
            futures_cfg.get("liq_buffer_pct", risk_cfg.get("liq_buffer_pct", 0.10))
        )
        self.margin_mode = str(
            futures_cfg.get("margin_mode", execution_cfg.get("margin_mode", "isolated"))
        )
        self.funding_overrides = futures_cfg.get("funding_rates", {})

    def calculate(
        self,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        direction: str,
        symbol: str,
        portfolio_value: float,
        position_size_pct: float = 0.02,
        current_funding_rate: Optional[float] = None,
        open_interest_usd: float = 0.0,
        funding_source: str = "estimated",
    ) -> FuturesMetrics:
        # 1. Basic distances (always positive fractions)
        sl_distance = max(abs(entry_price - stop_loss) / max(entry_price, 1e-12), 1e-4)
        tp_distance = max(abs(take_profit - entry_price) / max(entry_price, 1e-12), 1e-4)

        # 2. Leverage calculations
        max_safe_leverage = self._calc_max_safe_leverage(sl_distance)
        suggested_leverage = min(
            max(1, int(max_safe_leverage * 0.5)),
            self.max_leverage,
        )
        leverage = max(suggested_leverage, self.default_leverage, 1)
        leverage = min(leverage, self.max_leverage)

        # 3. Liquidation prices
        liq_price_long, liq_price_short = self._calc_liquidation_prices(
            entry_price, leverage, symbol
        )

        # 4. Position sizing & margin (fixed formula: no bogus * entry_price)
        initial_margin_pct = 1.0 / leverage
        maintenance_margin_pct = self._get_maintenance_margin(symbol)
        position_notional = portfolio_value * position_size_pct * leverage
        margin_used = position_notional * initial_margin_pct
        available_margin = max(0.0, portfolio_value - margin_used)

        # 5. Returns (TP is always positive gain, SL is always negative loss for both long & short)
        spot_return_tp = tp_distance
        spot_return_sl = -sl_distance

        futures_return_tp = spot_return_tp * leverage
        futures_return_sl = spot_return_sl * leverage

        roe_at_tp = futures_return_tp * 100.0
        roe_at_sl = futures_return_sl * 100.0

        # 6. Funding costs (positive funding: longs pay, shorts earn; negative: shorts pay, longs earn)
        if current_funding_rate is not None:
            funding_rate = float(current_funding_rate)
            src = funding_source
        else:
            funding_rate = self._estimate_funding_rate(symbol)
            src = "estimated"

        avg_hold_hours = self._estimate_hold_time(sl_distance, tp_distance)
        funding_periods = avg_hold_hours / 8.0
        direction_sign = 1.0 if direction == "long" else -1.0
        # Positive cost_to_tp means trader pays funding; negative means trader earns funding
        funding_cost_to_tp = funding_rate * direction_sign * funding_periods * leverage * 100.0

        # 7. Liquidation buffer from Stop Loss
        if direction == "long":
            liq_buffer = (
                (stop_loss - liq_price_long) / stop_loss
                if stop_loss > 0 and liq_price_long < stop_loss
                else 0.0
            )
        else:
            liq_buffer = (
                (liq_price_short - stop_loss) / stop_loss
                if stop_loss > 0 and liq_price_short > stop_loss
                else 0.0
            )

        # 8. Risk scoring
        liq_risk = self._calc_liquidation_risk(liq_buffer, leverage, funding_rate, direction)

        return FuturesMetrics(
            suggested_leverage=leverage,
            max_safe_leverage=max_safe_leverage,
            liq_price_long=liq_price_long,
            liq_price_short=liq_price_short,
            liq_buffer_pct=liq_buffer * 100.0,
            initial_margin_pct=initial_margin_pct * 100.0,
            maintenance_margin_pct=maintenance_margin_pct * 100.0,
            margin_required_usdt=margin_used,
            spot_return_at_tp=spot_return_tp * 100.0,
            spot_return_at_sl=spot_return_sl * 100.0,
            futures_return_at_tp=futures_return_tp * 100.0,
            futures_return_at_sl=futures_return_sl * 100.0,
            roe_at_tp=roe_at_tp,
            roe_at_sl=roe_at_sl,
            funding_rate_8h=funding_rate * 100.0,
            funding_rate_daily=funding_rate * 3.0 * 100.0,
            funding_cost_to_tp=funding_cost_to_tp,
            funding_source=src,
            open_interest_usd=float(open_interest_usd or 0.0),
            max_drawdown_estimate=abs(futures_return_sl) * 100.0,
            liquidation_risk_score=liq_risk,
            position_size_usdt=position_notional,
            margin_used_usdt=margin_used,
            available_margin_usdt=available_margin,
        )

    def _calc_max_safe_leverage(self, sl_distance: float) -> int:
        max_lev = (1.0 / max(sl_distance, 1e-4)) * (1.0 - self.liq_buffer)
        return max(1, min(100, int(max_lev)))

    def _calc_liquidation_prices(self, entry: float, leverage: int, symbol: str) -> tuple:
        mmr = self._get_maintenance_margin(symbol)
        liq_long = max(0.0, entry * (1.0 - 1.0 / leverage + mmr))
        liq_short = entry * (1.0 + 1.0 / leverage - mmr)
        return liq_long, liq_short

    def _get_maintenance_margin(self, symbol: str) -> float:
        return self.MAINTENANCE_MARGIN_RATES.get(symbol, self.MAINTENANCE_MARGIN_RATES["default"])

    def _estimate_funding_rate(self, symbol: str) -> float:
        if symbol in self.funding_overrides:
            return float(self.funding_overrides[symbol])
        if "default" in self.funding_overrides:
            return float(self.funding_overrides["default"])
        return self.FUNDING_RATE_ESTIMATES.get(symbol, self.FUNDING_RATE_ESTIMATES["default"])

    def _estimate_hold_time(self, sl_dist: float, tp_dist: float) -> float:
        avg_dist = (sl_dist + tp_dist) / 2.0
        return max(4.0, min(72.0, avg_dist * 400.0))

    def _calc_liquidation_risk(
        self, liq_buffer: float, leverage: int, funding_rate: float, direction: str
    ) -> float:
        risk = 0.0
        if leverage >= 20:
            risk += 0.4
        elif leverage >= 10:
            risk += 0.25
        elif leverage >= 5:
            risk += 0.1

        if liq_buffer < 0.02:
            risk += 0.35
        elif liq_buffer < 0.05:
            risk += 0.2
        elif liq_buffer < 0.10:
            risk += 0.1

        # High adverse funding adds carry risk
        adverse_funding = funding_rate if direction == "long" else -funding_rate
        if adverse_funding > 0.0005:
            risk += 0.15
        elif adverse_funding > 0.0002:
            risk += 0.05

        return min(1.0, risk)


def add_futures_to_signal(
    signal_dict: dict,
    config: dict,
    portfolio_value: float = 100.0,
    live_funding_rate: Optional[float] = None,
    open_interest_usd: float = 0.0,
    funding_source: str = "estimated",
) -> dict:
    """Attach futures risk, margin, liquidation, and live funding/OI metrics to a signal dict."""
    calc = FuturesCalculator(config)

    metrics = calc.calculate(
        entry_price=signal_dict["entry_price"],
        stop_loss=signal_dict["stop_loss"],
        take_profit=signal_dict["take_profit"],
        direction=signal_dict["direction"],
        symbol=signal_dict["symbol"],
        portfolio_value=portfolio_value,
        position_size_pct=signal_dict.get("metadata", {}).get("position_size_pct", 0.02),
        current_funding_rate=live_funding_rate,
        open_interest_usd=open_interest_usd,
        funding_source=funding_source,
    )

    if "metadata" not in signal_dict:
        signal_dict["metadata"] = {}

    signal_dict["metadata"]["futures"] = {
        "leverage": {
            "suggested": int(metrics.suggested_leverage),
            "max_safe": int(metrics.max_safe_leverage),
            "current": int(metrics.suggested_leverage),
        },
        "liquidation": {
            "long_price": round_price(metrics.liq_price_long),
            "short_price": round_price(metrics.liq_price_short),
            "buffer_from_sl_pct": round(metrics.liq_buffer_pct, 2),
        },
        "margin": {
            "initial_pct": round(metrics.initial_margin_pct, 2),
            "maintenance_pct": round(metrics.maintenance_margin_pct, 3),
            "required_usdt": round(metrics.margin_required_usdt, 2),
            "mode": calc.margin_mode,
        },
        "returns": {
            "spot_tp_pct": round(metrics.spot_return_at_tp, 2),
            "spot_sl_pct": round(metrics.spot_return_at_sl, 2),
            "futures_tp_pct": round(metrics.futures_return_at_tp, 2),
            "futures_sl_pct": round(metrics.futures_return_at_sl, 2),
            "roe_tp_pct": round(metrics.roe_at_tp, 2),
            "roe_sl_pct": round(metrics.roe_at_sl, 2),
        },
        "funding": {
            "rate_8h_pct": round(metrics.funding_rate_8h, 4),
            "rate_daily_pct": round(metrics.funding_rate_daily, 4),
            "cost_to_tp_pct": round(metrics.funding_cost_to_tp, 4),
            "source": metrics.funding_source,
        },
        "open_interest_usd": round(metrics.open_interest_usd, 2),
        "risk": {
            "max_dd_estimate_pct": round(metrics.max_drawdown_estimate, 2),
            "liquidation_risk_score": round(metrics.liquidation_risk_score, 2),
            "risk_level": (
                "HIGH"
                if metrics.liquidation_risk_score > 0.5
                else "MEDIUM"
                if metrics.liquidation_risk_score > 0.25
                else "LOW"
            ),
        },
        "position": {
            "notional_usdt": round(metrics.position_size_usdt, 2),
            "margin_used_usdt": round(metrics.margin_used_usdt, 2),
            "free_margin_usdt": round(metrics.available_margin_usdt, 2),
        },
    }

    return signal_dict
