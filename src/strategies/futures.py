"""Futures Analysis Module - Multi-Tier Leverage Matrix (5x-100x), Liquidation Safety, Live Funding & OI"""

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_DOWN
import math
from typing import Dict, List, Optional

from src.strategies.base import round_price


def floor_to_step(value: float, step_size: float) -> float:
    """Floor a quantity/price strictly down to Binance stepSize/tickSize without float drift."""
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    if not math.isfinite(step_size) or step_size <= 0.0:
        return float(value)
    d_val = Decimal(str(value))
    d_step = Decimal(str(step_size)).normalize()
    if d_step <= 0:
        return float(value)
    floored = (d_val // d_step) * d_step
    return float(floored) if floored > 0 else 0.0


def calc_safe_leverage_2x_sl(sl_distance: float, mmr: float = 0.005) -> int:
    """Max leverage where isolated Liq distance from entry >= 2x SL distance from entry."""
    if not math.isfinite(sl_distance) or sl_distance <= 0.0:
        return 1
    req_imr = 2.0 * sl_distance + max(0.0, mmr)
    return max(1, min(100, int(1.0 / max(req_imr, 1e-4))))


@dataclass
class LeverageTierResult:
    leverage: int
    label: str                  # SAFE, MOD, HIGH, SCALP, DEGEN
    liq_price: float
    liq_distance_pct: float     # % distance from entry to liquidation
    sl_before_liq: bool         # True if SL triggers safely before liquidation
    buffer_from_sl_pct: float   # Positive = safe margin beyond SL; negative = REKT before SL
    margin_required_usdt: float
    notional_usdt: float
    roe_tp_pct: float
    roe_sl_pct: float
    funding_cost_to_tp_pct: float
    status: str                 # SAFE, TIGHT, REKT_BEFORE_SL


@dataclass
class FuturesMetrics:
    """Complete futures analysis metrics for a signal across conservative and high-leverage tiers."""

    suggested_leverage: int
    aggressive_leverage: int             # Highest safe high-lev tier (SL triggers before liq)
    max_safe_leverage: int               # Mathematical max leverage before liq hits SL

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

    sl_distance_pct: float = 0.0
    tp_distance_pct: float = 0.0
    tiers: List[LeverageTierResult] = field(default_factory=list)


class FuturesCalculator:
    """Calculate futures risk, margin, liquidation safety, and multi-tier 5x-100x matrix."""

    MAINTENANCE_MARGIN_RATES = {
        "default": 0.005,
        "BTCUSDT": 0.004,
        "ETHUSDT": 0.004,
        "SOLUSDT": 0.005,
    }

    FUNDING_RATE_ESTIMATES = {
        "BTCUSDT": 0.0001,
        "ETHUSDT": 0.0001,
        "default": 0.0002,
    }

    DEFAULT_TIERS = [
        (5, "SAFE"),
        (10, "MOD"),
        (20, "HIGH"),
        (50, "SCALP"),
        (100, "DEGEN"),
    ]

    # Conservative fallback minimum notional (USD) ONLY when live exchangeInfo is unavailable offline
    MIN_NOTIONAL_USD = {
        "BTCUSDT": 100.0,
        "ETHUSDT": 20.0,
        "BNBUSDT": 10.0,
        "SOLUSDT": 10.0,
        "default": 5.0,
    }

    def __init__(self, config: dict = None):
        self.config = config or {}
        futures_cfg = self.config.get("futures", {})
        execution_cfg = self.config.get("execution", {})
        risk_cfg = self.config.get("risk", {})

        self.default_leverage = int(
            futures_cfg.get("default_leverage", execution_cfg.get("leverage", 1))
        )
        self.max_leverage = int(
            futures_cfg.get("max_leverage", risk_cfg.get("max_leverage", 25))
        )
        self.sniper_max_leverage = int(futures_cfg.get("sniper_max_leverage", 50))
        self.liq_buffer = float(
            futures_cfg.get("liq_buffer_pct", risk_cfg.get("liq_buffer_pct", 0.10))
        )
        self.margin_mode = str(
            futures_cfg.get("margin_mode", execution_cfg.get("margin_mode", "isolated"))
        )
        self.fee_round_trip = float(futures_cfg.get("fee_round_trip_pct", 0.0009))
        self.micro_budget_usd = float(futures_cfg.get("micro_budget_usd", 10.0))
        self.max_sl_margin_risk_pct = float(futures_cfg.get("max_sl_margin_risk_pct", 0.30))
        self.funding_overrides = futures_cfg.get("funding_rates", {})
        raw_tiers = futures_cfg.get("leverage_tiers", [5, 10, 20, 50, 100])
        label_map = {3: "LOW", 5: "SAFE", 10: "MOD", 15: "MOD+", 20: "HIGH", 25: "HIGH", 50: "SCALP", 75: "DEGEN", 100: "DEGEN"}
        self.tiers_spec = [(int(t), label_map.get(int(t), f"{int(t)}x")) for t in raw_tiers]

    def get_min_notional(self, symbol: str, symbol_filters: Optional[Dict] = None) -> float:
        live_val = float((symbol_filters or {}).get("min_notional") or 0.0)
        if math.isfinite(live_val) and live_val > 0.0:
            return live_val
        return float(self.MIN_NOTIONAL_USD.get(symbol, self.MIN_NOTIONAL_USD["default"]))

    def calculate_risk_sizing(
        self,
        symbol: str,
        entry_price: float,
        sl_distance: float,
        tp1_distance: float,
        tp2_distance: float,
        direction: str,
        equity_usd: float,
        risk_pct: float,
        leverage: int,
        fee_rt_pct: float,
        slippage_pct: float,
        symbol_filters: Optional[Dict] = None,
    ) -> Dict:
        """
        Risk % of Account Equity position sizing:
          risk_usd = equity * risk_pct
          notional = risk_usd / (sl_distance + fee_rt + slippage)
          qty      = floor_to_step(notional / entry_price, stepSize)
        Never auto-bumps size or leverage when notional < min_notional.
        """
        def _finite_nonneg(val, default: float = 0.0) -> float:
            try:
                f = float(val)
                return f if math.isfinite(f) and f >= 0.0 else default
            except (TypeError, ValueError):
                return default

        entry_p = _finite_nonneg(entry_price, 0.0)
        eq = _finite_nonneg(equity_usd, 0.0)
        rp = _finite_nonneg(risk_pct, 0.0)
        lev = max(1, min(100, int(leverage or 1)))
        sl_d = max(1e-6, _finite_nonneg(sl_distance, 0.0))
        tp1_d = _finite_nonneg(tp1_distance, 0.0)
        tp2_d = _finite_nonneg(tp2_distance, 0.0)
        fee_p = _finite_nonneg(fee_rt_pct, 0.0)
        slip_p = _finite_nonneg(slippage_pct, 0.0)
        cost_d = (fee_p + slip_p) / 100.0
        mmr = self._get_maintenance_margin(symbol)

        filters = symbol_filters or {}
        min_notional = self.get_min_notional(symbol, filters)
        step_size = _finite_nonneg(filters.get("step_size"), 0.0)
        tick_size = _finite_nonneg(filters.get("tick_size"), 0.0)

        risk_usd = eq * rp
        raw_notional = risk_usd / (sl_d + cost_d) if (sl_d + cost_d) > 0 else 0.0
        raw_qty = (raw_notional / entry_p) if entry_p > 0 else 0.0
        qty = floor_to_step(raw_qty, step_size) if step_size > 0 else raw_qty
        notional = qty * entry_p if qty > 0 else 0.0
        margin_required = (notional / lev) if notional > 0 else 0.0

        liq_long, liq_short = self._calc_liquidation_prices(entry_p, lev, mmr)
        liq_price = liq_long if direction == "long" else liq_short
        liq_dist_pct = abs(entry_p - liq_price) / max(entry_p, 1e-12) * 100.0 if entry_p > 0 else 0.0
        safe_lev_2x = calc_safe_leverage_2x_sl(sl_d, mmr)

        below_min_notional = (notional < min_notional) or (qty <= 0.0)
        margin_exceeds_equity = margin_required > eq

        # Notional minimum nyata juga dibatasi lot terkecil (stepSize * entry), bukan minNot saja.
        effective_min_notional = max(min_notional, step_size * entry_p) if entry_p > 0 else min_notional
        min_equity_needed = (effective_min_notional * (sl_d + cost_d)) / rp if rp > 0 else 0.0
        fee_usd = notional * (fee_p / 100.0)
        slip_usd = notional * (slip_p / 100.0)
        cost_usd = fee_usd + slip_usd
        net_sl_usd = -min(margin_required, notional * sl_d + cost_usd) if margin_required > 0 else 0.0
        net_tp1_usd = (notional * tp1_d - cost_usd) if notional > 0 else 0.0
        net_tp2_usd = (notional * tp2_d - cost_usd) if notional > 0 else 0.0

        risk_pct_margin = (abs(net_sl_usd) / margin_required * 100.0) if margin_required > 0 else 0.0
        risk_pct_equity = (abs(net_sl_usd) / eq * 100.0) if eq > 0 else 0.0

        reason = ""
        if margin_exceeds_equity:
            reason = f"margin dibutuhkan (${margin_required:.2f}) melebihi equity (${eq:.2f})"
        elif below_min_notional:
            reason = (
                f"size di bawah min notional untuk risk {rp * 100:.1f}% equity ini "
                f"(notional ${notional:.2f} < minNot efektif ${effective_min_notional:.2f}; "
                f"butuh min notional ${effective_min_notional:.2f} atau equity >= ${min_equity_needed:.2f})"
            )

        return {
            "mode": "risk_equity",
            "equity_usd": round(eq, 2),
            "risk_pct": round(rp * 100.0, 2),
            "risk_usd": round(risk_usd, 4),
            "cost_pct": round(cost_d * 100.0, 3),
            "raw_notional_usd": round(raw_notional, 2),
            "notional_usd": round(notional, 2),
            "qty": qty,
            "step_size": step_size,
            "tick_size": tick_size,
            "min_notional_usd": round(min_notional, 2),
            "effective_min_notional_usd": round(effective_min_notional, 2),
            "min_equity_for_risk_usd": round(min_equity_needed, 2),
            "leverage": lev,
            "safe_leverage_2x_sl": safe_lev_2x,
            "margin_required_usd": round(margin_required, 2),
            "est_liq_isolated": round_price(liq_price),
            "liq_distance_pct": round(liq_dist_pct, 2),
            "liq_ge_2x_sl": bool(liq_dist_pct >= sl_d * 200.0),
            "fee_usd": round(fee_usd, 4),
            "slippage_usd": round(slip_usd, 4),
            "total_cost_usd": round(cost_usd, 4),
            "net_tp1_usd": round(net_tp1_usd, 2),
            "net_tp2_usd": round(net_tp2_usd, 2),
            "net_sl_usd": round(net_sl_usd, 2),
            "risk_pct_margin": round(risk_pct_margin, 1),
            "risk_pct_equity": round(risk_pct_equity, 2),
            "below_min_notional": bool(below_min_notional),
            "margin_exceeds_equity": bool(margin_exceeds_equity),
            "is_valid": bool((not below_min_notional) and (not margin_exceeds_equity)),
            "reason": reason,
            "isolated_warning": lev >= 20,
        }

    def calculate_micro_plan(
        self,
        symbol: str,
        sl_distance: float,
        tp_distance: float,
        max_safe_leverage: int,
        suggested_leverage: int,
        budget_usd: float = None,
        leverage_class: str = "swing_5x_15x",
        fee_round_trip: Optional[float] = None,
        symbol_filters: Optional[Dict] = None,
    ) -> Dict:
        """
        Compute realistic <$10 entry feasibility for Binance/Bybit/OKX USDT-M Futures:
        - Respects exchange minimum order notional ($5 alts, $10 SOL/BNB, $20 ETH, $100 BTC).
        - Respects each strategy's native leverage class (5x-15x / 20x-35x / 50x / 100x)
          while guaranteeing SL triggers before liquidation.
        - Models round-trip fee (0.09% taker, 0.06% maker-limit for 100x precision) for honest net PnL.
        """
        budget = float(budget_usd if budget_usd is not None else self.micro_budget_usd)
        min_notional = self.get_min_notional(symbol, symbol_filters)
        fee_rt = float(fee_round_trip if fee_round_trip is not None else self.fee_round_trip)

        if leverage_class == "ultra_100x":
            safe_micro_lev = max(50, min(max_safe_leverage, 100))
        elif leverage_class == "scalp_50x":
            safe_micro_lev = max(25, min(max_safe_leverage, 50))
        elif leverage_class == "sniper_20x_35x":
            risk_capped_lev = max(1, int(0.35 / max(sl_distance, 1e-4)))
            safe_micro_lev = max(5, min(max_safe_leverage, risk_capped_lev, 35))
        else:
            # Cap swing 1h leverage so Stop Loss NEVER risks more than ~30% of isolated margin
            risk_capped_lev = max(1, int(self.max_sl_margin_risk_pct / max(sl_distance, 1e-4)))
            safe_micro_lev = max(2, min(max_safe_leverage, risk_capped_lev, 20))

        # Smallest margin ($) that satisfies exchange min notional at safe_micro_lev
        min_margin_needed = max(1.0, round(min_notional / safe_micro_lev + 0.05, 2))
        rec_margin = min(budget, max(2.0, min_margin_needed))
        if rec_margin * safe_micro_lev < min_notional and leverage_class == "swing_5x_15x":
            # Allow slightly higher leverage only if SL still risks <= 40% of margin and strictly < max_safe
            needed_lev = int((min_notional / max(rec_margin, 0.5)) + 0.999)
            hard_risk_cap = max(1, int(0.40 / max(sl_distance, 1e-4)))
            if needed_lev <= min(max_safe_leverage, hard_risk_cap):
                safe_micro_lev = needed_lev

        notional = rec_margin * safe_micro_lev
        eligible = (min_margin_needed <= budget) and (notional >= min_notional) and (safe_micro_lev <= max_safe_leverage)

        fee_usd = notional * fee_rt
        gross_tp_usd = notional * tp_distance
        gross_sl_usd = notional * sl_distance
        net_tp_usd = gross_tp_usd - fee_usd
        net_sl_usd = min(rec_margin, gross_sl_usd + fee_usd)
        sl_margin_risk_pct = (net_sl_usd / max(rec_margin, 1e-6)) * 100.0
        tp_margin_roi_pct = (net_tp_usd / max(rec_margin, 1e-6)) * 100.0
        fee_share_of_tp = (fee_usd / gross_tp_usd * 100.0) if gross_tp_usd > 0 else 100.0

        return {
            "eligible_under_10": bool(eligible and min_margin_needed < 10.0),
            "budget_usd": round(budget, 2),
            "min_notional_usd": round(min_notional, 2),
            "min_margin_usd": round(min_margin_needed, 2),
            "recommended_margin_usd": round(rec_margin, 2),
            "recommended_leverage": int(safe_micro_lev),
            "notional_usd": round(notional, 2),
            "est_fee_usd": round(fee_usd, 3),
            "net_tp_usd": round(net_tp_usd, 2),
            "net_sl_usd": round(-net_sl_usd, 2),
            "sl_margin_risk_pct": round(sl_margin_risk_pct, 1),
            "tp_margin_roi_pct": round(tp_margin_roi_pct, 1),
            "fee_share_of_tp_pct": round(fee_share_of_tp, 1),
        }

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
        sniper_mode: bool = False,
        leverage_class: str = "swing_5x_15x",
    ) -> FuturesMetrics:
        sl_distance = max(abs(entry_price - stop_loss) / max(entry_price, 1e-12), 1e-4)
        tp_distance = max(abs(take_profit - entry_price) / max(entry_price, 1e-12), 1e-4)

        mmr = self._get_maintenance_margin(symbol)

        # Exact max safe leverage where liquidation still sits beyond SL + safety buffer
        # Isolated long liq distance ≈ (1/L - mmr); require (1/L - mmr) >= sl_distance * (1 + liq_buffer)
        max_safe_leverage = self._calc_max_safe_leverage(sl_distance, mmr)

        if leverage_class == "ultra_100x":
            lev_cap = 100
            suggested_leverage = max(50, min(100, max_safe_leverage))
            aggressive_leverage = min(100, max_safe_leverage)
        elif leverage_class == "scalp_50x":
            lev_cap = 50
            # Keep SL risk <= 48% of margin while hitting its native 50x tier when SL is tight enough
            suggested_leverage = max(25, min(50, max_safe_leverage, max(25, int(0.48 / max(sl_distance, 1e-4)))))
            aggressive_leverage = min(50, max_safe_leverage)
        elif leverage_class == "sniper_20x_35x" or sniper_mode:
            lev_cap = self.sniper_max_leverage
            risk_capped_lev = max(1, int(0.30 / max(sl_distance, 1e-4)))
            suggested_leverage = min(max(1, risk_capped_lev), max(1, int(max_safe_leverage * 0.65)), lev_cap)
            aggressive_leverage = min(max(suggested_leverage, int(max_safe_leverage * 0.85)), lev_cap)
        else:
            lev_cap = self.max_leverage
            # Keep auto suggested leverage disciplined: SL loses <= ~30% of isolated margin!
            risk_capped_lev = max(1, int(self.max_sl_margin_risk_pct / max(sl_distance, 1e-4)))
            suggested_leverage = min(max(1, risk_capped_lev), max(1, int(max_safe_leverage * 0.55)), lev_cap)
            aggressive_leverage = min(max(suggested_leverage, int(max_safe_leverage * 0.80)), lev_cap)

        leverage = max(suggested_leverage, self.default_leverage, 1)
        leverage = min(leverage, lev_cap)

        liq_price_long, liq_price_short = self._calc_liquidation_prices(entry_price, leverage, mmr)

        initial_margin_pct = 1.0 / leverage
        margin_used = portfolio_value * position_size_pct
        position_notional = margin_used * leverage
        available_margin = max(0.0, portfolio_value - margin_used)

        spot_return_tp = tp_distance
        spot_return_sl = -sl_distance
        futures_return_tp = spot_return_tp * leverage
        futures_return_sl = spot_return_sl * leverage
        roe_at_tp = futures_return_tp * 100.0
        roe_at_sl = futures_return_sl * 100.0

        if current_funding_rate is not None:
            funding_rate = float(current_funding_rate)
            src = funding_source
        else:
            funding_rate = self._estimate_funding_rate(symbol)
            src = "estimated"

        avg_hold_hours = self._estimate_hold_time(sl_distance, tp_distance)
        funding_periods = avg_hold_hours / 8.0
        direction_sign = 1.0 if direction == "long" else -1.0
        funding_cost_to_tp = funding_rate * direction_sign * funding_periods * leverage * 100.0

        liq_buffer = self._calc_buffer_from_sl(
            direction, stop_loss, liq_price_long if direction == "long" else liq_price_short
        )

        liq_risk = self._calc_liquidation_risk(liq_buffer, leverage, funding_rate, direction)

        # Build Multi-Tier Leverage Matrix (5x / 10x / 20x / 50x / 100x)
        tiers: List[LeverageTierResult] = []
        for tier_lev, tier_label in self.tiers_spec:
            t_liq_long, t_liq_short = self._calc_liquidation_prices(entry_price, tier_lev, mmr)
            t_liq = t_liq_long if direction == "long" else t_liq_short
            t_liq_dist = abs(entry_price - t_liq) / max(entry_price, 1e-12)
            t_buf = self._calc_buffer_from_sl(direction, stop_loss, t_liq)
            sl_before_liq = t_buf > 0.0

            if not sl_before_liq:
                status = "REKT_BEFORE_SL"
            elif t_buf < 0.01:
                status = "TIGHT"
            else:
                status = "SAFE"

            t_margin = portfolio_value * position_size_pct
            t_notional = t_margin * tier_lev
            t_roe_tp = tp_distance * tier_lev * 100.0
            t_roe_sl = max(-100.0, -sl_distance * tier_lev * 100.0) if sl_before_liq else -100.0
            t_fund = funding_rate * direction_sign * funding_periods * tier_lev * 100.0

            tiers.append(
                LeverageTierResult(
                    leverage=tier_lev,
                    label=tier_label,
                    liq_price=round_price(t_liq),
                    liq_distance_pct=round(t_liq_dist * 100.0, 2),
                    sl_before_liq=sl_before_liq,
                    buffer_from_sl_pct=round(t_buf * 100.0, 2),
                    margin_required_usdt=round(t_margin, 2),
                    notional_usdt=round(t_notional, 2),
                    roe_tp_pct=round(t_roe_tp, 1),
                    roe_sl_pct=round(t_roe_sl, 1),
                    funding_cost_to_tp_pct=round(t_fund, 3),
                    status=status,
                )
            )

        return FuturesMetrics(
            suggested_leverage=leverage,
            aggressive_leverage=aggressive_leverage,
            max_safe_leverage=max_safe_leverage,
            liq_price_long=liq_price_long,
            liq_price_short=liq_price_short,
            liq_buffer_pct=liq_buffer * 100.0,
            initial_margin_pct=initial_margin_pct * 100.0,
            maintenance_margin_pct=mmr * 100.0,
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
            sl_distance_pct=sl_distance * 100.0,
            tp_distance_pct=tp_distance * 100.0,
            tiers=tiers,
        )

    def _calc_max_safe_leverage(self, sl_distance: float, mmr: float) -> int:
        # Require (1 / L) - mmr >= sl_distance * (1 + liq_buffer)
        required_imr = sl_distance * (1.0 + self.liq_buffer) + mmr
        max_lev = 1.0 / max(required_imr, 1e-4)
        return max(1, min(100, int(max_lev)))

    @staticmethod
    def _calc_liquidation_prices(entry: float, leverage: int, mmr: float) -> tuple:
        liq_long = max(0.0, entry * (1.0 - 1.0 / leverage + mmr))
        liq_short = entry * (1.0 + 1.0 / leverage - mmr)
        return liq_long, liq_short

    @staticmethod
    def _calc_buffer_from_sl(direction: str, stop_loss: float, liq_price: float) -> float:
        if stop_loss <= 0:
            return 0.0
        if direction == "long":
            return (stop_loss - liq_price) / stop_loss
        return (liq_price - stop_loss) / stop_loss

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
        return max(2.0, min(72.0, avg_dist * 400.0))

    def _calc_liquidation_risk(
        self, liq_buffer: float, leverage: int, funding_rate: float, direction: str
    ) -> float:
        risk = 0.0
        if leverage >= 50:
            risk += 0.45
        elif leverage >= 20:
            risk += 0.35
        elif leverage >= 10:
            risk += 0.22
        elif leverage >= 5:
            risk += 0.1

        if liq_buffer <= 0:
            risk += 0.5
        elif liq_buffer < 0.015:
            risk += 0.3
        elif liq_buffer < 0.04:
            risk += 0.18
        elif liq_buffer < 0.08:
            risk += 0.08

        adverse_funding = funding_rate if direction == "long" else -funding_rate
        if adverse_funding > 0.0005:
            risk += 0.15
        elif adverse_funding > 0.0002:
            risk += 0.05

        return min(1.0, risk)


def add_futures_to_signal(
    signal_dict: dict,
    config: dict,
    portfolio_value: float = 1000.0,
    live_funding_rate: Optional[float] = None,
    open_interest_usd: float = 0.0,
    funding_source: str = "estimated",
    symbol_filters: Optional[Dict] = None,
) -> dict:
    """Attach futures risk, margin, liquidation, live funding/OI, and 5x-100x tier matrix."""
    calc = FuturesCalculator(config)
    meta = signal_dict.get("metadata", {})
    sniper_mode = bool(meta.get("sniper_mode", False))
    strategy_name = str(signal_dict.get("strategy", ""))

    # Resolve leverage class natively from strategy metadata
    if meta.get("leverage_class"):
        leverage_class = str(meta["leverage_class"])
    elif strategy_name == "ultra_100x":
        leverage_class = "ultra_100x"
    elif strategy_name == "scalp_50x":
        leverage_class = "scalp_50x"
    elif strategy_name == "high_lev_sniper" or sniper_mode:
        leverage_class = "sniper_20x_35x"
    else:
        leverage_class = "swing_5x_15x"

    class_defaults = {
        "swing_5x_15x": ("5x–15x Swing (1h)", [5, 15]),
        "sniper_20x_35x": ("20x–35x Sniper (15m)", [20, 35]),
        "scalp_50x": ("50x Scalp (5m)", [25, 50]),
        "ultra_100x": ("100x Precision (5m Limit)", [75, 100]),
    }
    class_label, default_range = class_defaults.get(leverage_class, ("5x–15x Swing (1h)", [5, 15]))
    native_range = meta.get("native_leverage_range", default_range)
    entry_type = str(meta.get("entry_type", "market"))
    fee_override = meta.get("fee_round_trip_override")
    effective_fee_rt = float(fee_override) if fee_override is not None else calc.fee_round_trip

    metrics = calc.calculate(
        entry_price=signal_dict["entry_price"],
        stop_loss=signal_dict["stop_loss"],
        take_profit=signal_dict["take_profit"],
        direction=signal_dict["direction"],
        symbol=signal_dict["symbol"],
        portfolio_value=portfolio_value,
        position_size_pct=meta.get("position_size_pct", 0.02),
        current_funding_rate=live_funding_rate,
        open_interest_usd=open_interest_usd,
        funding_source=funding_source,
        sniper_mode=sniper_mode,
        leverage_class=leverage_class,
    )

    if "metadata" not in signal_dict:
        signal_dict["metadata"] = {}

    micro_plan = calc.calculate_micro_plan(
        symbol=signal_dict["symbol"],
        sl_distance=metrics.sl_distance_pct / 100.0,
        tp_distance=metrics.tp_distance_pct / 100.0,
        max_safe_leverage=metrics.max_safe_leverage,
        suggested_leverage=metrics.suggested_leverage,
        leverage_class=leverage_class,
        fee_round_trip=effective_fee_rt,
        symbol_filters=symbol_filters,
    )
    live_min_notional = calc.get_min_notional(signal_dict["symbol"], symbol_filters)
    step_size = float((symbol_filters or {}).get("step_size") or 0.0)
    tick_size = float((symbol_filters or {}).get("tick_size") or 0.0)
    safe_lev_2x = calc_safe_leverage_2x_sl(metrics.sl_distance_pct / 100.0, metrics.maintenance_margin_pct / 100.0)

    signal_dict["metadata"]["leverage_class"] = leverage_class
    signal_dict["metadata"]["entry_type"] = entry_type

    signal_dict["metadata"]["futures"] = {
        "leverage_class": leverage_class,
        "leverage_class_label": class_label,
        "native_leverage_range": native_range,
        "entry_type": entry_type,
        "fee_round_trip_pct": round(effective_fee_rt * 100.0, 3),
        "micro_plan": micro_plan,
        "min_notional_usd": round(live_min_notional, 2),
        "step_size": step_size,
        "tick_size": tick_size,
        "filter_source": str((symbol_filters or {}).get("source", "fallback")),
        "leverage": {
            "suggested": int(metrics.suggested_leverage),
            "aggressive": int(metrics.aggressive_leverage),
            "max_safe": int(metrics.max_safe_leverage),
            "safe_2x_sl": int(safe_lev_2x),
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
        "sl_distance_pct": round(metrics.sl_distance_pct, 2),
        "tp_distance_pct": round(metrics.tp_distance_pct, 2),
        "tiers": [
            {
                "leverage": t.leverage,
                "label": t.label,
                "liq_price": t.liq_price,
                "liq_distance_pct": t.liq_distance_pct,
                "sl_before_liq": t.sl_before_liq,
                "buffer_from_sl_pct": t.buffer_from_sl_pct,
                "margin_usdt": t.margin_required_usdt,
                "notional_usdt": t.notional_usdt,
                "roe_tp_pct": t.roe_tp_pct,
                "roe_sl_pct": t.roe_sl_pct,
                "funding_cost_pct": t.funding_cost_to_tp_pct,
                "status": t.status,
            }
            for t in metrics.tiers
        ],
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
