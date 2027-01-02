"""Evidence-Calibrated Confidence Engine (0-100), Hard Quality Gates & Executable Trade Planner.

Replaces ad-hoc additive confidence boosts with a transparent, multi-pillar evidence score:
  1. Regime & MTF Alignment        (0-24 pts, hard counter-trend penalties & caps)
  2. Backtest Statistical Edge     (0-24 pts, Bayesian sample-size shrinkage)
  3. Risk/Reward & Net Payoff      (0-16 pts, net of fees + dynamic slippage)
  4. Liquidation Safety & Buffer   (0-14 pts, SL strictly before liquidation)
  5. Market Microstructure         (0-12 pts, volume, real spread, live funding, OI)
  6. Structure, Flow & Confluence  (0-10 pts, Binance taker_buy_ratio + independent families)

Classifies every candidate strictly into:
  - VALID_SETUP : 0 failed hard gates AND calibrated score >= 65
  - WATCHLIST   : 1-2 non-fatal failed gates (or experimental) AND safe SL/liq AND score >= 45
  - NO_TRADE    : fatal gate failure, unconfirmed strong counter-trend, or insufficient edge
"""

from typing import Dict, List, Optional, Set, Tuple

from src.strategies.base import Signal, round_price, safe_float
from src.strategies.futures import FuturesCalculator, calc_safe_leverage_2x_sl, floor_to_step

# Strategy family mapping so two near-duplicate mean-reversion triggers never fake "2x confluence"
STRATEGY_FAMILY = {
    "mean_reversion": "mean_reversion",
    "mean_reversion_scalp": "mean_reversion",
    "smart_ta_confluence": "mean_reversion",
    "high_lev_sniper": "intraday_momentum",
    "scalp_50x": "intraday_momentum",
    "ultra_100x": "ultra_precision",
    "momentum": "trend_momentum",
    "trend_following": "trend_momentum",
    "breakout": "breakout",
    "volume_breakout": "breakout",
    "volatility": "volatility",
}

MARGIN_PRESETS_USD = (2.0, 5.0, 10.0, 50.0)


def estimate_slippage_pct(
    spread_pct: float,
    volume_24h_usd: float,
    entry_type: str = "market",
    timeframe: str = "1h",
) -> float:
    """Estimate round-trip slippage (%) from real bid-ask spread, 24h liquidity, and order type."""
    spread = max(0.0, safe_float(spread_pct, 0.0))
    vol = max(0.0, safe_float(volume_24h_usd, 0.0))
    if entry_type == "limit":
        # Limit entry pays maker on entry and taker/stop on exit -> half spread + small stop slippage
        base = max(0.015, spread * 0.6)
    else:
        base = max(0.03, spread * 1.25)

    if vol > 0:
        if vol < 5_000_000:
            base += 0.08
        elif vol < 15_000_000:
            base += 0.04
        elif vol < 50_000_000:
            base += 0.015

    if timeframe == "5m":
        base += 0.01

    return round(min(0.60, base), 3)


def has_confirmed_structural_reversal(
    direction: str,
    full_ta: Optional[Dict],
    taker_buy_ratio: Optional[float],
    volume_ratio: float = 1.0,
) -> Tuple[bool, List[str]]:
    """
    Determine whether a counter-trend setup has objective structural reversal confirmation
    (NOT merely an oversold oscillator reading in a falling trend).
    Requires:
      1. Structural/price-action reversal signal (Wyckoff spring/upthrust, RSI divergence,
         BOS in signal direction, or validated reversal candle pattern), AND
      2. Real Binance taker orderflow stepping in (>=0.54 for long / <=0.46 for short), AND
      3. Participation volume >= 1.15x average.
    """
    evidence: List[str] = []
    st = (full_ta or {}).get("structure") or {}

    wyckoff = str(st.get("wyckoff", "none"))
    div = str(st.get("divergence", "none"))
    bos = str(st.get("bos", "none"))
    candle = str(st.get("candle_pattern", "none"))

    struct_ok = False
    if direction == "long":
        if wyckoff == "spring_bull":
            struct_ok = True
            evidence.append("Wyckoff Spring")
        if div == "bullish_rsi_div":
            struct_ok = True
            evidence.append("Bullish RSI Divergence")
        if bos == "bullish_bos":
            struct_ok = True
            evidence.append("Bullish BOS")
        if candle in ("bullish_engulfing", "hammer_pinbar"):
            struct_ok = True
            evidence.append(candle.replace("_", " ").title())
    else:
        if wyckoff == "upthrust_bear":
            struct_ok = True
            evidence.append("Wyckoff Upthrust")
        if div == "bearish_rsi_div":
            struct_ok = True
            evidence.append("Bearish RSI Divergence")
        if bos == "bearish_bos":
            struct_ok = True
            evidence.append("Bearish BOS")
        if candle in ("bearish_engulfing", "shooting_star"):
            struct_ok = True
            evidence.append(candle.replace("_", " ").title())

    flow_ok = False
    if taker_buy_ratio is not None:
        if direction == "long" and taker_buy_ratio >= 0.54:
            flow_ok = True
            evidence.append(f"Taker buy {taker_buy_ratio * 100:.0f}%")
        elif direction == "short" and taker_buy_ratio <= 0.46:
            flow_ok = True
            evidence.append(f"Taker sell {(1.0 - taker_buy_ratio) * 100:.0f}%")

    vol_ok = volume_ratio >= 1.15
    if vol_ok:
        evidence.append(f"Vol {volume_ratio:.1f}x")

    return bool(struct_ok and flow_ok and vol_ok), evidence


def build_margin_sizing_table(
    symbol: str,
    entry_price: float,
    sl_dist_dec: float,
    tp1_dist_dec: float,
    tp2_dist_dec: float,
    safe_leverage: int,
    sl_before_liq: bool,
    min_notional_usd: float,
    fee_rt_pct: float,
    slippage_pct: float,
    margins: Tuple[float, ...] = MARGIN_PRESETS_USD,
    step_size: float = 0.0,
    account_equity_usd: float = 10.0,
) -> List[Dict]:
    """Compute exact executable sizing, coin qty, fee+slippage, and net USD PnL for $2/$5/$10/$50."""
    fee_dec = fee_rt_pct / 100.0
    slip_dec = slippage_pct / 100.0
    rows: List[Dict] = []

    for margin in margins:
        raw_notional = margin * safe_leverage
        raw_qty = (raw_notional / entry_price) if entry_price > 0 else 0.0
        qty = floor_to_step(raw_qty, step_size) if step_size > 0 else raw_qty
        notional = (qty * entry_price) if step_size > 0 else raw_notional
        fee_usd = notional * fee_dec
        slip_usd = notional * slip_dec
        cost_usd = fee_usd + slip_usd

        gross_tp1 = notional * tp1_dist_dec
        gross_tp2 = notional * tp2_dist_dec
        gross_sl = min(margin, notional * sl_dist_dec) if sl_before_liq else margin

        net_tp1 = gross_tp1 - cost_usd
        net_tp2 = gross_tp2 - cost_usd
        net_sl = -min(margin, gross_sl + cost_usd)
        eq_risk_pct = (abs(net_sl) / account_equity_usd * 100.0) if account_equity_usd > 0 else 0.0

        rows.append(
            {
                "margin_usd": round(margin, 2),
                "leverage": int(safe_leverage),
                "notional_usd": round(notional, 2),
                "qty": qty if step_size > 0 else round(qty, 6 if qty < 1 else 3 if qty < 100 else 1),
                "meets_min_notional": bool(notional >= min_notional_usd and qty > 0),
                "min_notional_usd": round(min_notional_usd, 2),
                "fee_usd": round(fee_usd, 4),
                "slippage_usd": round(slip_usd, 4),
                "total_cost_usd": round(cost_usd, 4),
                "net_tp1_usd": round(net_tp1, 2),
                "net_tp2_usd": round(net_tp2, 2),
                "net_sl_usd": round(net_sl, 2),
                "sl_margin_risk_pct": round(abs(net_sl) / margin * 100.0, 1) if margin > 0 else 100.0,
                "risk_pct_equity": round(eq_risk_pct, 2),
                "tp2_roi_pct": round(net_tp2 / margin * 100.0, 1) if margin > 0 else 0.0,
            }
        )
    return rows


def evaluate_and_calibrate_signal(
    signal: Signal,
    config: dict,
    market_regime: Optional[Dict],
    mtf_eval: Optional[Dict],
    full_ta: Optional[Dict],
    bt_info: Optional[Dict],
    futures_meta: Optional[Dict],
    symbol_stats: Optional[Dict],
    agreeing_strategies: Optional[List[str]] = None,
    symbol_filters: Optional[Dict] = None,
    account_equity_usd: Optional[float] = None,
    risk_per_trade_pct: Optional[float] = None,
) -> Dict:
    """
    Audit a candidate signal across all 6 institutional evidence pillars, enforce minimum
    hard quality gates, build a complete executable trade plan (entry range, SL invalidation,
    TP1/TP2, $2/$5/$10/$50 sizing, fee+slippage, cancel conditions), and classify it into:
      VALID_SETUP | WATCHLIST | NO_TRADE
    """
    screening_cfg = config.get("screening", {})
    gates_cfg = screening_cfg.get("gates", {})
    bt_cfg = config.get("backtest", {})

    min_rr = float(gates_cfg.get("min_rr", screening_cfg.get("min_risk_reward", 1.50)))
    min_pf = float(gates_cfg.get("min_profit_factor", 1.20))
    min_bt_1h = int(gates_cfg.get("min_backtest_trades_1h", 15))
    min_bt_intraday = int(gates_cfg.get("min_backtest_trades_intraday", 12))
    min_vol_usd = float(gates_cfg.get("min_volume_24h_usd", 15_000_000.0))
    max_spread_pct = float(gates_cfg.get("max_spread_pct", 0.25))
    max_adverse_funding_pct = float(gates_cfg.get("max_adverse_funding_8h_pct", 0.05))
    min_valid_score = int(gates_cfg.get("min_valid_confidence_score", 65))
    min_watchlist_score = int(gates_cfg.get("min_watchlist_confidence_score", 45))
    be_r = float(bt_cfg.get("breakeven_at_r", 0.95))
    be_lock_pct = float(bt_cfg.get("breakeven_lock_pct", 0.0015))

    meta = signal.metadata or {}
    direction = signal.direction
    tf = str(meta.get("timeframe", "1h"))
    entry_type = str(meta.get("entry_type", "market"))
    lev_class = str(meta.get("leverage_class", "swing_5x_15x"))
    is_experimental = bool(meta.get("experimental", False) or signal.strategy == "ultra_100x")
    is_mr = STRATEGY_FAMILY.get(signal.strategy) == "mean_reversion"

    entry = float(signal.entry_price)
    sl = float(signal.stop_loss)
    tp2 = float(signal.take_profit)
    risk = max(abs(entry - sl), 1e-12)
    sl_dist_dec = risk / max(entry, 1e-12)
    tp2_dist_dec = abs(tp2 - entry) / max(entry, 1e-12)

    # TP1 at breakeven trigger (0.95R partial take-profit + SL moved to BE lock)
    tp1_dist_dec = min(tp2_dist_dec * 0.65, sl_dist_dec * be_r)
    if direction == "long":
        tp1 = entry * (1.0 + tp1_dist_dec)
        be_lock = entry * (1.0 + be_lock_pct)
    else:
        tp1 = entry * (1.0 - tp1_dist_dec)
        be_lock = entry * (1.0 - be_lock_pct)

    # Actionable entry range around entry price
    band_half = 0.0015 if tf == "5m" else (0.0025 if tf == "15m" else 0.0035)
    entry_range = [round_price(entry * (1.0 - band_half)), round_price(entry * (1.0 + band_half))]

    # Market microstructure stats
    stats = symbol_stats or {}
    vol_24h = safe_float(stats.get("quote_volume_24h", meta.get("volume_24h_usd", 0.0)), 0.0)
    spread_pct = safe_float(stats.get("spread_pct", meta.get("spread_pct", 0.0)), 0.0)
    has_live_vol = vol_24h > 0.0
    has_live_spread = spread_pct > 0.0

    # Futures metrics & fee/slippage
    fut = futures_meta or meta.get("futures") or {}
    lev_obj = fut.get("leverage") or {}
    liq_obj = fut.get("liquidation") or {}
    fund_obj = fut.get("funding") or {}
    safe_lev = max(1, int(lev_obj.get("suggested", 5)))
    max_safe_lev = max(1, int(lev_obj.get("max_safe", safe_lev)))
    liq_price = safe_float(
        liq_obj.get("long_price") if direction == "long" else liq_obj.get("short_price"),
        0.0,
    )
    liq_buf_pct = safe_float(liq_obj.get("buffer_from_sl_pct"), 0.0)
    sl_before_liq = bool(liq_buf_pct > 0.0 and safe_lev <= max_safe_lev)
    fee_rt_pct = safe_float(fut.get("fee_round_trip_pct"), 0.06 if entry_type == "limit" else 0.09)
    slippage_pct = estimate_slippage_pct(spread_pct, vol_24h, entry_type=entry_type, timeframe=tf)
    total_cost_pct = round(fee_rt_pct + slippage_pct, 3)

    funding_8h_pct = safe_float(fund_obj.get("rate_8h_pct"), 0.0)
    funding_src = str(fund_obj.get("source", "estimated"))
    oi_usd = safe_float(fut.get("open_interest_usd"), 0.0)
    fut_calc = FuturesCalculator(config)
    eff_filters = dict(symbol_filters or {})
    if not eff_filters.get("min_notional") and fut.get("min_notional_usd"):
        eff_filters["min_notional"] = safe_float(fut.get("min_notional_usd"))
    if not eff_filters.get("step_size") and fut.get("step_size"):
        eff_filters["step_size"] = safe_float(fut.get("step_size"))
    if not eff_filters.get("tick_size") and fut.get("tick_size"):
        eff_filters["tick_size"] = safe_float(fut.get("tick_size"))

    min_notional_usd = fut_calc.get_min_notional(signal.symbol, eff_filters)
    step_size = safe_float(eff_filters.get("step_size"), 0.0)
    tick_size = safe_float(eff_filters.get("tick_size"), 0.0)
    mmr_dec = safe_float((fut.get("margin") or {}).get("maintenance_pct"), 0.5) / 100.0
    safe_lev_2x = calc_safe_leverage_2x_sl(sl_dist_dec, mmr_dec)

    # Risk % of Account Equity sizing (optional explicit check when account equity & risk % configured)
    fut_cfg = config.get("futures", {})
    eff_equity = safe_float(
        account_equity_usd if account_equity_usd is not None else fut_cfg.get("portfolio_value_usdt", 10.0),
        10.0,
    )
    eff_risk_pct = safe_float(
        risk_per_trade_pct if risk_per_trade_pct is not None else fut_cfg.get("risk_per_trade_pct", 0.02),
        0.02,
    )
    risk_sizing = fut_calc.calculate_risk_sizing(
        symbol=signal.symbol,
        entry_price=entry,
        sl_distance=sl_dist_dec,
        tp1_distance=tp1_dist_dec,
        tp2_distance=tp2_dist_dec,
        direction=direction,
        equity_usd=eff_equity,
        risk_pct=eff_risk_pct,
        leverage=safe_lev,
        fee_rt_pct=fee_rt_pct,
        slippage_pct=slippage_pct,
        symbol_filters={"min_notional": min_notional_usd, "step_size": step_size, "tick_size": tick_size},
    )

    # Gross and Net R:R (after fees + slippage)
    gross_rr = tp2_dist_dec / max(sl_dist_dec, 1e-6)
    cost_dec = total_cost_pct / 100.0
    net_reward_dec = max(0.0, tp2_dist_dec - cost_dec)
    net_risk_dec = sl_dist_dec + cost_dec
    net_rr = net_reward_dec / max(net_risk_dec, 1e-6)

    # Orderflow & reversal verification
    tbr_raw = meta.get("taker_buy_ratio")
    tbr = safe_float(tbr_raw) if tbr_raw is not None else None
    vol_ratio = safe_float(meta.get("volume_ratio"), 1.0)
    rev_confirmed, rev_evidence = has_confirmed_structural_reversal(
        direction=direction,
        full_ta=full_ta,
        taker_buy_ratio=tbr,
        volume_ratio=vol_ratio,
    )

    # =========================================================================
    # PILLAR 1: REGIME & MTF ALIGNMENT (0 - 24 pts) + COUNTER-TREND PENALTIES
    # =========================================================================
    reg = market_regime or {}
    btc_regime_str = str(reg.get("regime", "UNKNOWN")).upper()
    btc_24h = safe_float(reg.get("btc_24h_pct"), 0.0)
    btc_1d = str(reg.get("tf_1d", "neutral"))

    btc_bearish = ("BEAR" in btc_regime_str) or (btc_1d == "bearish" and btc_24h <= -1.2) or (btc_24h <= -2.5)
    btc_bullish = ("BULL" in btc_regime_str) or (btc_1d == "bullish" and btc_24h >= 1.5)
    opposes_btc = (direction == "long" and btc_bearish) or (direction == "short" and btc_bullish)
    aligned_btc = (direction == "long" and btc_bullish) or (direction == "short" and btc_bearish)

    mtf = mtf_eval or {}
    mtf_align = str(mtf.get("alignment", "neutral"))
    tf_4h = str(mtf.get("tf_4h", "neutral"))
    tf_1d = str(mtf.get("tf_1d", "neutral"))

    p1_regime = 12
    penalties: List[Dict] = []
    caps: List[Dict] = []

    if mtf_align == "aligned_all":
        p1_regime = 20
    elif mtf_align == "aligned_4h":
        p1_regime = 16
    elif mtf_align == "neutral":
        p1_regime = 11
    elif mtf_align == "counter_4h":
        p1_regime = 4
        penalties.append({"reason": f"Counter-trend vs 4H ({tf_4h})", "points": -8})
    elif mtf_align == "counter_trend":
        p1_regime = 0
        penalties.append({"reason": f"Counter-trend vs 4H ({tf_4h}) & 1D ({tf_1d})", "points": -14})

    if aligned_btc:
        p1_regime = min(24, p1_regime + 4)
    elif opposes_btc:
        pen = -6 if rev_confirmed else -12
        penalties.append({"reason": f"Opposes BTC regime ({btc_regime_str}, {btc_24h:+.1f}%)", "points": pen})
        p1_regime = max(0, p1_regime - 4)

    is_counter_regime_or_htf = opposes_btc or mtf_align in ("counter_4h", "counter_trend")
    severe_counter = (opposes_btc and mtf_align in ("counter_4h", "counter_trend")) or (mtf_align == "counter_trend")

    if severe_counter and not rev_confirmed:
        caps.append({"cap": 45, "reason": "Unconfirmed counter-trend against BTC regime / HTF"})
    elif is_counter_regime_or_htf and not rev_confirmed:
        caps.append({"cap": 58, "reason": "Counter-trend without confirmed structural reversal"})
    elif is_counter_regime_or_htf and rev_confirmed:
        caps.append({"cap": 68, "reason": "Counter-trend reversal cap (confirmed structure)"})

    # =========================================================================
    # PILLAR 2: BACKTEST STATISTICAL EDGE (0 - 24 pts) — Bayesian shrinkage
    # =========================================================================
    bt = bt_info or {}
    bt_trades = int(bt.get("total_trades", 0))
    bt_wr = safe_float(bt.get("win_rate"), 0.0)
    bt_nl = safe_float(bt.get("non_loss_rate"), bt_wr)
    bt_pf = safe_float(bt.get("profit_factor"), 0.0)
    bt_exp = safe_float(bt.get("expectancy"), 0.0)

    min_sample_req = min_bt_intraday if tf in ("5m", "15m") else min_bt_1h
    reliability = bt_trades / (bt_trades + 15.0) if bt_trades > 0 else 0.0

    # PF points (0-10)
    if bt_pf >= 1.8:
        pf_pts = 10.0
    elif bt_pf >= 1.5:
        pf_pts = 8.0
    elif bt_pf >= 1.3:
        pf_pts = 6.5
    elif bt_pf >= 1.2:
        pf_pts = 5.0
    elif bt_pf >= 1.05:
        pf_pts = 2.5
    else:
        pf_pts = 0.0

    # WR + Expectancy points (0-8)
    wr_pts = 0.0
    if bt_exp > 0:
        wr_pts += min(4.0, (bt_exp / 0.005) * 4.0)  # +0.5% avg exp = 4 pts
    if bt_wr >= 0.50:
        wr_pts += 4.0
    elif bt_wr >= 0.42:
        wr_pts += 3.0
    elif bt_wr >= 0.35:
        wr_pts += 2.0
    elif bt_nl >= 0.55:
        wr_pts += 1.5

    # Sample depth points (0-6)
    if bt_trades >= 40:
        samp_pts = 6.0
    elif bt_trades >= 25:
        samp_pts = 4.5
    elif bt_trades >= min_sample_req:
        samp_pts = 3.5
    elif bt_trades >= 8:
        samp_pts = 1.5
    else:
        samp_pts = 0.0

    p2_backtest = int(round((pf_pts + wr_pts) * (0.35 + 0.65 * reliability) + samp_pts))
    p2_backtest = max(0, min(24, p2_backtest))

    if bt_trades > 0 and (bt_exp <= 0.0 or bt_pf < 1.0):
        penalties.append({"reason": f"Negative backtest edge (PF {bt_pf:.2f}, Exp {bt_exp*100:+.2f}%)", "points": -15})
        caps.append({"cap": 35, "reason": "Negative historical backtest edge"})

    # =========================================================================
    # PILLAR 3: RISK/REWARD & NET PAYOFF (0 - 16 pts)
    # =========================================================================
    if net_rr >= 2.0:
        p3_rr = 16
    elif net_rr >= 1.75:
        p3_rr = 14
    elif net_rr >= 1.50:
        p3_rr = 11
    elif net_rr >= 1.35:
        p3_rr = 7
    elif net_rr >= 1.20:
        p3_rr = 4
    else:
        p3_rr = 0

    cost_share_tp2 = (cost_dec / max(tp2_dist_dec, 1e-6)) * 100.0
    if cost_share_tp2 > 15.0:
        p3_rr = max(0, p3_rr - 4)
        penalties.append({"reason": f"Fee+slippage eats {cost_share_tp2:.1f}% of TP2", "points": -4})

    # =========================================================================
    # PILLAR 4: LIQUIDATION SAFETY & SL BUFFER (0 - 14 pts)
    # =========================================================================
    min_liq_buf = 0.35 if lev_class in ("scalp_50x", "ultra_100x") else 1.0
    max_sl_margin_risk = 55.0 if lev_class in ("scalp_50x", "ultra_100x") else 35.0
    sl_margin_risk_pct = min(100.0, (sl_dist_dec + cost_dec) * safe_lev * 100.0) if sl_before_liq else 100.0

    if not sl_before_liq:
        p4_liq = 0
        penalties.append({"reason": "Liquidation occurs before Stop Loss", "points": -25})
        caps.append({"cap": 20, "reason": "Unsafe leverage (liq before SL)"})
    else:
        if liq_buf_pct >= 5.0:
            p4_liq = 10
        elif liq_buf_pct >= 2.0:
            p4_liq = 8
        elif liq_buf_pct >= min_liq_buf:
            p4_liq = 5
        else:
            p4_liq = 2

        if sl_margin_risk_pct <= 25.0:
            p4_liq += 4
        elif sl_margin_risk_pct <= 35.0:
            p4_liq += 2
        elif sl_margin_risk_pct > 50.0:
            p4_liq = max(0, p4_liq - 2)

    p4_liq = max(0, min(14, p4_liq))

    # =========================================================================
    # PILLAR 5: MARKET MICROSTRUCTURE — FUNDING, OI, VOLUME, SPREAD (0 - 12 pts)
    # =========================================================================
    p5_micro = 0
    # Volume (0-4)
    if not has_live_vol:
        p5_micro += 2  # Neutral when offline/synthetic
    elif vol_24h >= 50_000_000:
        p5_micro += 4
    elif vol_24h >= min_vol_usd:
        p5_micro += 3
    elif vol_24h >= 5_000_000:
        p5_micro += 1

    # Spread (0-3)
    if not has_live_spread:
        p5_micro += 2
    elif spread_pct <= 0.05:
        p5_micro += 3
    elif spread_pct <= 0.15:
        p5_micro += 2
    elif spread_pct <= max_spread_pct:
        p5_micro += 1

    # Funding crowding (0-3)
    adverse_funding_pct = funding_8h_pct if direction == "long" else -funding_8h_pct
    if adverse_funding_pct <= 0.01:
        p5_micro += 3
    elif adverse_funding_pct <= 0.03:
        p5_micro += 2
    elif adverse_funding_pct <= max_adverse_funding_pct:
        p5_micro += 1
    else:
        penalties.append({"reason": f"Crowded adverse funding ({funding_8h_pct:+.4f}%/8h)", "points": -8})

    # Open Interest (0-2)
    if oi_usd >= 10_000_000:
        p5_micro += 2
    elif oi_usd >= 2_000_000:
        p5_micro += 1

    p5_micro = max(0, min(12, p5_micro))

    # =========================================================================
    # PILLAR 6: ENTRY STRUCTURE, ORDERFLOW & INDEPENDENT CONFLUENCE (0 - 10 pts)
    # =========================================================================
    p6_struct = 0

    # Real Binance taker orderflow (0-3)
    if tbr is not None:
        if (direction == "long" and tbr >= 0.54) or (direction == "short" and tbr <= 0.46):
            p6_struct += 3
        elif (direction == "long" and tbr >= 0.50) or (direction == "short" and tbr <= 0.50):
            p6_struct += 1
        else:
            penalties.append({"reason": f"Orderflow opposes entry (taker buy {tbr*100:.0f}%)", "points": -6})

    # Full TA consensus & structural confirmation (0-4)
    ta_score = int((full_ta or {}).get("score", 50)) if full_ta else 50
    ta_rating = str((full_ta or {}).get("rating", "Neutral")) if full_ta else "Neutral"
    ta_strongly_opposes = (direction == "long" and ta_score <= 28) or (direction == "short" and ta_score >= 72)
    ta_aligned = (direction == "long" and ta_score >= 58) or (direction == "short" and ta_score <= 42)

    if ta_aligned:
        p6_struct += 4
    elif rev_confirmed:
        p6_struct += 3
    elif 42 < ta_score < 58:
        p6_struct += 2
    elif ta_strongly_opposes:
        pen = -4 if rev_confirmed else -10
        penalties.append({"reason": f"TA consensus strongly opposes ({ta_rating}, {ta_score}/100)", "points": pen})
        if not rev_confirmed:
            caps.append({"cap": 54, "reason": f"Unconfirmed entry against TA {ta_rating}"})

    # Independent strategy-family confluence (0-3)
    all_strats = sorted(set((agreeing_strategies or []) + [signal.strategy]))
    families: Set[str] = {STRATEGY_FAMILY.get(st, st) for st in all_strats}
    indep_count = len(families)
    if indep_count >= 2:
        p6_struct += 3
    elif len(all_strats) >= 2:
        # Same-family agreement (e.g. mean_reversion + smart_ta_confluence) = minor confirmation only
        p6_struct += 1

    p6_struct = max(0, min(10, p6_struct))

    # =========================================================================
    # HARD QUALITY GATES
    # =========================================================================
    failed_gates: List[Dict] = []
    passed_gates: List[str] = []

    def _gate(gid: str, ok: bool, detail: str, requirement: str, fatal: bool = False):
        if ok:
            passed_gates.append(gid)
        else:
            failed_gates.append({"gate": gid, "detail": detail, "requirement": requirement, "fatal": fatal})

    _gate(
        "rr_min",
        net_rr >= min_rr,
        f"Net R:R {net_rr:.2f}:1 < {min_rr:.2f}:1 (gross {gross_rr:.2f}:1, cost {total_cost_pct:.2f}%)",
        f"Net R:R >= {min_rr:.2f}:1 after fee+slippage",
        fatal=net_rr < 1.20,
    )
    _gate(
        "backtest_pf",
        bt_pf > min_pf and bt_exp > 0.0,
        f"Backtest PF {bt_pf:.2f} / Exp {bt_exp*100:+.2f}% (need PF > {min_pf:.2f} & Exp > 0)",
        f"Walk-forward PF > {min_pf:.2f} and positive expectancy",
        fatal=(bt_trades >= 5 and (bt_exp <= 0.0 or bt_pf < 1.0)),
    )
    _gate(
        "backtest_sample",
        bt_trades >= min_sample_req,
        f"Backtest sample {bt_trades} trades < minimum {min_sample_req}",
        f"At least {min_sample_req} walk-forward trades on this pair",
        fatal=False,
    )
    _gate(
        "liquidation_safety",
        sl_before_liq and liq_buf_pct >= min_liq_buf and sl_margin_risk_pct <= max_sl_margin_risk,
        f"SL/Liq unsafe (sl_before_liq={sl_before_liq}, buf={liq_buf_pct:.2f}%, SL margin risk={sl_margin_risk_pct:.0f}%)",
        f"SL before Liq with >= {min_liq_buf:.2f}% buffer and <= {max_sl_margin_risk:.0f}% SL margin risk",
        fatal=not sl_before_liq,
    )
    _gate(
        "regime_mtf_alignment",
        (not is_counter_regime_or_htf) or (rev_confirmed and not severe_counter) or (rev_confirmed and is_mr),
        (
            f"Counter-trend ({btc_regime_str} / 4H {tf_4h} / 1D {tf_1d}) without confirmed structural reversal"
            if not rev_confirmed
            else f"Severe counter-trend against {btc_regime_str} & HTF ({tf_4h}/{tf_1d})"
        ),
        "Align with BTC regime + 4H/1D trend, or confirm reversal (Wyckoff/Div/BOS/Candle + Taker Flow + Vol)",
        fatal=bool(severe_counter and not rev_confirmed),
    )
    _gate(
        "liquidity_spread",
        ((not has_live_vol) or vol_24h >= min_vol_usd) and ((not has_live_spread) or spread_pct <= max_spread_pct),
        f"Liquidity/spread below threshold (vol ${vol_24h/1e6:.1f}M, spread {spread_pct:.3f}%)",
        f"24h volume >= ${min_vol_usd/1e6:.0f}M and bid-ask spread <= {max_spread_pct:.2f}%",
        fatal=bool(has_live_vol and vol_24h < 5_000_000.0),
    )
    _gate(
        "funding_crowding",
        adverse_funding_pct <= max_adverse_funding_pct,
        f"Adverse 8h funding {funding_8h_pct:+.4f}% exceeds {max_adverse_funding_pct:.2f}% cap",
        f"Adverse funding <= {max_adverse_funding_pct:.2f}% / 8h",
        fatal=bool(adverse_funding_pct > 0.08),
    )
    _gate(
        "non_experimental",
        not is_experimental,
        "Experimental 100x strategy excluded from Valid Setup",
        "Use core validated strategies (5x-50x)",
        fatal=False,
    )
    # Risk % Equity min-notional & equity-margin gate:
    # - margin_required > equity -> fatal NO_TRADE
    # - notional < MIN_NOTIONAL -> NEVER auto-bump size/lev; downgrade VALID_SETUP -> WATCHLIST
    if risk_sizing["margin_exceeds_equity"]:
        _gate(
            "risk_min_notional",
            False,
            risk_sizing["reason"],
            f"Margin dibutuhkan (${risk_sizing['margin_required_usd']:.2f}) harus <= equity (${eff_equity:.2f})",
            fatal=True,
        )
    elif risk_sizing["below_min_notional"]:
        _gate(
            "risk_min_notional",
            False,
            risk_sizing["reason"],
            f"Notional >= ${risk_sizing.get('effective_min_notional_usd', min_notional_usd):.2f} (atau equity >= ${risk_sizing['min_equity_for_risk_usd']:.2f} pada risk {eff_risk_pct*100:.1f}%)",
            fatal=False,
        )
    else:
        passed_gates.append("risk_min_notional")

    # =========================================================================
    # FINAL CALIBRATED SCORE (0-100) & SETUP STATUS VERDICT
    # =========================================================================
    raw_subtotal = p1_regime + p2_backtest + p3_rr + p4_liq + p5_micro + p6_struct
    total_penalty = sum(p["points"] for p in penalties)
    score = max(0, min(100, raw_subtotal + total_penalty))

    if failed_gates:
        caps.append({"cap": 59, "reason": f"{len(failed_gates)} quality gate(s) not met"})

    applied_cap = None
    if caps:
        min_cap_obj = min(caps, key=lambda c: c["cap"])
        if score > min_cap_obj["cap"]:
            score = min_cap_obj["cap"]
            applied_cap = min_cap_obj

    any_fatal = any(g["fatal"] for g in failed_gates)
    if len(failed_gates) == 0 and score >= min_valid_score:
        setup_status = "VALID_SETUP"
    elif (not any_fatal) and len(failed_gates) <= 2 and score >= min_watchlist_score and sl_before_liq and net_rr >= 1.2:
        setup_status = "WATCHLIST"
    else:
        setup_status = "NO_TRADE"

    grade = "A" if score >= 80 else "B" if score >= 65 else "C" if score >= 50 else "D"

    # =========================================================================
    # COMPLETE EXECUTABLE TRADE PLAN + CANCEL CONDITIONS + MARGIN SIZING TABLE
    # =========================================================================
    margin_sizing = build_margin_sizing_table(
        symbol=signal.symbol,
        entry_price=entry,
        sl_dist_dec=sl_dist_dec,
        tp1_dist_dec=tp1_dist_dec,
        tp2_dist_dec=tp2_dist_dec,
        safe_leverage=safe_lev,
        sl_before_liq=sl_before_liq,
        min_notional_usd=min_notional_usd,
        fee_rt_pct=fee_rt_pct,
        slippage_pct=slippage_pct,
        step_size=step_size,
        account_equity_usd=eff_equity,
    )

    exp_cfg = (config.get("history") or {}).get("pending_expiry_hours") or {}
    expiry_hours = safe_float(exp_cfg.get(tf), 2.0 if tf == "5m" else (6.0 if tf == "15m" else 24.0))
    sl_verb = "below" if direction == "long" else "above"
    tp1_verb = "above" if direction == "long" else "below"
    cancel_conditions = [
        f"Invalidation: {tf} candle closes {sl_verb} SL {round_price(sl)} ({sl_dist_dec*100:.2f}% risk).",
        f"Cancel unfilled entry (CANCELLED_TP_BEFORE_FILL) if price reaches TP1 {round_price(tp1)} ({tp1_verb} zone) before filling.",
        f"Cancel unfilled entry (CANCELLED_SL_BEFORE_FILL) if price hits SL {round_price(sl)} before filling.",
        f"Expire unfilled setup (EXPIRED_NO_FILL) if entry zone {entry_range[0]}–{entry_range[1]} is not filled within {expiry_hours:g}h.",
        f"BE rule: move SL to BE lock {round_price(be_lock)} ONLY on the next candle after a {tf} candle closes past TP1 {round_price(tp1)}.",
        f"Abort if BTC dumps >2.0% in 1h (for LONG) / pumps >2.0% (for SHORT) or adverse funding > {max_adverse_funding_pct:.2f}%/8h.",
    ]

    invalidation_text = (
        f"Setup invalidated if price breaks {sl_verb} {round_price(sl)} "
        f"(-{sl_dist_dec*100:.2f}% spot, {sl_margin_risk_pct:.1f}% margin risk at {safe_lev}x; Est. Liq (Isolated) {round_price(liq_price)})."
    )

    trade_plan = {
        "verdict": setup_status,
        "pair": signal.symbol,
        "side": direction.upper(),
        "timeframe": tf,
        "strategy": signal.strategy,
        "strategy_family": STRATEGY_FAMILY.get(signal.strategy, signal.strategy),
        "leverage_class": lev_class,
        "entry_type": entry_type,
        "entry_price": round_price(entry),
        "entry_range": entry_range,
        "stop_loss": round_price(sl),
        "invalidation": invalidation_text,
        "tp1": round_price(tp1),
        "tp1_pct": round(tp1_dist_dec * 100.0, 2),
        "tp1_action": f"TP1 (partial 40–50%, BE after candle close past {round_price(tp1)} -> lock {round_price(be_lock)})",
        "be_lock_price": round_price(be_lock),
        "tp2": round_price(tp2),
        "tp2_pct": round(tp2_dist_dec * 100.0, 2),
        "gross_rr": round(gross_rr, 2),
        "net_rr": round(net_rr, 2),
        "safe_leverage": int(safe_lev),
        "safe_leverage_2x_sl": int(safe_lev_2x),
        "max_safe_leverage": int(max_safe_lev),
        "liq_price": round_price(liq_price),
        "est_liq_isolated": round_price(liq_price),
        "margin_mode": "ISOLATED",
        "liq_buffer_pct": round(liq_buf_pct, 2),
        "sl_before_liq": sl_before_liq,
        "fee_round_trip_pct": round(fee_rt_pct, 3),
        "slippage_est_pct": round(slippage_pct, 3),
        "total_cost_pct": total_cost_pct,
        "spread_pct": round(spread_pct, 4),
        "volume_24h_usd": round(vol_24h, 2),
        "open_interest_usd": round(oi_usd, 2),
        "funding_8h_pct": round(funding_8h_pct, 4),
        "funding_source": funding_src,
        "taker_buy_ratio": round(tbr, 3) if tbr is not None else None,
        "exchange_filters": {
            "min_notional_usd": round(min_notional_usd, 2),
            "step_size": step_size,
            "tick_size": tick_size,
        },
        "risk_sizing": risk_sizing,
        "reasons": list(meta.get("reasons") or []),
        "reversal_confirmed": rev_confirmed,
        "reversal_evidence": rev_evidence,
        "margin_sizing": margin_sizing,
        "cancel_conditions": cancel_conditions,
        "failed_gates": failed_gates,
        "passed_gates": passed_gates,
    }

    confidence_breakdown = {
        "score": int(score),
        "grade": grade,
        "raw_subtotal": int(raw_subtotal),
        "total_penalty": int(total_penalty),
        "applied_cap": applied_cap,
        "independent_confluence": int(indep_count),
        "same_family_count": len(all_strats),
        "pillars": {
            "regime_mtf": {"score": int(p1_regime), "max": 24},
            "backtest_edge": {"score": int(p2_backtest), "max": 24},
            "risk_reward": {"score": int(p3_rr), "max": 16},
            "liquidation_safety": {"score": int(p4_liq), "max": 14},
            "microstructure": {"score": int(p5_micro), "max": 12},
            "structure_flow": {"score": int(p6_struct), "max": 10},
        },
        "penalties": penalties,
    }

    return {
        "setup_status": setup_status,
        "confidence_score": int(score),
        "confidence": round(score / 100.0, 3),
        "confidence_grade": grade,
        "confidence_breakdown": confidence_breakdown,
        "trade_plan": trade_plan,
        "failed_gates": failed_gates,
        "passed_gates": passed_gates,
        "independent_confluence": int(indep_count),
        "net_rr": round(net_rr, 2),
        "slippage_est_pct": slippage_pct,
        "spread_pct": round(spread_pct, 4),
    }
