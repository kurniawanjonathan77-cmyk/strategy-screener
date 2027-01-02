"""Backtest Metrics Calculation (Spot Normalized % Returns + High-Leverage Liquidation Simulator)"""

import math
from typing import Dict, List

import numpy as np
import pandas as pd


def calculate_metrics(trades: pd.DataFrame, initial_capital: float = 10000.0) -> dict:
    """Calculate comprehensive backtest metrics using normalized trade returns."""
    if trades.empty:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "total_return": 0.0,
            "time_exits": 0,
            "equity_curve": [],
        }

    total_trades = len(trades)
    ret_col = "return_dec" if "return_dec" in trades.columns else "pnl"
    is_time_exit = (
        trades["exit_reason"].astype(str).str.upper().eq("TIME_EXIT")
        if "exit_reason" in trades.columns
        else pd.Series(False, index=trades.index)
    )
    # Honest metrics: tiny breakeven locks (<= +0.25%) and TIME_EXIT are NOT counted as full TP wins
    be_thresh = 0.0025 if ret_col == "return_dec" else 2.5
    real_wins = trades[(trades[ret_col] > be_thresh) & (~is_time_exit)]
    breakevens = trades[(trades[ret_col] >= -0.001) & (trades[ret_col] <= be_thresh) & (~is_time_exit)]
    pos_trades = trades[trades[ret_col] > 0]
    losses = trades[trades[ret_col] < 0]

    win_rate = len(real_wins) / total_trades if total_trades > 0 else 0.0
    non_loss_rate = (len(real_wins) + len(breakevens)) / total_trades if total_trades > 0 else 0.0
    avg_win = float(pos_trades[ret_col].mean()) if len(pos_trades) > 0 else 0.0
    avg_loss = float(losses[ret_col].mean()) if len(losses) > 0 else 0.0

    gross_profit = float(pos_trades[ret_col].sum()) if len(pos_trades) > 0 else 0.0
    gross_loss = abs(float(losses[ret_col].sum())) if len(losses) > 0 else 0.0
    if gross_loss > 1e-12:
        profit_factor = min(gross_profit / gross_loss, 99.99)
    elif gross_profit > 0:
        profit_factor = 10.0
    else:
        profit_factor = 0.0

    expectancy = float(trades[ret_col].mean()) if total_trades > 0 else 0.0

    equity = float(initial_capital)
    equity_curve = [equity]
    if "pnl" in trades.columns:
        for pnl in trades["pnl"]:
            equity += float(pnl)
            equity_curve.append(max(1.0, equity))
    else:
        for r in trades[ret_col]:
            equity *= 1.0 + float(r)
            equity_curve.append(max(1.0, equity))

    equity_series = pd.Series(equity_curve)
    returns = equity_series.pct_change().dropna()

    if len(returns) > 1 and returns.std() > 1e-12:
        sharpe_ratio = float(returns.mean() / returns.std() * np.sqrt(252))
        if not math.isfinite(sharpe_ratio):
            sharpe_ratio = 0.0
    else:
        sharpe_ratio = 0.0

    running_max = equity_series.expanding().max()
    drawdown = (equity_series - running_max) / running_max.replace(0, np.nan)
    max_drawdown = float(drawdown.min()) if not drawdown.empty and math.isfinite(drawdown.min()) else 0.0

    total_return = (equity - initial_capital) / initial_capital

    return {
        "total_trades": int(total_trades),
        "win_rate": round(float(win_rate), 4),
        "non_loss_rate": round(float(non_loss_rate), 4),
        "avg_win": round(float(avg_win), 4),
        "avg_loss": round(float(avg_loss), 4),
        "profit_factor": round(float(profit_factor), 2),
        "expectancy": round(float(expectancy), 4),
        "sharpe_ratio": round(float(sharpe_ratio), 2),
        "max_drawdown": round(float(max_drawdown), 4),
        "total_return": round(float(total_return), 4),
        "time_exits": int(is_time_exit.sum()),
        "equity_curve": [round(float(v), 2) for v in equity_curve[-100:]],
    }


def simulate_leveraged_performance(
    trades: List[Dict],
    leverages: List[int] = None,
    margin_alloc_pct: float = 0.05,
    fee_pct: float = 0.0008,
    mmr: float = 0.005,
) -> Dict[str, Dict]:
    """
    Simulate isolated-margin leveraged performance across leverage tiers (e.g. 5x, 10x, 20x, 50x),
    checking intra-trade max adverse excursion (MAE) against the exact liquidation threshold.
    """
    leverages = leverages or [5, 10, 20, 50]
    results: Dict[str, Dict] = {}

    if not trades:
        return results

    for lev in leverages:
        liq_threshold = max(0.001, (1.0 / lev) - mmr)
        equity = 10000.0
        peak_equity = equity
        max_dd = 0.0
        wins = 0
        liquidations = 0
        roes: List[float] = []

        for t in trades:
            mae = float(t.get("mae_dec", 0.0))
            gross_ret = float(t.get("gross_return_dec", t.get("return_dec", 0.0)))

            if mae >= liq_threshold:
                # Liquidated before SL/TP — entire isolated margin for this trade is lost (-100% ROE)
                liquidations += 1
                roe = -1.0
            else:
                roe = max(-1.0, (gross_ret - fee_pct) * lev)
                if roe > 0:
                    wins += 1

            roes.append(roe)
            margin = equity * margin_alloc_pct
            equity = max(0.0, equity + margin * roe)
            if equity > peak_equity:
                peak_equity = equity
            if peak_equity > 0:
                dd = (equity - peak_equity) / peak_equity
                if dd < max_dd:
                    max_dd = dd

        n = len(trades)
        total_ret = (equity - 10000.0) / 10000.0
        avg_roe = float(np.mean(roes)) if roes else 0.0

        results[f"{lev}x"] = {
            "leverage": int(lev),
            "total_trades": int(n),
            "win_rate": round(wins / n, 4) if n else 0.0,
            "liquidations": int(liquidations),
            "liq_rate": round(liquidations / n, 4) if n else 0.0,
            "avg_roe_pct": round(avg_roe * 100.0, 2),
            "total_return_pct": round(total_ret * 100.0, 2),
            "max_drawdown_pct": round(max_dd * 100.0, 2),
            "survived": bool(equity > 1000.0),
        }

    return results


def calculate_trade_return(
    entry: float,
    exit_price: float,
    direction: str,
    fee_pct: float = 0.0008,
) -> float:
    """Calculate net decimal return for a single trade (including round-trip fee/slippage)."""
    if entry <= 0:
        return 0.0
    if direction == "long":
        gross_ret = (exit_price - entry) / entry
    else:
        gross_ret = (entry - exit_price) / entry
    return gross_ret - fee_pct


def calculate_trade_pnl(
    entry: float,
    exit_price: float,
    direction: str,
    notional_usd: float = 1000.0,
    fee_pct: float = 0.0008,
) -> float:
    """Calculate net USD PnL for a fixed-notional trade."""
    return calculate_trade_return(entry, exit_price, direction, fee_pct=fee_pct) * notional_usd
