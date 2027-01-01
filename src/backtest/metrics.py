"""Backtest Metrics Calculation (Normalized % Returns)"""

import math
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
            "equity_curve": [],
        }

    total_trades = len(trades)
    # Use percentage return per trade so metrics are comparable across BTC ($90k) and BONK ($0.00002)
    ret_col = "return_dec" if "return_dec" in trades.columns else "pnl"
    wins = trades[trades[ret_col] > 0]
    losses = trades[trades[ret_col] < 0]

    win_rate = len(wins) / total_trades if total_trades > 0 else 0.0
    avg_win = float(wins[ret_col].mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses[ret_col].mean()) if len(losses) > 0 else 0.0

    gross_profit = float(wins[ret_col].sum()) if len(wins) > 0 else 0.0
    gross_loss = abs(float(losses[ret_col].sum())) if len(losses) > 0 else 0.0
    if gross_loss > 1e-12:
        profit_factor = min(gross_profit / gross_loss, 99.99)
    elif gross_profit > 0:
        profit_factor = 10.0
    else:
        profit_factor = 0.0

    # Expectancy = expected decimal return per trade (e.g. 0.015 = +1.5% per trade)
    expectancy = (win_rate * avg_win) + ((1.0 - win_rate) * avg_loss)

    # Equity curve with fixed 10% capital allocation per trade (or direct pnl)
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
        "avg_win": round(float(avg_win), 4),
        "avg_loss": round(float(avg_loss), 4),
        "profit_factor": round(float(profit_factor), 2),
        "expectancy": round(float(expectancy), 4),
        "sharpe_ratio": round(float(sharpe_ratio), 2),
        "max_drawdown": round(float(max_drawdown), 4),
        "total_return": round(float(total_return), 4),
        "equity_curve": [round(float(v), 2) for v in equity_curve[-100:]],
    }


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
