"""Walk-Forward Backtest Engine (1h, 15m & 5m + Close-Confirmed BE + SL-First Intrabar + Time-Stop)"""

from datetime import datetime, timezone
import math
from typing import Dict, List, Optional, Tuple

import pandas as pd
from loguru import logger

from src.backtest.metrics import (
    calculate_metrics,
    calculate_trade_pnl,
    calculate_trade_return,
    simulate_leveraged_performance,
)
from src.strategies.base import BaseStrategy, round_price


DEFAULT_TIME_STOPS_HOURS = {
    "mean_reversion_1h": 8.0,
    "mean_reversion_15m": 4.0,
    "scalp_5m": 1.5,
}


def _to_utc_ts(ts) -> Optional[pd.Timestamp]:
    if ts is None:
        return None
    try:
        t = pd.Timestamp(ts)
        if pd.isna(t):
            return None
        if t.tzinfo is None:
            return t.tz_localize(timezone.utc)
        return t.tz_convert(timezone.utc)
    except Exception:
        return None


def _elapsed_hours(start_ts, end_ts) -> float:
    t0 = _to_utc_ts(start_ts)
    t1 = _to_utc_ts(end_ts)
    if t0 is None or t1 is None:
        return 0.0
    return max(0.0, (t1 - t0).total_seconds() / 3600.0)


class WalkForwardBacktest:
    def __init__(self, config: dict):
        self.config = config["backtest"]
        self.wf_config = self.config["walk_forward"]
        self.metrics_config = self.config["metrics"]

        self.train_window = self.wf_config["train_window_days"]
        self.test_window = self.wf_config["test_window_days"]
        self.step = self.wf_config["step_days"]
        self.min_train_samples = self.wf_config["min_train_samples"]
        self.fee_pct = self.config.get("fee_round_trip_pct", 0.0008)
        self.notional_usd = self.config.get("trade_notional_usd", 1000.0)
        self.sim_leverages = self.config.get("simulate_leverages", [5, 10, 20, 50])
        # Move SL to breakeven (+0.15% to cover fees) ONLY starting on the next bar after a candle CLOSES past TP1
        self.breakeven_at_r = float(self.config.get("breakeven_at_r", 0.9))
        self.breakeven_lock_pct = float(self.config.get("breakeven_lock_pct", 0.0015))
        ts_cfg = self.config.get("time_stops_hours") or {}
        self.time_stops_hours = {**DEFAULT_TIME_STOPS_HOURS, **{k: float(v) for k, v in ts_cfg.items() if v is not None}}

        self.min_trades = self.metrics_config["min_trades"]
        self.max_dd = self.metrics_config["max_drawdown"]
        self.min_sharpe = self.metrics_config["min_sharpe"]
        self.min_wr = self.metrics_config["min_win_rate"]
        self.min_pf = self.metrics_config["min_profit_factor"]
        self.min_expectancy = self.metrics_config["min_expectancy"]

    def _resolve_time_stop_hours(self, strategy_name: str, timeframe: str) -> Optional[float]:
        sname = str(strategy_name or "")
        tf = str(timeframe or "1h")
        if sname in ("mean_reversion", "mean_reversion_scalp", "smart_ta_confluence"):
            if tf == "1h":
                return float(self.time_stops_hours.get("mean_reversion_1h", 8.0))
            if tf == "15m":
                return float(self.time_stops_hours.get("mean_reversion_15m", 4.0))
        if tf == "5m" and (sname in ("scalp_50x", "ultra_100x", "mean_reversion_scalp") or "scalp" in sname):
            return float(self.time_stops_hours.get("scalp_5m", 1.5))
        return None

    def run(
        self,
        strategy: BaseStrategy,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str = "1h",
    ) -> Optional[Dict]:
        """Run walk-forward backtest on 1h, 15m, or 5m OHLCV data, including leveraged liquidation sim."""
        if timeframe == "5m":
            bars_per_day = 288
            train_window = 1 * bars_per_day
            test_window = 1 * bars_per_day
            step = 1 * bars_per_day
        elif timeframe == "15m":
            bars_per_day = 96
            train_window = 2 * bars_per_day
            test_window = 2 * bars_per_day
            step = 2 * bars_per_day
        else:
            bars_per_day = 24
            train_window = self.train_window * bars_per_day
            test_window = self.test_window * bars_per_day
            step = self.step * bars_per_day

        if len(df) < train_window + test_window + 50:
            logger.debug(f"{symbol} ({timeframe}): Insufficient data ({len(df)} bars) for walk-forward")
            return None

        df_ind = strategy.calculate_indicators(df)

        all_trades: List[Dict] = []
        window_results: List[Dict] = []

        for i in range(0, len(df_ind) - train_window - test_window + 1, step):
            train_end = i + train_window
            test_end = train_end + test_window

            if test_end > len(df_ind):
                break

            if train_end - i < self.min_train_samples:
                continue

            test_trades = self._simulate_trades(
                strategy, df_ind, train_end, test_end, symbol, timeframe=timeframe
            )

            if test_trades:
                all_trades.extend(test_trades)
                window_metrics = calculate_metrics(pd.DataFrame(test_trades))
                window_results.append(
                    {
                        "window_start": df_ind.index[train_end].isoformat(),
                        "window_end": df_ind.index[test_end - 1].isoformat(),
                        **window_metrics,
                    }
                )

        if not all_trades:
            return None

        trades_df = pd.DataFrame(all_trades)
        overall_metrics = calculate_metrics(trades_df)
        passes = self._passes_filters(overall_metrics)
        leverage_sim = simulate_leveraged_performance(
            all_trades,
            leverages=self.sim_leverages,
            fee_pct=self.fee_pct,
        )

        return {
            "strategy": strategy.name,
            "symbol": symbol,
            "timeframe": timeframe,
            "overall": overall_metrics,
            "leverage_sim": leverage_sim,
            "windows": window_results,
            "trades": all_trades[-50:],
            "passes_filters": bool(passes),
        }

    def _simulate_trades(
        self,
        strategy: BaseStrategy,
        df_ind: pd.DataFrame,
        start_idx: int,
        end_idx: int,
        symbol: str,
        timeframe: str = "1h",
    ) -> List[Dict]:
        """Simulate trades over df_ind[start_idx:end_idx] with SL-first intrabar, close-confirmed BE & time-stop."""
        trades: List[Dict] = []
        direction: Optional[str] = None
        entry_price = 0.0
        entry_time = None
        stop_loss_pct = 0.05
        take_profit_pct = 0.10
        max_adverse_dec = 0.0
        breakeven_armed = False
        time_stop_h = self._resolve_time_stop_hours(strategy.name, timeframe)

        for idx in range(start_idx + 1, end_idx):
            current = df_ind.iloc[idx]
            if not (
                math.isfinite(float(current["high"]))
                and math.isfinite(float(current["low"]))
                and math.isfinite(float(current["close"]))
                and float(current["close"]) > 0
            ):
                continue

            if direction is not None:
                adverse = self._bar_adverse_excursion(direction, entry_price, current)
                if adverse > max_adverse_dec:
                    max_adverse_dec = adverse

                # Conservative intrabar rule: check exit against stop active at start of bar (SL evaluated BEFORE TP)
                active_sl_pct = -self.breakeven_lock_pct if breakeven_armed else stop_loss_pct
                exit_price, exit_reason = self._check_exit(
                    direction, entry_price, current, active_sl_pct, take_profit_pct, breakeven_armed
                )

                if exit_price is not None:
                    gross_ret = (
                        (exit_price - entry_price) / entry_price
                        if direction == "long"
                        else (entry_price - exit_price) / entry_price
                    )
                    ret_dec = calculate_trade_return(
                        entry_price, exit_price, direction, fee_pct=self.fee_pct
                    )
                    pnl = calculate_trade_pnl(
                        entry_price,
                        exit_price,
                        direction,
                        notional_usd=self.notional_usd,
                        fee_pct=self.fee_pct,
                    )
                    effective_mae = (
                        min(max_adverse_dec, stop_loss_pct)
                        if exit_reason == "stop_loss"
                        else max_adverse_dec
                    )
                    trades.append(
                        {
                            "symbol": symbol,
                            "strategy": strategy.name,
                            "direction": direction,
                            "entry_time": entry_time.isoformat(),
                            "exit_time": current.name.isoformat(),
                            "entry_price": round_price(entry_price),
                            "exit_price": round_price(exit_price),
                            "pnl": round(pnl, 2),
                            "gross_return_dec": round(gross_ret, 6),
                            "return_dec": round(ret_dec, 6),
                            "return_pct": round(ret_dec * 100, 2),
                            "mae_dec": round(effective_mae, 6),
                            "exit_reason": exit_reason,
                        }
                    )
                    direction = None
                    max_adverse_dec = 0.0
                    breakeven_armed = False
                    continue

                # Close-confirmed TP1/BE rule: arm BE for NEXT bar ONLY after a setup-TF candle CLOSES past TP1
                # (never on intrabar high/low wick touch).
                if not breakeven_armed and self.breakeven_at_r > 0:
                    be_trigger = min(take_profit_pct * 0.95, stop_loss_pct * self.breakeven_at_r)
                    bar_close = float(current["close"])
                    if direction == "long" and bar_close > entry_price * (1.0 + be_trigger):
                        breakeven_armed = True
                    elif direction == "short" and bar_close < entry_price * (1.0 - be_trigger):
                        breakeven_armed = True

                # Time-stop for mean_reversion / scalp if TP1 still not reached within configured window
                if (
                    time_stop_h is not None
                    and not breakeven_armed
                    and _elapsed_hours(entry_time, current.name) >= time_stop_h
                ):
                    exit_price = float(current["close"])
                    gross_ret = (
                        (exit_price - entry_price) / entry_price
                        if direction == "long"
                        else (entry_price - exit_price) / entry_price
                    )
                    ret_dec = calculate_trade_return(
                        entry_price, exit_price, direction, fee_pct=self.fee_pct
                    )
                    pnl = calculate_trade_pnl(
                        entry_price,
                        exit_price,
                        direction,
                        notional_usd=self.notional_usd,
                        fee_pct=self.fee_pct,
                    )
                    trades.append(
                        {
                            "symbol": symbol,
                            "strategy": strategy.name,
                            "direction": direction,
                            "entry_time": entry_time.isoformat(),
                            "exit_time": current.name.isoformat(),
                            "entry_price": round_price(entry_price),
                            "exit_price": round_price(exit_price),
                            "pnl": round(pnl, 2),
                            "gross_return_dec": round(gross_ret, 6),
                            "return_dec": round(ret_dec, 6),
                            "return_pct": round(ret_dec * 100, 2),
                            "mae_dec": round(max_adverse_dec, 6),
                            "exit_reason": "TIME_EXIT",
                        }
                    )
                    direction = None
                    max_adverse_dec = 0.0
                    breakeven_armed = False
                    continue

            window_slice = df_ind.iloc[: idx + 1]
            signal = strategy.generate_signal(window_slice, symbol, precomputed=True)

            if signal and direction is None and signal.entry_price > 0:
                direction = signal.direction
                entry_price = float(signal.entry_price)
                entry_time = signal.timestamp
                stop_loss_pct = abs(signal.stop_loss - entry_price) / entry_price
                take_profit_pct = abs(signal.take_profit - entry_price) / entry_price
                max_adverse_dec = 0.0
                breakeven_armed = False

        if direction is not None:
            last = df_ind.iloc[end_idx - 1]
            exit_price = float(last["close"])
            gross_ret = (
                (exit_price - entry_price) / entry_price
                if direction == "long"
                else (entry_price - exit_price) / entry_price
            )
            ret_dec = calculate_trade_return(
                entry_price, exit_price, direction, fee_pct=self.fee_pct
            )
            pnl = calculate_trade_pnl(
                entry_price,
                exit_price,
                direction,
                notional_usd=self.notional_usd,
                fee_pct=self.fee_pct,
            )
            trades.append(
                {
                    "symbol": symbol,
                    "strategy": strategy.name,
                    "direction": direction,
                    "entry_time": entry_time.isoformat(),
                    "exit_time": last.name.isoformat(),
                    "entry_price": round_price(entry_price),
                    "exit_price": round_price(exit_price),
                    "pnl": round(pnl, 2),
                    "gross_return_dec": round(gross_ret, 6),
                    "return_dec": round(ret_dec, 6),
                    "return_pct": round(ret_dec * 100, 2),
                    "mae_dec": round(max_adverse_dec, 6),
                    "exit_reason": "end_of_window",
                }
            )

        return trades

    @staticmethod
    def _bar_adverse_excursion(direction: str, entry: float, current: pd.Series) -> float:
        if entry <= 0:
            return 0.0
        if direction == "long":
            return max(0.0, (entry - float(current["low"])) / entry)
        return max(0.0, (float(current["high"]) - entry) / entry)

    def _check_exit(
        self,
        direction: str,
        entry: float,
        current: pd.Series,
        sl_pct: float,
        tp_pct: float,
        is_breakeven: bool = False,
    ) -> Tuple[Optional[float], str]:
        # Conservative worst-case intrabar rule: when a single candle touches both SL and TP,
        # SL is always evaluated first and assumed hit before TP.
        high = float(current["high"])
        low = float(current["low"])
        stop_label = "breakeven" if is_breakeven else "stop_loss"

        if direction == "long":
            stop_price = entry * (1.0 - sl_pct)
            target_price = entry * (1.0 + tp_pct)
            if low <= stop_price:
                return stop_price, stop_label
            if high >= target_price:
                return target_price, "take_profit"
        else:
            stop_price = entry * (1.0 + sl_pct)
            target_price = entry * (1.0 - tp_pct)
            if high >= stop_price:
                return stop_price, stop_label
            if low <= target_price:
                return target_price, "take_profit"

        return None, ""

    def _passes_filters(self, metrics: dict) -> bool:
        checks = [
            metrics["total_trades"] >= self.min_trades,
            metrics["max_drawdown"] >= -self.max_dd,
            metrics["sharpe_ratio"] >= self.min_sharpe,
            metrics["win_rate"] >= self.min_wr,
            metrics["profit_factor"] >= self.min_pf,
            metrics["expectancy"] >= self.min_expectancy,
        ]
        return all(checks)


def run_symbol_backtest(
    strategy: BaseStrategy,
    df: pd.DataFrame,
    symbol: str,
    config: dict,
    timeframe: str = "1h",
) -> Optional[Dict]:
    """Convenience function"""
    backtest = WalkForwardBacktest(config)
    return backtest.run(strategy, df, symbol, timeframe=timeframe)
