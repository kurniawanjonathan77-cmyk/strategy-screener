"""Walk-Forward Backtest Engine (Fixed Long/Short Exits, Normalized PnL, Fast Precomputed Indicators)"""

from typing import Dict, List, Optional, Tuple

import pandas as pd
from loguru import logger

from src.backtest.metrics import calculate_metrics, calculate_trade_pnl, calculate_trade_return
from src.strategies.base import BaseStrategy, round_price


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

        self.min_trades = self.metrics_config["min_trades"]
        self.max_dd = self.metrics_config["max_drawdown"]
        self.min_sharpe = self.metrics_config["min_sharpe"]
        self.min_wr = self.metrics_config["min_win_rate"]
        self.min_pf = self.metrics_config["min_profit_factor"]
        self.min_expectancy = self.metrics_config["min_expectancy"]

    def run(self, strategy: BaseStrategy, df: pd.DataFrame, symbol: str) -> Optional[Dict]:
        """Run walk-forward backtest on hourly OHLCV data."""
        bars_per_day = 24
        train_window = self.train_window * bars_per_day
        test_window = self.test_window * bars_per_day
        step = self.step * bars_per_day

        if len(df) < train_window + test_window + 50:
            logger.debug(f"{symbol}: Insufficient data ({len(df)} bars) for walk-forward")
            return None

        # Compute all causal indicators ONCE for the whole series (major speedup, zero lookahead)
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

            test_trades = self._simulate_trades(strategy, df_ind, train_end, test_end, symbol)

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

        return {
            "strategy": strategy.name,
            "symbol": symbol,
            "overall": overall_metrics,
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
    ) -> List[Dict]:
        """Simulate trades over df_ind[start_idx:end_idx] without lookahead bias."""
        trades: List[Dict] = []
        direction: Optional[str] = None
        entry_price = 0.0
        entry_time = None
        stop_loss_pct = 0.05
        take_profit_pct = 0.10

        for idx in range(start_idx + 1, end_idx):
            current = df_ind.iloc[idx]

            # Check exit conditions first
            if direction is not None:
                exit_price, exit_reason = self._check_exit(
                    direction, entry_price, current, stop_loss_pct, take_profit_pct
                )
                if exit_price is not None:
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
                            "return_dec": round(ret_dec, 6),
                            "return_pct": round(ret_dec * 100, 2),
                            "exit_reason": exit_reason,
                        }
                    )
                    direction = None
                    continue

            # Generate new signal using precomputed causal indicators up to idx
            window_slice = df_ind.iloc[: idx + 1]
            signal = strategy.generate_signal(window_slice, symbol, precomputed=True)

            if signal and direction is None and signal.entry_price > 0:
                direction = signal.direction
                entry_price = float(signal.entry_price)
                entry_time = signal.timestamp
                stop_loss_pct = abs(signal.stop_loss - entry_price) / entry_price
                take_profit_pct = abs(signal.take_profit - entry_price) / entry_price

        # Close any open position at end of test window
        if direction is not None:
            last = df_ind.iloc[end_idx - 1]
            exit_price = float(last["close"])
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
                    "return_dec": round(ret_dec, 6),
                    "return_pct": round(ret_dec * 100, 2),
                    "exit_reason": "end_of_window",
                }
            )

        return trades

    def _check_exit(
        self,
        direction: str,
        entry: float,
        current: pd.Series,
        sl_pct: float,
        tp_pct: float,
    ) -> Tuple[Optional[float], str]:
        """Check stop loss / take profit for long or short positions (conservative: SL checked first)."""
        high = float(current["high"])
        low = float(current["low"])

        if direction == "long":
            stop_price = entry * (1.0 - sl_pct)
            target_price = entry * (1.0 + tp_pct)

            if low <= stop_price:
                return stop_price, "stop_loss"
            if high >= target_price:
                return target_price, "take_profit"
        else:  # short
            stop_price = entry * (1.0 + sl_pct)
            target_price = entry * (1.0 - tp_pct)

            if high >= stop_price:
                return stop_price, "stop_loss"
            if low <= target_price:
                return target_price, "take_profit"

        return None, ""

    def _passes_filters(self, metrics: dict) -> bool:
        """Check if strategy passes minimum walk-forward criteria."""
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
    strategy: BaseStrategy, df: pd.DataFrame, symbol: str, config: dict
) -> Optional[Dict]:
    """Convenience function"""
    backtest = WalkForwardBacktest(config)
    return backtest.run(strategy, df, symbol)
