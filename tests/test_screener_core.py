"""Core unit tests for Strategy Screener bug fixes and features."""

import json
import re
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.alerts.notifier import AlertNotifier
from src.analysis.full_ta import summarize_full_ta
from src.analysis.scoring import evaluate_and_calibrate_signal
from src.backtest.engine import WalkForwardBacktest
from src.backtest.metrics import (
    calculate_metrics,
    calculate_trade_pnl,
    calculate_trade_return,
    simulate_leveraged_performance,
)
from src.dashboard.generate import generate_dashboard
from src.data.binance import BinanceClient
from src.data.cache import safe_json_dumps, sanitize_for_json
from src.history.tracker import LiveHistoryTracker, compute_paper_equity
from src.strategies import (
    BreakoutStrategy,
    HighLevSniperStrategy,
    MeanReversionScalpStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    Scalp50xStrategy,
    SmartTAConfluenceStrategy,
    TrendFollowingStrategy,
    Ultra100xStrategy,
    VolatilityStrategy,
    VolumeBreakoutStrategy,
)
from src.strategies.base import BaseStrategy, Signal, round_price
from src.strategies.futures import FuturesCalculator, add_futures_to_signal, calc_safe_leverage_2x_sl, floor_to_step
from src.strategies.mtf import analyze_mtf, classify_market_regime, evaluate_mtf_alignment


def make_synthetic_ohlcv(bars: int = 600, base_price: float = 100.0, trend: float = 0.0005) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-01-01", periods=bars, freq="1h", tz="UTC")
    noise = rng.normal(trend, 0.015, size=bars)
    close = base_price * np.exp(np.cumsum(noise))
    open_ = np.roll(close, 1)
    open_[0] = base_price
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.012, size=bars))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.012, size=bars))
    volume = rng.uniform(500.0, 5000.0, size=bars)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def make_test_config() -> dict:
    return {
        "strategies": {
            "mean_reversion": {"enabled": True, "weight": 1.0, "min_score": 0.5, "params": {}},
            "momentum": {"enabled": True, "weight": 1.0, "min_score": 0.5, "params": {}},
            "breakout": {"enabled": True, "weight": 0.8, "min_score": 0.5, "params": {}},
            "volatility": {"enabled": True, "weight": 0.7, "min_score": 0.5, "params": {}},
            "trend_following": {"enabled": True, "weight": 1.0, "min_score": 0.5, "params": {}},
            "volume_breakout": {"enabled": True, "weight": 0.9, "min_score": 0.5, "params": {}},
            "mean_reversion_scalp": {"enabled": True, "weight": 0.6, "min_score": 0.5, "params": {}},
            "high_lev_sniper": {"enabled": True, "weight": 1.1, "min_score": 0.5, "params": {}},
            "smart_ta_confluence": {"enabled": True, "weight": 1.2, "min_score": 0.55, "params": {}},
        },
        "backtest": {
            "fee_round_trip_pct": 0.0008,
            "trade_notional_usd": 1000.0,
            "walk_forward": {
                "train_window_days": 5,
                "test_window_days": 5,
                "step_days": 5,
                "min_train_samples": 20,
            },
            "metrics": {
                "min_trades": 1,
                "max_drawdown": 0.50,
                "min_sharpe": -10.0,
                "min_win_rate": 0.0,
                "min_profit_factor": 0.0,
                "min_expectancy": -1.0,
            },
        },
        "futures": {
            "enabled": True,
            "default_leverage": 1,
            "max_leverage": 5,
            "margin_mode": "isolated",
            "liq_buffer_pct": 0.10,
            "position_size_pct": 0.02,
            "portfolio_value_usdt": 1000.0,
            "funding_rates": {"BTCUSDT": 0.0001, "default": 0.0002},
        },
        "output": {
            "dashboard": {
                "title": "Test Dashboard",
                "repo_url": "https://github.com/test/repo",
                "update_interval_min": 30,
                "show_futures": True,
            }
        },
        "alerts": {
            "enabled": True,
            "min_confidence": 0.70,
            "max_signals_per_run": 3,
        },
    }


class TestCoreFixes(unittest.TestCase):
    def test_json_sanitization_handles_numpy_bool_and_nan(self):
        payload = {
            "np_bool": np.bool_(True),
            "np_int": np.int64(42),
            "np_float": np.float64(3.14),
            "nan_val": float("nan"),
            "inf_val": float("inf"),
            "nested": [{"flag": np.bool_(False), "ts": pd.Timestamp("2026-01-01T00:00:00Z")}],
        }
        encoded = safe_json_dumps(payload)
        decoded = json.loads(encoded)
        self.assertIs(decoded["np_bool"], True)
        self.assertEqual(decoded["np_int"], 42)
        self.assertIsNone(decoded["nan_val"])
        self.assertIsNone(decoded["inf_val"])
        self.assertIs(decoded["nested"][0]["flag"], False)

    def test_backtest_check_exit_long_vs_short(self):
        bt = WalkForwardBacktest(make_test_config())
        # Long hits TP at 110
        row_up = pd.Series({"high": 112.0, "low": 99.0, "close": 111.0})
        price, reason = bt._check_exit("long", 100.0, row_up, 0.05, 0.10)
        self.assertAlmostEqual(price, 110.0)
        self.assertEqual(reason, "take_profit")

        # Long hits SL at 95
        row_down = pd.Series({"high": 101.0, "low": 94.0, "close": 95.0})
        price, reason = bt._check_exit("long", 100.0, row_down, 0.05, 0.10)
        self.assertAlmostEqual(price, 95.0)
        self.assertEqual(reason, "stop_loss")

        # Short hits TP at 90
        row_short_tp = pd.Series({"high": 101.0, "low": 89.0, "close": 90.0})
        price, reason = bt._check_exit("short", 100.0, row_short_tp, 0.05, 0.10)
        self.assertAlmostEqual(price, 90.0)
        self.assertEqual(reason, "take_profit")

    def test_normalized_pnl_for_low_price_memecoin(self):
        # BONK-like price $0.00002 -> +10% move
        ret = calculate_trade_return(0.00002, 0.000022, "long", fee_pct=0.0008)
        pnl = calculate_trade_pnl(0.00002, 0.000022, "long", notional_usd=1000.0, fee_pct=0.0008)
        self.assertGreater(ret, 0.09)
        self.assertGreater(pnl, 90.0)
        self.assertEqual(round_price(0.00002123), 0.00002123)

    def test_futures_calculator_config_and_short_roe(self):
        cfg = make_test_config()
        calc = FuturesCalculator(cfg)
        self.assertEqual(calc.max_leverage, 5)

        m_short = calc.calculate(
            entry_price=100.0,
            stop_loss=105.0,
            take_profit=90.0,
            direction="short",
            symbol="SOLUSDT",
            portfolio_value=1000.0,
            position_size_pct=0.02,
            current_funding_rate=0.0001,
            open_interest_usd=25_000_000.0,
            funding_source="live:hyperliquid",
        )
        # TP ROE must be positive, SL ROE negative even for short
        self.assertGreater(m_short.roe_at_tp, 0)
        self.assertLess(m_short.roe_at_sl, 0)
        # Margin required should NOT be multiplied by entry_price
        self.assertAlmostEqual(m_short.margin_required_usdt, 20.0, places=2)
        self.assertEqual(m_short.open_interest_usd, 25_000_000.0)
        self.assertEqual(m_short.funding_source, "live:hyperliquid")

    def test_all_strategies_and_dashboard_generation(self):
        cfg = make_test_config()
        df = make_synthetic_ohlcv(bars=600, base_price=0.000025, trend=0.001)
        strategy_classes = [
            MeanReversionStrategy,
            MomentumStrategy,
            BreakoutStrategy,
            VolatilityStrategy,
            TrendFollowingStrategy,
            VolumeBreakoutStrategy,
            MeanReversionScalpStrategy,
        ]
        bt_engine = WalkForwardBacktest(cfg)
        backtests = []
        for cls in strategy_classes:
            strat = cls(cfg)
            df_ind = strat.calculate_indicators(df)
            sig = strat.generate_signal(df_ind, "BONKUSDT", precomputed=True)
            if sig is not None:
                # Must serialize cleanly even with numpy booleans
                json.loads(safe_json_dumps(sig.to_dict()))
            res = bt_engine.run(strat, df, "BONKUSDT")
            if res:
                backtests.append(res)

        mtf = analyze_mtf(df)
        self.assertIn(mtf["tf_4h"], {"bullish", "bearish", "neutral"})
        eval_mtf = evaluate_mtf_alignment("long", "momentum", mtf)
        self.assertIn("alignment", eval_mtf)

        regime = classify_market_regime(df)
        self.assertIn("regime", regime)

        sample_sig = Signal(
            symbol="BONKUSDT",
            strategy="breakout",
            direction="long",
            entry_price=0.000025,
            stop_loss=0.00002375,
            take_profit=0.00002875,
            confidence=0.78,
            risk_reward=3.0,
            timestamp=datetime.now(timezone.utc),
            metadata={
                "breakout_up": np.bool_(True),
                "reasons": ["Donchian upper breakout + volume surge"],
                "mtf": eval_mtf,
                "confluence": {"count": 2, "strategies": ["breakout", "momentum"], "is_confluent": True},
            },
        )
        sig_dict = add_futures_to_signal(sample_sig.to_dict(), cfg, portfolio_value=1000.0)
        sample_sig.metadata.update(sig_dict["metadata"])

        with tempfile.TemporaryDirectory() as tmpdir:
            generate_dashboard(
                signals=[sample_sig],
                backtests=backtests,
                config=cfg,
                output_dir=tmpdir,
                market_regime=regime,
                discovered_count=50,
                live_futures_count=120,
            )
            out = Path(tmpdir)
            self.assertTrue((out / "index.html").exists())
            self.assertTrue((out / "signals.json").exists())
            self.assertTrue((out / "performance.json").exists())
            # Verify valid JSON
            sigs_json = json.loads((out / "signals.json").read_text(encoding="utf-8"))
            self.assertEqual(len(sigs_json["signals"]), 1)

    def test_alert_selection_deduplicates(self):
        cfg = make_test_config()
        notifier = AlertNotifier(cfg)
        now = datetime.now(timezone.utc)
        s1 = Signal("BTCUSDT", "breakout", "long", 90000, 86000, 99000, 0.82, 2.25, now, {"confluence": {"count": 2}})
        s2 = Signal("BTCUSDT", "momentum", "long", 90000, 85000, 100000, 0.76, 2.0, now, {"confluence": {"count": 2}})
        s3 = Signal("ETHUSDT", "volatility", "short", 3000, 3120, 2700, 0.55, 2.5, now, {"confluence": {"count": 1}})
        selected = notifier.select_alert_signals([s1, s2, s3])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].symbol, "BTCUSDT")

    def test_high_lev_sniper_and_tier_liquidation_safety(self):
        cfg = make_test_config()
        cfg["futures"]["max_leverage"] = 25
        cfg["futures"]["sniper_max_leverage"] = 50
        calc = FuturesCalculator(cfg)

        # Tight 0.8% SL sniper setup -> 5x/10x/20x/50x should have SL before liq, 100x should REKT before SL
        m = calc.calculate(
            entry_price=100.0,
            stop_loss=99.2,
            take_profit=102.0,
            direction="long",
            symbol="BTCUSDT",
            portfolio_value=1000.0,
            sniper_mode=True,
        )
        self.assertGreaterEqual(m.max_safe_leverage, 50)
        tier_map = {t.leverage: t for t in m.tiers}
        self.assertTrue(tier_map[20].sl_before_liq)
        self.assertTrue(tier_map[50].sl_before_liq)
        self.assertFalse(tier_map[100].sl_before_liq)
        self.assertEqual(tier_map[100].status, "REKT_BEFORE_SL")

        # Leveraged backtest liquidation simulator checks MAE against (1/L - mmr)
        trades = [
            {"gross_return_dec": 0.02, "return_dec": 0.0192, "mae_dec": 0.005},   # safe at 50x
            {"gross_return_dec": -0.03, "return_dec": -0.0308, "mae_dec": 0.03},  # liq at 50x (1.5%), safe at 10x (9.5%)
        ]
        sim = simulate_leveraged_performance(trades, leverages=[5, 10, 50])
        self.assertEqual(sim["5x"]["liquidations"], 0)
        self.assertEqual(sim["10x"]["liquidations"], 0)
        self.assertEqual(sim["50x"]["liquidations"], 1)

        # 15m HighLevSniperStrategy walk-forward runs cleanly
        df_15m = make_synthetic_ohlcv(bars=700, base_price=50000.0, trend=0.0003)
        df_15m.index = pd.date_range("2026-01-01", periods=700, freq="15min", tz="UTC")
        sniper = HighLevSniperStrategy(cfg)
        bt_engine = WalkForwardBacktest(cfg)
        res = bt_engine.run(sniper, df_15m, "BTCUSDT", timeframe="15m")
        if res is not None:
            self.assertIn("50x", res["leverage_sim"])
            json.loads(safe_json_dumps(res))

    def test_micro_capital_under_10_plan(self):
        cfg = make_test_config()
        cfg["futures"]["micro_budget_usd"] = 10.0
        calc = FuturesCalculator(cfg)

        # Altcoin ($5 min notional) with 3% SL -> easily enterable under $10 safely
        alt_plan = calc.calculate_micro_plan(
            symbol="DOGEUSDT",
            sl_distance=0.03,
            tp_distance=0.045,
            max_safe_leverage=25,
            suggested_leverage=10,
        )
        self.assertTrue(alt_plan["eligible_under_10"])
        self.assertLessEqual(alt_plan["min_margin_usd"], 2.0)
        self.assertGreater(alt_plan["net_tp_usd"], 0)

        # BTC ($100 min notional) with wide 5% SL (max safe 16x -> min margin ~$6.3)
        btc_wide = calc.calculate_micro_plan(
            symbol="BTCUSDT",
            sl_distance=0.08,
            tp_distance=0.12,
            max_safe_leverage=8,
            suggested_leverage=4,
        )
        # 100 / 8 = $12.5 > $10 -> honestly flagged as NOT eligible under $10!
        self.assertFalse(btc_wide["eligible_under_10"])
        self.assertGreater(btc_wide["min_margin_usd"], 10.0)

        # SL risk on recommended micro plan must stay disciplined (<= ~35% of margin, NOT ~100%)
        self.assertLessEqual(alt_plan["sl_margin_risk_pct"], 36.0)

    def test_full_ta_engine_and_smart_confluence_strategy(self):
        cfg = make_test_config()
        df = make_synthetic_ohlcv(bars=300, base_price=50.0, trend=0.001)
        summary = summarize_full_ta(df)
        self.assertIn("score", summary)
        self.assertIn("rating", summary)
        self.assertIn("ichimoku", summary["indicators"])
        self.assertIn("supertrend", summary["indicators"])
        self.assertIn("poc", summary["volume_profile"])
        self.assertIn("fib_618", summary["fibonacci"])
        self.assertIn("structure", summary["structure"])
        # Must serialize cleanly to strict JSON
        json.loads(safe_json_dumps(summary))

        strat = SmartTAConfluenceStrategy(cfg)
        df_ind = strat.calculate_indicators(df)
        sig = strat.generate_signal(df_ind, "SOLUSDT", precomputed=True)
        if sig is not None:
            self.assertGreaterEqual(sig.risk_reward, 1.5)
            json.loads(safe_json_dumps(sig.to_dict()))

    def test_leverage_native_50x_and_100x_strategies(self):
        cfg = make_test_config()
        cfg["backtest"]["simulate_leverages"] = [5, 10, 20, 50, 100]

        # Build calm 5m uptrend series (low ATR ~0.25% per 5m bar, realistic for BTC/ETH majors)
        rng = np.random.default_rng(7)
        bars = 800
        idx = pd.date_range("2026-01-01", periods=bars, freq="5min", tz="UTC")
        noise = rng.normal(0.00012, 0.0022, size=bars)
        close = 90000.0 * np.exp(np.cumsum(noise))
        open_ = np.roll(close, 1)
        open_[0] = 90000.0
        high = np.maximum(open_, close) * (1 + rng.uniform(0.0004, 0.0018, size=bars))
        low = np.minimum(open_, close) * (1 - rng.uniform(0.0004, 0.0018, size=bars))
        vol = rng.uniform(500.0, 2500.0, size=bars)
        df_5m = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

        # 50x Scalp Strategy must keep SL <= 0.95% and strictly before 50x liquidation
        s50 = Scalp50xStrategy(cfg)
        bt_engine = WalkForwardBacktest(cfg)
        res50 = bt_engine.run(s50, df_5m, "BTCUSDT", timeframe="5m")
        if res50 is not None:
            self.assertIn("50x", res50["leverage_sim"])
            self.assertIn("100x", res50["leverage_sim"])
            json.loads(safe_json_dumps(res50))

        # 100x Limit Precision Strategy live scan emits a LIMIT order zone with SL <= 0.38% (safe at 100x!)
        s100 = Ultra100xStrategy(cfg)
        sig100 = s100.generate_signal(df_5m, "BTCUSDT", live_scan=True)
        if sig100 is not None:
            sl_pct = abs(sig100.entry_price - sig100.stop_loss) / sig100.entry_price
            self.assertLessEqual(sl_pct, 0.0039)
            self.assertEqual(sig100.metadata["leverage_class"], "ultra_100x")
            self.assertEqual(sig100.metadata["entry_type"], "limit")
            enriched = add_futures_to_signal(sig100.to_dict(), cfg, portfolio_value=10.0)
            fut = enriched["metadata"]["futures"]
            self.assertGreaterEqual(fut["leverage"]["max_safe"], 100)
            tier100 = next(t for t in fut["tiers"] if t["leverage"] == 100)
            self.assertTrue(tier100["sl_before_liq"])
            self.assertEqual(fut["fee_round_trip_pct"], 0.06)

        # Verify FuturesCalculator keeps 50x-native SL safe at 50x while flagging 1h wide SL as REKT at 50x
        calc = FuturesCalculator(cfg)
        m50 = calc.calculate(100.0, 99.25, 101.65, "long", "SOLUSDT", 10.0, leverage_class="scalp_50x")
        t50 = {t.leverage: t for t in m50.tiers}[50]
        self.assertTrue(t50.sl_before_liq)
        m100 = calc.calculate(100.0, 99.65, 100.84, "long", "BTCUSDT", 10.0, leverage_class="ultra_100x")
        t100 = {t.leverage: t for t in m100.tiers}[100]
        self.assertTrue(t100.sl_before_liq)
        self.assertGreaterEqual(m100.suggested_leverage, 90)

    def test_live_history_grading_and_10_dollar_compounding_equity(self):
        cfg = make_test_config()
        cfg["backtest"]["breakeven_at_r"] = 0.95
        cfg["history"] = {
            "enabled": True,
            "schema_version": 3,
            "local_path": "/tmp/test_hist.json",
            "remote_url": "",
            "max_records": 500,
            "max_concurrent_open": 4,
            "max_same_direction": 2,
            "min_volume_24h_usd": 15_000_000.0,
            "exclude_experimental": True,
            "paper_start_balance_usd": 10.0,
            "paper_margin_fraction": 0.20,
        }
        tracker = LiveHistoryTracker(cfg)
        t0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)

        # 1) Market LONG with live price inside entry_range -> instant OPEN, hits TP -> WIN
        sig_win = Signal(
            symbol="ETHUSDT", strategy="scalp_50x", direction="long",
            entry_price=100.0, stop_loss=99.2, take_profit=101.6,
            confidence=0.82, risk_reward=2.0, timestamp=t0,
            metadata={
                "timeframe": "5m", "leverage_class": "scalp_50x", "entry_type": "market",
                "current_market_price": 100.0, "spread_pct": 0.02,
                "volume_24h_usd": 450_000_000.0, "taker_buy_ratio": 0.61,
                "futures": {"leverage": {"suggested": 50}, "margin": {"maintenance_pct": 0.5}, "fee_round_trip_pct": 0.09},
            },
        )
        # 2) Duplicate ETHUSDT must be blocked (max 1 active trade per symbol)
        sig_dup = Signal(
            symbol="ETHUSDT", strategy="scalp_50x", direction="long",
            entry_price=100.1, stop_loss=99.3, take_profit=101.7,
            confidence=0.70, risk_reward=2.0, timestamp=t0,
            metadata={"timeframe": "5m", "leverage_class": "scalp_50x", "entry_type": "market", "futures": {"leverage": {"suggested": 50}}},
        )
        # 3) Market LONG inside zone that CLOSES above 0.95R (TP1=100.95) on bar 1 then retraces to entry on bar 2 -> BE
        sig_be = Signal(
            symbol="SOLUSDT", strategy="smart_ta_confluence", direction="long",
            entry_price=100.0, stop_loss=99.0, take_profit=102.0,
            confidence=0.80, risk_reward=2.0, timestamp=t0,
            metadata={
                "timeframe": "1h", "leverage_class": "swing_5x_15x", "entry_type": "market",
                "current_market_price": 100.0, "spread_pct": 0.02,
                "volume_24h_usd": 220_000_000.0, "taker_buy_ratio": 0.55,
                "futures": {"leverage": {"suggested": 10}, "margin": {"maintenance_pct": 0.5}, "fee_round_trip_pct": 0.09},
            },
        )
        # 4) 3rd LONG must be blocked by max_same_direction=2!
        sig_third_long = Signal(
            symbol="AVAXUSDT", strategy="mean_reversion", direction="long",
            entry_price=50.0, stop_loss=49.0, take_profit=52.0,
            confidence=0.75, risk_reward=2.0, timestamp=t0,
            metadata={"timeframe": "1h", "leverage_class": "swing_5x_15x", "entry_type": "market", "volume_24h_usd": 50_000_000.0, "futures": {"leverage": {"suggested": 10}}},
        )
        # 5) Illiquid low-cap SHORT (<$15M vol) must be blocked by min_volume_24h_usd!
        sig_illiquid = Signal(
            symbol="MONUSDT", strategy="mean_reversion", direction="short",
            entry_price=0.01, stop_loss=0.0103, take_profit=0.0095,
            confidence=0.84, risk_reward=1.7, timestamp=t0,
            metadata={"timeframe": "1h", "leverage_class": "swing_5x_15x", "entry_type": "market", "volume_24h_usd": 3_200_000.0, "futures": {"leverage": {"suggested": 8}}},
        )
        # 6) Experimental 100x limit must be excluded from automated $10 paper journal!
        sig_100x = Signal(
            symbol="XRPUSDT", strategy="ultra_100x", direction="short",
            entry_price=2.0, stop_loss=2.006, take_profit=1.988,
            confidence=0.88, risk_reward=2.0, timestamp=t0,
            metadata={"timeframe": "5m", "leverage_class": "ultra_100x", "entry_type": "limit", "experimental": True, "volume_24h_usd": 300_000_000.0, "futures": {"leverage": {"suggested": 100}}},
        )
        # 7) Non-experimental Limit SHORT (50x scalp pullback) that never gets touched past 2h 5m expiry -> EXPIRED_NO_FILL
        sig_exp = Signal(
            symbol="BTCUSDT", strategy="scalp_50x", direction="short",
            entry_price=101.0, stop_loss=101.7, take_profit=99.7,
            confidence=0.85, risk_reward=1.85, timestamp=t0,
            metadata={
                "timeframe": "5m", "leverage_class": "scalp_50x", "entry_type": "limit",
                "volume_24h_usd": 1_200_000_000.0, "taker_buy_ratio": 0.41,
                "futures": {"leverage": {"suggested": 50}, "margin": {"maintenance_pct": 0.5}, "fee_round_trip_pct": 0.06},
            },
        )

        records, added = tracker.record_new_signals(
            [], [sig_win, sig_dup, sig_be, sig_third_long, sig_illiquid, sig_100x, sig_exp], now=t0,
            market_regime={"regime": "BULLISH", "btc_price": 90000.0, "btc_24h_pct": 1.5},
        )
        self.assertEqual(added, 3)  # duplicate, 3rd long, illiquid MON, and experimental 100x all blocked!
        syms = {r["symbol"] for r in records}
        self.assertNotIn("AVAXUSDT", syms)
        self.assertNotIn("MONUSDT", syms)
        self.assertNotIn("XRPUSDT", syms)
        self.assertIn("analysis", records[0])
        self.assertEqual(records[0]["analysis"]["btc_regime"], "BULLISH")
        self.assertIsNotNone(records[0]["analysis"]["taker_buy_ratio"])

        idx_5m = pd.date_range("2027-01-01 10:05", periods=4, freq="5min", tz="UTC")
        df_eth = pd.DataFrame(
            {"open": [100.0, 100.5, 101.0, 101.5], "high": [100.6, 101.8, 101.9, 102.0], "low": [99.8, 100.4, 100.9, 101.2], "close": [100.5, 101.6, 101.7, 101.8], "volume": [100]*4},
            index=idx_5m,
        )
        idx_1h = pd.date_range("2027-01-01 11:00", periods=3, freq="1h", tz="UTC")
        df_sol = pd.DataFrame(
            # Bar 1 CLOSES at 101.10 (> TP1=100.95) to arm BE for bar 2; Bar 2 retraces to 99.8 hitting BE lock (100.15)
            {"open": [100.0, 101.1, 100.0], "high": [101.20, 101.1, 100.2], "low": [99.6, 99.8, 99.9], "close": [101.10, 99.9, 100.0], "volume": [100]*3},
            index=idx_1h,
        )
        df_btc = pd.DataFrame(
            # Stays between 100.4 and 100.8 -> never touches short limit 101.0 and never breaches TP1 (100.335)
            {"open": [100.6]*4, "high": [100.8]*4, "low": [100.4]*4, "close": [100.6]*4, "volume": [100]*4},
            index=idx_5m,
        )

        # Grade at t0 + 3h so BTC 5m limit (2h expiry) expires cleanly as EXPIRED_NO_FILL
        graded = tracker.grade_records(
            records,
            market_data_1h={"SOLUSDT": df_sol},
            market_data_15m={},
            market_data_5m={"ETHUSDT": df_eth, "BTCUSDT": df_btc},
            now=datetime(2027, 1, 1, 13, 0, tzinfo=timezone.utc),
        )
        by_sym = {r["symbol"]: r for r in graded}
        self.assertEqual(by_sym["ETHUSDT"]["status"], "WIN")
        self.assertTrue(by_sym["ETHUSDT"]["outcome_summary"])
        self.assertGreater(by_sym["ETHUSDT"]["max_favorable_pct"], 0)
        self.assertEqual(by_sym["SOLUSDT"]["status"], "BE")
        self.assertGreaterEqual(by_sym["SOLUSDT"]["max_favorable_r"], 0.95)
        self.assertEqual(by_sym["BTCUSDT"]["status"], "EXPIRED_NO_FILL")

        paper = compute_paper_equity(graded, start_balance=10.0, margin_fraction=0.20)
        self.assertEqual(paper["wins"], 1)
        self.assertEqual(paper["breakevens"], 1)
        self.assertEqual(paper["expired_count"], 1)
        self.assertGreater(paper["current_balance_usd"], 11.0)
        self.assertEqual(paper["non_loss_rate_pct"], 100.0)
        self.assertGreaterEqual(len(paper["equity_curve"]), 3)

    def test_ena_counter_trend_strong_sell_cannot_score_high_or_pass_valid(self):
        """Regression guard: exact ENAUSDT counter-trend Strong Sell case must NEVER score 91% or pass VALID_SETUP."""
        cfg = make_test_config()
        cfg["futures"]["max_leverage"] = 25
        cfg["futures"]["max_sl_margin_risk_pct"] = 0.25
        cfg["screening"] = {
            "gates": {
                "min_rr": 1.50,
                "min_profit_factor": 1.20,
                "min_backtest_trades_1h": 15,
                "min_volume_24h_usd": 15_000_000.0,
                "max_spread_pct": 0.25,
                "max_adverse_funding_8h_pct": 0.05,
                "min_valid_confidence_score": 65,
                "min_watchlist_confidence_score": 45,
            }
        }
        t0 = datetime(2027, 1, 2, 10, 52, tzinfo=timezone.utc)
        ena_sig = Signal(
            symbol="ENAUSDT",
            strategy="mean_reversion",
            direction="long",
            entry_price=0.1134,
            stop_loss=0.108326,
            take_profit=0.121385,
            confidence=0.82,
            risk_reward=1.57,
            timestamp=t0,
            metadata={"timeframe": "1h", "reasons": ["RSI reversal (2->10)", "BB lower bounce (pct=0.12)", "Z-score snap (-1.54)"]},
        )
        enriched = add_futures_to_signal(
            ena_sig.to_dict(), cfg, portfolio_value=10.0,
            live_funding_rate=0.000025, open_interest_usd=34_014_108.46, funding_source="live:hyperliquid"
        )
        ena_sig.metadata.update(enriched["metadata"])

        res = evaluate_and_calibrate_signal(
            signal=ena_sig,
            config=cfg,
            market_regime={"regime": "RISK-OFF (BEAR)", "btc_price": 47164.96, "btc_24h_pct": -4.87, "tf_4h": "bearish", "tf_1d": "bearish"},
            mtf_eval={"tf_4h": "bearish", "tf_1d": "neutral", "alignment": "counter_4h"},
            full_ta={"score": 18, "rating": "Strong Sell", "structure": {"wyckoff": "none", "divergence": "none", "bos": "none", "candle_pattern": "none"}},
            bt_info={"win_rate": 0.3871, "non_loss_rate": 0.56, "profit_factor": 1.40, "expectancy": 0.0048, "total_trades": 31},
            futures_meta=ena_sig.metadata["futures"],
            symbol_stats={"quote_volume_24h": 44_145_316.95, "spread_pct": 0.08},
            agreeing_strategies=["mean_reversion", "smart_ta_confluence"],
        )

        # Must be heavily penalized, capped <= 45, and rejected as NO_TRADE!
        self.assertLessEqual(res["confidence_score"], 45)
        self.assertEqual(res["setup_status"], "NO_TRADE")
        self.assertEqual(res["independent_confluence"], 1)  # Correlated MR pair NOT double-counted
        self.assertIn("regime_mtf_alignment", [g["gate"] for g in res["failed_gates"]])

        # Tracker must NOT admit NO_TRADE signals into $10 paper journal
        ena_sig.confidence = res["confidence"]
        ena_sig.metadata["setup_status"] = res["setup_status"]
        tracker = LiveHistoryTracker(cfg)
        recs, added = tracker.record_new_signals([], [ena_sig], now=t0)
        self.assertEqual(added, 0)
        self.assertEqual(len(recs), 0)

    def test_valid_setup_watchlist_and_bad_signal_sanity_gates(self):
        """Sanity checks: high confidence ONLY when all gates pass; Watchlist vs NO_TRADE separation."""
        cfg = make_test_config()
        cfg["futures"]["max_leverage"] = 25
        cfg["futures"]["max_sl_margin_risk_pct"] = 0.25
        cfg["screening"] = {"gates": {"min_rr": 1.50, "min_profit_factor": 1.20, "min_backtest_trades_1h": 15, "min_valid_confidence_score": 65}}
        t0 = datetime(2027, 1, 2, 12, 0, tzinfo=timezone.utc)

        # 1) Clean aligned VALID_SETUP with full evidence
        good_sig = Signal(
            symbol="SOLUSDT", strategy="high_lev_sniper", direction="long",
            entry_price=150.0, stop_loss=147.9, take_profit=153.9,
            confidence=0.70, risk_reward=1.86, timestamp=t0,
            metadata={"timeframe": "15m", "sniper_mode": True, "leverage_class": "sniper_20x_35x", "taker_buy_ratio": 0.62, "volume_ratio": 1.6, "reasons": ["15m impulse z=+1.8", "Taker buy 62%"]},
        )
        good_sig.metadata.update(add_futures_to_signal(
            good_sig.to_dict(), cfg, portfolio_value=10.0,
            live_funding_rate=0.00008, open_interest_usd=210_000_000.0, funding_source="live:hyperliquid"
        )["metadata"])

        valid_res = evaluate_and_calibrate_signal(
            signal=good_sig, config=cfg,
            market_regime={"regime": "RISK-ON (BULL)", "btc_price": 95000.0, "btc_24h_pct": 2.4, "tf_4h": "bullish", "tf_1d": "bullish"},
            mtf_eval={"tf_4h": "bullish", "tf_1d": "bullish", "alignment": "aligned_all"},
            full_ta={"score": 76, "rating": "Strong Buy", "structure": {"wyckoff": "none", "divergence": "none", "bos": "bullish_bos", "candle_pattern": "bullish_engulfing"}},
            bt_info={"win_rate": 0.48, "non_loss_rate": 0.66, "profit_factor": 1.68, "expectancy": 0.0052, "total_trades": 28},
            futures_meta=good_sig.metadata["futures"],
            symbol_stats={"quote_volume_24h": 420_000_000.0, "spread_pct": 0.02},
            agreeing_strategies=["high_lev_sniper", "mean_reversion"],
        )
        self.assertEqual(valid_res["setup_status"], "VALID_SETUP")
        self.assertGreaterEqual(valid_res["confidence_score"], 78)
        self.assertEqual(valid_res["failed_gates"], [])
        plan = valid_res["trade_plan"]
        self.assertEqual([r["margin_usd"] for r in plan["margin_sizing"]], [2.0, 5.0, 10.0, 50.0])
        self.assertLess(plan["stop_loss"], plan["entry_price"])
        self.assertLess(plan["entry_price"], plan["tp1"])
        self.assertLess(plan["tp1"], plan["tp2"])
        self.assertGreaterEqual(len(plan["cancel_conditions"]), 3)

        # 2) Same strong setup but insufficient backtest sample (8 trades < 12) -> WATCHLIST (capped <= 59)
        watch_res = evaluate_and_calibrate_signal(
            signal=good_sig, config=cfg,
            market_regime={"regime": "RISK-ON (BULL)", "btc_price": 95000.0, "btc_24h_pct": 2.4, "tf_4h": "bullish", "tf_1d": "bullish"},
            mtf_eval={"tf_4h": "bullish", "tf_1d": "bullish", "alignment": "aligned_all"},
            full_ta={"score": 76, "rating": "Strong Buy", "structure": {"wyckoff": "none", "divergence": "none", "bos": "bullish_bos", "candle_pattern": "none"}},
            bt_info={"win_rate": 0.50, "non_loss_rate": 0.62, "profit_factor": 1.55, "expectancy": 0.0040, "total_trades": 8},
            futures_meta=good_sig.metadata["futures"],
            symbol_stats={"quote_volume_24h": 420_000_000.0, "spread_pct": 0.02},
            agreeing_strategies=["high_lev_sniper"],
        )
        self.assertEqual(watch_res["setup_status"], "WATCHLIST")
        self.assertLessEqual(watch_res["confidence_score"], 59)
        self.assertEqual([g["gate"] for g in watch_res["failed_gates"]], ["backtest_sample"])

        # 3) Negative backtest PF (0.85) -> ALWAYS NO_TRADE
        bad_bt_res = evaluate_and_calibrate_signal(
            signal=good_sig, config=cfg,
            market_regime={"regime": "RISK-ON (BULL)", "btc_price": 95000.0, "btc_24h_pct": 2.4, "tf_4h": "bullish", "tf_1d": "bullish"},
            mtf_eval={"tf_4h": "bullish", "tf_1d": "bullish", "alignment": "aligned_all"},
            full_ta={"score": 76, "rating": "Strong Buy", "structure": {}},
            bt_info={"win_rate": 0.30, "non_loss_rate": 0.42, "profit_factor": 0.85, "expectancy": -0.0030, "total_trades": 25},
            futures_meta=good_sig.metadata["futures"],
            symbol_stats={"quote_volume_24h": 420_000_000.0, "spread_pct": 0.02},
            agreeing_strategies=["high_lev_sniper"],
        )
        self.assertEqual(bad_bt_res["setup_status"], "NO_TRADE")
        self.assertLessEqual(bad_bt_res["confidence_score"], 35)

    def test_a_risk_equity_sizing_stepsize_and_min_notional_downgrade(self):
        """(a) Risk % equity formula, stepSize flooring, BTC (50) & ETH (20) < minNot downgrade without auto-bump."""
        # Binance exchangeInfo filter parsing
        parsed = BinanceClient._parse_symbol_filters([
            {"filterType": "LOT_SIZE", "stepSize": "0.00100000"},
            {"filterType": "PRICE_FILTER", "tickSize": "0.10"},
            {"filterType": "MIN_NOTIONAL", "notional": "50"},
        ])
        self.assertAlmostEqual(parsed["step_size"], 0.001)
        self.assertAlmostEqual(parsed["tick_size"], 0.1)
        self.assertAlmostEqual(parsed["min_notional"], 50.0)

        # floor_to_step edge cases (including qty -> 0 and step >= 10)
        self.assertEqual(floor_to_step(0.000404, 0.001), 0.0)
        self.assertAlmostEqual(floor_to_step(0.00199, 0.001), 0.001)
        self.assertAlmostEqual(floor_to_step(27.8, 10.0), 20.0)
        self.assertEqual(floor_to_step(float("nan"), 0.01), 0.0)

        # Safe leverage with liq distance >= 2x SL distance
        safe_lev = calc_safe_leverage_2x_sl(0.004, mmr=0.004)
        self.assertEqual(safe_lev, 83)
        self.assertGreaterEqual((1.0 / safe_lev) - 0.004, 2.0 * 0.004)

        cfg = make_test_config()
        cfg["futures"]["max_leverage"] = 50
        cfg["futures"]["portfolio_value_usdt"] = 10.0
        cfg["futures"]["risk_per_trade_pct"] = 0.02
        cfg["screening"] = {"gates": {"min_rr": 1.50, "min_profit_factor": 1.20, "min_backtest_trades_1h": 15, "min_valid_confidence_score": 65}}
        t0 = datetime(2027, 1, 2, 12, 0, tzinfo=timezone.utc)

        # Case 1: BTC MIN_NOTIONAL=50, SL=0.4%, fee+slip=0.15%, equity=$10, risk=2% ($0.20)
        # raw_notional = 0.20 / (0.004 + 0.0015) = $36.36 < $50 -> MUST downgrade to WATCHLIST, NEVER bump size/lev
        btc_filters = {"min_notional": 50.0, "step_size": 0.0001, "tick_size": 0.1, "source": "binance_futures"}
        btc_sig = Signal(
            symbol="BTCUSDT", strategy="scalp_50x", direction="long",
            entry_price=90000.0, stop_loss=89640.0, take_profit=90864.0,
            confidence=0.80, risk_reward=2.4, timestamp=t0,
            metadata={"timeframe": "5m", "leverage_class": "scalp_50x", "taker_buy_ratio": 0.62, "volume_ratio": 1.8, "reasons": ["5m impulse breakout"]},
        )
        btc_sig.metadata.update(add_futures_to_signal(
            btc_sig.to_dict(), cfg, portfolio_value=10.0,
            live_funding_rate=0.00005, open_interest_usd=2_500_000_000.0, funding_source="live:hyperliquid",
            symbol_filters=btc_filters,
        )["metadata"])

        btc_res = evaluate_and_calibrate_signal(
            signal=btc_sig, config=cfg,
            market_regime={"regime": "RISK-ON (BULL)", "btc_price": 90000.0, "btc_24h_pct": 2.0, "tf_4h": "bullish", "tf_1d": "bullish"},
            mtf_eval={"tf_4h": "bullish", "tf_1d": "bullish", "alignment": "aligned_all"},
            full_ta={"score": 78, "rating": "Strong Buy", "structure": {"bos": "bullish_bos"}},
            bt_info={"win_rate": 0.50, "non_loss_rate": 0.68, "profit_factor": 1.75, "expectancy": 0.004, "total_trades": 30},
            futures_meta=btc_sig.metadata["futures"],
            symbol_stats={"quote_volume_24h": 5_000_000_000.0, "spread_pct": 0.04},  # 0.04*1.25 + 0.01(5m) = 0.06% slip + 0.09% fee = 0.15%
            agreeing_strategies=["scalp_50x", "mean_reversion"],
            symbol_filters=btc_filters,
            account_equity_usd=10.0,
            risk_per_trade_pct=0.02,
        )
        rs = btc_res["trade_plan"]["risk_sizing"]
        self.assertAlmostEqual(rs["risk_usd"], 0.20, places=4)
        self.assertAlmostEqual(rs["cost_pct"], 0.15, places=3)
        self.assertAlmostEqual(rs["raw_notional_usd"], 36.36, places=2)
        self.assertTrue(rs["below_min_notional"])
        self.assertLess(rs["notional_usd"], 50.0)
        self.assertIn("size di bawah min notional", rs["reason"])
        self.assertEqual(btc_res["setup_status"], "WATCHLIST")
        self.assertIn("risk_min_notional", [g["gate"] for g in btc_res["failed_gates"]])

        # Must NOT leak to LiveHistoryTracker or AlertNotifier!
        btc_sig.confidence = btc_res["confidence"]
        btc_sig.metadata["setup_status"] = btc_res["setup_status"]
        btc_sig.metadata["trade_plan"] = btc_res["trade_plan"]
        tracker = LiveHistoryTracker(cfg)
        recs, added = tracker.record_new_signals([], [btc_sig], now=t0)
        self.assertEqual(added, 0)
        self.assertEqual(recs, [])
        notifier = AlertNotifier(cfg)
        self.assertEqual(notifier.select_alert_signals([btc_sig]), [])

        # Case 2: ETH MIN_NOTIONAL=20, SL=1.0%, cost=0.12%, equity=$10, risk=2% -> notional ~$17.85 < $20 -> WATCHLIST
        eth_filters = {"min_notional": 20.0, "step_size": 0.001, "tick_size": 0.01, "source": "binance_futures"}
        eth_sig = Signal(
            symbol="ETHUSDT", strategy="high_lev_sniper", direction="long",
            entry_price=3000.0, stop_loss=2970.0, take_profit=3060.0,
            confidence=0.80, risk_reward=2.0, timestamp=t0,
            metadata={"timeframe": "15m", "leverage_class": "sniper_20x_35x", "taker_buy_ratio": 0.60, "volume_ratio": 1.5},
        )
        eth_sig.metadata.update(add_futures_to_signal(
            eth_sig.to_dict(), cfg, portfolio_value=10.0,
            live_funding_rate=0.00005, open_interest_usd=1_000_000_000.0, funding_source="live:hyperliquid",
            symbol_filters=eth_filters,
        )["metadata"])
        eth_res = evaluate_and_calibrate_signal(
            signal=eth_sig, config=cfg,
            market_regime={"regime": "RISK-ON (BULL)", "btc_price": 90000.0, "btc_24h_pct": 2.0, "tf_4h": "bullish", "tf_1d": "bullish"},
            mtf_eval={"tf_4h": "bullish", "tf_1d": "bullish", "alignment": "aligned_all"},
            full_ta={"score": 76, "rating": "Strong Buy", "structure": {"bos": "bullish_bos"}},
            bt_info={"win_rate": 0.50, "non_loss_rate": 0.66, "profit_factor": 1.70, "expectancy": 0.005, "total_trades": 30},
            futures_meta=eth_sig.metadata["futures"],
            symbol_stats={"quote_volume_24h": 2_000_000_000.0, "spread_pct": 0.02},
            agreeing_strategies=["high_lev_sniper", "mean_reversion"],
            symbol_filters=eth_filters,
            account_equity_usd=10.0,
            risk_per_trade_pct=0.02,
        )
        self.assertTrue(eth_res["trade_plan"]["risk_sizing"]["below_min_notional"])
        self.assertEqual(eth_res["setup_status"], "WATCHLIST")

        # Case 3: margin_required > equity -> fatal NO_TRADE
        calc = FuturesCalculator(cfg)
        rs_over = calc.calculate_risk_sizing(
            symbol="SOLUSDT", entry_price=100.0, sl_distance=0.005, tp1_distance=0.005, tp2_distance=0.015,
            direction="long", equity_usd=10.0, risk_pct=0.05, leverage=2,
            fee_rt_pct=0.09, slippage_pct=0.03, symbol_filters={"min_notional": 5.0, "step_size": 0.01},
        )
        # risk=$0.50 / 0.0062 = $80.6 notional; at 2x margin=$40.3 > $10 equity!
        self.assertTrue(rs_over["margin_exceeds_equity"])
        self.assertFalse(rs_over["is_valid"])

        # Case 4: stepSize lot ($90 BTC) lebih besar dari minNot ($50) -> min equity mengikuti stepSize, qty 0 aman
        rs_step = calc.calculate_risk_sizing(
            symbol="BTCUSDT", entry_price=90000.0, sl_distance=0.004, tp1_distance=0.004, tp2_distance=0.012,
            direction="long", equity_usd=10.0, risk_pct=0.02, leverage=20,
            fee_rt_pct=0.09, slippage_pct=0.06, symbol_filters={"min_notional": 50.0, "step_size": 0.001},
        )
        self.assertEqual(rs_step["qty"], 0.0)
        self.assertTrue(rs_step["below_min_notional"])
        self.assertAlmostEqual(rs_step["effective_min_notional_usd"], 90.0, places=2)
        self.assertAlmostEqual(rs_step["min_equity_for_risk_usd"], 24.75, places=2)

    def test_b_pending_until_zone_touched_and_logical_fill_across_runs(self):
        """(b) Signals stay PENDING until entry_range is touched, fill at logical approach edge, and grade safely across runs."""
        cfg = make_test_config()
        tracker = LiveHistoryTracker(cfg)
        t0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)

        # Market signal without current_market_price inside zone -> enters as PENDING
        sig = Signal(
            symbol="SOLUSDT", strategy="trend_following", direction="long",
            entry_price=100.0, stop_loss=98.0, take_profit=104.0,
            confidence=0.80, risk_reward=2.0, timestamp=t0,
            metadata={
                "timeframe": "1h", "setup_status": "VALID_SETUP", "entry_type": "market",
                "trade_plan": {"entry_range": [99.5, 100.5], "tp1": 101.9},
                "futures": {"leverage": {"suggested": 5}, "margin": {"maintenance_pct": 0.5}, "fee_round_trip_pct": 0.09},
            },
        )
        recs, added = tracker.record_new_signals([], [sig], now=t0)
        self.assertEqual(added, 1)
        self.assertEqual(recs[0]["status"], "PENDING")
        self.assertIsNone(recs[0]["filled_at"])

        # Run 1: Bar 1 stays at 101.0-101.5 (does NOT touch [99.5, 100.5] and below TP1=101.9) -> still PENDING
        df1 = pd.DataFrame(
            {"open": [101.2], "high": [101.5], "low": [101.0], "close": [101.3], "volume": [100]},
            index=pd.date_range("2027-01-01 11:00", periods=1, freq="1h", tz="UTC"),
        )
        recs = tracker.grade_records(recs, {"SOLUSDT": df1}, {}, {}, now=t0 + timedelta(hours=1, minutes=5))
        self.assertEqual(recs[0]["status"], "PENDING")

        # Run 2: Bar 2 approaches from ABOVE (open=101.3 > upper=100.5) and dips to low=100.1 -> fills at upper edge 100.5!
        df2 = pd.DataFrame(
            {
                "open": [101.2, 101.3],
                "high": [101.5, 101.4],
                "low": [101.0, 100.1],
                "close": [101.3, 100.8],
                "volume": [100, 120],
            },
            index=pd.date_range("2027-01-01 11:00", periods=2, freq="1h", tz="UTC"),
        )
        recs = tracker.grade_records(recs, {"SOLUSDT": df2}, {}, {}, now=t0 + timedelta(hours=2, minutes=5))
        self.assertEqual(recs[0]["status"], "OPEN")
        self.assertAlmostEqual(recs[0]["entry_price"], 100.5)

        # Run 3: Bar 3 closes at 102.2 (> TP1=101.9) -> arms BE; re-running grade_records with same bars must NOT stop out on bar 3!
        df3 = pd.DataFrame(
            {
                "open": [101.2, 101.3, 100.4],
                "high": [101.5, 101.4, 102.4],
                "low": [101.0, 100.1, 100.2],  # below be_lock (~100.65), but BE wasn't armed until AFTER bar 3 closed!
                "close": [101.3, 100.8, 102.2],
                "volume": [100, 120, 150],
            },
            index=pd.date_range("2027-01-01 11:00", periods=3, freq="1h", tz="UTC"),
        )
        recs = tracker.grade_records(recs, {"SOLUSDT": df3}, {}, {}, now=t0 + timedelta(hours=3, minutes=5))
        self.assertEqual(recs[0]["status"], "OPEN")
        self.assertTrue(recs[0]["be_armed"])
        # Re-grade idempotently on same candles (simulating 30-min CI run before next 1h bar closes)
        recs = tracker.grade_records(recs, {"SOLUSDT": df3}, {}, {}, now=t0 + timedelta(hours=3, minutes=35))
        self.assertEqual(recs[0]["status"], "OPEN")

    def test_c_cancelled_tp_and_sl_before_fill_excluded_from_stats(self):
        """(c) CANCELLED_TP_BEFORE_FILL and CANCELLED_SL_BEFORE_FILL have PnL 0 and never enter WR/PF/Track Record."""
        cfg = make_test_config()
        tracker = LiveHistoryTracker(cfg)
        t0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)

        sig_tp = Signal(
            symbol="SOLUSDT", strategy="trend_following", direction="long",
            entry_price=100.0, stop_loss=98.0, take_profit=104.0,
            confidence=0.80, risk_reward=2.0, timestamp=t0,
            metadata={"timeframe": "1h", "setup_status": "VALID_SETUP", "trade_plan": {"entry_range": [99.8, 100.2], "tp1": 101.9}},
        )
        sig_sl = Signal(
            symbol="AVAXUSDT", strategy="trend_following", direction="long",
            entry_price=100.0, stop_loss=98.0, take_profit=104.0,
            confidence=0.80, risk_reward=2.0, timestamp=t0,
            metadata={"timeframe": "1h", "setup_status": "VALID_SETUP", "trade_plan": {"entry_range": [99.8, 100.2], "tp1": 101.9}},
        )
        recs, added = tracker.record_new_signals([], [sig_tp, sig_sl], now=t0)
        self.assertEqual(added, 2)

        idx = pd.date_range("2027-01-01 11:00", periods=1, freq="1h", tz="UTC")
        # SOL rallies directly above TP1=101.9 without ever dipping to 100.2
        df_sol = pd.DataFrame({"open": [100.8], "high": [102.5], "low": [100.6], "close": [102.1], "volume": [100]}, index=idx)
        # AVAX dumps below SL=98.0 without touching 99.8
        df_avax = pd.DataFrame({"open": [99.0], "high": [99.4], "low": [97.5], "close": [97.8], "volume": [100]}, index=idx)

        graded = tracker.grade_records(recs, {"SOLUSDT": df_sol, "AVAXUSDT": df_avax}, {}, {}, now=t0 + timedelta(hours=2))
        by_sym = {r["symbol"]: r for r in graded}
        self.assertEqual(by_sym["SOLUSDT"]["status"], "CANCELLED_TP_BEFORE_FILL")
        self.assertEqual(by_sym["SOLUSDT"]["paper_pnl_usd"], 0.0)
        self.assertEqual(by_sym["AVAXUSDT"]["status"], "CANCELLED_SL_BEFORE_FILL")
        self.assertEqual(by_sym["AVAXUSDT"]["paper_pnl_usd"], 0.0)

        paper = compute_paper_equity(graded, start_balance=10.0, margin_fraction=0.15)
        self.assertEqual(paper["total_closed"], 0)
        self.assertEqual(paper["cancelled_count"], 2)
        self.assertEqual(paper["current_balance_usd"], 10.0)
        self.assertEqual(paper["track_record"]["overall"]["n"], 0)

    def test_d_pending_expiry_per_timeframe(self):
        """(d) Expiry follows timeframe: 5m=2h (not 24h), 15m=6h, 1h=24h."""
        cfg = make_test_config()
        cfg["history"] = {"pending_expiry_hours": {"5m": 2.0, "15m": 6.0, "1h": 24.0}, "max_concurrent_open": 6, "max_same_direction": 4}
        tracker = LiveHistoryTracker(cfg)
        t0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)

        s5 = Signal("SOLUSDT", "scalp_50x", "long", 100.0, 99.0, 102.0, 0.80, 2.0, t0, {"timeframe": "5m", "setup_status": "VALID_SETUP", "trade_plan": {"entry_range": [99.9, 100.1], "tp1": 100.95}})
        s15 = Signal("ETHUSDT", "high_lev_sniper", "long", 100.0, 99.0, 102.0, 0.80, 2.0, t0, {"timeframe": "15m", "setup_status": "VALID_SETUP", "trade_plan": {"entry_range": [99.9, 100.1], "tp1": 100.95}})
        s1h = Signal("AVAXUSDT", "trend_following", "long", 100.0, 99.0, 102.0, 0.80, 2.0, t0, {"timeframe": "1h", "setup_status": "VALID_SETUP", "trade_plan": {"entry_range": [99.9, 100.1], "tp1": 100.95}})

        recs, added = tracker.record_new_signals([], [s5, s15, s1h], now=t0)
        self.assertEqual(added, 3)

        # At t0 + 2.5h, flat candles at 100.5 (never touch zone or TP1/SL)
        df_5m = pd.DataFrame({"open": [100.5], "high": [100.6], "low": [100.4], "close": [100.5], "volume": [100]}, index=pd.date_range("2027-01-01 10:30", periods=1, freq="5min", tz="UTC"))
        df_15m = pd.DataFrame({"open": [100.5], "high": [100.6], "low": [100.4], "close": [100.5], "volume": [100]}, index=pd.date_range("2027-01-01 10:30", periods=1, freq="15min", tz="UTC"))
        df_1h = pd.DataFrame({"open": [100.5], "high": [100.6], "low": [100.4], "close": [100.5], "volume": [100]}, index=pd.date_range("2027-01-01 11:00", periods=1, freq="1h", tz="UTC"))

        graded = tracker.grade_records(
            recs, {"AVAXUSDT": df_1h}, {"ETHUSDT": df_15m}, {"SOLUSDT": df_5m},
            now=t0 + timedelta(hours=2, minutes=30),
        )
        by_sym = {r["symbol"]: r for r in graded}
        self.assertEqual(by_sym["SOLUSDT"]["status"], "EXPIRED_NO_FILL")
        self.assertEqual(by_sym["ETHUSDT"]["status"], "PENDING")
        self.assertEqual(by_sym["AVAXUSDT"]["status"], "PENDING")

    def test_e_intrabar_sl_first_worst_case(self):
        """(e) Single candle touching both SL and TP resolves as SL (worst-case) in backtest & tracker."""
        cfg = make_test_config()
        bt = WalkForwardBacktest(cfg)
        wild_bar = pd.Series({"open": 100.0, "high": 115.0, "low": 90.0, "close": 112.0})
        p_long, r_long = bt._check_exit("long", 100.0, wild_bar, 0.05, 0.10)
        self.assertEqual(r_long, "stop_loss")
        self.assertAlmostEqual(p_long, 95.0)
        p_short, r_short = bt._check_exit("short", 100.0, wild_bar, 0.05, 0.10)
        self.assertEqual(r_short, "stop_loss")
        self.assertAlmostEqual(p_short, 105.0)

        tracker = LiveHistoryTracker(cfg)
        t0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)
        sig = Signal(
            "SOLUSDT", "trend_following", "long", 100.0, 95.0, 110.0, 0.80, 2.0, t0,
            {"timeframe": "1h", "setup_status": "VALID_SETUP", "entry_type": "market", "current_market_price": 100.0, "futures": {"leverage": {"suggested": 5}, "margin": {"maintenance_pct": 0.5}}},
        )
        recs, _ = tracker.record_new_signals([], [sig], now=t0)
        df = pd.DataFrame(
            {"open": [100.0], "high": [115.0], "low": [90.0], "close": [112.0], "volume": [100]},
            index=pd.date_range("2027-01-01 11:00", periods=1, freq="1h", tz="UTC"),
        )
        graded = tracker.grade_records(recs, {"SOLUSDT": df}, {}, {}, now=t0 + timedelta(hours=2))
        self.assertEqual(graded[0]["status"], "LOSS")
        self.assertAlmostEqual(graded[0]["exit_price"], 95.0)

    def test_f_be_requires_candle_close_past_tp1_not_wick(self):
        """(f) BE arms ONLY after a candle CLOSES strictly past TP1 (not intrabar wick), and R-multiple stays consistent."""
        cfg = make_test_config()
        cfg["backtest"]["breakeven_at_r"] = 0.95
        tracker = LiveHistoryTracker(cfg)
        t0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)

        # Case 1 (Tracker): Bar 1 WICK reaches 101.2 (> TP1=100.95), but CLOSE=100.8 <= TP1 -> BE NOT armed!
        # Bar 2 dips to 99.8 (below BE lock 100.15, above SL 99.0) -> must stay OPEN, NOT exit BE!
        sig = Signal(
            "SOLUSDT", "trend_following", "long", 100.0, 99.0, 102.0, 0.80, 2.0, t0,
            {"timeframe": "1h", "setup_status": "VALID_SETUP", "entry_type": "market", "current_market_price": 100.0, "futures": {"leverage": {"suggested": 5}, "margin": {"maintenance_pct": 0.5}, "fee_round_trip_pct": 0.09}},
        )
        recs, _ = tracker.record_new_signals([], [sig], now=t0)
        idx = pd.date_range("2027-01-01 11:00", periods=4, freq="1h", tz="UTC")
        df_wick_only = pd.DataFrame(
            {
                "open":  [100.0, 100.8, 100.2, 101.1],
                "high":  [101.2, 100.9, 101.3, 101.2],
                "low":   [99.6,  99.8,  100.0, 99.7],
                "close": [100.8, 100.2, 101.1, 99.9],
                "volume": [100]*4,
            },
            index=idx,
        )
        # Grade bars 1-2 only -> wick did NOT arm BE, bar 2 dip did NOT trigger BE
        graded_2 = tracker.grade_records(recs, {"SOLUSDT": df_wick_only.iloc[:2]}, {}, {}, now=t0 + timedelta(hours=2, minutes=10))
        self.assertEqual(graded_2[0]["status"], "OPEN")
        self.assertFalse(graded_2[0]["be_armed"])

        # Now grade bars 3-4 -> Bar 3 CLOSES at 101.1 (> 100.95) arming BE; Bar 4 dips to 99.7 -> exits BE!
        graded_4 = tracker.grade_records(graded_2, {"SOLUSDT": df_wick_only}, {}, {}, now=t0 + timedelta(hours=4, minutes=10))
        self.assertEqual(graded_4[0]["status"], "BE")
        paper = compute_paper_equity(graded_4, start_balance=10.0, margin_fraction=0.15)
        self.assertGreater(graded_4[0]["paper_initial_risk_usd"], 0.0)
        self.assertAlmostEqual(graded_4[0]["initial_sl_dist_pct"], 1.0, places=2)
        self.assertTrue(abs(graded_4[0]["paper_r_multiple"]) < 0.5)

        # Case 2 (Backtest engine): verify wick past TP1 does NOT arm BE while close past TP1 DOES
        class _OneShotStrategy(BaseStrategy):
            def __init__(self, c):
                super().__init__("trend_following", c)
                self.fired = False
            def calculate_indicators(self, df):
                return df
            def generate_signal(self, df, symbol, precomputed=False):
                if not self.fired and len(df) == 2:
                    self.fired = True
                    return Signal(symbol, self.name, "long", 100.0, 99.0, 102.0, 0.8, 2.0, df.index[-1], {})
                return None

        bt = WalkForwardBacktest(cfg)
        bt_df = pd.DataFrame(
            {
                "open":  [100.0, 100.0, 100.0, 100.8, 100.2],
                "high":  [100.1, 100.1, 101.2, 100.9, 100.5],
                "low":   [99.9,  99.9,  99.6,  99.8,  98.9],
                "close": [100.0, 100.0, 100.8, 100.2, 99.0],
                "volume": [100]*5,
            },
            index=pd.date_range("2027-01-01 09:00", periods=5, freq="1h", tz="UTC"),
        )
        trades = bt._simulate_trades(_OneShotStrategy(cfg), bt_df, 0, 5, "SOLUSDT", timeframe="1h")
        self.assertEqual(len(trades), 1)
        # Bar 2 wick touched 101.2 (>0.95R) but closed 100.8 -> NOT BE; Bar 3 dipped 99.8 (survived); Bar 4 hit SL 99.0!
        self.assertEqual(trades[0]["exit_reason"], "stop_loss")

    def test_g_time_stop_triggers_time_exit_with_real_net_pnl(self):
        """(g) Mean reversion & scalp time-stop triggers TIME_EXIT with real net PnL and is excluded from full TP wins."""
        cfg = make_test_config()
        cfg["backtest"]["time_stops_hours"] = {"mean_reversion_1h": 8.0, "mean_reversion_15m": 4.0, "scalp_5m": 1.5}
        cfg["history"] = {"time_stops_hours": {"mean_reversion_1h": 8.0, "mean_reversion_15m": 4.0, "scalp_5m": 1.5}}
        tracker = LiveHistoryTracker(cfg)
        t0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)

        sig_mr = Signal(
            "SOLUSDT", "mean_reversion", "long", 100.0, 97.0, 105.0, 0.80, 1.67, t0,
            {"timeframe": "1h", "setup_status": "VALID_SETUP", "entry_type": "market", "current_market_price": 100.0, "slippage_est_pct": 0.05, "futures": {"leverage": {"suggested": 5}, "margin": {"maintenance_pct": 0.5}, "fee_round_trip_pct": 0.09}},
        )
        sig_sc = Signal(
            "ETHUSDT", "scalp_50x", "long", 100.0, 99.2, 101.6, 0.80, 2.0, t0,
            {"timeframe": "5m", "setup_status": "VALID_SETUP", "entry_type": "market", "current_market_price": 100.0, "slippage_est_pct": 0.04, "futures": {"leverage": {"suggested": 20}, "margin": {"maintenance_pct": 0.5}, "fee_round_trip_pct": 0.09}},
        )
        recs, added = tracker.record_new_signals([], [sig_mr, sig_sc], now=t0)
        self.assertEqual(added, 2)

        # SOL MR 1h drifts modestly to +0.6% (below TP1=102.85) for 9 hours -> TIME_EXIT at hour 8
        idx_1h = pd.date_range("2027-01-01 11:00", periods=9, freq="1h", tz="UTC")
        df_mr = pd.DataFrame(
            {"open": [100.2]*9, "high": [100.8]*9, "low": [99.8]*9, "close": [100.6]*9, "volume": [100]*9},
            index=idx_1h,
        )
        # ETH 5m scalp drifts to -0.1% for 2 hours (24 bars) -> TIME_EXIT at 1.5h (bar 18)
        idx_5m = pd.date_range("2027-01-01 10:05", periods=24, freq="5min", tz="UTC")
        df_sc = pd.DataFrame(
            {"open": [100.0]*24, "high": [100.2]*24, "low": [99.7]*24, "close": [99.9]*24, "volume": [100]*24},
            index=idx_5m,
        )

        graded = tracker.grade_records(recs, {"SOLUSDT": df_mr}, {}, {"ETHUSDT": df_sc}, now=t0 + timedelta(hours=10))
        by_sym = {r["symbol"]: r for r in graded}
        self.assertEqual(by_sym["SOLUSDT"]["status"], "TIME_EXIT")
        self.assertEqual(by_sym["ETHUSDT"]["status"], "TIME_EXIT")
        # SOL +0.6% spot - 0.14% cost = +0.46% * 5x = +2.3% net ROE
        self.assertAlmostEqual(by_sym["SOLUSDT"]["realized_lev_roe_pct"], 2.3, places=1)
        # ETH -0.1% spot - 0.13% cost = -0.23% * 20x = -4.6% net ROE
        self.assertAlmostEqual(by_sym["ETHUSDT"]["realized_lev_roe_pct"], -4.6, places=1)

        paper = compute_paper_equity(graded, start_balance=10.0, margin_fraction=0.15)
        self.assertEqual(paper["total_closed"], 2)
        self.assertEqual(paper["wins"], 0)  # TIME_EXIT NEVER counted as full TP win!
        self.assertEqual(paper["time_exits"], 2)
        self.assertEqual(paper["track_record"]["overall"]["outcomes"]["time_exit"], 2)
        self.assertEqual(paper["track_record"]["overall"]["win_rate_pct"], 0.0)

        # Backtest metrics also exclude TIME_EXIT from full TP wins
        m = calculate_metrics(pd.DataFrame([
            {"return_dec": 0.005, "pnl": 5.0, "exit_reason": "TIME_EXIT"},
            {"return_dec": 0.020, "pnl": 20.0, "exit_reason": "take_profit"},
        ]))
        self.assertEqual(m["time_exits"], 1)
        self.assertAlmostEqual(m["win_rate"], 0.5)

    def test_h_dedup_and_cooldown_history_and_alerts(self):
        """(h) Dedup blocks active (symbol,tf,side), cooldown blocks re-entry per TF, and alerts mirror dedup/cooldown."""
        cfg = make_test_config()
        cfg["history"] = {"cooldown_hours": {"5m": 1.0, "15m": 4.0, "1h": 8.0}}
        tracker = LiveHistoryTracker(cfg)
        notifier = AlertNotifier(cfg)
        t0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)

        sig_5m = Signal("SOLUSDT", "scalp_50x", "long", 100.0, 99.2, 101.6, 0.80, 2.0, t0, {"timeframe": "5m", "setup_status": "VALID_SETUP"})
        recs, added1 = tracker.record_new_signals([], [sig_5m], now=t0)
        self.assertEqual(added1, 1)
        self.assertEqual(len(tracker.last_added_signals), 1)

        # While PENDING, duplicate signal must be blocked in both tracker and notifier
        recs, added_dup = tracker.record_new_signals(recs, [sig_5m], now=t0 + timedelta(minutes=15))
        self.assertEqual(added_dup, 0)
        self.assertEqual(tracker.last_added_signals, [])
        self.assertEqual(notifier.select_alert_signals([sig_5m], existing_records=recs, now=t0 + timedelta(minutes=15)), [])

        # Close record at t0 + 30m -> 5m cooldown is 1h (until t0 + 90m)
        recs[0]["status"] = "LOSS"
        recs[0]["closed_at"] = (t0 + timedelta(minutes=30)).isoformat()

        # Inside cooldown (t0 + 60m = 30m after close < 1h) -> blocked
        recs, added_cd = tracker.record_new_signals(recs, [sig_5m], now=t0 + timedelta(minutes=60))
        self.assertEqual(added_cd, 0)
        self.assertEqual(notifier.select_alert_signals([sig_5m], existing_records=recs, now=t0 + timedelta(minutes=60)), [])

        # Past cooldown (t0 + 95m = 65m after close >= 1h) -> allowed!
        recs, added_ok = tracker.record_new_signals(recs, [sig_5m], now=t0 + timedelta(minutes=95))
        self.assertEqual(added_ok, 1)
        self.assertEqual(len(tracker.last_added_signals), 1)
        self.assertEqual(len(notifier.select_alert_signals([sig_5m], existing_records=recs[1:], now=t0 + timedelta(minutes=95))), 1)

    def test_i_dashboard_ui_labels_isolated_risk_equity_and_js_syntax(self):
        """(i) Dashboard HTML contains Isolated Liq, Risk % equity, TP1 close rule, Track Record warning & valid JS."""
        cfg = make_test_config()
        t0 = datetime(2027, 1, 2, 12, 0, tzinfo=timezone.utc)
        sig = Signal(
            "SOLUSDT", "mean_reversion", "long", 150.0, 147.0, 156.0, 0.78, 2.0, t0,
            {"timeframe": "1h", "setup_status": "VALID_SETUP", "reasons": ["RSI bounce"]},
        )
        sig.metadata.update(add_futures_to_signal(sig.to_dict(), cfg, portfolio_value=10.0)["metadata"])
        hist_summary = compute_paper_equity(
            [{"id": "1", "symbol": "SOLUSDT", "strategy": "mean_reversion", "leverage_class": "swing_5x_15x", "status": "WIN", "setup_status": "VALID_SETUP", "native_leverage": 5, "realized_spot_pct": 3.0, "fee_round_trip_pct": 0.09, "slippage_pct": 0.03, "initial_sl_dist_pct": 1.5, "created_at": t0.isoformat(), "closed_at": t0.isoformat()}],
            start_balance=10.0,
            margin_fraction=0.15,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            generate_dashboard(
                signals=[sig],
                backtests=[],
                config=cfg,
                output_dir=tmpdir,
                market_regime={"regime": "RISK-ON (BULL)", "btc_price": 95000.0, "btc_24h_pct": 1.8},
                history_data={"schema_version": 4, "summary": hist_summary, "records": []},
            )
            html_text = (Path(tmpdir) / "index.html").read_text(encoding="utf-8")
            self.assertIn("Est. Liq (Isolated)", html_text)
            self.assertIn("ISOLATED", html_text)
            self.assertIn("Liq dihitung Isolated. Jika pakai Cross: SL wajib terpasang di server", html_text)
            self.assertIn("Risk % account equity", html_text)
            self.assertIn("Risk % margin", html_text)
            self.assertIn("Account equity ($)", html_text)
            self.assertIn("Risk per trade (% equity)", html_text)
            self.assertIn("TP1 (partial 40–50%, BE after candle close)", html_text)
            self.assertIn("Sampel live belum cukup", html_text)
            self.assertIn("Out-of-Sample Track Record", html_text)
            self.assertIn("Rencana Order", html_text)
            self.assertIn("Copy Rencana", html_text)
            self.assertIn("Sizing Saya", html_text)
            self.assertIn("Alasan Skor", html_text)
            self.assertIn("Perbandingan Ukuran &amp; Leverage", html_text)
            self.assertIn("Konteks Pasar", html_text)
            self.assertIn("Aturan Batal", html_text)
            self.assertIn("Belum ada trade VALID_SETUP yang tertutup", html_text)
            # Dead legacy v3 filter IDs must be gone
            self.assertNotIn("microChip", html_text)
            self.assertNotIn("posBtChip", html_text)
            self.assertNotIn("confChip", html_text)

            # Verify inline JS parses cleanly with node --check AND test floorToStep with 1e-7 stepSize
            scripts = re.findall(r"<script>(.*?)</script>", html_text, flags=re.DOTALL)
            self.assertTrue(scripts)
            js_file = Path(tmpdir) / "check.js"
            js_file.write_text(scripts[-1], encoding="utf-8")
            proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=f"JS syntax error: {proc.stderr}")

            # Extract floorToStep and execute in node to verify scientific notation stepSize (1e-7) & zero-flooring
            m_fn = re.search(r"function floorToStep\(val, step\)\s*\{.*?\n    \}", scripts[-1], flags=re.DOTALL)
            self.assertIsNotNone(m_fn)
            node_eval = subprocess.run(
                [
                    "node", "-e",
                    m_fn.group(0) + "\n"
                    "if (floorToStep(0.0004, 0.001) !== 0) process.exit(1);\n"
                    "if (floorToStep(0.0000025, 1e-7) !== 0.0000025) process.exit(2);\n"
                    "if (floorToStep(27.8, 10) !== 20) process.exit(3);\n"
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(node_eval.returncode, 0, msg=f"JS floorToStep check failed: {node_eval.stderr}")

    def test_j_self_review_regressions_nan_bars_utc_and_watchlist_isolation(self):
        """Self-review regressions: NaN OHLC bars never falsely stop out, naive UTC df grades cleanly, WATCHLIST excluded from Track Record."""
        cfg = make_test_config()
        tracker = LiveHistoryTracker(cfg)
        t0 = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)

        sig = Signal(
            "SOLUSDT", "trend_following", "long", 100.0, 98.0, 104.0, 0.80, 2.0, t0,
            {"timeframe": "1h", "setup_status": "VALID_SETUP", "entry_type": "market", "current_market_price": 100.0, "spread_pct": 0.03, "futures": {"leverage": {"suggested": 5}, "margin": {"maintenance_pct": 0.5}}},
        )
        recs, _ = tracker.record_new_signals([], [sig], now=t0)

        # Bar 1 has NaN low/high/close (corrupt candle), Bar 2 is timezone-naive healthy bar -> must NOT falsely stop out!
        naive_idx = pd.date_range("2027-01-01 11:00", periods=2, freq="1h")  # naive UTC timestamps
        df_nan = pd.DataFrame(
            {
                "open": [float("nan"), 100.5],
                "high": [float("nan"), 101.0],
                "low": [float("nan"), 99.5],
                "close": [float("nan"), 100.8],
                "volume": [0.0, 100.0],
            },
            index=naive_idx,
        )
        graded = tracker.grade_records(recs, {"SOLUSDT": df_nan}, {}, {}, now=t0 + timedelta(hours=2, minutes=10))
        self.assertEqual(graded[0]["status"], "OPEN")

        # WATCHLIST record must NEVER count in compute_paper_equity / track_record even if closed
        paper = compute_paper_equity(
            [
                {"id": "w1", "symbol": "BTCUSDT", "strategy": "scalp_50x", "leverage_class": "scalp_50x", "status": "WIN", "setup_status": "WATCHLIST", "native_leverage": 20, "realized_spot_pct": 2.0, "fee_round_trip_pct": 0.09, "slippage_pct": 0.03, "initial_sl_dist_pct": 0.5, "created_at": t0.isoformat(), "closed_at": t0.isoformat()},
            ],
            start_balance=10.0,
            margin_fraction=0.15,
        )
        self.assertEqual(paper["total_closed"], 0)
        self.assertEqual(paper["track_record"]["overall"]["n"], 0)
        self.assertEqual(paper["current_balance_usd"], 10.0)


if __name__ == "__main__":
    unittest.main()
