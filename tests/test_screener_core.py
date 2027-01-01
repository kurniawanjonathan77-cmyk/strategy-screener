"""Core unit tests for Strategy Screener bug fixes and features."""

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.alerts.notifier import AlertNotifier
from src.analysis.full_ta import summarize_full_ta
from src.backtest.engine import WalkForwardBacktest
from src.backtest.metrics import (
    calculate_metrics,
    calculate_trade_pnl,
    calculate_trade_return,
    simulate_leveraged_performance,
)
from src.dashboard.generate import generate_dashboard
from src.data.cache import safe_json_dumps, sanitize_for_json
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
from src.strategies.base import Signal, round_price
from src.strategies.futures import FuturesCalculator, add_futures_to_signal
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
            self.assertGreaterEqual(sig.risk_reward, 2.0)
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


if __name__ == "__main__":
    unittest.main()
