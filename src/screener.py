"""Main Screener Orchestrator - Multi-Timeframe, 15m High-Lev Sniper, Live Funding/OI, Confluence & Alerts"""

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Set

import pandas as pd
import yaml
from loguru import logger

from src.alerts.notifier import AlertNotifier
from src.analysis.full_ta import summarize_full_ta
from src.backtest.engine import run_symbol_backtest
from src.dashboard.generate import generate_dashboard
from src.data.binance import BinanceClient
from src.data.cache import JSONCache
from src.data.coingecko import CoinGeckoClient
from src.data.futures_data import LiveFuturesClient
from src.data.polymarket import PolymarketClient
from src.history.tracker import ACTIVE_STATUSES, LiveHistoryTracker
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
from src.strategies.base import Signal
from src.strategies.futures import add_futures_to_signal
from src.strategies.mtf import analyze_mtf, classify_market_regime, evaluate_mtf_alignment


class StrategyScreener:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.setup_logging()

        # Data clients
        self.coingecko = CoinGeckoClient(self.config)
        self.binance = BinanceClient(self.config)
        self.polymarket = PolymarketClient(self.config)
        self.live_futures = LiveFuturesClient(self.config)
        self.notifier = AlertNotifier(self.config)
        self.history_tracker = LiveHistoryTracker(self.config)
        self.json_cache = JSONCache("docs")

        # Strategies (1h swing/intraday + 15m high-lev sniper)
        self.strategies = self._init_strategies()

        # Results storage
        self.all_signals: List[Signal] = []
        self.all_backtests: List[Dict] = []
        self.discovered_symbols: Set[str] = set()
        self.market_regime: Dict = {}
        self.symbol_24h_stats: Dict[str, Dict] = {}

    def setup_logging(self):
        logger.remove()
        logger.add("logs/screener.log", rotation="1 day", retention="7 days")
        logger.add(lambda msg: print(msg, end=""), level="INFO")

    def _init_strategies(self) -> Dict:
        strategies = {}
        strat_configs = self.config["strategies"]

        mapping = {
            "mean_reversion": MeanReversionStrategy,
            "momentum": MomentumStrategy,
            "breakout": BreakoutStrategy,
            "volatility": VolatilityStrategy,
            "trend_following": TrendFollowingStrategy,
            "volume_breakout": VolumeBreakoutStrategy,
            "mean_reversion_scalp": MeanReversionScalpStrategy,
            "high_lev_sniper": HighLevSniperStrategy,
            "scalp_50x": Scalp50xStrategy,
            "ultra_100x": Ultra100xStrategy,
            "smart_ta_confluence": SmartTAConfluenceStrategy,
        }
        for name, cls in mapping.items():
            if strat_configs.get(name, {}).get("enabled", False):
                strategies[name] = cls(self.config)
        return strategies

    async def run_screening(self):
        """Main screening pipeline."""
        logger.info("Starting strategy screening...")

        # 1. Discover symbols & prefetch live funding/OI in parallel
        await asyncio.gather(
            self._discover_symbols(),
            self.live_futures.fetch_all(),
            return_exceptions=True,
        )

        # 2. Fetch 1h market data for discovered symbols
        market_data_1h = await self._fetch_market_data()
        logger.info(f"Got 1h market data for {len(market_data_1h)} symbols")

        # 2b. Fetch 15m market data for top liquid symbols (for High-Lev Sniper strategy)
        market_data_15m: Dict[str, pd.DataFrame] = {}
        if "high_lev_sniper" in self.strategies:
            market_data_15m = await self._fetch_sniper_15m_data(market_data_1h)
            logger.info(f"Got 15m sniper data for {len(market_data_15m)} liquid symbols")

        # 2c. Fetch 5m market data for top ultra-liquid pairs (for 50x Scalp & 100x Limit Precision)
        market_data_5m: Dict[str, pd.DataFrame] = {}
        if "scalp_50x" in self.strategies or "ultra_100x" in self.strategies:
            market_data_5m = await self._fetch_scalp_5m_data(market_data_1h)
            logger.info(f"Got 5m scalp/precision data for {len(market_data_5m)} ultra-liquid symbols")

        # Compute overall market regime from BTCUSDT
        btc_df = market_data_1h.get("BTCUSDT")
        self.market_regime = classify_market_regime(btc_df)
        logger.info(
            f"Market regime: {self.market_regime.get('regime')} "
            f"(BTC ${self.market_regime.get('btc_price', 0):,.2f}, "
            f"24h {self.market_regime.get('btc_24h_pct', 0):+.2f}%)"
        )

        # 3. Fetch Polymarket data
        pm_markets = []
        if self.config["data"]["polymarket"]["enabled"]:
            logger.info("Fetching Polymarket data...")
            pm_markets = await self.polymarket.get_markets()
            logger.info(f"Got {len(pm_markets)} Polymarket markets")

        # 4. Run walk-forward backtests (1h + 15m + 5m, with 5x/10x/20x/50x/100x liquidation sim)
        logger.info("Running walk-forward backtests (1h, 15m, 5m + leveraged liquidation sim)...")
        await self._run_backtests(market_data_1h, market_data_15m, market_data_5m)
        logger.info(f"Completed {len(self.all_backtests)} backtest runs")

        # 5. Generate current signals across all 4 leverage classes
        logger.info("Generating signals across all leverage classes...")
        await self._generate_signals(market_data_1h, market_data_15m, market_data_5m, pm_markets)

        # 5b. Load, grade, and update Live Signal History + $10 Compounding Paper Equity
        history_data = None
        if self.history_tracker.enabled:
            logger.info("Updating live signal history & $10 compounding paper equity...")
            records = await self.history_tracker.load_existing()

            # Fetch recent klines for any active history symbol missing from current discovery
            missing_1h = sorted(
                {
                    r["symbol"]
                    for r in records
                    if r.get("status") in ACTIVE_STATUSES
                    and r.get("symbol")
                    and r["symbol"] not in market_data_1h
                }
            )
            if missing_1h:
                logger.info(f"Fetching klines for {len(missing_1h)} active history symbols outside discovery...")
                extra = await self.binance.get_multiple_market_data(missing_1h[:30], interval="1h", days=15)
                for sym, data in extra.items():
                    if not data.ohlcv.empty:
                        market_data_1h[sym] = data.ohlcv

            records = self.history_tracker.grade_records(
                records, market_data_1h, market_data_15m, market_data_5m
            )
            records, added_count = self.history_tracker.record_new_signals(
                records, self.all_signals, market_regime=self.market_regime
            )
            history_data = self.history_tracker.build_and_save(records, output_dir="docs")
            hs = history_data.get("summary", {})
            logger.info(
                f"Live history updated: +{added_count} new | total={hs.get('total_recorded', 0)} | "
                f"closed={hs.get('total_closed', 0)} (W:{hs.get('wins', 0)} BE:{hs.get('breakevens', 0)} "
                f"L:{hs.get('losses', 0)} LIQ:{hs.get('liquidations', 0)}) | "
                f"paper=${hs.get('current_balance_usd', 10.0):.2f} ({hs.get('total_return_pct', 0.0):+.1f}%)"
            )

        # 6. Generate interactive dashboard + JSON APIs
        logger.info("Generating dashboard...")
        generate_dashboard(
            signals=self.all_signals,
            backtests=self.all_backtests,
            config=self.config,
            output_dir="docs",
            market_regime=self.market_regime,
            discovered_count=len(self.discovered_symbols),
            live_futures_count=len(self.live_futures.snapshots),
            history_data=history_data,
        )

        # 7. Save summary JSON
        self._save_json_output()

        # 8. Optional Telegram / Discord alerts
        await self.notifier.notify(self.all_signals, self.market_regime)

        logger.info("Screening complete!")

    async def _discover_symbols(self):
        """Discover symbols from Binance (with CoinGecko fallback)."""
        discovery_cfg = self.config["data"]["discovery"]

        if not discovery_cfg.get("enabled", True):
            logger.info("Symbol discovery disabled, using static CoinGecko symbols")
            return

        all_symbols: Set[str] = set()
        binance_success = False

        if discovery_cfg.get("primary_source", "binance") == "binance":
            modes = discovery_cfg.get("modes", ["top_volume", "top_gainers"])
            for mode in modes:
                try:
                    symbols = await self.binance.discover_symbols(mode)
                    if symbols:
                        all_symbols.update(symbols)
                        binance_success = True
                except Exception as e:
                    logger.error(f"Binance discovery error for {mode}: {e}")

        all_symbols.update({"BTCUSDT", "ETHUSDT", "SOLUSDT"})

        if not binance_success or len(all_symbols) < 10:
            logger.info("Binance discovery insufficient, falling back to CoinGecko...")
            try:
                cg_data = await self.coingecko.get_all_markets()
                for symbol in cg_data.keys():
                    all_symbols.add(self._cg_to_binance(symbol))
                logger.info(f"CoinGecko fallback added symbols (total={len(all_symbols)})")
            except Exception as e:
                logger.error(f"CoinGecko fallback also failed: {e}")

        all_symbols = self._filter_symbols(all_symbols, discovery_cfg)

        max_symbols = discovery_cfg.get("max_total_symbols", 80)
        if len(all_symbols) > max_symbols:
            ticker_map = self.binance._ticker_map
            ordered = sorted(
                all_symbols,
                key=lambda s: (
                    s in {"BTCUSDT", "ETHUSDT", "SOLUSDT"},
                    ticker_map[s].quote_volume_24h if s in ticker_map else 0.0,
                ),
                reverse=True,
            )
            all_symbols = set(ordered[:max_symbols])

        self.discovered_symbols = all_symbols
        logger.info(f"Total discovered symbols: {len(self.discovered_symbols)}")

    def _filter_symbols(self, symbols: Set[str], discovery_cfg: dict) -> Set[str]:
        stables = {
            "USDT", "USDC", "BUSD", "TUSD", "FDUSD", "PYUSD", "DAI",
            "USDP", "USDE", "EUR", "AEUR", "EURI", "XUSD", "USD1", "RLUSD",
        }
        leverage_tokens = ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT", "3LUSDT", "3SUSDT", "5LUSDT", "5SUSDT")
        filtered = set()

        for sym in symbols:
            base = sym
            for q in ("USDT", "USDC", "BUSD"):
                if sym.endswith(q):
                    base = sym[: -len(q)]
                    break

            if discovery_cfg.get("exclude_stablecoins", True) and base in stables:
                continue
            if discovery_cfg.get("exclude_leverage_tokens", True) and sym.endswith(leverage_tokens):
                continue
            filtered.add(sym)

        return filtered

    async def _fetch_market_data(self) -> Dict[str, pd.DataFrame]:
        market_data: Dict[str, pd.DataFrame] = {}
        binance_cfg = self.config["data"]["binance"]
        interval = binance_cfg.get("interval", "1h")
        days = binance_cfg.get("days_history", 45)
        min_price = self.config["data"]["discovery"].get("min_price_usd", 0.0000001)

        symbols_list = sorted(self.discovered_symbols)
        if binance_cfg.get("enabled", True) and symbols_list:
            logger.info(f"Fetching Binance 1h market data for {len(symbols_list)} symbols...")
            fetched = await self.binance.get_multiple_market_data(symbols_list, interval, days)
            for symbol, data in fetched.items():
                if data.current_price >= min_price and not data.ohlcv.empty:
                    market_data[symbol] = data.ohlcv
                    self.symbol_24h_stats[symbol] = {
                        "price_change_pct_24h": round(float(data.price_change_pct_24h), 2),
                        "quote_volume_24h": round(float(data.quote_volume_24h), 2),
                        "source": "binance",
                    }

        if self.config["data"]["coingecko"].get("enabled", True) and len(market_data) < 10:
            logger.info("Supplementing market data from CoinGecko...")
            try:
                cg_data = await self.coingecko.get_all_markets()
                for symbol, data in cg_data.items():
                    binance_symbol = self._cg_to_binance(symbol)
                    if binance_symbol not in market_data and not data.ohlcv.empty:
                        market_data[binance_symbol] = data.ohlcv
                        self.symbol_24h_stats[binance_symbol] = {
                            "price_change_pct_24h": round(float(data.price_change_pct_24h), 2),
                            "quote_volume_24h": round(float(data.volume_24h), 2),
                            "source": "coingecko",
                        }
            except Exception as e:
                logger.error(f"CoinGecko fetch error: {e}")

        logger.info(f"Final 1h market data loaded: {len(market_data)} symbols")
        return market_data

    async def _fetch_sniper_15m_data(
        self, market_data_1h: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """Fetch 15m klines for top liquid perpetual pairs (for tight-SL high-leverage sniper)."""
        sniper_cfg = self.config["strategies"].get("high_lev_sniper", {}).get("params", {})
        max_sniper_symbols = int(sniper_cfg.get("max_symbols", 30))

        # Prioritize symbols that have live perpetual futures feeds + highest 24h volume
        ranked = sorted(
            market_data_1h.keys(),
            key=lambda s: (
                s in self.live_futures.snapshots,
                self.symbol_24h_stats.get(s, {}).get("quote_volume_24h", 0.0),
            ),
            reverse=True,
        )[:max_sniper_symbols]

        if not ranked:
            return {}

        logger.info(f"Fetching Binance 15m sniper data for top {len(ranked)} liquid perp pairs...")
        fetched = await self.binance.get_multiple_market_data(ranked, interval="15m", days=11)
        return {sym: data.ohlcv for sym, data in fetched.items() if not data.ohlcv.empty}

    async def _fetch_scalp_5m_data(
        self, market_data_1h: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """Fetch 5m klines (~1000 bars = 3.5d) for top ultra-liquid pairs (50x Scalp & 100x Limit Precision)."""
        c50 = int(self.config["strategies"].get("scalp_50x", {}).get("params", {}).get("max_symbols", 25))
        c100 = int(self.config["strategies"].get("ultra_100x", {}).get("params", {}).get("max_symbols", 15))
        max_5m_symbols = max(c50, c100)

        ranked = sorted(
            market_data_1h.keys(),
            key=lambda s: (
                s in {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"},
                s in self.live_futures.snapshots,
                self.symbol_24h_stats.get(s, {}).get("quote_volume_24h", 0.0),
            ),
            reverse=True,
        )[:max_5m_symbols]

        if not ranked:
            return {}

        logger.info(f"Fetching Binance 5m data for top {len(ranked)} ultra-liquid perp pairs...")
        fetched = await self.binance.get_multiple_market_data(ranked, interval="5m", days=4)
        return {sym: data.ohlcv for sym, data in fetched.items() if not data.ohlcv.empty}

    def _cg_to_binance(self, cg_symbol: str) -> str:
        mapping = {
            "bitcoin": "BTCUSDT",
            "ethereum": "ETHUSDT",
            "solana": "SOLUSDT",
            "bonk": "BONKUSDT",
            "dogwifhat": "WIFUSDT",
            "popcat": "POPCATUSDT",
            "jupiter-exchange-solana": "JUPUSDT",
            "render-token": "RENDERUSDT",
            "fetch-ai": "FETUSDT",
            "near": "NEARUSDT",
        }
        return mapping.get(cg_symbol, cg_symbol.upper() + "USDT")

    async def _run_backtests(
        self,
        market_data_1h: Dict[str, pd.DataFrame],
        market_data_15m: Dict[str, pd.DataFrame],
        market_data_5m: Dict[str, pd.DataFrame] = None,
    ):
        """Run walk-forward backtests across 1h, 15m sniper, and 5m 50x/100x strategies."""
        market_data_5m = market_data_5m or {}
        max_bt_symbols = self.config.get("backtest", {}).get("max_symbols", 40)
        ranked_1h = sorted(
            market_data_1h.keys(),
            key=lambda s: self.symbol_24h_stats.get(s, {}).get("quote_volume_24h", 0.0),
            reverse=True,
        )[:max_bt_symbols]
        ranked_5m = sorted(
            market_data_5m.keys(),
            key=lambda s: self.symbol_24h_stats.get(s, {}).get("quote_volume_24h", 0.0),
            reverse=True,
        )

        for strategy_name, strategy in self.strategies.items():
            if strategy_name in ("scalp_50x", "ultra_100x"):
                cap = int(self.config["strategies"].get(strategy_name, {}).get("params", {}).get("max_symbols", 20))
                symbols_to_test = ranked_5m[:cap]
                logger.info(f"Backtesting {strategy_name} (5m) across {len(symbols_to_test)} symbols...")
                for symbol in symbols_to_test:
                    df = market_data_5m[symbol]
                    if len(df) < 630:
                        continue
                    try:
                        result = run_symbol_backtest(strategy, df, symbol, self.config, timeframe="5m")
                        if result:
                            self.all_backtests.append(result)
                    except Exception as e:
                        logger.error(f"Backtest error {strategy_name}/{symbol}: {e}")
                continue

            if strategy_name == "high_lev_sniper":
                symbols_to_test = list(market_data_15m.keys())
                logger.info(f"Backtesting {strategy_name} (15m) across {len(symbols_to_test)} symbols...")
                for symbol in symbols_to_test:
                    df = market_data_15m[symbol]
                    if len(df) < 300:
                        continue
                    try:
                        result = run_symbol_backtest(strategy, df, symbol, self.config, timeframe="15m")
                        if result:
                            self.all_backtests.append(result)
                    except Exception as e:
                        logger.error(f"Backtest error {strategy_name}/{symbol}: {e}")
                continue

            logger.info(f"Backtesting {strategy_name} (1h) across {len(ranked_1h)} symbols...")
            for symbol in ranked_1h:
                df = market_data_1h[symbol]
                if len(df) < 100:
                    continue
                try:
                    result = run_symbol_backtest(strategy, df, symbol, self.config, timeframe="1h")
                    if result:
                        self.all_backtests.append(result)
                except Exception as e:
                    logger.error(f"Backtest error {strategy_name}/{symbol}: {e}")

    async def _generate_signals(
        self,
        market_data_1h: Dict[str, pd.DataFrame],
        market_data_15m: Dict[str, pd.DataFrame],
        market_data_5m: Dict[str, pd.DataFrame],
        pm_markets: List,
    ):
        """Generate current signals across 1h (5x-15x), 15m (20x-35x), and 5m (50x Scalp & 100x Limit)."""
        screening_cfg = self.config["screening"]
        mtf_enabled = self.config.get("multi_timeframe", {}).get("enabled", True)
        futures_cfg = self.config.get("futures", {})
        positive_bt_only = bool(screening_cfg.get("positive_backtest_only", False))

        # Precompute MTF context & Full 20+ Indicator TA Consensus per symbol once
        mtf_cache: Dict[str, Dict] = {}
        full_ta_cache: Dict[str, Dict] = {}
        for symbol, df in market_data_1h.items():
            if len(df) >= 65:
                if mtf_enabled:
                    mtf_cache[symbol] = analyze_mtf(df)
                try:
                    full_ta_cache[symbol] = summarize_full_ta(df)
                except Exception as e:
                    logger.debug(f"Full TA summary error for {symbol}: {e}")

        # Backtest lookup map + strategy-level aggregate edge
        bt_map: Dict[tuple, Dict] = {}
        strat_pf_acc: Dict[str, List[float]] = defaultdict(list)
        strat_exp_acc: Dict[str, List[float]] = defaultdict(list)
        for bt in self.all_backtests:
            ov = bt["overall"]
            bt_map[(bt["strategy"], bt["symbol"])] = {
                "win_rate": ov["win_rate"],
                "non_loss_rate": ov.get("non_loss_rate", ov["win_rate"]),
                "expectancy": ov["expectancy"],
                "sharpe": ov["sharpe_ratio"],
                "max_dd": ov["max_drawdown"],
                "profit_factor": ov["profit_factor"],
                "total_trades": ov["total_trades"],
                "passes_filters": bt.get("passes_filters", False),
                "leverage_sim": bt.get("leverage_sim", {}),
            }
            if ov.get("total_trades", 0) >= 3:
                strat_pf_acc[bt["strategy"]].append(float(ov["profit_factor"]))
                strat_exp_acc[bt["strategy"]].append(float(ov["expectancy"]))

        strat_avg_pf = {k: sum(v) / len(v) for k, v in strat_pf_acc.items() if v}
        strat_avg_exp = {k: sum(v) / len(v) for k, v in strat_exp_acc.items() if v}

        # Macro BTC Regime Gate (prevents 30+ altcoin LONGS getting wiped out during BTC dumps!)
        enforce_btc_gate = bool(screening_cfg.get("enforce_btc_regime_gate", True))
        btc_regime_str = str(self.market_regime.get("regime", "")).upper()
        btc_24h = float(self.market_regime.get("btc_24h_pct", 0.0))
        btc_1d = str(self.market_regime.get("tf_1d", "neutral"))
        btc_4h = str(self.market_regime.get("tf_4h", "neutral"))
        btc_bearish = (
            ("BEAR" in btc_regime_str)
            or (btc_1d == "bearish" and btc_24h <= -1.2)
            or (btc_24h <= -2.5)
        )
        btc_strong_bull = (
            ("RISK-ON" in btc_regime_str and btc_24h >= 1.5)
            or (btc_1d == "bullish" and btc_4h == "bullish" and btc_24h >= 2.0)
        )
        is_chop = "CHOP" in btc_regime_str or "SIDEWAYS" in btc_regime_str

        raw_crypto_signals: List[Signal] = []

        def _enrich_and_collect(symbol: str, strategy_name: str, signal: Signal, timeframe: str):
            stats_24h = self.symbol_24h_stats.get(symbol, {})
            coin_chg_24h = float(stats_24h.get("price_change_pct_24h", 0.0))
            is_mr = strategy_name in ("mean_reversion", "mean_reversion_scalp", "smart_ta_confluence")

            mtf_eval = None
            if mtf_enabled and symbol in mtf_cache:
                mtf_eval = evaluate_mtf_alignment(signal.direction, strategy_name, mtf_cache[symbol])
                # Hard MTF gate for intraday momentum/scalp (never fight both 4h & 1d)
                if (not is_mr) and mtf_eval.get("alignment") == "counter_trend":
                    return
                signal.confidence = max(0.1, min(0.90, signal.confidence + mtf_eval["confidence_adj"]))
                signal.metadata["mtf"] = mtf_eval

            # Strategy-Specific Macro BTC Regime Gate (regime-detection-and-adaptation):
            # - 1h Mean Reversion thrives on normal -2% to -5% dips; only halt Longs in severe panic (<= -6%)
            #   and halt Shorts in strong parabolic breakouts (>= +4%).
            # - 15m/5m Orderflow Momentum must align with BTC regime unless coin is a strong relative outperformer.
            if enforce_btc_gate:
                coin_4h = (mtf_eval or {}).get("tf_4h", "neutral")
                coin_1d = (mtf_eval or {}).get("tf_1d", "neutral")
                if is_mr:
                    if signal.direction == "long" and btc_24h <= -6.0:
                        return
                    if signal.direction == "short" and btc_24h >= 4.0:
                        return
                else:
                    if btc_bearish and signal.direction == "long":
                        strong_outperformer = (
                            (coin_chg_24h >= btc_24h + 4.0)
                            and coin_4h == "bullish"
                            and coin_1d == "bullish"
                        )
                        if not strong_outperformer:
                            return
                    elif btc_strong_bull and signal.direction == "short":
                        strong_underperformer = (
                            (coin_chg_24h <= btc_24h - 4.0)
                            and coin_4h == "bearish"
                            and coin_1d == "bearish"
                        )
                        if not strong_underperformer:
                            return

            # Funding Rate Crowding Filter (crypto-specific-strategy-pitfalls):
            # Block crowded longs (> +0.05%/8h) and crowded shorts (< -0.05%/8h)
            live_fut = self.live_futures.get(symbol)
            if live_fut is not None:
                fr = float(live_fut.funding_rate_8h)
                if signal.direction == "long" and fr > 0.0005:
                    return
                if signal.direction == "short" and fr < -0.0005:
                    return

            # Attach Full 20+ Indicator TA & Market Structure Consensus
            # Note: Mean-reversion Longs are intentionally oversold (low TA score), so only apply
            # directional TA veto to momentum/trend strategies!
            ta_summary = full_ta_cache.get(symbol)
            if ta_summary:
                signal.metadata["full_ta"] = ta_summary
                ta_score = int(ta_summary.get("score", 50))
                if is_mr:
                    if signal.direction == "long" and ta_score <= 35:
                        signal.confidence = min(0.90, signal.confidence + 0.03)
                    elif signal.direction == "short" and ta_score >= 65:
                        signal.confidence = min(0.90, signal.confidence + 0.03)
                else:
                    if signal.direction == "long":
                        if ta_score >= 65:
                            signal.confidence = min(0.90, signal.confidence + 0.04)
                        elif ta_score <= 38:
                            return  # Never fire momentum LONG when 20+ TA consensus is clearly bearish
                    elif signal.direction == "short":
                        if ta_score <= 35:
                            signal.confidence = min(0.90, signal.confidence + 0.04)
                        elif ta_score >= 62:
                            return  # Never fire momentum SHORT when 20+ TA consensus is clearly bullish

            # Positive Backtest Edge Gate + Honest Confidence Calibration
            bt_info = bt_map.get((strategy_name, symbol), {})
            bt_trades = int(bt_info.get("total_trades", 0))
            bt_exp = float(bt_info.get("expectancy", 0.0))
            bt_pf = float(bt_info.get("profit_factor", 0.0))
            is_bt_positive = bool(bt_trades >= 4 and bt_exp > 0.0 and bt_pf >= 1.08)

            if bt_trades >= 4:
                if positive_bt_only and not is_bt_positive:
                    return
                if is_bt_positive:
                    if bt_pf >= 1.5:
                        signal.confidence = min(0.90, signal.confidence + 0.05)
                    elif bt_pf >= 1.15:
                        signal.confidence = min(0.86, signal.confidence + 0.02)
                else:
                    signal.confidence = min(signal.confidence, 0.54)
            else:
                # No per-pair history: check strategy-wide edge & cap confidence honestly
                if positive_bt_only and strat_avg_exp.get(strategy_name, 0.0) < -0.0015:
                    return
                signal.confidence = min(signal.confidence, 0.72)

            if is_chop and not is_mr:
                signal.confidence = min(signal.confidence, 0.78)

            if signal.confidence < screening_cfg["min_confidence"]:
                return
            if signal.risk_reward < screening_cfg["min_risk_reward"]:
                return

            signal.metadata["timeframe"] = signal.metadata.get("timeframe", timeframe)
            signal.metadata["backtest"] = bt_info
            signal.metadata["positive_backtest"] = is_bt_positive
            signal.metadata["source"] = stats_24h.get("source", "binance")
            signal.metadata["change_24h_pct"] = stats_24h.get("price_change_pct_24h", 0.0)
            signal.metadata["volume_24h_usd"] = stats_24h.get("quote_volume_24h", 0.0)
            signal.metadata["position_size_pct"] = screening_cfg.get("default_position_size_pct", 0.02)

            if futures_cfg.get("enabled", False):
                signal_dict = signal.to_dict()
                portfolio_value = float(futures_cfg.get("portfolio_value_usdt", 1000.0))
                signal_dict = add_futures_to_signal(
                    signal_dict,
                    self.config,
                    portfolio_value=portfolio_value,
                    live_funding_rate=live_fut.funding_rate_8h if live_fut else None,
                    open_interest_usd=live_fut.open_interest_usd if live_fut else 0.0,
                    funding_source=f"live:{live_fut.source}" if live_fut else "estimated",
                )
                signal.metadata.update(signal_dict["metadata"])

            raw_crypto_signals.append(signal)

        # 1h strategies (5x-15x Swing/Intraday)
        for symbol, df in market_data_1h.items():
            if len(df) < 30:
                continue
            for strategy_name, strategy in self.strategies.items():
                if strategy_name in ("high_lev_sniper", "scalp_50x", "ultra_100x"):
                    continue
                try:
                    sig = strategy.generate_signal(df, symbol)
                    if sig:
                        _enrich_and_collect(symbol, strategy_name, sig, "1h")
                except Exception as e:
                    logger.error(f"Signal error {strategy_name}/{symbol}: {e}")

        # 15m High-Leverage Sniper signals (20x-35x)
        if "high_lev_sniper" in self.strategies:
            sniper_strat = self.strategies["high_lev_sniper"]
            for symbol, df_15m in market_data_15m.items():
                if len(df_15m) < 70:
                    continue
                try:
                    sig = sniper_strat.generate_signal(df_15m, symbol)
                    if sig:
                        _enrich_and_collect(symbol, "high_lev_sniper", sig, "15m")
                except Exception as e:
                    logger.error(f"Signal error high_lev_sniper/{symbol}: {e}")

        # 5m 50x Micro-Scalp & 100x Limit-Order Precision signals
        ranked_5m = sorted(
            (market_data_5m or {}).keys(),
            key=lambda s: self.symbol_24h_stats.get(s, {}).get("quote_volume_24h", 0.0),
            reverse=True,
        )
        if "scalp_50x" in self.strategies:
            s50 = self.strategies["scalp_50x"]
            cap50 = int(self.config["strategies"].get("scalp_50x", {}).get("params", {}).get("max_symbols", 25))
            for symbol in ranked_5m[:cap50]:
                df_5m = market_data_5m[symbol]
                if len(df_5m) < 220:
                    continue
                try:
                    sig = s50.generate_signal(df_5m, symbol, live_scan=True)
                    if sig:
                        _enrich_and_collect(symbol, "scalp_50x", sig, "5m")
                except Exception as e:
                    logger.error(f"Signal error scalp_50x/{symbol}: {e}")

        if "ultra_100x" in self.strategies:
            s100 = self.strategies["ultra_100x"]
            cap100 = int(self.config["strategies"].get("ultra_100x", {}).get("params", {}).get("max_symbols", 15))
            for symbol in ranked_5m[:cap100]:
                df_5m = market_data_5m[symbol]
                if len(df_5m) < 220:
                    continue
                try:
                    sig = s100.generate_signal(df_5m, symbol, live_scan=True)
                    if sig:
                        _enrich_and_collect(symbol, "ultra_100x", sig, "5m")
                except Exception as e:
                    logger.error(f"Signal error ultra_100x/{symbol}: {e}")

        # Cross-Strategy Confluence Scoring
        grouped = defaultdict(list)
        for sig in raw_crypto_signals:
            grouped[(sig.symbol, sig.direction)].append(sig.strategy)

        for sig in raw_crypto_signals:
            agreeing = sorted(set(grouped[(sig.symbol, sig.direction)]))
            count = len(agreeing)
            if count >= 2:
                boost = min(0.15, (count - 1) * 0.05)
                sig.confidence = min(0.98, sig.confidence + boost)
            sig.metadata["confluence"] = {
                "count": count,
                "strategies": agreeing,
                "is_confluent": count >= 2,
            }

        # Polymarket mispricing signals
        pm_signals: List[Signal] = []
        for market in pm_markets:
            misprice = self.polymarket.find_mispricing(market)
            if not misprice:
                continue
            first_price = list(misprice["prices"].values())[0]
            signal = Signal(
                symbol=market.condition_id,
                strategy="polymarket_arb",
                direction=misprice["direction"],
                entry_price=first_price,
                stop_loss=max(0.01, first_price * 0.98),
                take_profit=min(0.99, first_price * 1.02),
                confidence=min(0.95, 0.5 + misprice["edge_pct"] / 10.0),
                risk_reward=1.0,
                timestamp=datetime.now(timezone.utc),
                metadata={
                    "market_question": market.question,
                    "slug": market.slug,
                    "outcomes": misprice["outcomes"],
                    "prices": misprice["prices"],
                    "prob_sum": misprice["prob_sum"],
                    "edge_pct": misprice["edge_pct"],
                    "volume_24h": misprice["volume_24h"],
                    "liquidity": misprice["liquidity"],
                    "source": "polymarket",
                },
            )
            pm_signals.append(signal)

        # Rank crypto signals: boost positive backtest, confluence, MTF alignment, and high-lev sniper
        def _rank_key(s: Signal) -> float:
            conf_count = s.metadata.get("confluence", {}).get("count", 1)
            bt_exp = s.metadata.get("backtest", {}).get("expectancy", 0.0)
            mtf_align = s.metadata.get("mtf", {}).get("alignment", "neutral")
            mtf_mult = 1.1 if mtf_align == "aligned_all" else 1.05 if mtf_align == "aligned_4h" else 1.0
            bt_mult = 1.12 if s.metadata.get("positive_backtest", False) else 0.95
            return (
                s.confidence
                * (1.0 + 0.18 * (conf_count - 1))
                * (1.0 + max(bt_exp, 0.0) * 5.0)
                * mtf_mult
                * bt_mult
            )

        raw_crypto_signals.sort(key=_rank_key, reverse=True)
        top_n = int(screening_cfg.get("top_n", 65))

        # Guarantee balanced representation across all 4 leverage classes so 50x & 100x setups
        # are never drowned out by 1h swing signals
        selected_crypto: List[Signal] = []
        seen_ids = set()
        for cls_name, quota in (("ultra_100x", 12), ("scalp_50x", 14), ("sniper_20x_35x", 14)):
            picked = [s for s in raw_crypto_signals if s.metadata.get("leverage_class") == cls_name][:quota]
            for s in picked:
                key_id = (s.symbol, s.strategy, s.direction)
                if key_id not in seen_ids:
                    seen_ids.add(key_id)
                    selected_crypto.append(s)

        for s in raw_crypto_signals:
            if len(selected_crypto) >= top_n:
                break
            key_id = (s.symbol, s.strategy, s.direction)
            if key_id not in seen_ids:
                seen_ids.add(key_id)
                selected_crypto.append(s)

        selected_crypto.sort(key=_rank_key, reverse=True)
        self.all_signals = selected_crypto + pm_signals[:15]

        sniper_count = sum(1 for s in selected_crypto if s.strategy == "high_lev_sniper")
        s50_count = sum(1 for s in selected_crypto if s.strategy == "scalp_50x")
        s100_count = sum(1 for s in selected_crypto if s.strategy == "ultra_100x")
        confluent_pairs = sum(1 for k, v in grouped.items() if len(set(v)) >= 2)
        logger.info(
            f"Generated {len(self.all_signals)} signals "
            f"({len(selected_crypto)} crypto [15m sniper: {sniper_count}, 5m 50x: {s50_count}, 5m 100x limit: {s100_count}], "
            f"{len(pm_signals[:15])} polymarket, {confluent_pairs} confluent pairs)"
        )

    def _save_json_output(self):
        """Save summary JSON metadata including aggregated leveraged backtest survival metrics."""
        strategy_stats = {}
        lev_accum = defaultdict(lambda: defaultdict(lambda: {
            "count": 0, "liquidations": 0, "total_trades": 0,
            "avg_return_pct": 0.0, "avg_dd_pct": 0.0, "survived": 0, "avg_wr": 0.0
        }))

        for bt in self.all_backtests:
            key = bt["strategy"]
            if key not in strategy_stats:
                strategy_stats[key] = {
                    "symbols": 0,
                    "timeframe": bt.get("timeframe", "1h"),
                    "total_trades": 0,
                    "avg_win_rate": 0.0,
                    "avg_expectancy": 0.0,
                    "avg_sharpe": 0.0,
                    "avg_profit_factor": 0.0,
                    "avg_max_dd": 0.0,
                }
            s = strategy_stats[key]
            s["symbols"] += 1
            s["total_trades"] += bt["overall"]["total_trades"]
            s["avg_win_rate"] += bt["overall"]["win_rate"]
            s["avg_expectancy"] += bt["overall"]["expectancy"]
            s["avg_sharpe"] += bt["overall"]["sharpe_ratio"]
            s["avg_profit_factor"] += bt["overall"]["profit_factor"]
            s["avg_max_dd"] += bt["overall"]["max_drawdown"]

            for lev_label, sim in bt.get("leverage_sim", {}).items():
                la = lev_accum[key][lev_label]
                la["count"] += 1
                la["total_trades"] += int(sim.get("total_trades", 0))
                la["liquidations"] += int(sim.get("liquidations", 0))
                la["avg_return_pct"] += float(sim.get("total_return_pct", 0.0))
                la["avg_dd_pct"] += float(sim.get("max_drawdown_pct", 0.0))
                la["avg_wr"] += float(sim.get("win_rate", 0.0))
                if sim.get("survived", False):
                    la["survived"] += 1

        for key, s in strategy_stats.items():
            if s["symbols"] > 0:
                s["avg_win_rate"] = round(s["avg_win_rate"] / s["symbols"], 4)
                s["avg_expectancy"] = round(s["avg_expectancy"] / s["symbols"], 4)
                s["avg_sharpe"] = round(s["avg_sharpe"] / s["symbols"], 2)
                s["avg_profit_factor"] = round(s["avg_profit_factor"] / s["symbols"], 2)
                s["avg_max_dd"] = round(s["avg_max_dd"] / s["symbols"], 4)

            lev_summary = {}
            for lev_label, la in lev_accum[key].items():
                c = max(1, la["count"])
                lev_summary[lev_label] = {
                    "avg_win_rate": round(la["avg_wr"] / c, 4),
                    "total_liquidations": int(la["liquidations"]),
                    "liq_rate": round(la["liquidations"] / max(1, la["total_trades"]), 4),
                    "avg_return_pct": round(la["avg_return_pct"] / c, 2),
                    "avg_max_dd_pct": round(la["avg_dd_pct"] / c, 2),
                    "survival_rate": round(la["survived"] / c, 4),
                }
            s["leverage_sim"] = lev_summary

        self.json_cache.save(
            "summary.json",
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "market_regime": self.market_regime,
                "total_signals": len(self.all_signals),
                "total_backtests": len(self.all_backtests),
                "discovered_symbols": len(self.discovered_symbols),
                "live_futures_pairs": len(self.live_futures.snapshots),
                "strategy_stats": strategy_stats,
            },
        )


async def main():
    screener = StrategyScreener()
    await screener.run_screening()


if __name__ == "__main__":
    asyncio.run(main())
