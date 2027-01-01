"""Main Screener Orchestrator - Multi-Timeframe, Live Funding/OI, Confluence & Alerts"""

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Set

import pandas as pd
import yaml
from loguru import logger

from src.alerts.notifier import AlertNotifier
from src.backtest.engine import run_symbol_backtest
from src.dashboard.generate import generate_dashboard
from src.data.binance import BinanceClient
from src.data.cache import JSONCache
from src.data.coingecko import CoinGeckoClient
from src.data.futures_data import LiveFuturesClient
from src.data.polymarket import PolymarketClient
from src.strategies import (
    BreakoutStrategy,
    MeanReversionScalpStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    TrendFollowingStrategy,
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
        self.json_cache = JSONCache("docs")

        # Strategies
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
        }
        for name, cls in mapping.items():
            if strat_configs.get(name, {}).get("enabled", False):
                strategies[name] = cls(self.config)
        return strategies

    async def run_screening(self):
        """Main screening pipeline."""
        logger.info("Starting strategy screening...")

        # 1. Discover symbols dynamically & prefetch live funding/OI in parallel
        await asyncio.gather(
            self._discover_symbols(),
            self.live_futures.fetch_all(),
            return_exceptions=True,
        )

        # 2. Fetch market data for discovered symbols
        market_data = await self._fetch_market_data()
        logger.info(f"Got market data for {len(market_data)} symbols")

        # Compute overall market regime from BTCUSDT
        btc_df = market_data.get("BTCUSDT")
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

        # 4. Run walk-forward backtests
        logger.info("Running walk-forward backtests...")
        await self._run_backtests(market_data)
        logger.info(f"Completed {len(self.all_backtests)} backtest runs")

        # 5. Generate current signals (with MTF, Live Funding/OI, and Confluence)
        logger.info("Generating signals...")
        await self._generate_signals(market_data, pm_markets)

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

        # Always include major benchmarks so market regime & core coins are present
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

        max_symbols = discovery_cfg.get("max_total_symbols", 100)
        if len(all_symbols) > max_symbols:
            # Keep BTC/ETH/SOL plus highest-volume symbols deterministically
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
        """Exclude stablecoins, wrapped stables, and leveraged tokens."""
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

            if discovery_cfg.get("exclude_leverage_tokens", True):
                if sym.endswith(leverage_tokens):
                    continue

            filtered.add(sym)

        return filtered

    async def _fetch_market_data(self) -> Dict[str, pd.DataFrame]:
        """Fetch OHLCV data for discovered symbols concurrently."""
        market_data: Dict[str, pd.DataFrame] = {}
        binance_cfg = self.config["data"]["binance"]
        interval = binance_cfg.get("interval", "1h")
        days = binance_cfg.get("days_history", 45)
        min_price = self.config["data"]["discovery"].get("min_price_usd", 0.000001)

        symbols_list = sorted(self.discovered_symbols)
        if binance_cfg.get("enabled", True) and symbols_list:
            logger.info(f"Fetching Binance market data for {len(symbols_list)} symbols...")
            fetched = await self.binance.get_multiple_market_data(symbols_list, interval, days)
            for symbol, data in fetched.items():
                if data.current_price >= min_price and not data.ohlcv.empty:
                    market_data[symbol] = data.ohlcv
                    self.symbol_24h_stats[symbol] = {
                        "price_change_pct_24h": round(float(data.price_change_pct_24h), 2),
                        "quote_volume_24h": round(float(data.quote_volume_24h), 2),
                        "source": "binance",
                    }

        # Use CoinGecko only when Binance didn't cover major symbols or failed completely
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

        logger.info(f"Final market data loaded: {len(market_data)} symbols")
        return market_data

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

    async def _run_backtests(self, market_data: Dict[str, pd.DataFrame]):
        """Run walk-forward backtests for top liquid symbols across all strategies."""
        max_bt_symbols = self.config.get("backtest", {}).get("max_symbols", 40)
        # Prioritize highest volume symbols for fast, representative walk-forward backtesting
        ranked_symbols = sorted(
            market_data.keys(),
            key=lambda s: self.symbol_24h_stats.get(s, {}).get("quote_volume_24h", 0.0),
            reverse=True,
        )[:max_bt_symbols]

        for strategy_name, strategy in self.strategies.items():
            logger.info(f"Backtesting {strategy_name} across {len(ranked_symbols)} symbols...")
            for symbol in ranked_symbols:
                df = market_data[symbol]
                if len(df) < 100:
                    continue
                try:
                    result = run_symbol_backtest(strategy, df, symbol, self.config)
                    if result:
                        self.all_backtests.append(result)
                except Exception as e:
                    logger.error(f"Backtest error {strategy_name}/{symbol}: {e}")

    async def _generate_signals(self, market_data: Dict[str, pd.DataFrame], pm_markets: List):
        """Generate current signals with MTF alignment, live funding/OI, and cross-strategy confluence."""
        screening_cfg = self.config["screening"]
        mtf_enabled = self.config.get("multi_timeframe", {}).get("enabled", True)
        futures_cfg = self.config.get("futures", {})

        # Precompute MTF context per symbol once
        mtf_cache: Dict[str, Dict] = {}
        if mtf_enabled:
            for symbol, df in market_data.items():
                if len(df) >= 60:
                    mtf_cache[symbol] = analyze_mtf(df)

        # Precompute backtest lookup map
        bt_map: Dict[tuple, Dict] = {}
        for bt in self.all_backtests:
            bt_map[(bt["strategy"], bt["symbol"])] = {
                "win_rate": bt["overall"]["win_rate"],
                "expectancy": bt["overall"]["expectancy"],
                "sharpe": bt["overall"]["sharpe_ratio"],
                "max_dd": bt["overall"]["max_drawdown"],
                "profit_factor": bt["overall"]["profit_factor"],
                "total_trades": bt["overall"]["total_trades"],
                "passes_filters": bt.get("passes_filters", False),
            }

        raw_crypto_signals: List[Signal] = []

        for symbol, df in market_data.items():
            if len(df) < 30:
                continue

            stats_24h = self.symbol_24h_stats.get(symbol, {})
            live_fut = self.live_futures.get(symbol)

            for strategy_name, strategy in self.strategies.items():
                try:
                    signal = strategy.generate_signal(df, symbol)
                    if not signal:
                        continue

                    # Apply Multi-Timeframe analysis & confidence adjustment
                    if mtf_enabled and symbol in mtf_cache:
                        mtf_eval = evaluate_mtf_alignment(
                            signal.direction, strategy_name, mtf_cache[symbol]
                        )
                        signal.confidence = max(
                            0.1, min(0.95, signal.confidence + mtf_eval["confidence_adj"])
                        )
                        signal.metadata["mtf"] = mtf_eval

                    if signal.confidence < screening_cfg["min_confidence"]:
                        continue
                    if signal.risk_reward < screening_cfg["min_risk_reward"]:
                        continue

                    signal.metadata["backtest"] = bt_map.get((strategy_name, symbol), {})
                    signal.metadata["source"] = stats_24h.get("source", "binance")
                    signal.metadata["change_24h_pct"] = stats_24h.get("price_change_pct_24h", 0.0)
                    signal.metadata["volume_24h_usd"] = stats_24h.get("quote_volume_24h", 0.0)
                    signal.metadata["position_size_pct"] = screening_cfg.get(
                        "default_position_size_pct", 0.02
                    )

                    # Attach Futures risk + Live Funding Rate & Open Interest
                    if futures_cfg.get("enabled", False):
                        signal_dict = signal.to_dict()
                        portfolio_value = float(futures_cfg.get("portfolio_value_usdt", 100.0))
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
                except Exception as e:
                    logger.error(f"Signal error {strategy_name}/{symbol}: {e}")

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

        # Rank crypto signals by composite conviction: confidence × confluence × backtest bonus
        def _rank_key(s: Signal) -> float:
            conf_count = s.metadata.get("confluence", {}).get("count", 1)
            bt_exp = s.metadata.get("backtest", {}).get("expectancy", 0.0)
            mtf_align = s.metadata.get("mtf", {}).get("alignment", "neutral")
            mtf_mult = 1.1 if mtf_align == "aligned_all" else 1.05 if mtf_align == "aligned_4h" else 1.0
            return s.confidence * (1.0 + 0.18 * (conf_count - 1)) * (1.0 + max(bt_exp, 0.0) * 5.0) * mtf_mult

        raw_crypto_signals.sort(key=_rank_key, reverse=True)
        top_n = int(screening_cfg.get("top_n", 40))
        self.all_signals = raw_crypto_signals[:top_n] + pm_signals[:15]

        confluent_pairs = sum(1 for k, v in grouped.items() if len(set(v)) >= 2)
        logger.info(
            f"Generated {len(self.all_signals)} signals "
            f"({len(raw_crypto_signals[:top_n])} crypto, {len(pm_signals[:15])} polymarket, "
            f"{confluent_pairs} confluent pairs)"
        )

    def _save_json_output(self):
        """Save summary JSON metadata alongside dashboard exports."""
        strategy_stats = {}
        for bt in self.all_backtests:
            key = bt["strategy"]
            if key not in strategy_stats:
                strategy_stats[key] = {
                    "symbols": 0,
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

        for s in strategy_stats.values():
            if s["symbols"] > 0:
                s["avg_win_rate"] = round(s["avg_win_rate"] / s["symbols"], 4)
                s["avg_expectancy"] = round(s["avg_expectancy"] / s["symbols"], 4)
                s["avg_sharpe"] = round(s["avg_sharpe"] / s["symbols"], 2)
                s["avg_profit_factor"] = round(s["avg_profit_factor"] / s["symbols"], 2)
                s["avg_max_dd"] = round(s["avg_max_dd"] / s["symbols"], 4)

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
