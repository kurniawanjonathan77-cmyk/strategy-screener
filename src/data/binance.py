"""Binance Data Source - Public Market Data API (geo-block resilient, async batched)"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Dict, List, Optional, Set, Tuple

import aiohttp
import pandas as pd
from loguru import logger

from src.data.cache import Cache


@dataclass
class MarketData:
    symbol: str
    name: str
    current_price: float
    price_change_24h: float
    price_change_pct_24h: float
    volume_24h: float
    quote_volume_24h: float
    ohlcv: pd.DataFrame
    last_updated: datetime
    bid_price: float = 0.0
    ask_price: float = 0.0
    spread_pct: float = 0.0
    min_notional: float = 0.0
    step_size: float = 0.0
    tick_size: float = 0.0


@dataclass
class SymbolInfo:
    symbol: str
    base_asset: str
    quote_asset: str
    status: str
    volume_24h: float
    price_change_pct_24h: float
    quote_volume_24h: float
    last_price: float = 0.0
    price_change_24h: float = 0.0
    high_24h: float = 0.0
    low_24h: float = 0.0
    bid_price: float = 0.0
    ask_price: float = 0.0
    spread_pct: float = 0.0
    min_notional: float = 0.0
    step_size: float = 0.0
    tick_size: float = 0.0


def resample_ohlcv(df: pd.DataFrame, rule: str = "4h") -> pd.DataFrame:
    """Resample OHLCV DataFrame to a higher timeframe (e.g., '4h', '1D') without extra API calls."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    resampled = (
        df.resample(rule)
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna()
    )
    return resampled


class BinanceClient:
    # data-api.binance.vision is Binance's official unrestricted public market data mirror
    # (works on US GitHub Actions runners without HTTP 451 geo-blocking).
    DEFAULT_ENDPOINTS = [
        "https://data-api.binance.vision",
        "https://api.binance.com",
        "https://api1.binance.com",
        "https://api2.binance.com",
        "https://api3.binance.com",
        "https://api4.binance.com",
    ]

    def __init__(self, config: dict):
        self.config = config["data"]["binance"]
        self.cache = Cache(config["data"]["cache"])

        configured_endpoints = self.config.get("endpoints")
        if configured_endpoints:
            # Always keep data-api.binance.vision at the front unless already present
            endpoints = list(configured_endpoints)
            if "https://data-api.binance.vision" not in endpoints:
                endpoints.insert(0, "https://data-api.binance.vision")
            self.endpoints = endpoints
        else:
            self.endpoints = list(self.DEFAULT_ENDPOINTS)

        self.base_url = self.endpoints[0]
        self.futures_url = self.config.get("futures_url", "https://fapi.binance.com")
        # Sort longest-first so suffix matching is unambiguous
        self.quote_assets = sorted(
            self.config.get("quote_assets", ["USDT", "USDC"]),
            key=len,
            reverse=True,
        )
        self.min_volume_usd = self.config.get("min_volume_usd", 1_000_000)
        self.max_symbols = self.config.get("max_symbols", 100)
        self.max_concurrency = self.config.get("max_concurrency", 8)

        self._endpoint_index = 0
        self._blocked_endpoints: Set[str] = set()
        self._ticker_map: Dict[str, SymbolInfo] = {}
        self._symbol_filters: Dict[str, Dict[str, float]] = {}

    def _split_symbol(self, symbol: str) -> Optional[Tuple[str, str]]:
        """Split a Binance symbol into (base_asset, quote_asset) if it matches configured quotes."""
        for quote in self.quote_assets:
            if symbol.endswith(quote) and len(symbol) > len(quote):
                return symbol[: -len(quote)], quote
        return None

    def _pick_next_endpoint(self) -> Optional[str]:
        """Rotate to the next non-blocked endpoint."""
        for _ in range(len(self.endpoints)):
            self._endpoint_index = (self._endpoint_index + 1) % len(self.endpoints)
            candidate = self.endpoints[self._endpoint_index]
            if candidate not in self._blocked_endpoints:
                self.base_url = candidate
                logger.warning(f"Switched Binance endpoint to: {self.base_url}")
                return candidate
        return None

    async def _fetch(self, session: aiohttp.ClientSession, path: str, params: dict = None):
        """Fetch JSON from Binance with instant failover on HTTP 451/403 geo-blocks."""
        if len(self._blocked_endpoints) >= len(self.endpoints):
            raise RuntimeError("All Binance endpoints are blocked or unreachable")

        if self.base_url in self._blocked_endpoints:
            if not self._pick_next_endpoint():
                raise RuntimeError("All Binance endpoints are blocked or unreachable")

        tried = 0
        max_attempts = len(self.endpoints)

        while tried < max_attempts:
            tried += 1
            url = f"{self.base_url}{path}"
            try:
                async with session.get(
                    url,
                    params=params,
                    timeout=aiohttp.ClientTimeout(total=12),
                ) as resp:
                    if resp.status in (451, 403):
                        logger.warning(
                            f"Binance endpoint {self.base_url} returned HTTP {resp.status} (geo-blocked); disabling endpoint"
                        )
                        self._blocked_endpoints.add(self.base_url)
                        if not self._pick_next_endpoint():
                            raise aiohttp.ClientResponseError(
                                resp.request_info,
                                resp.history,
                                status=resp.status,
                                message="All Binance endpoints geo-blocked",
                            )
                        continue

                    if resp.status == 429:
                        retry_after = min(int(resp.headers.get("Retry-After", "5")), 15)
                        logger.warning(f"Binance rate limited (429), sleeping {retry_after}s")
                        await asyncio.sleep(retry_after)
                        continue

                    if resp.status == 400:
                        # Invalid symbol or parameter; don't rotate endpoint
                        text = await resp.text()
                        raise ValueError(f"Binance 400 for {path} {params}: {text[:120]}")

                    resp.raise_for_status()
                    return await resp.json()

            except ValueError:
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                logger.warning(f"Binance endpoint {self.base_url} error: {e}")
                if not self._pick_next_endpoint():
                    raise
                await asyncio.sleep(0.5)

        raise RuntimeError(f"Failed to fetch {path} after {max_attempts} endpoint attempts")

    @staticmethod
    def _parse_symbol_filters(raw_filters: List[dict]) -> Dict[str, float]:
        """Extract min_notional, step_size, and tick_size from Binance exchangeInfo filters."""
        min_notional = 0.0
        step_size = 0.0
        tick_size = 0.0
        for flt in raw_filters or []:
            ftype = flt.get("filterType", "")
            if ftype == "LOT_SIZE":
                try:
                    val = float(flt.get("stepSize", 0) or 0)
                    if math.isfinite(val) and val > 0:
                        step_size = val
                except (ValueError, TypeError):
                    pass
            elif ftype == "PRICE_FILTER":
                try:
                    val = float(flt.get("tickSize", 0) or 0)
                    if math.isfinite(val) and val > 0:
                        tick_size = val
                except (ValueError, TypeError):
                    pass
            elif ftype in ("MIN_NOTIONAL", "NOTIONAL"):
                try:
                    val = float(flt.get("notional", flt.get("minNotional", 0)) or 0)
                    if math.isfinite(val) and val > 0:
                        min_notional = val
                except (ValueError, TypeError):
                    pass
        return {
            "min_notional": min_notional,
            "step_size": step_size,
            "tick_size": tick_size,
        }

    async def get_exchange_info(self) -> List[SymbolInfo]:
        """Get all active trading pairs and live LOT_SIZE / PRICE_FILTER / MIN_NOTIONAL filters."""
        cache_key = "binance_exchange_info_v2"
        cached = self.cache.get(cache_key)
        if cached:
            if not self._symbol_filters:
                for s in cached:
                    if s.min_notional > 0 or s.step_size > 0 or s.tick_size > 0:
                        self._symbol_filters[s.symbol] = {
                            "min_notional": s.min_notional,
                            "step_size": s.step_size,
                            "tick_size": s.tick_size,
                            "source": "binance_cached",
                        }
            return cached

        async with aiohttp.ClientSession() as session:
            # Prefer USDT-M Futures exchangeInfo for live futures MIN_NOTIONAL & stepSize;
            # fall back gracefully to unrestricted spot mirror if fapi is geo-blocked (HTTP 451).
            futures_filters: Dict[str, Dict[str, float]] = {}
            try:
                async with session.get(
                    f"{self.futures_url}/fapi/v1/exchangeInfo",
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as fresp:
                    if fresp.status == 200:
                        fdata = await fresp.json()
                        for s in fdata.get("symbols", []):
                            if s.get("status") == "TRADING" and s.get("quoteAsset") in self.quote_assets:
                                futures_filters[s["symbol"]] = self._parse_symbol_filters(s.get("filters", []))
            except Exception as e:
                logger.debug(f"Binance futures exchangeInfo unavailable, using spot mirror filters: {e}")

            data = await self._fetch(session, "/api/v3/exchangeInfo")

        symbols = []
        for s in data.get("symbols", []):
            if s.get("status") == "TRADING" and s.get("quoteAsset") in self.quote_assets:
                sym = s["symbol"]
                spot_f = self._parse_symbol_filters(s.get("filters", []))
                fut_f = futures_filters.get(sym, {})
                min_not = fut_f.get("min_notional") or spot_f.get("min_notional") or 0.0
                step_sz = fut_f.get("step_size") or spot_f.get("step_size") or 0.0
                tick_sz = fut_f.get("tick_size") or spot_f.get("tick_size") or 0.0
                self._symbol_filters[sym] = {
                    "min_notional": min_not,
                    "step_size": step_sz,
                    "tick_size": tick_sz,
                    "source": "binance_futures" if fut_f.get("min_notional") else "binance_spot",
                }
                symbols.append(
                    SymbolInfo(
                        symbol=sym,
                        base_asset=s["baseAsset"],
                        quote_asset=s["quoteAsset"],
                        status=s["status"],
                        volume_24h=0.0,
                        price_change_pct_24h=0.0,
                        quote_volume_24h=0.0,
                        min_notional=min_not,
                        step_size=step_sz,
                        tick_size=tick_sz,
                    )
                )

        # Preserve filters for futures-only symbols absent from spot exchangeInfo
        for sym, fut_f in futures_filters.items():
            if sym not in self._symbol_filters:
                self._symbol_filters[sym] = {
                    "min_notional": fut_f.get("min_notional", 0.0),
                    "step_size": fut_f.get("step_size", 0.0),
                    "tick_size": fut_f.get("tick_size", 0.0),
                    "source": "binance_futures",
                }

        self.cache.set(cache_key, symbols)
        return symbols

    def get_symbol_filters(self, symbol: str) -> Dict[str, float]:
        """Return cached exchangeInfo filters (min_notional, step_size, tick_size) for symbol."""
        return dict(self._symbol_filters.get(symbol, {}))

    async def get_24h_tickers(self, session: Optional[aiohttp.ClientSession] = None) -> List[SymbolInfo]:
        """Get 24h ticker statistics for all pairs in a single request."""
        cache_key = "binance_24h_tickers"
        cached = self.cache.get(cache_key)
        if cached:
            self._ticker_map = {t.symbol: t for t in cached}
            return cached

        own_session = session is None
        if own_session:
            session = aiohttp.ClientSession()

        try:
            data = await self._fetch(session, "/api/v3/ticker/24hr")
        finally:
            if own_session:
                await session.close()

        tickers: List[SymbolInfo] = []
        for t in data:
            sym = t.get("symbol", "")
            split = self._split_symbol(sym)
            if not split:
                continue
            base_asset, quote_asset = split
            try:
                last_price = float(t.get("lastPrice", 0))
                if last_price <= 0:
                    continue
                bid_price = float(t.get("bidPrice", 0) or 0)
                ask_price = float(t.get("askPrice", 0) or 0)
                mid = (bid_price + ask_price) / 2.0 if (bid_price > 0 and ask_price >= bid_price) else 0.0
                spread_pct = ((ask_price - bid_price) / mid * 100.0) if mid > 0 else 0.0
                tickers.append(
                    SymbolInfo(
                        symbol=sym,
                        base_asset=base_asset,
                        quote_asset=quote_asset,
                        status="TRADING",
                        volume_24h=float(t.get("volume", 0)),
                        price_change_pct_24h=float(t.get("priceChangePercent", 0)),
                        quote_volume_24h=float(t.get("quoteVolume", 0)),
                        last_price=last_price,
                        price_change_24h=float(t.get("priceChange", 0)),
                        high_24h=float(t.get("highPrice", 0)),
                        low_24h=float(t.get("lowPrice", 0)),
                        bid_price=bid_price,
                        ask_price=ask_price,
                        spread_pct=round(spread_pct, 4),
                    )
                )
            except (ValueError, TypeError):
                continue

        self._ticker_map = {t.symbol: t for t in tickers}
        self.cache.set(cache_key, tickers)
        return tickers

    async def discover_symbols(self, mode: str = "top_volume") -> List[str]:
        """
        Discover symbols based on mode:
        - top_volume: Highest quote volume (most liquid)
        - top_gainers: Biggest 24h % gain
        - top_losers: Biggest 24h % loss
        - high_volatility: Highest 24h (high-low)/last range
        - all_liquid: All above min volume
        """
        tickers = await self.get_24h_tickers()
        tickers = [t for t in tickers if t.quote_volume_24h >= self.min_volume_usd]

        # Deduplicate base assets (prefer USDT over USDC so BTCUSDT & BTCUSDC aren't duplicated)
        preferred_by_base: Dict[str, SymbolInfo] = {}
        for t in tickers:
            existing = preferred_by_base.get(t.base_asset)
            if existing is None:
                preferred_by_base[t.base_asset] = t
            elif existing.quote_asset != "USDT" and t.quote_asset == "USDT":
                preferred_by_base[t.base_asset] = t
            elif existing.quote_asset == t.quote_asset and t.quote_volume_24h > existing.quote_volume_24h:
                preferred_by_base[t.base_asset] = t
        tickers = list(preferred_by_base.values())

        if mode == "top_volume":
            tickers.sort(key=lambda x: x.quote_volume_24h, reverse=True)
        elif mode == "top_gainers":
            tickers.sort(key=lambda x: x.price_change_pct_24h, reverse=True)
        elif mode == "top_losers":
            tickers.sort(key=lambda x: x.price_change_pct_24h)
        elif mode == "high_volatility":
            tickers.sort(
                key=lambda x: (x.high_24h - x.low_24h) / x.last_price if x.last_price > 0 else 0,
                reverse=True,
            )
        else:
            tickers.sort(key=lambda x: x.quote_volume_24h, reverse=True)

        symbols = [t.symbol for t in tickers[: self.max_symbols]]
        logger.info(f"Discovered {len(symbols)} symbols via {mode}")
        return symbols

    async def get_klines(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 500,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> pd.DataFrame:
        """Get OHLCV klines."""
        cache_key = f"binance_klines_{symbol}_{interval}_{limit}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": min(limit, 1000),
        }

        own_session = session is None
        if own_session:
            session = aiohttp.ClientSession()

        try:
            data = await self._fetch(session, "/api/v3/klines", params)
        finally:
            if own_session:
                await session.close()

        if not data:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

        df = pd.DataFrame(
            data,
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                "quote_volume",
                "trades",
                "taker_buy_base",
                "taker_buy_quote",
                "ignore",
            ],
        )

        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        for col in ["open", "high", "low", "close", "volume", "taker_buy_base"]:
            df[col] = df[col].astype(float)

        df["taker_buy_ratio"] = (
            df["taker_buy_base"] / df["volume"].replace(0, pd.NA)
        ).astype(float).fillna(0.5).clip(0.0, 1.0)

        df = df[["timestamp", "open", "high", "low", "close", "volume", "taker_buy_base", "taker_buy_ratio"]]
        df = df.set_index("timestamp").sort_index()

        self.cache.set(cache_key, df)
        return df

    async def get_market_data(
        self,
        symbol: str,
        interval: str = "1h",
        days: int = 90,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> Optional[MarketData]:
        """Get complete market data for a symbol (reuses cached bulk 24h ticker)."""
        cache_key = f"binance_market_{symbol}_{interval}_{days}d"
        cached = self.cache.get(cache_key)
        if cached:
            return cached

        interval_minutes = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}
        limit = min(1000, max(100, (days * 1440) // interval_minutes.get(interval, 60)))

        own_session = session is None
        if own_session:
            session = aiohttp.ClientSession()

        try:
            df = await self.get_klines(symbol, interval, limit, session=session)
            if df.empty:
                return None

            ticker_info = self._ticker_map.get(symbol)
            bid_price = 0.0
            ask_price = 0.0
            spread_pct = 0.0
            if ticker_info is None:
                try:
                    raw = await self._fetch(session, "/api/v3/ticker/24hr", {"symbol": symbol})
                    last_price = float(raw["lastPrice"])
                    price_change = float(raw["priceChange"])
                    price_change_pct = float(raw["priceChangePercent"])
                    volume_24h = float(raw["volume"])
                    quote_volume_24h = float(raw["quoteVolume"])
                    bid_price = float(raw.get("bidPrice", 0) or 0)
                    ask_price = float(raw.get("askPrice", 0) or 0)
                    mid = (bid_price + ask_price) / 2.0 if (bid_price > 0 and ask_price >= bid_price) else 0.0
                    spread_pct = round(((ask_price - bid_price) / mid * 100.0), 4) if mid > 0 else 0.0
                except Exception:
                    last_price = float(df["close"].iloc[-1])
                    prev_24 = float(df["close"].iloc[-25]) if len(df) > 25 else last_price
                    price_change = last_price - prev_24
                    price_change_pct = (price_change / prev_24 * 100) if prev_24 > 0 else 0.0
                    volume_24h = float(df["volume"].tail(24).sum())
                    quote_volume_24h = volume_24h * last_price
            else:
                last_price = ticker_info.last_price or float(df["close"].iloc[-1])
                price_change = ticker_info.price_change_24h
                price_change_pct = ticker_info.price_change_pct_24h
                volume_24h = ticker_info.volume_24h
                quote_volume_24h = ticker_info.quote_volume_24h
                bid_price = ticker_info.bid_price
                ask_price = ticker_info.ask_price
                spread_pct = ticker_info.spread_pct

            data = MarketData(
                symbol=symbol,
                name=symbol,
                current_price=last_price,
                price_change_24h=price_change,
                price_change_pct_24h=price_change_pct,
                volume_24h=volume_24h,
                quote_volume_24h=quote_volume_24h,
                ohlcv=df,
                last_updated=datetime.now(timezone.utc),
                bid_price=bid_price,
                ask_price=ask_price,
                spread_pct=spread_pct,
            )

            self.cache.set(cache_key, data)
            return data

        except Exception as e:
            logger.debug(f"Could not fetch market data for {symbol}: {e}")
            return None
        finally:
            if own_session:
                await session.close()

    async def get_multiple_market_data(
        self,
        symbols: List[str],
        interval: str = "1h",
        days: int = 90,
    ) -> Dict[str, MarketData]:
        """Concurrently fetch market data for multiple symbols using a shared session."""
        if not symbols or len(self._blocked_endpoints) >= len(self.endpoints):
            return {}

        sem = asyncio.Semaphore(self.max_concurrency)
        results: Dict[str, MarketData] = {}

        connector = aiohttp.TCPConnector(limit=self.max_concurrency * 2)
        async with aiohttp.ClientSession(connector=connector) as session:
            # Ensure ticker map is populated once so each symbol only needs 1 klines call
            if not self._ticker_map:
                try:
                    await self.get_24h_tickers(session=session)
                except Exception as e:
                    logger.warning(f"Bulk 24h ticker prefetch skipped: {e}")

            async def _fetch_one(sym: str):
                async with sem:
                    if len(self._blocked_endpoints) >= len(self.endpoints):
                        return
                    data = await self.get_market_data(sym, interval, days, session=session)
                    if data is not None:
                        results[sym] = data

            await asyncio.gather(*[_fetch_one(sym) for sym in symbols], return_exceptions=True)

        return results
