"""CoinGecko Data Source - Free fallback, no API key required"""

import asyncio
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional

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
    market_cap: float
    ohlcv: pd.DataFrame  # columns: open, high, low, close, volume
    last_updated: datetime


class CoinGeckoClient:
    def __init__(self, config: dict):
        self.config = config["data"]["coingecko"]
        self.cache = Cache(config["data"]["cache"])
        self.base_url = self.config["base_url"]
        self.symbols = self.config["symbols"]
        self.vs_currency = self.config["vs_currency"]
        self.days_history = self.config["days_history"]
        self.rate_limit = self.config.get("rate_limit", 25)

        self._last_request = 0.0
        self._min_interval = 60.0 / max(1, self.rate_limit)

    async def _rate_limit_wait(self):
        elapsed = time.time() - self._last_request
        if elapsed < self._min_interval:
            await asyncio.sleep(self._min_interval - elapsed)
        self._last_request = time.time()

    async def _fetch(
        self,
        session: aiohttp.ClientSession,
        endpoint: str,
        params: dict = None,
        max_retries: int = 2,
    ) -> dict:
        url = f"{self.base_url}{endpoint}"
        for attempt in range(max_retries + 1):
            await self._rate_limit_wait()
            try:
                async with session.get(
                    url,
                    params=params,
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as resp:
                    if resp.status == 429:
                        if attempt >= max_retries:
                            raise aiohttp.ClientResponseError(
                                resp.request_info,
                                resp.history,
                                status=429,
                                message="CoinGecko rate limit exceeded",
                            )
                        wait_s = min(30, 10 * (attempt + 1))
                        logger.warning(f"CoinGecko rate limited (429), waiting {wait_s}s...")
                        await asyncio.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    return await resp.json()
            except Exception as e:
                if attempt >= max_retries:
                    logger.error(f"CoinGecko fetch error {endpoint}: {e}")
                    raise
                await asyncio.sleep(2)
        return {}

    async def get_market_data(self, symbol: str) -> Optional[MarketData]:
        """Get current market data + hourly OHLCV history (<=90 days)."""
        cache_key = f"coingecko_{symbol}_{self.days_history}d"
        cached = self.cache.get(cache_key)
        if cached:
            return cached

        chart_days = min(self.days_history, 90)

        async with aiohttp.ClientSession() as session:
            current = await self._fetch(
                session,
                "/simple/price",
                {
                    "ids": symbol,
                    "vs_currencies": self.vs_currency,
                    "include_24hr_change": "true",
                    "include_24hr_vol": "true",
                    "include_market_cap": "true",
                    "include_last_updated_at": "true",
                },
            )

            if symbol not in current:
                return None

            c = current[symbol]
            market_chart = await self._fetch(
                session,
                f"/coins/{symbol}/market_chart",
                {
                    "vs_currency": self.vs_currency,
                    "days": chart_days,
                },
            )

        df = self._build_ohlcv_from_chart(market_chart)
        if df.empty:
            return None

        data = MarketData(
            symbol=symbol,
            name=symbol.replace("-", " ").title(),
            current_price=float(c.get(self.vs_currency, 0)),
            price_change_24h=float(c.get(f"{self.vs_currency}_24h_change", 0) or 0),
            price_change_pct_24h=float(c.get(f"{self.vs_currency}_24h_change", 0) or 0),
            volume_24h=float(c.get(f"{self.vs_currency}_24h_vol", 0) or 0),
            market_cap=float(c.get(f"{self.vs_currency}_market_cap", 0) or 0),
            ohlcv=df,
            last_updated=datetime.fromtimestamp(
                c.get("last_updated_at", time.time()), tz=timezone.utc
            ),
        )

        self.cache.set(cache_key, data)
        return data

    def _build_ohlcv_from_chart(self, market_chart: dict) -> pd.DataFrame:
        """Build hourly OHLCV from CoinGecko market_chart prices array."""
        prices = market_chart.get("prices", [])
        volumes = market_chart.get("total_volumes", [])

        if not prices:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

        price_df = pd.DataFrame(prices, columns=["timestamp", "price"])
        price_df["timestamp"] = pd.to_datetime(price_df["timestamp"], unit="ms", utc=True)
        price_df = price_df.set_index("timestamp")

        ohlc = price_df["price"].resample("1h").ohlc()

        if volumes:
            vol_df = pd.DataFrame(volumes, columns=["timestamp", "volume"])
            vol_df["timestamp"] = pd.to_datetime(vol_df["timestamp"], unit="ms", utc=True)
            vol_df = vol_df.set_index("timestamp")
            vol = vol_df["volume"].resample("1h").mean()
        else:
            vol = pd.Series(0.0, index=ohlc.index)

        df = pd.concat([ohlc, vol.rename("volume")], axis=1).dropna()
        return df[["open", "high", "low", "close", "volume"]]

    async def get_all_markets(self) -> Dict[str, MarketData]:
        """Fetch all configured CoinGecko symbols with per-symbol error isolation."""
        results: Dict[str, MarketData] = {}
        chart_days = min(self.days_history, 90)

        async with aiohttp.ClientSession() as session:
            current = await self._fetch(
                session,
                "/simple/price",
                {
                    "ids": ",".join(self.symbols),
                    "vs_currencies": self.vs_currency,
                    "include_24hr_change": "true",
                    "include_24hr_vol": "true",
                    "include_market_cap": "true",
                    "include_last_updated_at": "true",
                },
            )

            for symbol in self.symbols:
                if symbol not in current:
                    continue
                cache_key = f"coingecko_{symbol}_{self.days_history}d"
                cached = self.cache.get(cache_key)
                if cached:
                    results[symbol] = cached
                    continue

                try:
                    market_chart = await self._fetch(
                        session,
                        f"/coins/{symbol}/market_chart",
                        {
                            "vs_currency": self.vs_currency,
                            "days": chart_days,
                        },
                    )
                    df = self._build_ohlcv_from_chart(market_chart)
                    if df.empty:
                        continue
                    c = current[symbol]
                    md = MarketData(
                        symbol=symbol,
                        name=symbol.replace("-", " ").title(),
                        current_price=float(c.get(self.vs_currency, 0)),
                        price_change_24h=float(c.get(f"{self.vs_currency}_24h_change", 0) or 0),
                        price_change_pct_24h=float(c.get(f"{self.vs_currency}_24h_change", 0) or 0),
                        volume_24h=float(c.get(f"{self.vs_currency}_24h_vol", 0) or 0),
                        market_cap=float(c.get(f"{self.vs_currency}_market_cap", 0) or 0),
                        ohlcv=df,
                        last_updated=datetime.fromtimestamp(
                            c.get("last_updated_at", time.time()), tz=timezone.utc
                        ),
                    )
                    self.cache.set(cache_key, md)
                    results[symbol] = md
                except Exception as e:
                    logger.warning(f"CoinGecko skipped {symbol}: {e}")
                    continue

        return results
