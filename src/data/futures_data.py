"""Live Futures Market Data Client (Funding Rates & Open Interest)

Fetches live perpetual futures funding rates and open interest from geo-unrestricted
public endpoints (Hyperliquid primary, OKX supplement, Binance Futures fallback).
Zero API keys required; works reliably on GitHub Actions US runners.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import aiohttp
from loguru import logger

from src.data.cache import Cache


@dataclass
class LiveFuturesSnapshot:
    symbol: str               # Normalized e.g. "BTCUSDT"
    funding_rate_8h: float    # Decimal 8h funding rate (e.g. 0.0001 = 0.01%)
    open_interest_usd: float  # Open interest in USD
    mark_price: float         # Perpetual mark price
    source: str               # "hyperliquid", "okx", "binance"


class LiveFuturesClient:
    HYPERLIQUID_URL = "https://api.hyperliquid.xyz/info"
    OKX_OI_URL = "https://www.okx.com/api/v5/public/open-interest"
    OKX_TICKERS_URL = "https://www.okx.com/api/v5/market/tickers"
    BINANCE_PREMIUM_URL = "https://fapi.binance.com/fapi/v1/premiumIndex"

    def __init__(self, config: dict):
        self.config = config
        self.cache = Cache(config.get("data", {}).get("cache", {}))
        self.snapshots: Dict[str, LiveFuturesSnapshot] = {}

    async def fetch_all(self) -> Dict[str, LiveFuturesSnapshot]:
        """Fetch live funding rates and open interest across perpetual markets."""
        cache_key = "live_futures_snapshots"
        cached = self.cache.get(cache_key)
        if cached:
            self.snapshots = cached
            return cached

        snapshots: Dict[str, LiveFuturesSnapshot] = {}
        timeout = aiohttp.ClientTimeout(total=15)

        async with aiohttp.ClientSession(timeout=timeout) as session:
            # 1. Hyperliquid: single POST returns funding + OI + markPx for 150+ perps
            hl_data = await self._fetch_hyperliquid(session)
            snapshots.update(hl_data)

            # 2. OKX supplement for symbols not covered by Hyperliquid (OI in USD)
            okx_data = await self._fetch_okx_oi(session)
            for sym, snap in okx_data.items():
                if sym not in snapshots:
                    snapshots[sym] = snap
                elif snapshots[sym].open_interest_usd <= 0 and snap.open_interest_usd > 0:
                    snapshots[sym].open_interest_usd = snap.open_interest_usd

            # 3. Binance Futures fallback (only if not geo-blocked)
            if len(snapshots) < 20:
                bn_data = await self._fetch_binance_funding(session)
                for sym, snap in bn_data.items():
                    if sym not in snapshots:
                        snapshots[sym] = snap

        self.snapshots = snapshots
        if snapshots:
            self.cache.set(cache_key, snapshots)
            logger.info(
                f"Loaded live futures metrics (funding/OI) for {len(snapshots)} perpetual pairs"
            )
        else:
            logger.warning("Could not load live futures data; falling back to config estimates")

        return snapshots

    async def _fetch_hyperliquid(self, session: aiohttp.ClientSession) -> Dict[str, LiveFuturesSnapshot]:
        results: Dict[str, LiveFuturesSnapshot] = {}
        try:
            async with session.post(
                self.HYPERLIQUID_URL,
                json={"type": "metaAndAssetCtxs"},
                headers={"Content-Type": "application/json"},
            ) as resp:
                if resp.status != 200:
                    logger.warning(f"Hyperliquid API returned HTTP {resp.status}")
                    return results
                payload = await resp.json()

            if not isinstance(payload, list) or len(payload) < 2:
                return results

            universe = payload[0].get("universe", [])
            asset_ctxs = payload[1]

            for meta, ctx in zip(universe, asset_ctxs):
                coin = str(meta.get("name", "")).upper()
                if not coin:
                    continue
                try:
                    # Hyperliquid funding is hourly; multiply by 8 to normalize to standard 8h rate
                    funding_1h = float(ctx.get("funding", 0) or 0)
                    funding_8h = funding_1h * 8.0
                    mark_px = float(ctx.get("markPx", 0) or ctx.get("midPx", 0) or 0)
                    oi_coins = float(ctx.get("openInterest", 0) or 0)
                    oi_usd = oi_coins * mark_px

                    # Handle k-prefixed meme coins (e.g. kPEPE -> PEPEUSDT, kBONK -> BONKUSDT, 1000PEPE)
                    normalized_bases = [coin]
                    if coin.startswith("K") and len(coin) > 2:
                        base_stripped = coin[1:]
                        normalized_bases.append(base_stripped)
                        normalized_bases.append(f"1000{base_stripped}")

                    for base in normalized_bases:
                        sym = f"{base}USDT"
                        results[sym] = LiveFuturesSnapshot(
                            symbol=sym,
                            funding_rate_8h=funding_8h,
                            open_interest_usd=oi_usd,
                            mark_price=mark_px,
                            source="hyperliquid",
                        )
                except (ValueError, TypeError):
                    continue

            logger.info(f"Hyperliquid live futures feed: {len(results)} pairs")
        except Exception as e:
            logger.warning(f"Hyperliquid live futures fetch failed: {e}")

        return results

    async def _fetch_okx_oi(self, session: aiohttp.ClientSession) -> Dict[str, LiveFuturesSnapshot]:
        results: Dict[str, LiveFuturesSnapshot] = {}
        try:
            async with session.get(self.OKX_OI_URL, params={"instType": "SWAP"}) as resp:
                if resp.status != 200:
                    return results
                payload = await resp.json()

            for item in payload.get("data", []):
                inst_id = item.get("instId", "")
                if not inst_id.endswith("-USDT-SWAP"):
                    continue
                base = inst_id.replace("-USDT-SWAP", "").upper()
                sym = f"{base}USDT"
                try:
                    oi_usd = float(item.get("oiUsd", 0) or 0)
                    results[sym] = LiveFuturesSnapshot(
                        symbol=sym,
                        funding_rate_8h=0.0001,  # Default neutral when only OI is fetched
                        open_interest_usd=oi_usd,
                        mark_price=0.0,
                        source="okx",
                    )
                except (ValueError, TypeError):
                    continue
            if results:
                logger.info(f"OKX live OI feed: {len(results)} pairs")
        except Exception as e:
            logger.debug(f"OKX OI fetch skipped: {e}")
        return results

    async def _fetch_binance_funding(self, session: aiohttp.ClientSession) -> Dict[str, LiveFuturesSnapshot]:
        results: Dict[str, LiveFuturesSnapshot] = {}
        try:
            async with session.get(self.BINANCE_PREMIUM_URL) as resp:
                if resp.status != 200:
                    return results
                payload = await resp.json()

            for item in payload:
                sym = item.get("symbol", "")
                if not sym.endswith("USDT"):
                    continue
                try:
                    results[sym] = LiveFuturesSnapshot(
                        symbol=sym,
                        funding_rate_8h=float(item.get("lastFundingRate", 0) or 0),
                        open_interest_usd=0.0,
                        mark_price=float(item.get("markPrice", 0) or 0),
                        source="binance",
                    )
                except (ValueError, TypeError):
                    continue
        except Exception as e:
            logger.debug(f"Binance futures premiumIndex skipped: {e}")
        return results

    def get(self, symbol: str) -> Optional[LiveFuturesSnapshot]:
        return self.snapshots.get(symbol)
