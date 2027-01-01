"""Polymarket Data Source - Public Gamma API (no API key needed)"""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

import aiohttp
from loguru import logger

from src.data.cache import Cache


@dataclass
class PolymarketMarket:
    condition_id: str
    question: str
    outcomes: List[str]
    outcome_prices: Dict[str, float]
    volume_24h: float
    liquidity: float
    category: str
    end_date: str
    last_updated: datetime
    slug: str = ""


class PolymarketClient:
    DEFAULT_GAMMA_URL = "https://gamma-api.polymarket.com"

    def __init__(self, config: dict):
        self.config = config["data"]["polymarket"]
        self.cache = Cache(config["data"]["cache"])
        raw_base = self.config.get("base_url", "https://clob.polymarket.com")
        # Migrate legacy .dev testnet URLs automatically to production public Gamma API
        if "polymarket.dev" in raw_base:
            raw_base = "https://clob.polymarket.com"
        self.base_url = raw_base
        self.gamma_url = self.config.get(
            "gamma_url",
            raw_base.replace("clob.", "gamma-api.") if "clob." in raw_base else self.DEFAULT_GAMMA_URL,
        )
        self.min_volume = self.config.get("min_volume_24h", 1000)
        self.min_liquidity = self.config.get("min_liquidity", 500)

    @staticmethod
    def _parse_json_list(value) -> list:
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
                return parsed if isinstance(parsed, list) else []
            except json.JSONDecodeError:
                return []
        return []

    async def get_markets(self) -> List[PolymarketMarket]:
        """Fetch active markets from Polymarket Gamma API."""
        cache_key = "polymarket_markets"
        cached = self.cache.get(cache_key)
        if cached:
            return cached

        url = f"{self.gamma_url}/markets"
        params = {
            "active": "true",
            "closed": "false",
            "limit": 200,
            "order": "volume24hr",
            "ascending": "false",
        }

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            try:
                async with session.get(url, params=params) as resp:
                    resp.raise_for_status()
                    data = await resp.json()
            except Exception as e:
                logger.warning(f"Polymarket fetch error ({url}): {e}")
                return []

        raw_markets = data if isinstance(data, list) else data.get("data", [])
        markets: List[PolymarketMarket] = []

        for m in raw_markets:
            try:
                volume = float(m.get("volume24hr", m.get("volume24h", 0)) or 0)
                liquidity = float(m.get("liquidityNum", m.get("liquidity", 0)) or 0)

                if volume < self.min_volume or liquidity < self.min_liquidity:
                    continue

                raw_outcomes = self._parse_json_list(m.get("outcomes", []))
                raw_prices = self._parse_json_list(m.get("outcomePrices", []))

                outcomes: List[str] = []
                prices: Dict[str, float] = {}

                if raw_outcomes and isinstance(raw_outcomes[0], dict):
                    for o in raw_outcomes:
                        name = str(o.get("name", ""))
                        outcomes.append(name)
                        prices[name] = float(o.get("price", 0) or 0)
                elif raw_outcomes and len(raw_outcomes) == len(raw_prices):
                    for name, p in zip(raw_outcomes, raw_prices):
                        sname = str(name)
                        outcomes.append(sname)
                        prices[sname] = float(p or 0)
                else:
                    continue

                cond_id = m.get("conditionId") or m.get("id")
                question = m.get("question")
                if not cond_id or not question:
                    continue

                markets.append(
                    PolymarketMarket(
                        condition_id=str(cond_id),
                        question=str(question),
                        outcomes=outcomes,
                        outcome_prices=prices,
                        volume_24h=volume,
                        liquidity=liquidity,
                        category=str(m.get("category", "general") or "general"),
                        end_date=str(m.get("endDate", "") or ""),
                        last_updated=datetime.now(timezone.utc),
                        slug=str(m.get("slug", "") or ""),
                    )
                )
            except Exception as e:
                logger.debug(f"Error parsing Polymarket market {m.get('conditionId')}: {e}")

        if markets:
            self.cache.set(cache_key, markets)
        return markets

    async def get_orderbook(self, asset_id: str) -> Optional[dict]:
        """Get orderbook for a specific asset token."""
        url = f"{self.base_url}/book"
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
            try:
                async with session.get(url, params={"token_id": asset_id}) as resp:
                    if resp.status == 200:
                        return await resp.json()
            except Exception as e:
                logger.debug(f"Orderbook fetch error: {e}")
        return None

    def calculate_implied_prob_sum(self, market: PolymarketMarket) -> float:
        return sum(market.outcome_prices.values())

    def find_mispricing(self, market: PolymarketMarket) -> Optional[dict]:
        """Detect complementary binary mispricing (YES + NO != 1.0)."""
        if len(market.outcomes) != 2:
            return None

        vals = list(market.outcome_prices.values())
        # Ignore resolved/illiquid extremes where both sides aren't actively traded
        if any(p <= 0.02 or p >= 0.98 for p in vals):
            return None

        prob_sum = self.calculate_implied_prob_sum(market)
        edge = abs(1.0 - prob_sum)

        # Require >= 1.5% edge to overcome spread/fees, cap absurd broken quotes (>25%)
        if edge < 0.015 or edge > 0.25:
            return None

        return {
            "condition_id": market.condition_id,
            "question": market.question,
            "slug": market.slug,
            "outcomes": market.outcomes,
            "prices": {k: round(v, 4) for k, v in market.outcome_prices.items()},
            "prob_sum": round(prob_sum, 4),
            "edge_pct": round(edge * 100, 2),
            "direction": "buy_both" if prob_sum < 1.0 else "sell_both",
            "volume_24h": round(market.volume_24h, 2),
            "liquidity": round(market.liquidity, 2),
        }
