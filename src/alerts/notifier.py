"""Telegram & Discord Alert Notifier (optional via GitHub Secrets / env vars)"""

import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

import aiohttp
from loguru import logger

from src.history.tracker import (
    ACTIVE_STATUSES,
    CANCELLED_STATUSES,
    CLOSED_STATUSES,
    DEFAULT_COOLDOWN_HOURS,
    _ensure_utc,
    _parse_iso,
)
from src.strategies.base import Signal


def _format_price(p: float) -> str:
    if p >= 1000:
        return f"${p:,.2f}"
    if p >= 1:
        return f"${p:,.4f}"
    if p >= 0.01:
        return f"${p:.6f}"
    return f"${p:.8f}"


class AlertNotifier:
    """Sends high-conviction signal alerts to Telegram and/or Discord when configured."""

    def __init__(self, config: dict):
        alerts_cfg = config.get("alerts", {})
        self.enabled = alerts_cfg.get("enabled", True)
        self.min_confidence = float(alerts_cfg.get("min_confidence", 0.70))
        self.require_confluence = bool(alerts_cfg.get("require_confluence", False))
        self.max_signals = int(alerts_cfg.get("max_signals_per_run", 5))
        self.dashboard_url = alerts_cfg.get("dashboard_url", "")

        self.telegram_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self.telegram_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        self.discord_webhook = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()

    @property
    def has_telegram(self) -> bool:
        return bool(self.telegram_token and self.telegram_chat_id)

    @property
    def has_discord(self) -> bool:
        return bool(self.discord_webhook)

    def select_alert_signals(
        self,
        signals: List[Signal],
        existing_records: Optional[List[Dict]] = None,
        now: Optional[datetime] = None,
        cooldown_hours: Optional[Dict[str, float]] = None,
    ) -> List[Signal]:
        """Select VALID_SETUP signals passing min-notional, dedup, and per-TF cooldown."""
        now_dt = _ensure_utc(now)
        cd_map = {**DEFAULT_COOLDOWN_HOURS, **(cooldown_hours or {})}
        active_keys = set()
        latest_finished: Dict[tuple, datetime] = {}

        if existing_records:
            for r in existing_records:
                st = r.get("status", "")
                k = (r.get("symbol", ""), str(r.get("timeframe", "1h")), r.get("direction", ""))
                if st in ACTIVE_STATUSES:
                    active_keys.add(k)
                elif st in (CLOSED_STATUSES | CANCELLED_STATUSES):
                    end_dt = _parse_iso(r.get("closed_at") or r.get("updated_at") or r.get("created_at"))
                    if end_dt is not None:
                        prev = latest_finished.get(k)
                        if prev is None or end_dt > prev:
                            latest_finished[k] = end_dt

        seen = set()
        seen_tf = set()
        selected: List[Signal] = []

        for sig in signals:
            if sig.strategy == "polymarket_arb":
                continue
            meta = sig.metadata or {}
            status = meta.get("setup_status")
            if status is not None and status != "VALID_SETUP":
                continue
            if meta.get("experimental") or sig.strategy == "ultra_100x":
                continue
            risk_sz = (meta.get("trade_plan") or {}).get("risk_sizing") or {}
            if risk_sz.get("below_min_notional") or risk_sz.get("margin_exceeds_equity"):
                continue

            conf_meta = meta.get("confluence", {})
            conf_count = conf_meta.get("independent_count", conf_meta.get("count", 1))

            if sig.confidence < self.min_confidence:
                continue
            if self.require_confluence and conf_count < 2:
                continue

            tf = str(meta.get("timeframe", "1h"))
            tf_key = (sig.symbol, tf, sig.direction)
            if tf_key in active_keys:
                continue
            last_end = latest_finished.get(tf_key)
            if last_end is not None:
                cd_h = float(cd_map.get(tf, DEFAULT_COOLDOWN_HOURS.get(tf, 8.0)))
                if (now_dt - last_end).total_seconds() < cd_h * 3600.0:
                    continue

            key = (sig.symbol, sig.direction)
            if key in seen or tf_key in seen_tf:
                continue
            seen.add(key)
            seen_tf.add(tf_key)
            selected.append(sig)
            if len(selected) >= self.max_signals:
                break

        return selected

    async def notify(self, signals: List[Signal], market_regime: Dict) -> None:
        if not self.enabled:
            return
        if not (self.has_telegram or self.has_discord):
            logger.info("Alerts skipped (set TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID or DISCORD_WEBHOOK_URL to enable)")
            return

        top_signals = self.select_alert_signals(signals)
        if not top_signals:
            logger.info("No signals met alert threshold; skipping notifications")
            return

        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            if self.has_telegram:
                await self._send_telegram(session, top_signals, market_regime)
            if self.has_discord:
                await self._send_discord(session, top_signals, market_regime)

    async def _send_telegram(
        self, session: aiohttp.ClientSession, signals: List[Signal], regime: Dict
    ) -> None:
        lines = [
            "<b>Strategy Screener Alert</b>",
            f"Regime: <b>{regime.get('regime', 'N/A')}</b> (BTC ${regime.get('btc_price', 0):,.0f} | 24h {regime.get('btc_24h_pct', 0):+.2f}%)",
            "",
        ]
        for s in signals:
            arrow = "🟢 LONG" if s.direction == "long" else "🔴 SHORT"
            mtf = s.metadata.get("mtf", {})
            conf = s.metadata.get("confluence", {})
            fut = s.metadata.get("futures", {})
            lev = fut.get("leverage", {}).get("suggested", 1)
            funding = fut.get("funding", {}).get("rate_8h_pct", 0.0)
            conf_tag = f" | 🔥 {conf.get('count', 1)}x Confluence" if conf.get("count", 1) >= 2 else ""

            lines.append(
                f"{arrow} <b>{s.symbol}</b> ({s.strategy}){conf_tag}\n"
                f"  Entry: <code>{_format_price(s.entry_price)}</code> | SL: <code>{_format_price(s.stop_loss)}</code> | TP: <code>{_format_price(s.take_profit)}</code>\n"
                f"  Conf: <b>{s.confidence:.0%}</b> | R:R <b>{s.risk_reward:.1f}:1</b> | Lev: {lev}x | Fund: {funding:+.3f}%\n"
                f"  MTF: 4h={mtf.get('tf_4h', '-')} / 1d={mtf.get('tf_1d', '-')}"
            )

        if self.dashboard_url:
            lines.append(f'\n<a href="{self.dashboard_url}">Open Dashboard</a>')

        text = "\n".join(lines)
        url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
        payload = {
            "chat_id": self.telegram_chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            async with session.post(url, json=payload) as resp:
                if resp.status == 200:
                    logger.info(f"Telegram alert sent ({len(signals)} signals)")
                else:
                    body = await resp.text()
                    logger.warning(f"Telegram send failed ({resp.status}): {body[:160]}")
        except Exception as e:
            logger.warning(f"Telegram send error: {e}")

    async def _send_discord(
        self, session: aiohttp.ClientSession, signals: List[Signal], regime: Dict
    ) -> None:
        fields = []
        for s in signals:
            arrow = "🟢 LONG" if s.direction == "long" else "🔴 SHORT"
            mtf = s.metadata.get("mtf", {})
            conf = s.metadata.get("confluence", {})
            fut = s.metadata.get("futures", {})
            lev = fut.get("leverage", {}).get("suggested", 1)
            funding = fut.get("funding", {}).get("rate_8h_pct", 0.0)
            conf_tag = f" • {conf.get('count', 1)}x Confluence" if conf.get("count", 1) >= 2 else ""

            fields.append(
                {
                    "name": f"{arrow} {s.symbol} — {s.strategy}{conf_tag}",
                    "value": (
                        f"**Entry:** `{_format_price(s.entry_price)}` | "
                        f"**SL:** `{_format_price(s.stop_loss)}` | "
                        f"**TP:** `{_format_price(s.take_profit)}`\n"
                        f"Conf: **{s.confidence:.0%}** | R:R **{s.risk_reward:.1f}:1** | "
                        f"Lev: `{lev}x` | Funding: `{funding:+.3f}%` | "
                        f"MTF: `4h:{mtf.get('tf_4h', '-')} / 1d:{mtf.get('tf_1d', '-')}`"
                    ),
                    "inline": False,
                }
            )

        embed = {
            "title": "Strategy Screener — High-Conviction Signals",
            "description": (
                f"**Market Regime:** `{regime.get('regime', 'N/A')}` | "
                f"BTC `${regime.get('btc_price', 0):,.0f}` ({regime.get('btc_24h_pct', 0):+.2f}% 24h)"
            ),
            "color": 0x3FB950 if "BULL" in str(regime.get("regime", "")) else 0x58A6FF,
            "fields": fields,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "footer": {"text": "Strategy Screener Automated Alert"},
        }
        if self.dashboard_url:
            embed["url"] = self.dashboard_url

        try:
            async with session.post(self.discord_webhook, json={"embeds": [embed]}) as resp:
                if resp.status in (200, 204):
                    logger.info(f"Discord alert sent ({len(signals)} signals)")
                else:
                    body = await resp.text()
                    logger.warning(f"Discord send failed ({resp.status}): {body[:160]}")
        except Exception as e:
            logger.warning(f"Discord send error: {e}")
