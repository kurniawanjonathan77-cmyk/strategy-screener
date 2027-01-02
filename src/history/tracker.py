"""Live Signal History Tracker - Auto-Grades Live Signals Against Real Binance Candles + $10 Compounding Equity."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json

import aiohttp
import pandas as pd
from loguru import logger

from src.data.cache import safe_json_dumps, sanitize_for_json
from src.strategies.base import Signal, round_price


ACTIVE_STATUSES = {"OPEN", "PENDING_LIMIT"}
CLOSED_STATUSES = {"WIN", "BE", "LOSS", "LIQ"}

# Limit-order expiration windows by timeframe
LIMIT_EXPIRY_HOURS = {
    "5m": 6.0,
    "15m": 12.0,
    "1h": 24.0,
}

# Safety timeout so orphaned OPEN trades without fresh data don't linger forever
MAX_OPEN_HOURS = {
    "5m": 72.0,
    "15m": 120.0,
    "1h": 336.0,  # 14 days
}


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        s = str(ts).replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _status_rank(status: str) -> int:
    """Higher rank wins when merging local cache and remote Pages history."""
    if status in CLOSED_STATUSES or status == "EXPIRED":
        return 3
    if status == "OPEN":
        return 2
    if status == "PENDING_LIMIT":
        return 1
    return 0


def compute_paper_equity(
    records: List[Dict],
    start_balance: float = 10.0,
    margin_fraction: float = 0.15,
) -> Dict:
    """
    Compute fixed micro-account ($10 start, 20% = $2 initial margin/trade compounding)
    using each signal's native leverage and real round-trip fees (0.06% limit / 0.09% market).
    """
    closed = [r for r in records if r.get("status") in CLOSED_STATUSES]
    closed.sort(key=lambda r: r.get("closed_at") or r.get("created_at") or "")

    balance = float(start_balance)
    peak = balance
    max_dd_pct = 0.0

    # Seed point at first recorded signal or now
    first_ts = None
    if records:
        first_ts = min((r.get("created_at") for r in records if r.get("created_at")), default=None)
    if not first_ts:
        first_ts = datetime.now(timezone.utc).isoformat()

    curve = [
        {
            "t": first_ts,
            "balance": round(balance, 2),
            "pnl_usd": 0.0,
            "symbol": "START",
            "status": "START",
            "leverage_class": "all",
        }
    ]

    wins = 0
    bes = 0
    losses = 0
    liqs = 0

    class_stats: Dict[str, Dict] = {}

    for rec in closed:
        cls = rec.get("leverage_class", "swing_5x_15x")
        if cls not in class_stats:
            class_stats[cls] = {"closed": 0, "wins": 0, "be": 0, "losses": 0, "liqs": 0, "net_pnl_usd": 0.0}

        status = rec["status"]
        lev = max(1, int(rec.get("native_leverage", 5)))
        fee_rt = float(rec.get("fee_round_trip_pct", 0.09)) / 100.0
        spot_ret = float(rec.get("realized_spot_pct", 0.0)) / 100.0

        # Compounding micro margin: 20% of current balance ($2 on $10 start), isolated cap
        margin = round(balance * margin_fraction, 4) if balance > 0.05 else 0.0
        notional = margin * lev
        fee_usd = notional * fee_rt

        if status == "LIQ":
            net_pnl = -margin
            liqs += 1
            class_stats[cls]["liqs"] += 1
        else:
            gross_pnl = notional * spot_ret
            net_pnl = max(-margin, gross_pnl - fee_usd)
            if status == "WIN":
                wins += 1
                class_stats[cls]["wins"] += 1
            elif status == "BE":
                bes += 1
                class_stats[cls]["be"] += 1
            else:
                losses += 1
                class_stats[cls]["losses"] += 1

        balance = max(0.0, balance + net_pnl)
        if balance > peak:
            peak = balance
        dd = ((peak - balance) / peak * 100.0) if peak > 0 else 0.0
        if dd > max_dd_pct:
            max_dd_pct = dd

        rec["paper_margin_usd"] = round(margin, 2)
        rec["paper_pnl_usd"] = round(net_pnl, 2)
        rec["paper_balance_after"] = round(balance, 2)

        class_stats[cls]["closed"] += 1
        class_stats[cls]["net_pnl_usd"] = round(class_stats[cls]["net_pnl_usd"] + net_pnl, 2)

        curve.append(
            {
                "t": rec.get("closed_at") or rec.get("created_at"),
                "balance": round(balance, 2),
                "pnl_usd": round(net_pnl, 2),
                "symbol": rec.get("symbol", ""),
                "status": status,
                "leverage_class": cls,
            }
        )

    total_closed = len(closed)
    open_count = sum(1 for r in records if r.get("status") == "OPEN")
    pending_count = sum(1 for r in records if r.get("status") == "PENDING_LIMIT")
    expired_count = sum(1 for r in records if r.get("status") == "EXPIRED")

    for cls, cs in class_stats.items():
        c = max(1, cs["closed"])
        cs["win_rate_pct"] = round((cs["wins"] / c) * 100.0, 1) if cs["closed"] else 0.0
        cs["non_loss_rate_pct"] = round(((cs["wins"] + cs["be"]) / c) * 100.0, 1) if cs["closed"] else 0.0

    return {
        "start_balance_usd": round(start_balance, 2),
        "margin_fraction_pct": round(margin_fraction * 100.0, 1),
        "initial_margin_usd": round(start_balance * margin_fraction, 2),
        "current_balance_usd": round(balance, 2),
        "net_pnl_usd": round(balance - start_balance, 2),
        "total_return_pct": round(((balance - start_balance) / start_balance) * 100.0, 2) if start_balance > 0 else 0.0,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "total_recorded": len(records),
        "total_closed": total_closed,
        "wins": wins,
        "breakevens": bes,
        "losses": losses,
        "liquidations": liqs,
        "open_count": open_count,
        "pending_count": pending_count,
        "expired_count": expired_count,
        "win_rate_pct": round((wins / total_closed) * 100.0, 1) if total_closed else 0.0,
        "non_loss_rate_pct": round(((wins + bes) / total_closed) * 100.0, 1) if total_closed else 0.0,
        "by_class": class_stats,
        "equity_curve": curve,
    }


class LiveHistoryTracker:
    """Loads, grades, deduplicates, records, and persists live forward-test signal history."""

    def __init__(self, config: dict):
        self.config = config
        hist_cfg = config.get("history", {})
        self.enabled = bool(hist_cfg.get("enabled", True))
        self.schema_version = int(hist_cfg.get("schema_version", 4))
        self.local_path = Path(hist_cfg.get("local_path", "data/history/history.json"))
        self.remote_url = str(
            hist_cfg.get(
                "remote_url",
                "https://kurniawanjonathan77-cmyk.github.io/strategy-screener/history.json",
            )
        )
        self.max_records = int(hist_cfg.get("max_records", 500))
        self.max_concurrent_open = int(hist_cfg.get("max_concurrent_open", 4))
        self.max_same_direction = int(hist_cfg.get("max_same_direction", 2))
        self.min_volume_24h_usd = float(hist_cfg.get("min_volume_24h_usd", 15_000_000.0))
        self.exclude_experimental = bool(hist_cfg.get("exclude_experimental", True))
        self.start_balance = float(hist_cfg.get("paper_start_balance_usd", 10.0))
        self.margin_fraction = float(hist_cfg.get("paper_margin_fraction", 0.15))

        bt_cfg = config.get("backtest", {})
        self.breakeven_at_r = float(bt_cfg.get("breakeven_at_r", 0.95))
        self.breakeven_lock_pct = float(bt_cfg.get("breakeven_lock_pct", 0.0015))

    async def load_existing(self) -> List[Dict]:
        """Merge local Actions cache history and live GitHub Pages history (only matching schema_version)."""
        local_recs: List[Dict] = []
        remote_recs: List[Dict] = []

        if self.local_path.exists():
            try:
                raw = json.loads(self.local_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and int(raw.get("schema_version", 1)) >= self.schema_version:
                    local_recs = raw.get("records", [])
                else:
                    logger.info(f"Ignoring legacy v1 local history cache (upgrading to schema v{self.schema_version})")
            except Exception as e:
                logger.warning(f"Could not read local history cache: {e}")

        if self.remote_url:
            try:
                timeout = aiohttp.ClientTimeout(total=10)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(self.remote_url) as resp:
                        if resp.status == 200:
                            raw = await resp.json(content_type=None)
                            if isinstance(raw, dict) and int(raw.get("schema_version", 1)) >= self.schema_version:
                                remote_recs = raw.get("records", [])
                            else:
                                logger.info(f"Ignoring legacy v1 remote history (upgrading to schema v{self.schema_version})")
            except Exception as e:
                logger.info(f"Remote history.json unavailable (first run or network): {e}")

        merged: Dict[str, Dict] = {}
        for rec in local_recs + remote_recs:
            rid = rec.get("id")
            if not rid:
                continue
            prev = merged.get(rid)
            if prev is None:
                merged[rid] = rec
            else:
                r_new = _status_rank(rec.get("status", ""))
                r_old = _status_rank(prev.get("status", ""))
                if r_new > r_old or (
                    r_new == r_old and (rec.get("updated_at") or "") > (prev.get("updated_at") or "")
                ):
                    merged[rid] = rec

        result = sorted(merged.values(), key=lambda r: r.get("created_at") or "", reverse=True)
        logger.info(
            f"Loaded signal history: {len(result)} records "
            f"(local={len(local_recs)}, remote={len(remote_recs)})"
        )
        return result[: self.max_records]

    def grade_records(
        self,
        records: List[Dict],
        market_data_1h: Dict[str, pd.DataFrame],
        market_data_15m: Dict[str, pd.DataFrame],
        market_data_5m: Dict[str, pd.DataFrame],
        now: Optional[datetime] = None,
    ) -> List[Dict]:
        """Causally grade all PENDING_LIMIT and OPEN records against real OHLCV candles."""
        now_dt = now or datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()

        for rec in records:
            status = rec.get("status", "OPEN")
            if status not in ACTIVE_STATUSES:
                continue

            symbol = rec.get("symbol", "")
            tf = rec.get("timeframe", "1h")
            df = self._pick_df(symbol, tf, market_data_1h, market_data_15m, market_data_5m)
            if df is None or df.empty:
                # Expire stale pending limits even if symbol dropped out of scan
                created_dt = _parse_iso(rec.get("created_at"))
                if status == "PENDING_LIMIT" and created_dt:
                    age_h = (now_dt - created_dt).total_seconds() / 3600.0
                    if age_h >= LIMIT_EXPIRY_HOURS.get(tf, 24.0):
                        rec["status"] = "EXPIRED"
                        rec["closed_at"] = now_iso
                        rec["updated_at"] = now_iso
                continue

            self._grade_single_record(rec, df, now_dt)
            rec["updated_at"] = now_iso

        return records

    def _pick_df(
        self,
        symbol: str,
        tf: str,
        m1h: Dict[str, pd.DataFrame],
        m15m: Dict[str, pd.DataFrame],
        m5m: Dict[str, pd.DataFrame],
    ) -> Optional[pd.DataFrame]:
        if tf == "5m":
            return m5m.get(symbol) if symbol in m5m else m15m.get(symbol, m1h.get(symbol))
        if tf == "15m":
            return m15m.get(symbol) if symbol in m15m else m1h.get(symbol)
        return m1h.get(symbol)

    def _grade_single_record(self, rec: Dict, df: pd.DataFrame, now_dt: datetime) -> None:
        created_dt = _parse_iso(rec.get("created_at"))
        if created_dt is None:
            return

        idx = df.index
        if getattr(idx, "tz", None) is None:
            df = df.copy()
            df.index = pd.to_datetime(df.index, utc=True)

        # Evaluate only candles strictly AFTER signal creation (zero lookahead)
        since_dt = _parse_iso(rec.get("filled_at")) if rec.get("status") == "OPEN" and rec.get("filled_at") else created_dt
        bars = df[df.index > since_dt]

        direction = rec.get("direction", "long")
        entry = float(rec.get("entry_price", 0.0))
        sl = float(rec.get("stop_loss", 0.0))
        tp = float(rec.get("take_profit", 0.0))
        liq = float(rec.get("liq_price", 0.0))
        be_trigger = float(rec.get("be_trigger_price", 0.0))
        be_lock = float(rec.get("be_lock_price", entry))
        lev = max(1, int(rec.get("native_leverage", 5)))
        tf = rec.get("timeframe", "1h")
        if entry <= 0:
            return

        status = rec.get("status", "OPEN")
        be_armed = bool(rec.get("be_armed", False))
        max_adv = float(rec.get("max_adverse_pct", 0.0))
        max_fav = float(rec.get("max_favorable_pct", 0.0))
        sl_dist_pct = abs(entry - sl) / entry * 100.0 if entry > 0 else 1.0

        # Step 1: Handle PENDING_LIMIT fill or expiration
        if status == "PENDING_LIMIT":
            expiry_h = LIMIT_EXPIRY_HOURS.get(tf, 24.0)
            expiry_dt = created_dt + timedelta(hours=expiry_h)
            filled_bar_pos = None

            for pos, (ts, row) in enumerate(bars.iterrows()):
                if ts > expiry_dt:
                    rec["status"] = "EXPIRED"
                    rec["closed_at"] = expiry_dt.isoformat()
                    rec["outcome_summary"] = f"Limit entry at {round_price(entry)} was not filled within {expiry_h:.0f}h — no capital risked."
                    return
                low = float(row["low"])
                high = float(row["high"])
                if low <= entry <= high:
                    status = "OPEN"
                    rec["status"] = "OPEN"
                    rec["filled_at"] = ts.isoformat()
                    filled_bar_pos = pos
                    break

            if status == "PENDING_LIMIT":
                if now_dt >= expiry_dt:
                    rec["status"] = "EXPIRED"
                    rec["closed_at"] = now_dt.isoformat()
                    rec["outcome_summary"] = f"Limit entry at {round_price(entry)} expired unfilled after {expiry_h:.0f}h — no capital risked."
                else:
                    rec["last_price"] = round_price(float(df["close"].iloc[-1]))
                return

            # Continue grading OPEN position starting AFTER the fill bar
            bars = bars.iloc[filled_bar_pos + 1 :]

        # Step 2: Grade OPEN position causally bar-by-bar with breakeven protection & MFE/MAE tracking
        for ts, row in bars.iterrows():
            high = float(row["high"])
            low = float(row["low"])
            ts_iso = ts.isoformat()

            if direction == "long":
                adv = max(0.0, (entry - low) / entry * 100.0)
                fav = max(0.0, (high - entry) / entry * 100.0)
                if adv > max_adv:
                    max_adv = adv
                if fav > max_fav:
                    max_fav = fav

                active_stop = be_lock if be_armed else sl
                if liq > 0 and low <= liq and (not be_armed) and liq >= active_stop:
                    self._close_record(rec, "LIQ", liq, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed)
                    return
                if low <= active_stop:
                    outcome = "BE" if be_armed else "LOSS"
                    self._close_record(rec, outcome, active_stop, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed)
                    return
                if high >= tp:
                    self._close_record(rec, "WIN", tp, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed)
                    return
                if not be_armed and be_trigger > 0 and high >= be_trigger:
                    be_armed = True
            else:
                adv = max(0.0, (high - entry) / entry * 100.0)
                fav = max(0.0, (entry - low) / entry * 100.0)
                if adv > max_adv:
                    max_adv = adv
                if fav > max_fav:
                    max_fav = fav

                active_stop = be_lock if be_armed else sl
                if liq > 0 and high >= liq and (not be_armed) and liq <= active_stop:
                    self._close_record(rec, "LIQ", liq, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed)
                    return
                if high >= active_stop:
                    outcome = "BE" if be_armed else "LOSS"
                    self._close_record(rec, outcome, active_stop, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed)
                    return
                if low <= tp:
                    self._close_record(rec, "WIN", tp, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed)
                    return
                if not be_armed and be_trigger > 0 and low <= be_trigger:
                    be_armed = True

        # Still OPEN: update live unrealized metrics
        last_close = float(df["close"].iloc[-1])
        spot_unr = (
            ((last_close - entry) / entry) * 100.0
            if direction == "long"
            else ((entry - last_close) / entry) * 100.0
        )
        rec["be_armed"] = be_armed
        rec["max_adverse_pct"] = round(max_adv, 2)
        rec["max_favorable_pct"] = round(max_fav, 2)
        rec["max_favorable_r"] = round(max_fav / max(sl_dist_pct, 0.05), 2)
        rec["last_price"] = round_price(last_close)
        rec["unrealized_spot_pct"] = round(spot_unr, 2)
        rec["unrealized_lev_roe_pct"] = round(max(-100.0, spot_unr * lev), 1)

        # Safety timeout for very old trades
        age_h = (now_dt - created_dt).total_seconds() / 3600.0
        if age_h >= MAX_OPEN_HOURS.get(tf, 336.0):
            outcome = "WIN" if spot_unr > 0.1 else "BE" if abs(spot_unr) <= 0.1 else "LOSS"
            self._close_record(rec, outcome, last_close, now_dt.isoformat(), entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed)

    @staticmethod
    def _close_record(
        rec: Dict,
        status: str,
        exit_price: float,
        closed_iso: str,
        entry: float,
        direction: str,
        lev: int,
        max_adv: float,
        max_fav: float,
        sl_dist_pct: float,
        be_armed: bool,
    ) -> None:
        spot_pct = (
            ((exit_price - entry) / entry) * 100.0
            if direction == "long"
            else ((entry - exit_price) / entry) * 100.0
        )
        fee_pct = float(rec.get("fee_round_trip_pct", 0.09))
        if status == "LIQ":
            lev_roe = -100.0
        else:
            lev_roe = max(-100.0, (spot_pct - fee_pct) * lev)

        mfe_r = round(max_fav / max(sl_dist_pct, 0.05), 2)
        start_dt = _parse_iso(rec.get("filled_at") or rec.get("created_at"))
        end_dt = _parse_iso(closed_iso)
        dur_min = int(max(0.0, (end_dt - start_dt).total_seconds() / 60.0)) if (start_dt and end_dt) else 0

        if status == "WIN":
            summary = f"Hit Take Profit ({spot_pct:+.2f}% spot, {lev_roe:+.1f}% ROE at {lev}x) after max drawdown -{max_adv:.2f}%."
        elif status == "BE":
            summary = f"Reached +{mfe_r:.2f}R (+{max_fav:.2f}% spot) to arm breakeven lock, then reversed to entry lock ({spot_pct:+.2f}%) — capital protected."
        elif status == "LIQ":
            summary = f"Liquidated at {round_price(exit_price)} before Stop Loss triggered (max adverse -{max_adv:.2f}%)."
        else:
            if mfe_r >= 0.65:
                summary = f"Reached +{mfe_r:.2f}R (+{max_fav:.2f}% spot) before reversing into Stop Loss ({spot_pct:.2f}% spot, {lev_roe:.1f}% ROE)."
            else:
                summary = f"Moved against entry (peak favorable only +{mfe_r:.2f}R / +{max_fav:.2f}%) and hit Stop Loss ({spot_pct:.2f}% spot)."

        rec["status"] = status
        rec["be_armed"] = be_armed
        rec["exit_price"] = round_price(exit_price)
        rec["last_price"] = round_price(exit_price)
        rec["closed_at"] = closed_iso
        rec["duration_min"] = dur_min
        rec["max_adverse_pct"] = round(max_adv, 2)
        rec["max_favorable_pct"] = round(max_fav, 2)
        rec["max_favorable_r"] = mfe_r
        rec["realized_spot_pct"] = round(spot_pct, 3)
        rec["realized_lev_roe_pct"] = round(lev_roe, 1)
        rec["outcome_summary"] = summary

    def record_new_signals(
        self,
        records: List[Dict],
        signals: List[Signal],
        now: Optional[datetime] = None,
        market_regime: Optional[Dict] = None,
    ) -> Tuple[List[Dict], int]:
        """
        Record ONLY top high-conviction signals respecting real $10 micro-account risk caps:
        - Max `max_concurrent_open` (default 4) active OPEN/PENDING trades simultaneously
          (prevents 50+ correlated altcoin positions wiping out a $10 account on one BTC candle!).
        - Max `max_same_direction` (default 2) active trades in the same direction (Long/Short).
        - Max 1 active trade per symbol at any time.
        """
        now_dt = now or datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()

        active_recs = [r for r in records if r.get("status") in ACTIVE_STATUSES]
        active_symbols = {r.get("symbol") for r in active_recs}
        dir_counts = {
            "long": sum(1 for r in active_recs if r.get("direction") == "long"),
            "short": sum(1 for r in active_recs if r.get("direction") == "short"),
        }
        total_active = len(active_recs)

        if total_active >= self.max_concurrent_open:
            return records, 0

        # Candidate crypto signals sorted by highest confidence (preferring positive backtest & confluence)
        candidates = [s for s in signals if s.strategy != "polymarket_arb" and s.confidence >= 0.60]
        candidates.sort(
            key=lambda s: (
                bool(s.metadata.get("positive_backtest", False)),
                int(s.metadata.get("confluence", {}).get("count", 1)) >= 2,
                float(s.confidence),
            ),
            reverse=True,
        )

        added = 0
        for sig in candidates:
            if total_active >= self.max_concurrent_open:
                break
            symbol = sig.symbol
            direction = sig.direction
            if symbol in active_symbols:
                continue
            if dir_counts.get(direction, 0) >= self.max_same_direction:
                continue

            cls = sig.metadata.get("leverage_class") or sig.metadata.get("futures", {}).get("leverage_class", "swing_5x_15x")
            meta = sig.metadata or {}
            # Only VALID_SETUP signals (never WATCHLIST or NO_TRADE) enter automated $10 paper journal
            setup_status = meta.get("setup_status")
            if setup_status is not None and setup_status != "VALID_SETUP":
                continue
            # Skip experimental setups (e.g., 100x limit) from automated $10 paper journal
            if self.exclude_experimental and (meta.get("experimental") or sig.strategy == "ultra_100x"):
                continue
            # Liquidity gate: block illiquid micro-cap traps (<$15M 24h volume) when live volume is known
            vol_24h = float(meta.get("volume_24h_usd") or 0.0)
            if vol_24h > 0.0 and vol_24h < self.min_volume_24h_usd:
                continue
            fut = meta.get("futures", {})
            entry = float(sig.entry_price)
            sl = float(sig.stop_loss)
            tp = float(sig.take_profit)
            if entry <= 0 or sl <= 0 or tp <= 0:
                continue

            entry_type = str(meta.get("entry_type") or fut.get("entry_type") or "market")
            tf = str(meta.get("timeframe", "1h"))
            lev = int(fut.get("leverage", {}).get("suggested", 5))
            mmr = float(fut.get("margin", {}).get("maintenance_pct", 0.5)) / 100.0
            liq = (
                max(0.0, entry * (1.0 - 1.0 / max(1, lev) + mmr))
                if direction == "long"
                else entry * (1.0 + 1.0 / max(1, lev) - mmr)
            )
            fee_rt_pct = float(fut.get("fee_round_trip_pct", 0.06 if entry_type == "limit" else 0.09))

            risk = abs(entry - sl)
            if direction == "long":
                be_trigger = entry + risk * self.breakeven_at_r
                be_lock = entry * (1.0 + self.breakeven_lock_pct)
            else:
                be_trigger = entry - risk * self.breakeven_at_r
                be_lock = entry * (1.0 - self.breakeven_lock_pct)

            rec_id = f"{symbol}|{cls}|{now_dt.strftime('%Y%m%d%H%M')}"
            status = "PENDING_LIMIT" if entry_type == "limit" else "OPEN"

            # Compact entry analysis snapshot so traders can audit WHY this setup was taken after Win/BE/Loss
            fta = meta.get("full_ta") or {}
            fta_ind = fta.get("indicators") or {}
            fta_st = fta.get("structure") or {}
            fta_vp = fta.get("volume_profile") or {}
            fta_fib = fta.get("fibonacci") or {}
            fta_cats = fta.get("category_scores") or {}
            bt_at_entry = meta.get("backtest") or {}
            mtf_at_entry = meta.get("mtf") or {}
            conf_at_entry = meta.get("confluence") or {}
            reg = market_regime or {}

            plan_at_entry = meta.get("trade_plan") or {}
            cb_at_entry = meta.get("confidence_breakdown") or {}
            analysis_snapshot = {
                "setup_status": meta.get("setup_status", "VALID_SETUP"),
                "confidence_score": meta.get("confidence_score", int(round(float(sig.confidence) * 100))),
                "confidence_grade": meta.get("confidence_grade", ""),
                "confidence_breakdown": cb_at_entry,
                "reasons": list(meta.get("reasons") or [])[:8],
                "entry_range": plan_at_entry.get("entry_range"),
                "tp1": plan_at_entry.get("tp1"),
                "tp2": plan_at_entry.get("tp2", round_price(tp)),
                "net_rr": plan_at_entry.get("net_rr", round(float(sig.risk_reward), 2)),
                "slippage_est_pct": meta.get("slippage_est_pct", 0.0),
                "spread_pct": meta.get("spread_pct", 0.0),
                "cancel_conditions": list(plan_at_entry.get("cancel_conditions") or [])[:4],
                "passed_gates": list(meta.get("passed_gates") or []),
                "sl_distance_pct": round(abs(entry - sl) / entry * 100.0, 2),
                "tp_distance_pct": round(abs(tp - entry) / entry * 100.0, 2),
                "btc_regime": reg.get("regime", ""),
                "btc_price": reg.get("btc_price", 0),
                "btc_24h_pct": reg.get("btc_24h_pct", 0),
                "mtf_4h": mtf_at_entry.get("tf_4h", ""),
                "mtf_1d": mtf_at_entry.get("tf_1d", ""),
                "mtf_alignment": mtf_at_entry.get("alignment", ""),
                "confluence_count": int(conf_at_entry.get("count", 1)),
                "independent_confluence": int(conf_at_entry.get("independent_count", 1)),
                "confluence_strategies": list(conf_at_entry.get("strategies") or []),
                "funding_8h_pct": fut.get("funding", {}).get("rate_8h_pct", 0.0),
                "open_interest_usd": fut.get("open_interest_usd", 0.0),
                "taker_buy_ratio": meta.get("taker_buy_ratio"),
                "volume_24h_usd": vol_24h,
                "bt_win_rate": bt_at_entry.get("win_rate"),
                "bt_profit_factor": bt_at_entry.get("profit_factor"),
                "bt_expectancy": bt_at_entry.get("expectancy"),
                "bt_trades": bt_at_entry.get("total_trades", 0),
                "ta_score": fta.get("score"),
                "ta_rating": fta.get("rating", ""),
                "ta_cats": fta_cats,
                "ta_indicators": {
                    "supertrend": fta_ind.get("supertrend", ""),
                    "ichimoku": fta_ind.get("ichimoku", ""),
                    "rsi_14": fta_ind.get("rsi_14"),
                    "mfi_14": fta_ind.get("mfi_14"),
                    "adx_14": fta_ind.get("adx_14"),
                    "obv_bias": fta_ind.get("obv_bias", ""),
                    "poc": fta_vp.get("poc"),
                    "fib_618": fta_fib.get("fib_618"),
                    "structure": fta_st.get("structure", ""),
                    "pattern": (
                        fta_st.get("wyckoff")
                        if fta_st.get("wyckoff") not in (None, "", "none")
                        else fta_st.get("bos")
                        if fta_st.get("bos") not in (None, "", "none")
                        else fta_st.get("divergence")
                        if fta_st.get("divergence") not in (None, "", "none")
                        else fta_st.get("candle_pattern", "")
                    ),
                },
            }

            records.insert(
                0,
                {
                    "id": rec_id,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                    "filled_at": None if status == "PENDING_LIMIT" else now_iso,
                    "closed_at": None,
                    "symbol": symbol,
                    "strategy": sig.strategy,
                    "direction": direction,
                    "timeframe": tf,
                    "leverage_class": cls,
                    "entry_type": entry_type,
                    "entry_price": round_price(entry),
                    "stop_loss": round_price(sl),
                    "take_profit": round_price(tp),
                    "be_trigger_price": round_price(be_trigger),
                    "be_lock_price": round_price(be_lock),
                    "liq_price": round_price(liq),
                    "native_leverage": lev,
                    "fee_round_trip_pct": round(fee_rt_pct, 3),
                    "confidence": round(float(sig.confidence), 3),
                    "risk_reward": round(float(sig.risk_reward), 2),
                    "status": status,
                    "be_armed": False,
                    "last_price": round_price(float(meta.get("current_market_price", entry))),
                    "exit_price": None,
                    "unrealized_spot_pct": 0.0,
                    "unrealized_lev_roe_pct": 0.0,
                    "realized_spot_pct": 0.0,
                    "realized_lev_roe_pct": 0.0,
                    "max_adverse_pct": 0.0,
                    "max_favorable_pct": 0.0,
                    "max_favorable_r": 0.0,
                    "duration_min": 0,
                    "outcome_summary": "",
                    "analysis": analysis_snapshot,
                },
            )
            active_symbols.add(symbol)
            dir_counts[direction] = dir_counts.get(direction, 0) + 1
            total_active += 1
            added += 1

        # Trim oldest records beyond max_records (always keeping active trades)
        if len(records) > self.max_records:
            active = [r for r in records if r.get("status") in ACTIVE_STATUSES]
            inactive = [r for r in records if r.get("status") not in ACTIVE_STATUSES]
            keep_inactive = max(0, self.max_records - len(active))
            records = active + inactive[:keep_inactive]

        records.sort(key=lambda r: r.get("created_at") or "", reverse=True)
        return records, added

    def build_and_save(self, records: List[Dict], output_dir: str = "docs") -> Dict:
        """Compute $10 compounding paper equity stats and save both cache and Pages history.json."""
        paper = compute_paper_equity(
            records,
            start_balance=self.start_balance,
            margin_fraction=self.margin_fraction,
        )
        payload = sanitize_for_json(
            {
                "schema_version": self.schema_version,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "summary": paper,
                "records": records,
            }
        )

        # Save to Actions cache directory
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        self.local_path.write_text(safe_json_dumps(payload, indent=2), encoding="utf-8")

        # Save to GitHub Pages output directory
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "history.json").write_text(safe_json_dumps(payload, indent=2), encoding="utf-8")
        return payload
