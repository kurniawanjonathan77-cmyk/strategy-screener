"""Live Signal History Tracker - Realistic Fills, SL-First Intrabar, Close-Confirmed BE, Time-Stops & Track Record."""

from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import aiohttp
import pandas as pd
from loguru import logger

from src.data.cache import safe_json_dumps, sanitize_for_json
from src.strategies.base import Signal, round_price, safe_float


PENDING_STATUSES = {"PENDING", "PENDING_LIMIT"}
ACTIVE_STATUSES = {"OPEN", "PENDING", "PENDING_LIMIT"}
CANCELLED_STATUSES = {
    "CANCELLED_SL_BEFORE_FILL",
    "CANCELLED_TP_BEFORE_FILL",
    "EXPIRED_NO_FILL",
    "EXPIRED",  # Legacy alias kept for backward compatibility
}
CLOSED_STATUSES = {"WIN", "BE", "LOSS", "LIQ", "TIME_EXIT"}

# Per-timeframe pending entry expiration windows (configurable in config.yaml -> history.pending_expiry_hours)
DEFAULT_PENDING_EXPIRY_HOURS = {
    "5m": 2.0,
    "15m": 6.0,
    "1h": 24.0,
}
LIMIT_EXPIRY_HOURS = DEFAULT_PENDING_EXPIRY_HOURS

# Per-timeframe cooldown after a position closes/cancels/expires on the same (symbol, timeframe, direction)
DEFAULT_COOLDOWN_HOURS = {
    "5m": 1.0,
    "15m": 4.0,
    "1h": 8.0,
}

# Time-stop windows for mean reversion & scalp if TP1 is not reached
DEFAULT_TIME_STOPS_HOURS = {
    "mean_reversion_1h": 8.0,
    "mean_reversion_15m": 4.0,
    "scalp_5m": 1.5,
}

# Safety timeout so orphaned OPEN trades without fresh data don't linger forever
MAX_OPEN_HOURS = {
    "5m": 72.0,
    "15m": 120.0,
    "1h": 336.0,  # 14 days
}


def _ensure_utc(dt: Optional[datetime]) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if isinstance(dt, pd.Timestamp):
        if pd.isna(dt):
            return datetime.now(timezone.utc)
        dt = dt.to_pydatetime()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_iso(ts) -> Optional[datetime]:
    if ts is None or ts == "":
        return None
    if isinstance(ts, pd.Timestamp):
        if pd.isna(ts):
            return None
        return _ensure_utc(ts.to_pydatetime())
    if isinstance(ts, datetime):
        return _ensure_utc(ts)
    try:
        s = str(ts).replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        return _ensure_utc(dt)
    except Exception:
        return None


def _status_rank(status: str) -> int:
    """Higher rank wins when merging local cache and remote Pages history."""
    if status in CLOSED_STATUSES or status in CANCELLED_STATUSES:
        return 3
    if status == "OPEN":
        return 2
    if status in PENDING_STATUSES:
        return 1
    return 0


def _is_valid_setup_record(rec: Dict) -> bool:
    """Only VALID_SETUP trades (never WATCHLIST, NO_TRADE, or below-min-notional) enter live statistics."""
    status = rec.get("setup_status")
    if status is None:
        status = (rec.get("analysis") or {}).get("setup_status", "VALID_SETUP")
    if status != "VALID_SETUP":
        return False
    if rec.get("risk_below_min_notional"):
        return False
    return True


def _summarize_track_group(rows: List[Dict], start_balance: float = 10.0) -> Dict:
    """Compute Out-of-Sample Live Paper metrics for a group of closed/TIME_EXIT VALID_SETUP trades."""
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_usd": 0.0,
            "expectancy_r": 0.0,
            "net_pnl_usd": 0.0,
            "max_drawdown_pct": 0.0,
            "max_drawdown_r": 0.0,
            "outcomes": {"tp2": 0, "tp1_be": 0, "sl": 0, "liq": 0, "time_exit": 0, "tp1_reached": 0},
            "sample_sufficient": False,
            "sample_warning": "Sampel live belum cukup (0/30) — bukan bukti edge",
        }

    tp2 = sum(1 for r in rows if r["status"] == "WIN")
    tp1_be = sum(1 for r in rows if r["status"] == "BE")
    sl_n = sum(1 for r in rows if r["status"] == "LOSS")
    liq_n = sum(1 for r in rows if r["status"] == "LIQ")
    time_n = sum(1 for r in rows if r["status"] == "TIME_EXIT")
    tp1_reached = sum(1 for r in rows if r.get("tp1_hit") or r["status"] in ("WIN", "BE"))

    pnls = [float(r["net_pnl_usd"]) for r in rows]
    r_mults = [float(r["r_multiple"]) for r in rows]

    gross_profit = sum(p for p in pnls if p > 0)
    gross_loss = abs(sum(p for p in pnls if p < 0))
    if gross_loss > 1e-9:
        pf = min(gross_profit / gross_loss, 99.99)
    elif gross_profit > 0:
        pf = 10.0
    else:
        pf = 0.0

    # Group sequential drawdown (% equity and R-units)
    eq = float(start_balance)
    peak_eq = eq
    max_dd_pct = 0.0
    cum_r = 0.0
    peak_r = 0.0
    max_dd_r = 0.0
    for p, r_val in zip(pnls, r_mults):
        eq = max(0.0, eq + p)
        if eq > peak_eq:
            peak_eq = eq
        if peak_eq > 0:
            dd = (peak_eq - eq) / peak_eq * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd
        cum_r += r_val
        if cum_r > peak_r:
            peak_r = cum_r
        dd_r = peak_r - cum_r
        if dd_r > max_dd_r:
            max_dd_r = dd_r

    sample_ok = n >= 30
    return {
        "n": int(n),
        "win_rate_pct": round((tp2 / n) * 100.0, 1),
        "profit_factor": round(pf, 2),
        "expectancy_usd": round(sum(pnls) / n, 3),
        "expectancy_r": round(sum(r_mults) / n, 3),
        "net_pnl_usd": round(sum(pnls), 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_r": round(max_dd_r, 2),
        "outcomes": {
            "tp2": int(tp2),
            "tp1_be": int(tp1_be),
            "sl": int(sl_n),
            "liq": int(liq_n),
            "time_exit": int(time_n),
            "tp1_reached": int(tp1_reached),
        },
        "sample_sufficient": bool(sample_ok),
        "sample_warning": "" if sample_ok else f"Sampel live belum cukup ({n}/30) — bukan bukti edge",
    }


def compute_paper_equity(
    records: List[Dict],
    start_balance: float = 10.0,
    margin_fraction: float = 0.15,
) -> Dict:
    """
    Compute fixed micro-account paper equity & Out-of-Sample Track Record strictly from
    closed/TIME_EXIT VALID_SETUP trades (excluding PENDING, CANCELLED_*, EXPIRED*, WATCHLIST).
    All PnL deducts round-trip fee + estimated slippage.
    """
    closed = [
        r for r in records
        if r.get("status") in CLOSED_STATUSES and _is_valid_setup_record(r)
    ]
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
    time_exits = 0

    class_stats: Dict[str, Dict] = {}
    graded_rows: List[Dict] = []
    by_strategy_rows: Dict[str, List[Dict]] = {}
    by_class_rows: Dict[str, List[Dict]] = {}

    for rec in closed:
        cls = rec.get("leverage_class", "swing_5x_15x")
        strat = rec.get("strategy", "unknown")
        if cls not in class_stats:
            class_stats[cls] = {
                "closed": 0, "wins": 0, "be": 0, "losses": 0, "liqs": 0, "time_exits": 0, "net_pnl_usd": 0.0
            }

        status = rec["status"]
        lev = max(1, int(rec.get("native_leverage", 5)))
        fee_rt_pct = safe_float(rec.get("fee_round_trip_pct"), 0.09)
        slip_pct = safe_float(
            rec.get("slippage_pct", (rec.get("analysis") or {}).get("slippage_est_pct", 0.03)),
            0.03,
        )
        total_cost_dec = max(0.0, (fee_rt_pct + slip_pct) / 100.0)
        spot_ret = safe_float(rec.get("realized_spot_pct"), 0.0) / 100.0

        margin = round(balance * margin_fraction, 4) if balance > 0.05 else 0.0
        notional = margin * lev
        cost_usd = notional * total_cost_dec

        if status == "LIQ":
            net_pnl = -margin
            liqs += 1
            class_stats[cls]["liqs"] += 1
        else:
            gross_pnl = notional * spot_ret
            net_pnl = max(-margin, gross_pnl - cost_usd)
            if status == "WIN":
                wins += 1
                class_stats[cls]["wins"] += 1
            elif status == "BE":
                bes += 1
                class_stats[cls]["be"] += 1
            elif status == "TIME_EXIT":
                # TIME_EXIT is NEVER counted as a full TP win
                time_exits += 1
                class_stats[cls]["time_exits"] += 1
            else:
                losses += 1
                class_stats[cls]["losses"] += 1

        # Consistent initial risk in USD & R-multiple (uses initial SL distance captured at fill, never distorted by BE)
        init_sl_pct = safe_float(rec.get("initial_sl_dist_pct"), 0.0)
        if init_sl_pct <= 0.0:
            ent = safe_float(rec.get("entry_price"), 0.0)
            sl_p = safe_float(rec.get("stop_loss"), 0.0)
            init_sl_pct = (abs(ent - sl_p) / ent * 100.0) if (ent > 0 and sl_p > 0) else 1.0
        init_risk_usd = min(margin, notional * (init_sl_pct / 100.0 + total_cost_dec)) if margin > 0 else 0.0
        r_mult = (net_pnl / init_risk_usd) if init_risk_usd > 1e-9 else 0.0

        balance = max(0.0, balance + net_pnl)
        if balance > peak:
            peak = balance
        dd = ((peak - balance) / peak * 100.0) if peak > 0 else 0.0
        if dd > max_dd_pct:
            max_dd_pct = dd

        rec["paper_margin_usd"] = round(margin, 2)
        rec["paper_pnl_usd"] = round(net_pnl, 2)
        rec["paper_balance_after"] = round(balance, 2)
        rec["paper_initial_risk_usd"] = round(init_risk_usd, 4)
        rec["paper_r_multiple"] = round(r_mult, 3)

        class_stats[cls]["closed"] += 1
        class_stats[cls]["net_pnl_usd"] = round(class_stats[cls]["net_pnl_usd"] + net_pnl, 2)

        row_info = {
            "status": status,
            "net_pnl_usd": net_pnl,
            "r_multiple": r_mult,
            "tp1_hit": bool(rec.get("tp1_hit", False)),
        }
        graded_rows.append(row_info)
        by_strategy_rows.setdefault(strat, []).append(row_info)
        by_class_rows.setdefault(cls, []).append(row_info)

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
    pending_count = sum(1 for r in records if r.get("status") in PENDING_STATUSES)
    expired_count = sum(1 for r in records if r.get("status") in ("EXPIRED", "EXPIRED_NO_FILL"))
    cancelled_count = sum(
        1 for r in records if r.get("status") in ("CANCELLED_SL_BEFORE_FILL", "CANCELLED_TP_BEFORE_FILL")
    )

    for cls, cs in class_stats.items():
        c = max(1, cs["closed"])
        cs["win_rate_pct"] = round((cs["wins"] / c) * 100.0, 1) if cs["closed"] else 0.0
        cs["non_loss_rate_pct"] = round(((cs["wins"] + cs["be"]) / c) * 100.0, 1) if cs["closed"] else 0.0

    overall_tr = _summarize_track_group(graded_rows, start_balance=start_balance)
    track_record = {
        "overall": overall_tr,
        "by_strategy": {
            st: _summarize_track_group(rows, start_balance=start_balance)
            for st, rows in sorted(by_strategy_rows.items())
        },
        "by_class": {
            cl: _summarize_track_group(rows, start_balance=start_balance)
            for cl, rows in sorted(by_class_rows.items())
        },
    }

    return {
        "start_balance_usd": round(start_balance, 2),
        "margin_fraction_pct": round(margin_fraction * 100.0, 1),
        "initial_margin_usd": round(start_balance * margin_fraction, 2),
        "current_balance_usd": round(balance, 2),
        "net_pnl_usd": round(balance - start_balance, 2),
        "total_return_pct": round(((balance - start_balance) / start_balance) * 100.0, 2) if start_balance > 0 else 0.0,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_r": overall_tr["max_drawdown_r"],
        "total_recorded": len(records),
        "total_closed": total_closed,
        "wins": wins,
        "breakevens": bes,
        "losses": losses,
        "liquidations": liqs,
        "time_exits": time_exits,
        "open_count": open_count,
        "pending_count": pending_count,
        "expired_count": expired_count,
        "cancelled_count": cancelled_count,
        "win_rate_pct": round((wins / total_closed) * 100.0, 1) if total_closed else 0.0,
        "non_loss_rate_pct": round(((wins + bes) / total_closed) * 100.0, 1) if total_closed else 0.0,
        "profit_factor": overall_tr["profit_factor"],
        "expectancy_usd": overall_tr["expectancy_usd"],
        "expectancy_r": overall_tr["expectancy_r"],
        "by_class": class_stats,
        "track_record": track_record,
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

        exp_cfg = hist_cfg.get("pending_expiry_hours") or {}
        self.pending_expiry_hours = {
            **DEFAULT_PENDING_EXPIRY_HOURS,
            **{str(k): float(v) for k, v in exp_cfg.items() if v is not None},
        }
        cd_cfg = hist_cfg.get("cooldown_hours") or {}
        self.cooldown_hours = {
            **DEFAULT_COOLDOWN_HOURS,
            **{str(k): float(v) for k, v in cd_cfg.items() if v is not None},
        }
        ts_cfg = hist_cfg.get("time_stops_hours") or bt_cfg.get("time_stops_hours") or {}
        self.time_stops_hours = {
            **DEFAULT_TIME_STOPS_HOURS,
            **{str(k): float(v) for k, v in ts_cfg.items() if v is not None},
        }
        self.last_added_signals: List[Signal] = []

    def _resolve_time_stop_hours(self, strategy_name: str, timeframe: str) -> Optional[float]:
        sname = str(strategy_name or "")
        tf = str(timeframe or "1h")
        if sname in ("mean_reversion", "mean_reversion_scalp", "smart_ta_confluence"):
            if tf == "1h":
                return float(self.time_stops_hours.get("mean_reversion_1h", 8.0))
            if tf == "15m":
                return float(self.time_stops_hours.get("mean_reversion_15m", 4.0))
        if tf == "5m" and (sname in ("scalp_50x", "ultra_100x", "mean_reversion_scalp") or "scalp" in sname):
            return float(self.time_stops_hours.get("scalp_5m", 1.5))
        return None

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
                if r_new > r_old:
                    merged[rid] = rec
                elif r_new == r_old:
                    t_new = _parse_iso(rec.get("updated_at"))
                    t_old = _parse_iso(prev.get("updated_at"))
                    if t_new is not None and (t_old is None or t_new > t_old):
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
        """Causally grade all PENDING/PENDING_LIMIT and OPEN records against real OHLCV candles."""
        now_dt = _ensure_utc(now)
        now_iso = now_dt.isoformat()

        for rec in records:
            status = rec.get("status", "OPEN")
            if status not in ACTIVE_STATUSES:
                continue

            symbol = rec.get("symbol", "")
            tf = rec.get("timeframe", "1h")
            df = self._pick_df(symbol, tf, market_data_1h, market_data_15m, market_data_5m)
            if df is None or df.empty:
                # Expire stale pending entries even if symbol dropped out of scan
                created_dt = _parse_iso(rec.get("created_at"))
                if status in PENDING_STATUSES and created_dt:
                    expiry_h = float(self.pending_expiry_hours.get(tf, DEFAULT_PENDING_EXPIRY_HOURS.get(tf, 24.0)))
                    age_h = (now_dt - created_dt).total_seconds() / 3600.0
                    if age_h >= expiry_h:
                        self._cancel_pending(
                            rec,
                            "EXPIRED_NO_FILL",
                            now_iso,
                            f"Pending entry expired unfilled after {expiry_h:g}h (symbol missing from scan) — PnL $0.",
                        )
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

    @staticmethod
    def _cancel_pending(rec: Dict, status: str, closed_iso: str, summary: str) -> None:
        rec["status"] = status
        rec["closed_at"] = closed_iso
        rec["exit_price"] = None
        rec["realized_spot_pct"] = 0.0
        rec["realized_lev_roe_pct"] = 0.0
        rec["paper_pnl_usd"] = 0.0
        rec["outcome_summary"] = summary

    def _grade_single_record(self, rec: Dict, df: pd.DataFrame, now_dt: datetime) -> None:
        now_dt = _ensure_utc(now_dt)
        created_dt = _parse_iso(rec.get("created_at"))
        if created_dt is None:
            return

        df = df.copy()
        if getattr(df.index, "tz", None) is None:
            df.index = pd.to_datetime(df.index, utc=True)
        else:
            df.index = df.index.tz_convert(timezone.utc)
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        direction = rec.get("direction", "long")
        entry = safe_float(rec.get("entry_price"), 0.0)
        sl = safe_float(rec.get("stop_loss"), 0.0)
        tp = safe_float(rec.get("take_profit"), 0.0)
        tp1 = safe_float(rec.get("tp1_price", rec.get("be_trigger_price")), 0.0)
        liq = safe_float(rec.get("liq_price"), 0.0)
        be_lock = safe_float(rec.get("be_lock_price"), entry)
        lev = max(1, int(rec.get("native_leverage", 5)))
        tf = str(rec.get("timeframe", "1h"))
        strategy = str(rec.get("strategy", ""))
        fee_pct = safe_float(rec.get("fee_round_trip_pct"), 0.09)
        slip_pct = safe_float(
            rec.get("slippage_pct", (rec.get("analysis") or {}).get("slippage_est_pct", 0.03)),
            0.03,
        )
        total_cost_pct = max(0.0, fee_pct + slip_pct)
        if entry <= 0:
            return

        status = rec.get("status", "PENDING")
        be_armed = bool(rec.get("be_armed", False))
        tp1_hit = bool(rec.get("tp1_hit", be_armed))
        max_adv = safe_float(rec.get("max_adverse_pct"), 0.0)
        max_fav = safe_float(rec.get("max_favorable_pct"), 0.0)
        sl_dist_pct = safe_float(rec.get("initial_sl_dist_pct"), 0.0)
        if sl_dist_pct <= 0.0:
            sl_dist_pct = abs(entry - sl) / entry * 100.0 if entry > 0 else 1.0

        # Step 1: Handle PENDING / PENDING_LIMIT fill, pre-fill SL/TP1 cancel, or per-TF expiration
        if status in PENDING_STATUSES:
            raw_range = rec.get("entry_range")
            if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
                z0, z1 = safe_float(raw_range[0], entry), safe_float(raw_range[1], entry)
                zone_lo, zone_hi = (min(z0, z1), max(z0, z1)) if (z0 > 0 and z1 > 0) else (entry, entry)
            else:
                zone_lo, zone_hi = entry, entry

            expiry_h = float(self.pending_expiry_hours.get(tf, DEFAULT_PENDING_EXPIRY_HOURS.get(tf, 24.0)))
            expiry_dt = created_dt + timedelta(hours=expiry_h)
            bars = df[df.index > created_dt]
            filled_bar_pos = None
            filled_dt = None

            for pos, (ts, row) in enumerate(bars.iterrows()):
                ts_dt = _ensure_utc(ts)
                if ts_dt > expiry_dt:
                    self._cancel_pending(
                        rec,
                        "EXPIRED_NO_FILL",
                        expiry_dt.isoformat(),
                        f"Entry zone {round_price(zone_lo)}–{round_price(zone_hi)} unfilled within {expiry_h:g}h — EXPIRED_NO_FILL (PnL $0).",
                    )
                    return

                bar_open = safe_float(row["open"], 0.0)
                high = safe_float(row["high"], 0.0)
                low = safe_float(row["low"], 0.0)
                close = safe_float(row["close"], 0.0)
                if bar_open <= 0 or low <= 0 or high <= 0 or close <= 0:
                    continue

                touches_zone = (low <= zone_hi) and (high >= zone_lo)
                sl_breached = (low <= sl) if direction == "long" else (high >= sl)
                tp1_breached = (tp1 > 0 and high >= tp1) if direction == "long" else (tp1 > 0 and low <= tp1)
                open_past_sl = (bar_open <= sl) if direction == "long" else (bar_open >= sl)
                open_past_tp1 = (tp1 > 0 and bar_open >= tp1) if direction == "long" else (tp1 > 0 and bar_open <= tp1)

                if not touches_zone:
                    # Conservative order: check SL invalidation before TP1 invalidation
                    if sl_breached:
                        self._cancel_pending(
                            rec,
                            "CANCELLED_SL_BEFORE_FILL",
                            ts_dt.isoformat(),
                            f"Price hit SL {round_price(sl)} before entry zone was filled — CANCELLED_SL_BEFORE_FILL (PnL $0).",
                        )
                        return
                    if tp1_breached:
                        self._cancel_pending(
                            rec,
                            "CANCELLED_TP_BEFORE_FILL",
                            ts_dt.isoformat(),
                            f"Price reached TP1 {round_price(tp1)} before entry zone was filled — CANCELLED_TP_BEFORE_FILL (PnL $0).",
                        )
                        return
                    continue

                # Bar touches entry_range: cancel if open already gapped beyond SL or TP1
                if open_past_sl:
                    self._cancel_pending(
                        rec,
                        "CANCELLED_SL_BEFORE_FILL",
                        ts_dt.isoformat(),
                        f"Candle opened past SL {round_price(sl)} before entry fill — CANCELLED_SL_BEFORE_FILL (PnL $0).",
                    )
                    return
                if open_past_tp1:
                    self._cancel_pending(
                        rec,
                        "CANCELLED_TP_BEFORE_FILL",
                        ts_dt.isoformat(),
                        f"Candle opened past TP1 {round_price(tp1)} before entry fill — CANCELLED_TP_BEFORE_FILL (PnL $0).",
                    )
                    return

                # Logical fill price based on direction of approach into entry_range
                if bar_open > zone_hi:
                    fill_price = zone_hi
                elif bar_open < zone_lo:
                    fill_price = zone_lo
                else:
                    fill_price = bar_open

                status = "OPEN"
                entry = fill_price
                filled_dt = ts_dt
                filled_bar_pos = pos

                mmr = safe_float(rec.get("mmr_pct"), 0.5) / 100.0
                be_lock = entry * (1.0 + self.breakeven_lock_pct) if direction == "long" else entry * (1.0 - self.breakeven_lock_pct)
                liq = max(0.0, entry * (1.0 - 1.0 / lev + mmr)) if direction == "long" else entry * (1.0 + 1.0 / lev - mmr)
                sl_dist_pct = abs(entry - sl) / max(entry, 1e-12) * 100.0

                rec["status"] = "OPEN"
                rec["filled_at"] = ts_dt.isoformat()
                rec["entry_price"] = round_price(entry)
                rec["be_lock_price"] = round_price(be_lock)
                rec["liq_price"] = round_price(liq)
                rec["initial_sl_dist_pct"] = round(sl_dist_pct, 4)
                fill_sp = round(safe_float((rec.get("analysis") or {}).get("spread_pct"), 0.0), 4)
                rec["fill_spread_pct"] = fill_sp
                if isinstance(rec.get("analysis"), dict):
                    rec["analysis"]["fill_spread_pct"] = fill_sp
                rec["last_graded_bar_at"] = ts_dt.isoformat()

                # Worst-case conservative check: if fill candle itself breaches LIQ or SL, stop out immediately
                if direction == "long":
                    adv = max(0.0, (entry - low) / entry * 100.0)
                    fav = max(0.0, (high - entry) / entry * 100.0)
                else:
                    adv = max(0.0, (high - entry) / entry * 100.0)
                    fav = max(0.0, (entry - low) / entry * 100.0)
                max_adv = max(max_adv, adv)
                max_fav = max(max_fav, fav)

                if direction == "long":
                    if liq > 0 and low <= liq and liq >= sl:
                        self._close_record(rec, "LIQ", liq, ts_dt.isoformat(), entry, direction, lev, max_adv, max_fav, sl_dist_pct, False, False)
                        return
                    if low <= sl:
                        self._close_record(rec, "LOSS", sl, ts_dt.isoformat(), entry, direction, lev, max_adv, max_fav, sl_dist_pct, False, False)
                        return
                    if tp1 > 0 and close > tp1:
                        be_armed = True
                        tp1_hit = True
                else:
                    if liq > 0 and high >= liq and liq <= sl:
                        self._close_record(rec, "LIQ", liq, ts_dt.isoformat(), entry, direction, lev, max_adv, max_fav, sl_dist_pct, False, False)
                        return
                    if high >= sl:
                        self._close_record(rec, "LOSS", sl, ts_dt.isoformat(), entry, direction, lev, max_adv, max_fav, sl_dist_pct, False, False)
                        return
                    if tp1 > 0 and close < tp1:
                        be_armed = True
                        tp1_hit = True

                rec["be_armed"] = be_armed
                rec["tp1_hit"] = tp1_hit
                break

            if status in PENDING_STATUSES:
                if now_dt >= expiry_dt:
                    self._cancel_pending(
                        rec,
                        "EXPIRED_NO_FILL",
                        now_dt.isoformat(),
                        f"Entry zone {round_price(zone_lo)}–{round_price(zone_hi)} expired unfilled after {expiry_h:g}h — EXPIRED_NO_FILL (PnL $0).",
                    )
                else:
                    rec["last_price"] = round_price(safe_float(df["close"].iloc[-1], entry))
                return

            bars = bars.iloc[filled_bar_pos + 1 :]
        else:
            filled_dt = _parse_iso(rec.get("filled_at")) or created_dt
            # Start strictly AFTER last already-graded bar so multi-run grading never double-grades or retroactively applies BE
            since_dt = _parse_iso(rec.get("last_graded_bar_at")) or filled_dt
            bars = df[df.index > since_dt]

        time_stop_h = self._resolve_time_stop_hours(strategy, tf)

        # Step 2: Grade OPEN position causally bar-by-bar
        # Conservative intrabar rule: when one candle touches both SL and TP, assume SL hits FIRST (worst-case).
        # BE rule: SL moves to BE lock ONLY starting on the next candle after a setup-TF candle CLOSES past TP1.
        for ts, row in bars.iterrows():
            ts_dt = _ensure_utc(ts)
            high = safe_float(row["high"], 0.0)
            low = safe_float(row["low"], 0.0)
            close = safe_float(row["close"], 0.0)
            if high <= 0 or low <= 0 or close <= 0:
                continue
            ts_iso = ts_dt.isoformat()

            if direction == "long":
                adv = max(0.0, (entry - low) / entry * 100.0)
                fav = max(0.0, (high - entry) / entry * 100.0)
                if adv > max_adv:
                    max_adv = adv
                if fav > max_fav:
                    max_fav = fav

                active_stop = be_lock if be_armed else sl
                if liq > 0 and low <= liq and (not be_armed) and liq >= active_stop:
                    self._close_record(rec, "LIQ", liq, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed, tp1_hit)
                    return
                if low <= active_stop:
                    outcome = "BE" if be_armed else "LOSS"
                    self._close_record(rec, outcome, active_stop, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed, tp1_hit)
                    return
                if high >= tp:
                    self._close_record(rec, "WIN", tp, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed, True)
                    return
                # Arm BE for NEXT candle ONLY after candle CLOSES strictly above TP1
                if not be_armed and tp1 > 0 and close > tp1:
                    be_armed = True
                    tp1_hit = True
            else:
                adv = max(0.0, (high - entry) / entry * 100.0)
                fav = max(0.0, (entry - low) / entry * 100.0)
                if adv > max_adv:
                    max_adv = adv
                if fav > max_fav:
                    max_fav = fav

                active_stop = be_lock if be_armed else sl
                if liq > 0 and high >= liq and (not be_armed) and liq <= active_stop:
                    self._close_record(rec, "LIQ", liq, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed, tp1_hit)
                    return
                if high >= active_stop:
                    outcome = "BE" if be_armed else "LOSS"
                    self._close_record(rec, outcome, active_stop, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed, tp1_hit)
                    return
                if low <= tp:
                    self._close_record(rec, "WIN", tp, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed, True)
                    return
                # Arm BE for NEXT candle ONLY after candle CLOSES strictly below TP1
                if not be_armed and tp1 > 0 and close < tp1:
                    be_armed = True
                    tp1_hit = True

            # Time-stop check for Mean Reversion & Scalp if TP1 still not reached
            if time_stop_h is not None and (not be_armed) and (not tp1_hit):
                elapsed_h = (ts_dt - filled_dt).total_seconds() / 3600.0
                if elapsed_h >= time_stop_h:
                    self._close_record(rec, "TIME_EXIT", close, ts_iso, entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed, tp1_hit)
                    return

            rec["last_graded_bar_at"] = ts_iso

        # Still OPEN: update live unrealized metrics (strictly net of fee + slippage)
        last_close = safe_float(df["close"].iloc[-1], entry)
        spot_unr = (
            ((last_close - entry) / entry) * 100.0
            if direction == "long"
            else ((entry - last_close) / entry) * 100.0
        )
        net_spot_unr = spot_unr - total_cost_pct
        rec["be_armed"] = be_armed
        rec["tp1_hit"] = tp1_hit
        rec["max_adverse_pct"] = round(max_adv, 2)
        rec["max_favorable_pct"] = round(max_fav, 2)
        rec["max_favorable_r"] = round(max_fav / max(sl_dist_pct, 0.05), 2)
        rec["last_price"] = round_price(last_close)
        rec["unrealized_spot_pct"] = round(spot_unr, 2)
        rec["unrealized_net_spot_pct"] = round(net_spot_unr, 2)
        rec["unrealized_lev_roe_pct"] = round(max(-100.0, net_spot_unr * lev), 1)

        # Wall-clock time-stop check when candle feed hasn't produced a bar past deadline yet
        elapsed_now_h = (now_dt - filled_dt).total_seconds() / 3600.0
        if time_stop_h is not None and (not be_armed) and (not tp1_hit) and elapsed_now_h >= time_stop_h:
            self._close_record(rec, "TIME_EXIT", last_close, now_dt.isoformat(), entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed, tp1_hit)
            return

        # Safety timeout for very old trades
        if elapsed_now_h >= MAX_OPEN_HOURS.get(tf, 336.0):
            self._close_record(rec, "TIME_EXIT", last_close, now_dt.isoformat(), entry, direction, lev, max_adv, max_fav, sl_dist_pct, be_armed, tp1_hit)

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
        tp1_hit: bool = False,
    ) -> None:
        spot_pct = (
            ((exit_price - entry) / entry) * 100.0
            if direction == "long"
            else ((entry - exit_price) / entry) * 100.0
        )
        fee_pct = safe_float(rec.get("fee_round_trip_pct"), 0.09)
        slip_pct = safe_float(
            rec.get("slippage_pct", (rec.get("analysis") or {}).get("slippage_est_pct", 0.03)),
            0.03,
        )
        total_cost_pct = max(0.0, fee_pct + slip_pct)
        if status == "LIQ":
            lev_roe = -100.0
        else:
            lev_roe = max(-100.0, (spot_pct - total_cost_pct) * lev)

        mfe_r = round(max_fav / max(sl_dist_pct, 0.05), 2)
        start_dt = _parse_iso(rec.get("filled_at") or rec.get("created_at"))
        end_dt = _parse_iso(closed_iso)
        dur_min = int(max(0.0, (end_dt - start_dt).total_seconds() / 60.0)) if (start_dt and end_dt) else 0

        if status == "WIN":
            summary = f"Hit Take Profit ({spot_pct:+.2f}% spot, {lev_roe:+.1f}% net ROE at {lev}x after {total_cost_pct:.2f}% cost) with max drawdown -{max_adv:.2f}%."
        elif status == "BE":
            summary = f"Closed candle past TP1 (+{mfe_r:.2f}R / +{max_fav:.2f}% spot) to arm BE lock, then reversed to entry lock ({spot_pct:+.2f}%, {lev_roe:+.1f}% net ROE)."
        elif status == "TIME_EXIT":
            summary = f"Time-stop reached before TP1; exited at {round_price(exit_price)} ({spot_pct:+.2f}% spot, {lev_roe:+.1f}% net ROE after {total_cost_pct:.2f}% fee+slippage)."
        elif status == "LIQ":
            summary = f"Liquidated at {round_price(exit_price)} before Stop Loss triggered (max adverse -{max_adv:.2f}%)."
        else:
            if mfe_r >= 0.65:
                summary = f"Reached +{mfe_r:.2f}R (+{max_fav:.2f}% spot) before reversing into Stop Loss ({spot_pct:.2f}% spot, {lev_roe:.1f}% net ROE)."
            else:
                summary = f"Moved against entry (peak favorable only +{mfe_r:.2f}R / +{max_fav:.2f}%) and hit Stop Loss ({spot_pct:.2f}% spot)."

        rec["status"] = status
        rec["be_armed"] = be_armed
        rec["tp1_hit"] = bool(tp1_hit or status in ("WIN", "BE"))
        rec["exit_price"] = round_price(exit_price)
        rec["last_price"] = round_price(exit_price)
        rec["closed_at"] = closed_iso
        rec["duration_min"] = dur_min
        rec["max_adverse_pct"] = round(max_adv, 2)
        rec["max_favorable_pct"] = round(max_fav, 2)
        rec["max_favorable_r"] = mfe_r
        rec["fee_round_trip_pct"] = round(fee_pct, 3)
        rec["slippage_pct"] = round(slip_pct, 3)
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
        Record ONLY VALID_SETUP signals passing min-notional, liquidity, dedup, cooldown & risk caps.
        New signals enter as PENDING unless entry_type == 'market' AND live price is inside entry_range.
        Stores newly accepted signals in `self.last_added_signals` for deduped alert dispatch.
        """
        now_dt = _ensure_utc(now)
        now_iso = now_dt.isoformat()
        self.last_added_signals = []

        active_recs = [r for r in records if r.get("status") in ACTIVE_STATUSES]
        active_symbols = {r.get("symbol") for r in active_recs}
        active_keys = {
            (r.get("symbol", ""), str(r.get("timeframe", "1h")), r.get("direction", ""))
            for r in active_recs
        }
        dir_counts = {
            "long": sum(1 for r in active_recs if r.get("direction") == "long"),
            "short": sum(1 for r in active_recs if r.get("direction") == "short"),
        }
        total_active = len(active_recs)

        # Latest finish timestamp per (symbol, timeframe, direction) for cooldown enforcement
        latest_finished_by_key: Dict[Tuple[str, str, str], datetime] = {}
        for r in records:
            if r.get("status") in (CLOSED_STATUSES | CANCELLED_STATUSES):
                k = (r.get("symbol", ""), str(r.get("timeframe", "1h")), r.get("direction", ""))
                end_dt = _parse_iso(r.get("closed_at") or r.get("updated_at") or r.get("created_at"))
                if end_dt is not None:
                    prev = latest_finished_by_key.get(k)
                    if prev is None or end_dt > prev:
                        latest_finished_by_key[k] = end_dt

        if total_active >= self.max_concurrent_open:
            return records, 0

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
            meta = sig.metadata or {}
            tf = str(meta.get("timeframe", "1h"))
            key = (symbol, tf, direction)

            # Dedup: block if same (symbol, tf, direction) or symbol is currently PENDING or OPEN
            if key in active_keys or symbol in active_symbols:
                continue
            # Cooldown: block if same (symbol, tf, direction) recently closed/cancelled/expired
            cd_h = float(self.cooldown_hours.get(tf, DEFAULT_COOLDOWN_HOURS.get(tf, 8.0)))
            last_end = latest_finished_by_key.get(key)
            if last_end is not None and (now_dt - last_end).total_seconds() < cd_h * 3600.0:
                continue
            if dir_counts.get(direction, 0) >= self.max_same_direction:
                continue

            cls = meta.get("leverage_class") or meta.get("futures", {}).get("leverage_class", "swing_5x_15x")
            # Strictly VALID_SETUP only (never WATCHLIST or NO_TRADE)
            setup_status = meta.get("setup_status")
            if setup_status is not None and setup_status != "VALID_SETUP":
                continue
            # Block signals whose risk-% equity size is below exchange MIN_NOTIONAL or exceeds equity
            plan_at_entry = meta.get("trade_plan") or {}
            risk_sz = plan_at_entry.get("risk_sizing") or {}
            if risk_sz.get("below_min_notional") or risk_sz.get("margin_exceeds_equity"):
                continue
            if self.exclude_experimental and (meta.get("experimental") or sig.strategy == "ultra_100x"):
                continue
            vol_24h = safe_float(meta.get("volume_24h_usd"), 0.0)
            if vol_24h > 0.0 and vol_24h < self.min_volume_24h_usd:
                continue

            fut = meta.get("futures", {})
            entry = safe_float(sig.entry_price, 0.0)
            sl = safe_float(sig.stop_loss, 0.0)
            tp = safe_float(sig.take_profit, 0.0)
            if entry <= 0 or sl <= 0 or tp <= 0:
                continue

            entry_type = str(meta.get("entry_type") or fut.get("entry_type") or "market")
            lev = max(1, int(fut.get("leverage", {}).get("suggested", 5)))
            mmr = safe_float(fut.get("margin", {}).get("maintenance_pct"), 0.5) / 100.0
            fee_rt_pct = safe_float(fut.get("fee_round_trip_pct"), 0.06 if entry_type == "limit" else 0.09)
            spread_pct = safe_float(meta.get("spread_pct", plan_at_entry.get("spread_pct", 0.0)), 0.0)
            slippage_pct = safe_float(
                meta.get("slippage_est_pct", plan_at_entry.get("slippage_est_pct")),
                0.015 if entry_type == "limit" else 0.03,
            )

            # Determine entry_range
            raw_range = plan_at_entry.get("entry_range")
            if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
                r0, r1 = safe_float(raw_range[0], 0.0), safe_float(raw_range[1], 0.0)
                if r0 > 0 and r1 > 0:
                    zone_lo, zone_hi = min(r0, r1), max(r0, r1)
                else:
                    zone_lo, zone_hi = entry, entry
            elif entry_type == "limit":
                zone_lo, zone_hi = entry, entry
            else:
                band = 0.0015 if tf == "5m" else (0.0025 if tf == "15m" else 0.0035)
                zone_lo, zone_hi = entry * (1.0 - band), entry * (1.0 + band)

            # Realistic fill: enter as PENDING unless market mode AND live market price is inside entry_range
            raw_mkt = meta.get("current_market_price")
            cur_mkt = safe_float(raw_mkt, 0.0) if raw_mkt is not None else 0.0
            can_instant_fill = (entry_type == "market") and (cur_mkt > 0.0) and (zone_lo <= cur_mkt <= zone_hi)

            if can_instant_fill:
                status = "OPEN"
                eff_entry = cur_mkt
                filled_at = now_iso
                fill_spread_pct = round(spread_pct, 4)
            else:
                status = "PENDING"
                eff_entry = entry
                filled_at = None
                fill_spread_pct = None

            liq = (
                max(0.0, eff_entry * (1.0 - 1.0 / lev + mmr))
                if direction == "long"
                else eff_entry * (1.0 + 1.0 / lev - mmr)
            )
            risk = abs(eff_entry - sl)
            raw_tp1 = safe_float(plan_at_entry.get("tp1"), 0.0)
            if direction == "long":
                tp1_price = raw_tp1 if (raw_tp1 > eff_entry and raw_tp1 < tp) else (eff_entry + risk * self.breakeven_at_r)
                be_lock = eff_entry * (1.0 + self.breakeven_lock_pct)
            else:
                tp1_price = raw_tp1 if (0.0 < raw_tp1 < eff_entry and raw_tp1 > tp) else (eff_entry - risk * self.breakeven_at_r)
                be_lock = eff_entry * (1.0 - self.breakeven_lock_pct)
            initial_sl_dist_pct = abs(eff_entry - sl) / max(eff_entry, 1e-12) * 100.0

            rec_id = f"{symbol}|{cls}|{tf}|{direction}|{now_dt.strftime('%Y%m%d%H%M')}"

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
            cb_at_entry = meta.get("confidence_breakdown") or {}

            analysis_snapshot = {
                "setup_status": meta.get("setup_status", "VALID_SETUP"),
                "confidence_score": meta.get("confidence_score", int(round(float(sig.confidence) * 100))),
                "confidence_grade": meta.get("confidence_grade", ""),
                "confidence_breakdown": cb_at_entry,
                "reasons": list(meta.get("reasons") or [])[:8],
                "entry_range": [round_price(zone_lo), round_price(zone_hi)],
                "tp1": round_price(tp1_price),
                "tp2": plan_at_entry.get("tp2", round_price(tp)),
                "net_rr": plan_at_entry.get("net_rr", round(float(sig.risk_reward), 2)),
                "fee_round_trip_pct": round(fee_rt_pct, 3),
                "slippage_pct": round(slippage_pct, 3),
                "slippage_est_pct": round(slippage_pct, 3),
                "spread_pct": round(spread_pct, 4),
                "fill_spread_pct": fill_spread_pct,
                "cancel_conditions": list(plan_at_entry.get("cancel_conditions") or [])[:6],
                "passed_gates": list(meta.get("passed_gates") or []),
                "sl_distance_pct": round(initial_sl_dist_pct, 2),
                "tp_distance_pct": round(abs(tp - eff_entry) / max(eff_entry, 1e-12) * 100.0, 2),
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
                    "filled_at": filled_at,
                    "last_graded_bar_at": None,
                    "closed_at": None,
                    "setup_status": "VALID_SETUP",
                    "symbol": symbol,
                    "strategy": sig.strategy,
                    "direction": direction,
                    "timeframe": tf,
                    "leverage_class": cls,
                    "entry_type": entry_type,
                    "signal_price": round_price(entry),
                    "entry_price": round_price(eff_entry),
                    "entry_range": [round_price(zone_lo), round_price(zone_hi)],
                    "stop_loss": round_price(sl),
                    "tp1_price": round_price(tp1_price),
                    "take_profit": round_price(tp),
                    "be_trigger_price": round_price(tp1_price),
                    "be_lock_price": round_price(be_lock),
                    "liq_price": round_price(liq),
                    "mmr_pct": round(mmr * 100.0, 3),
                    "initial_sl_dist_pct": round(initial_sl_dist_pct, 4),
                    "native_leverage": lev,
                    "fee_round_trip_pct": round(fee_rt_pct, 3),
                    "slippage_pct": round(slippage_pct, 3),
                    "fill_spread_pct": fill_spread_pct,
                    "confidence": round(float(sig.confidence), 3),
                    "risk_reward": round(float(sig.risk_reward), 2),
                    "status": status,
                    "be_armed": False,
                    "tp1_hit": False,
                    "last_price": round_price(cur_mkt if cur_mkt > 0 else entry),
                    "exit_price": None,
                    "unrealized_spot_pct": 0.0,
                    "unrealized_net_spot_pct": 0.0,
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
            active_keys.add(key)
            dir_counts[direction] = dir_counts.get(direction, 0) + 1
            total_active += 1
            added += 1
            self.last_added_signals.append(sig)

        # Trim oldest records beyond max_records (always keeping active trades)
        if len(records) > self.max_records:
            active = [r for r in records if r.get("status") in ACTIVE_STATUSES]
            inactive = [r for r in records if r.get("status") not in ACTIVE_STATUSES]
            keep_inactive = max(0, self.max_records - len(active))
            records = active + inactive[:keep_inactive]

        records.sort(key=lambda r: r.get("created_at") or "", reverse=True)
        return records, added

    @staticmethod
    def _atomic_write_text(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)

    def build_and_save(self, records: List[Dict], output_dir: str = "docs") -> Dict:
        """Compute paper equity & Out-of-Sample Track Record and atomically save cache + Pages history.json."""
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
        serialized = safe_json_dumps(payload, indent=2)

        lock_fp = None
        try:
            import fcntl

            self.local_path.parent.mkdir(parents=True, exist_ok=True)
            lock_fp = open(self.local_path.parent / ".history.lock", "w", encoding="utf-8")
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        except Exception:
            lock_fp = None

        try:
            self._atomic_write_text(self.local_path, serialized)
            out_path = Path(output_dir)
            self._atomic_write_text(out_path / "history.json", serialized)
        finally:
            if lock_fp is not None:
                try:
                    import fcntl

                    fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
                lock_fp.close()

        return payload
