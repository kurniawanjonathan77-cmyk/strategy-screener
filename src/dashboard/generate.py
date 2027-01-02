"""Dashboard Generator - Flat Native Split-Pane Desk UI (Progressive Disclosure)"""

import html as html_lib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from src.data.cache import safe_json_dumps, sanitize_for_json
from src.strategies.base import Signal


def generate_dashboard(
    signals: List[Signal],
    backtests: List[Dict],
    config: dict,
    output_dir: str = "docs",
    market_regime: Optional[Dict] = None,
    discovered_count: int = 0,
    live_futures_count: int = 0,
    history_data: Optional[Dict] = None,
    watchlist: Optional[List[Signal]] = None,
    rejected: Optional[List[Signal]] = None,
):
    """Generate static interactive HTML dashboard and RFC-valid JSON API files."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    now_iso = datetime.now(timezone.utc).isoformat()
    signals_data = sanitize_for_json([s.to_dict() for s in signals])
    watchlist_data = sanitize_for_json([s.to_dict() for s in (watchlist or [])])
    rejected_data = sanitize_for_json([s.to_dict() for s in (rejected or [])])
    valid_crypto_count = sum(1 for s in signals if s.strategy != "polymarket_arb")

    backtests_data = []
    for bt in backtests:
        overall = bt.get("overall", {})
        backtests_data.append(
            sanitize_for_json(
                {
                    "strategy": bt["strategy"],
                    "symbol": bt["symbol"],
                    "timeframe": bt.get("timeframe", "1h"),
                    "trades": overall.get("total_trades", 0),
                    "win_rate": overall.get("win_rate", 0.0),
                    "expectancy": overall.get("expectancy", 0.0),
                    "sharpe": overall.get("sharpe_ratio", 0.0),
                    "max_dd": overall.get("max_drawdown", 0.0),
                    "profit_factor": overall.get("profit_factor", 0.0),
                    "total_return": overall.get("total_return", 0.0),
                    "passes_filters": bt.get("passes_filters", False),
                    "leverage_sim": bt.get("leverage_sim", {}),
                }
            )
        )

    strategy_summary: Dict[str, Dict] = {}
    lev_accum = defaultdict(
        lambda: defaultdict(
            lambda: {
                "count": 0,
                "trades": 0,
                "liqs": 0,
                "ret": 0.0,
                "dd": 0.0,
                "wr": 0.0,
                "survived": 0,
            }
        )
    )

    for bt in backtests:
        key = bt["strategy"]
        overall = bt.get("overall", {})
        if key not in strategy_summary:
            strategy_summary[key] = {
                "count": 0,
                "timeframe": bt.get("timeframe", "1h"),
                "total_trades": 0,
                "avg_wr": 0.0,
                "avg_exp": 0.0,
                "avg_sharpe": 0.0,
                "avg_dd": 0.0,
                "avg_pf": 0.0,
                "passed": 0,
                "leverage_sim": {},
            }
        s = strategy_summary[key]
        s["count"] += 1
        s["total_trades"] += int(overall.get("total_trades", 0))
        s["avg_wr"] += float(overall.get("win_rate", 0.0))
        s["avg_exp"] += float(overall.get("expectancy", 0.0))
        s["avg_sharpe"] += float(overall.get("sharpe_ratio", 0.0))
        s["avg_dd"] += float(overall.get("max_drawdown", 0.0))
        s["avg_pf"] += float(overall.get("profit_factor", 0.0))
        if bt.get("passes_filters", False):
            s["passed"] += 1

        for lev_label, sim in bt.get("leverage_sim", {}).items():
            la = lev_accum[key][lev_label]
            la["count"] += 1
            la["trades"] += int(sim.get("total_trades", 0))
            la["liqs"] += int(sim.get("liquidations", 0))
            la["ret"] += float(sim.get("total_return_pct", 0.0))
            la["dd"] += float(sim.get("max_drawdown_pct", 0.0))
            la["wr"] += float(sim.get("win_rate", 0.0))
            if sim.get("survived", False):
                la["survived"] += 1

    for key, s in strategy_summary.items():
        if s["count"] > 0:
            s["avg_wr"] = round(s["avg_wr"] / s["count"], 4)
            s["avg_exp"] = round(s["avg_exp"] / s["count"], 4)
            s["avg_sharpe"] = round(s["avg_sharpe"] / s["count"], 2)
            s["avg_dd"] = round(s["avg_dd"] / s["count"], 4)
            s["avg_pf"] = round(s["avg_pf"] / s["count"], 2)

        lev_out = {}
        for lev_label, la in lev_accum[key].items():
            c = max(1, la["count"])
            lev_out[lev_label] = {
                "avg_wr": round(la["wr"] / c, 4),
                "total_liqs": int(la["liqs"]),
                "liq_rate": round(la["liqs"] / max(1, la["trades"]), 4),
                "avg_ret_pct": round(la["ret"] / c, 2),
                "avg_dd_pct": round(la["dd"] / c, 2),
                "survival_rate": round(la["survived"] / c, 4),
            }
        s["leverage_sim"] = lev_out

    regime = sanitize_for_json(market_regime or {})

    (output_path / "signals.json").write_text(
        safe_json_dumps(
            {
                "timestamp": now_iso,
                "verdict": "VALID_SETUPS_AVAILABLE" if valid_crypto_count > 0 else "NO_TRADE",
                "market_regime": regime,
                "counts": {
                    "valid_setups": valid_crypto_count,
                    "watchlist": len(watchlist_data),
                    "no_trade": len(rejected_data),
                    "polymarket": len(signals_data) - valid_crypto_count,
                },
                "signals": signals_data,
                "watchlist": watchlist_data,
                "no_trade": rejected_data,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (output_path / "performance.json").write_text(
        safe_json_dumps(
            {
                "timestamp": now_iso,
                "backtests": backtests_data,
                "strategy_summary": strategy_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    payload = {
        "timestamp": now_iso,
        "title": config.get("output", {}).get("dashboard", {}).get("title", "Strategy Screener"),
        "repo_url": config.get("output", {}).get("dashboard", {}).get(
            "repo_url", "https://github.com/kurniawanjonathan77-cmyk/strategy-screener"
        ),
        "update_interval_min": config.get("output", {}).get("dashboard", {}).get("update_interval_min", 30),
        "discovered_count": discovered_count,
        "live_futures_count": live_futures_count,
        "market_regime": regime,
        "signals": signals_data,
        "watchlist": watchlist_data,
        "no_trade": rejected_data,
        "backtests": backtests_data,
        "strategy_summary": strategy_summary,
        "history": sanitize_for_json(history_data or {"summary": {}, "records": []}),
    }

    html_doc = generate_html(payload)
    (output_path / "index.html").write_text(html_doc, encoding="utf-8")

    # Publish editorial architecture diagram alongside dashboard if present
    arch_src = Path("diagrams/strategy-screener-architecture.html")
    if arch_src.exists():
        (output_path / "architecture.html").write_text(
            arch_src.read_text(encoding="utf-8"), encoding="utf-8"
        )

    print(f"Dashboard generated in {output_path}")


def generate_html(payload: Dict) -> str:
    """Build a decluttered, progressive-disclosure trade desk UI (light sheet + graphite dark)."""
    title = html_lib.escape(str(payload.get("title", "Strategy Screener")))
    repo_url = html_lib.escape(str(payload.get("repo_url", "https://github.com")))
    update_min = int(payload.get("update_interval_min", 30))
    embedded_json = safe_json_dumps(payload, indent=None).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="id" data-theme="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js" defer></script>
  <style>
    :root {{
      --bg: #ffffff;
      --bg-subtle: #f5f6f8;
      --bg-hover: #f0f2f5;
      --bg-selected: #eceff3;
      --line: #e4e6eb;
      --line-strong: #cdd2da;

      --ink: #14171a;
      --ink-2: #536471;
      --ink-3: #76838f;

      --inv-bg: #14171a;
      --inv-ink: #ffffff;

      --pos: #137333;
      --pos-bg: #e9f6ee;
      --neg: #c5221f;
      --neg-bg: #fceeee;
      --warn: #9a5700;
      --warn-bg: #fdf5e7;
      --info-bg: #f1f4f9;

      --font: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}

    [data-theme="dark"] {{
      --bg: #16181c;
      --bg-subtle: #1d2026;
      --bg-hover: #23272f;
      --bg-selected: #282d37;
      --line: #2b3038;
      --line-strong: #3e4551;

      --ink: #ebedf0;
      --ink-2: #9ba3ae;
      --ink-3: #7b8491;

      --inv-bg: #ebedf0;
      --inv-ink: #16181c;

      --pos: #34c759;
      --pos-bg: rgba(52, 199, 89, 0.14);
      --neg: #ff5a52;
      --neg-bg: rgba(255, 90, 82, 0.14);
      --warn: #f0a83c;
      --warn-bg: rgba(240, 168, 60, 0.15);
      --info-bg: #1f242e;
    }}

    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html {{ font-size: 14px; -webkit-font-smoothing: antialiased; }}
    body {{
      font-family: var(--font);
      font-feature-settings: "cv02", "cv03", "cv04", "tnum";
      background: var(--bg);
      color: var(--ink);
      line-height: 1.45;
      min-height: 100vh;
      overflow-x: hidden;
    }}
    button, input, select {{ font: inherit; color: inherit; }}
    button {{ cursor: pointer; background: none; border: none; }}
    a {{ color: inherit; text-decoration: none; }}
    :focus-visible {{ outline: 2px solid var(--ink); outline-offset: 1px; }}

    .tnum {{ font-variant-numeric: tabular-nums; }}
    .pos {{ color: var(--pos); }}
    .neg {{ color: var(--neg); }}
    .warn {{ color: var(--warn); }}
    .muted {{ color: var(--ink-2); }}
    .faint {{ color: var(--ink-3); }}

    /* Top Navigation Bar (46px) */
    .topbar {{
      height: 46px;
      padding: 0 20px;
      border-bottom: 1px solid var(--line);
      background: var(--bg);
      display: flex; align-items: center; justify-content: space-between; gap: 16px;
      position: sticky; top: 0; z-index: 40;
    }}
    .topbar-left {{ display: flex; align-items: center; gap: 24px; min-width: 0; }}
    .wordmark {{ font-weight: 600; font-size: 0.96rem; letter-spacing: -0.02em; white-space: nowrap; }}

    .nav-tabs {{ display: flex; align-items: stretch; height: 46px; gap: 4px; }}
    .nav-tab {{
      padding: 0 10px;
      font-size: 0.9rem; font-weight: 500; color: var(--ink-2);
      border-bottom: 2px solid transparent;
      display: inline-flex; align-items: center; gap: 6px;
      white-space: nowrap;
    }}
    .nav-tab:hover {{ color: var(--ink); }}
    .nav-tab.active {{ color: var(--ink); border-bottom-color: var(--ink); font-weight: 600; }}
    .nav-count {{ font-size: 0.8rem; color: var(--ink-3); font-weight: 400; }}

    .topbar-right {{ display: flex; align-items: center; gap: 14px; font-size: 0.84rem; white-space: nowrap; }}
    .btc-readout {{ display: flex; align-items: center; gap: 8px; color: var(--ink-2); }}
    .btc-readout strong {{ color: var(--ink); font-weight: 600; }}
    .theme-btn {{
      padding: 4px 10px; border: 1px solid var(--line); border-radius: 5px;
      font-size: 0.8rem; color: var(--ink-2);
    }}
    .theme-btn:hover {{ border-color: var(--line-strong); color: var(--ink); }}

    .view {{ display: none; }}
    .view.active {{ display: block; }}

    /* Split-Pane Trade Desk */
    .split-desk {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 460px;
      height: calc(100vh - 46px);
      min-height: 560px;
    }}

    /* Left Pane: Compact 2-Row Filter + Scannable 6-Column Table */
    .list-pane {{
      display: flex; flex-direction: column;
      border-right: 1px solid var(--line);
      min-width: 0; height: 100%; overflow: hidden;
    }}
    .filter-header {{
      padding: 10px 16px;
      border-bottom: 1px solid var(--line);
      background: var(--bg);
      display: flex; flex-direction: column; gap: 8px;
    }}
    .filter-row {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    }}

    .bucket-tabs {{
      display: inline-flex; border: 1px solid var(--line-strong); border-radius: 6px;
      overflow: hidden; background: var(--bg-subtle);
    }}
    .bucket-tabs button {{
      height: 32px; padding: 0 12px; font-size: 0.85rem; font-weight: 500;
      color: var(--ink-2); border-right: 1px solid var(--line);
      display: inline-flex; align-items: center; gap: 5px; white-space: nowrap;
    }}
    .bucket-tabs button:last-child {{ border-right: none; }}
    .bucket-tabs button:hover {{ color: var(--ink); background: var(--bg-hover); }}
    .bucket-tabs button.active {{ background: var(--inv-bg); color: var(--inv-ink); font-weight: 600; }}
    .bucket-tabs button.active .b-cnt {{ color: inherit; opacity: 0.78; }}
    .b-cnt {{ font-size: 0.78rem; color: var(--ink-3); }}

    .seg-inline {{
      display: inline-flex; border: 1px solid var(--line-strong); border-radius: 5px;
      overflow: hidden; background: var(--bg);
    }}
    .seg-inline button {{
      height: 30px; padding: 0 10px; font-size: 0.81rem; color: var(--ink-2);
      border-right: 1px solid var(--line); white-space: nowrap;
    }}
    .seg-inline button:last-child {{ border-right: none; }}
    .seg-inline button:hover {{ color: var(--ink); background: var(--bg-hover); }}
    .seg-inline button.active {{ background: var(--inv-bg); color: var(--inv-ink); font-weight: 500; }}

    .search-input {{
      flex: 1 1 180px; min-width: 140px; height: 32px; padding: 0 10px;
      border: 1px solid var(--line); border-radius: 5px; background: var(--bg-subtle);
      font-size: 0.84rem;
    }}
    .search-input:focus {{ background: var(--bg); border-color: var(--line-strong); outline: none; }}
    .ctrl-select {{
      height: 28px; padding: 0 8px; border: 1px solid var(--line); border-radius: 5px;
      background: var(--bg); font-size: 0.81rem; color: var(--ink);
    }}
    .list-meta {{
      margin-left: auto; font-size: 0.78rem; color: var(--ink-3);
      display: inline-flex; align-items: center; gap: 10px;
    }}
    .text-link {{ color: var(--ink-2); text-decoration: underline; text-underline-offset: 2px; font-size: 0.8rem; }}
    .text-link:hover {{ color: var(--ink); }}

    /* Badges */
    .badge {{
      display: inline-flex; align-items: center; gap: 4px;
      padding: 1px 6px; border-radius: 4px;
      font-size: 0.72rem; font-weight: 600; line-height: 1.5; white-space: nowrap;
    }}
    .badge-valid {{ background: var(--pos); color: #ffffff; }}
    .badge-watch {{ background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn); }}
    .badge-notrade {{ background: var(--bg-subtle); color: var(--ink-2); border: 1px solid var(--line-strong); }}
    .badge-long {{ background: var(--pos-bg); color: var(--pos); }}
    .badge-short {{ background: var(--neg-bg); color: var(--neg); }}
    .badge-over {{ background: var(--neg-bg); color: var(--neg); border: 1px solid var(--neg); }}
    .badge-safe {{ background: var(--pos-bg); color: var(--pos); }}
    .badge-iso {{ background: var(--bg-subtle); color: var(--ink-2); border: 1px solid var(--line-strong); font-weight: 500; }}
    .tag-outline {{
      display: inline-block; padding: 1px 6px;
      border: 1px solid var(--line-strong); border-radius: 4px;
      font-size: 0.72rem; font-weight: 500; color: var(--ink-2); vertical-align: middle;
    }}
    .tag-warn {{ border-color: var(--neg); color: var(--neg); background: var(--neg-bg); }}

    /* Setup Table */
    .table-scroll {{ flex: 1; overflow-y: auto; }}
    table.desk-table {{ width: 100%; border-collapse: collapse; }}
    table.desk-table thead th {{
      position: sticky; top: 0; z-index: 5;
      background: var(--bg-subtle);
      border-bottom: 1px solid var(--line);
      padding: 8px 12px;
      font-size: 0.77rem; font-weight: 500; color: var(--ink-2);
      text-align: left; white-space: nowrap;
    }}
    table.desk-table thead th.num, table.desk-table tbody td.num {{ text-align: right; }}
    table.desk-table tbody tr {{
      border-bottom: 1px solid var(--line);
      cursor: pointer;
    }}
    table.desk-table tbody tr:hover {{ background: var(--bg-hover); }}
    table.desk-table tbody tr.selected {{
      background: var(--bg-selected);
      box-shadow: inset 3px 0 0 var(--ink);
    }}
    table.desk-table tbody td {{
      padding: 10px 12px; vertical-align: middle; white-space: nowrap;
    }}
    .cell-main {{ font-weight: 600; font-size: 0.9rem; color: var(--ink); display: flex; align-items: center; gap: 6px; }}
    .cell-sub {{ font-size: 0.77rem; color: var(--ink-2); margin-top: 2px; }}

    /* Right Pane: 3-Tier Progressive Disclosure Inspector */
    .detail-pane {{
      height: 100%; overflow-y: auto;
      background: var(--bg);
      display: flex; flex-direction: column;
      min-width: 0;
    }}
    .detail-mobile-bar {{
      display: none;
      position: sticky; top: 0; z-index: 15;
      height: 46px; padding: 0 14px;
      background: var(--bg); border-bottom: 1px solid var(--line);
      align-items: center; justify-content: space-between; gap: 10px;
      flex-shrink: 0;
    }}
    .detail-mobile-back {{
      font-size: 0.88rem; font-weight: 500; color: var(--ink);
      padding: 6px 6px; min-height: 36px; display: inline-flex; align-items: center; gap: 4px;
    }}
    .detail-mobile-sym {{ font-size: 0.92rem; font-weight: 600; }}

    .detail-inner {{
      padding: 16px 20px 32px;
      display: flex; flex-direction: column; gap: 14px;
      min-width: 0;
    }}
    .det-head {{
      display: flex; align-items: flex-start; justify-content: space-between; gap: 10px;
      padding-bottom: 12px; border-bottom: 1px solid var(--line);
    }}
    .det-sym-row {{ display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }}
    .det-sym {{ font-size: 1.2rem; font-weight: 600; letter-spacing: -0.02em; }}
    .det-sub {{ font-size: 0.82rem; color: var(--ink-2); margin-top: 4px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}

    .btn-flat {{
      height: 32px; padding: 0 12px; border-radius: 5px;
      border: 1px solid var(--line-strong); background: var(--bg); color: var(--ink);
      font-size: 0.82rem; font-weight: 500; display: inline-flex; align-items: center; justify-content: center; gap: 6px;
      white-space: nowrap;
    }}
    .btn-flat:hover {{ background: var(--bg-hover); }}
    .btn-primary {{
      background: var(--inv-bg); color: var(--inv-ink); border-color: var(--inv-bg);
    }}
    .btn-primary:hover {{ opacity: 0.88; background: var(--inv-bg); }}
    .btn-copy-full {{
      width: 100%; height: 38px; font-size: 0.88rem; font-weight: 600; border-radius: 6px;
    }}

    .notice {{
      padding: 8px 11px; font-size: 0.81rem; border-radius: 5px;
      border-left: 3px solid var(--ink); background: var(--info-bg);
      line-height: 1.4;
    }}
    .notice.danger {{ border-left-color: var(--neg); background: var(--neg-bg); color: var(--neg); }}
    .notice.caution {{ border-left-color: var(--warn); background: var(--warn-bg); color: var(--ink); }}

    .iso-strip {{
      display: flex; align-items: baseline; gap: 8px;
      font-size: 0.78rem; color: var(--ink-2);
      padding: 6px 10px; border-radius: 5px;
      background: var(--bg-subtle); border: 1px solid var(--line);
      line-height: 1.38;
    }}
    .iso-strip.high-lev {{ border-color: var(--neg); background: var(--neg-bg); color: var(--neg); }}

    /* Rencana Order Card */
    .order-card {{
      border: 1px solid var(--line-strong); border-radius: 8px;
      padding: 14px; background: var(--bg);
      display: flex; flex-direction: column; gap: 12px;
      min-width: 0;
    }}
    .order-card-head {{
      display: flex; justify-content: space-between; align-items: baseline; gap: 8px;
    }}
    .order-card-title {{ font-size: 0.92rem; font-weight: 600; }}
    .order-grid {{
      display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px 14px;
      border-top: 1px solid var(--line);
      padding-top: 10px;
    }}
    .og-item {{ min-width: 0; }}
    .og-item.full {{ grid-column: 1 / -1; }}
    .og-k {{ font-size: 0.75rem; color: var(--ink-2); }}
    .og-v {{ font-size: 0.9rem; font-weight: 600; margin-top: 1px; word-break: break-word; }}
    .og-sub {{ font-size: 0.74rem; color: var(--ink-3); margin-top: 1px; line-height: 1.35; }}

    .order-highlights {{
      display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px; padding-top: 4px;
    }}
    .hl-box {{
      border: 1px solid var(--line); border-radius: 6px;
      padding: 8px 10px; background: var(--bg-subtle); min-width: 0;
    }}
    .hl-k {{ font-size: 0.73rem; color: var(--ink-2); }}
    .hl-v {{ font-size: 1rem; font-weight: 600; margin-top: 2px; letter-spacing: -0.01em; }}
    .hl-sub {{ font-size: 0.71rem; color: var(--ink-3); margin-top: 2px; line-height: 1.25; }}

    /* Sizing Saya Panel (Persistent DOM) */
    .sizing-card {{
      border: 1px solid var(--line); border-radius: 8px;
      padding: 12px 14px; background: var(--bg-subtle);
      display: flex; flex-direction: column; gap: 10px;
    }}
    .sizing-head {{
      display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
    }}
    .sizing-title {{ font-size: 0.84rem; font-weight: 600; }}
    .sizing-grid {{
      display: grid; grid-template-columns: 1fr 1fr; gap: 10px; align-items: start;
    }}
    .sz-field {{ display: flex; flex-direction: column; gap: 4px; min-width: 0; }}
    .sz-field.full {{ grid-column: 1 / -1; }}
    .sz-field label {{ font-size: 0.76rem; color: var(--ink-2); font-weight: 500; }}
    .sz-row {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
    .num-input {{
      width: 82px; height: 30px; padding: 0 8px;
      border: 1px solid var(--line-strong); border-radius: 5px;
      background: var(--bg); text-align: right; font-size: 0.84rem; font-weight: 500;
    }}
    .sz-hint {{ font-size: 0.72rem; color: var(--ink-3); }}

    /* Progressive Disclosure Accordions (<details>) */
    .acc-stack {{ display: flex; flex-direction: column; border-top: 1px solid var(--line); }}
    details.acc {{
      border-bottom: 1px solid var(--line);
    }}
    details.acc > summary {{
      list-style: none; cursor: pointer;
      padding: 11px 2px;
      font-size: 0.85rem; font-weight: 600; color: var(--ink);
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      user-select: none;
    }}
    details.acc > summary::-webkit-details-marker {{ display: none; }}
    details.acc > summary::after {{
      content: "▸"; font-size: 0.82rem; color: var(--ink-3);
      transition: transform 0.14s ease;
    }}
    details.acc[open] > summary::after {{ transform: rotate(90deg); }}
    .acc-body {{ padding: 2px 0 14px; display: flex; flex-direction: column; gap: 12px; }}

    details.sub-acc {{
      border-top: 1px solid var(--line); padding-top: 6px; margin-top: 4px;
    }}
    details.sub-acc > summary {{
      list-style: none; cursor: pointer; font-size: 0.8rem; font-weight: 500; color: var(--ink-2);
      padding: 4px 0; display: flex; align-items: center; justify-content: space-between;
    }}
    details.sub-acc > summary::-webkit-details-marker {{ display: none; }}
    details.sub-acc > summary::after {{ content: "▸"; font-size: 0.76rem; color: var(--ink-3); }}
    details.sub-acc[open] > summary::after {{ transform: rotate(90deg); }}

    /* Score Pillar Bars & Gate Chips */
    .pillar-list {{ display: flex; flex-direction: column; gap: 7px; }}
    .pillar-row {{ display: grid; grid-template-columns: 118px minmax(0, 1fr) 46px; align-items: center; gap: 8px; font-size: 0.79rem; }}
    .pillar-bar {{ height: 6px; border-radius: 3px; background: var(--bg-selected); overflow: hidden; }}
    .pillar-fill {{ height: 100%; background: var(--ink); border-radius: 3px; }}
    .gate-chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .gate-chip {{
      font-size: 0.75rem; padding: 3px 8px; border-radius: 4px; line-height: 1.35;
      border: 1px solid var(--line); background: var(--bg-subtle); color: var(--ink-2);
    }}
    .gate-chip.fail {{ border-color: var(--neg); background: var(--neg-bg); color: var(--neg); }}
    .gate-chip.pass {{ border-color: var(--line); color: var(--ink-2); }}

    /* Key-Value Ledger & Mini Table */
    .ledger {{ border-top: 1px solid var(--line); }}
    .ledger-row {{
      display: flex; justify-content: space-between; align-items: baseline; gap: 10px;
      padding: 6px 0; border-bottom: 1px solid var(--line); font-size: 0.82rem;
    }}
    .ledger-row .k {{ color: var(--ink-2); }}
    .ledger-row .v {{ font-weight: 500; text-align: right; }}
    .ledger-2col {{
      display: grid; grid-template-columns: 1fr 1fr; gap: 0 16px;
      border-top: 1px solid var(--line);
    }}
    .mini-table-wrap {{ overflow-x: auto; }}
    table.mini-table {{ width: 100%; border-collapse: collapse; font-size: 0.78rem; border-top: 1px solid var(--line); }}
    table.mini-table th {{
      padding: 6px 5px; text-align: right; font-weight: 500; color: var(--ink-2);
      border-bottom: 1px solid var(--line); font-size: 0.73rem; white-space: nowrap;
    }}
    table.mini-table th:first-child, table.mini-table td:first-child {{ text-align: left; padding-left: 4px; }}
    table.mini-table th:last-child, table.mini-table td:last-child {{ padding-right: 4px; }}
    table.mini-table td {{ padding: 6px 5px; text-align: right; border-bottom: 1px solid var(--line); cursor: pointer; white-space: nowrap; }}
    table.mini-table tbody tr:hover {{ background: var(--bg-hover); }}
    table.mini-table tbody tr.active-tier {{ background: var(--bg-selected); outline: 1px solid var(--ink); font-weight: 600; }}

    .rule-list {{
      padding-left: 16px; display: flex; flex-direction: column; gap: 5px;
      font-size: 0.8rem; color: var(--ink-2); line-height: 1.42;
    }}
    .sec-head {{
      font-size: 0.83rem; font-weight: 600; color: var(--ink);
      display: flex; justify-content: space-between; align-items: baseline; gap: 8px;
      margin-bottom: 8px;
    }}
    .sec-head span:last-child {{ font-size: 0.77rem; font-weight: 400; color: var(--ink-2); }}

    /* Full-Page Views (History, Backtests & Polymarket) */
    .page-sheet {{ max-width: 1160px; margin: 0 auto; padding: 22px 20px 56px; }}
    .sheet-title {{ font-size: 1.2rem; font-weight: 600; letter-spacing: -0.02em; margin-bottom: 4px; }}
    .sheet-sub {{ font-size: 0.85rem; color: var(--ink-2); margin-bottom: 18px; max-width: 78ch; }}
    .charts-2col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-bottom: 26px; }}
    .chart-wrap {{ border-top: 1px solid var(--line); padding-top: 12px; }}
    .chart-box {{ height: 220px; position: relative; margin-top: 8px; }}

    .sheet-table-wrap {{ overflow-x: auto; margin-bottom: 24px; border-top: 1px solid var(--line); }}
    table.sheet-table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    table.sheet-table th {{
      padding: 8px 10px; border-bottom: 1px solid var(--line-strong);
      font-size: 0.77rem; font-weight: 500; color: var(--ink-2);
      text-align: left; background: var(--bg-subtle); white-space: nowrap;
    }}
    table.sheet-table th.num, table.sheet-table td.num {{ text-align: right; }}
    table.sheet-table td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
    table.sheet-table tbody tr:hover {{ background: var(--bg-hover); }}

    .sheet-foot {{
      margin-top: 24px; padding-top: 14px; border-top: 1px solid var(--line);
      font-size: 0.78rem; color: var(--ink-3); display: flex; flex-wrap: wrap; gap: 14px;
    }}
    .sheet-foot a:hover {{ color: var(--ink); text-decoration: underline; }}

    /* History Summary & Track Record Strip */
    .stat-strip {{
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
      border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
      margin-bottom: 14px;
    }}
    .stat-cell {{
      padding: 12px 14px;
      border-right: 1px solid var(--line);
    }}
    .stat-cell:first-child {{ padding-left: 0; }}
    .stat-cell:last-child {{ border-right: none; }}
    .stat-k {{ font-size: 0.77rem; color: var(--ink-2); }}
    .stat-v {{ font-size: 1.18rem; font-weight: 600; margin-top: 2px; letter-spacing: -0.02em; }}
    .stat-s {{ font-size: 0.75rem; color: var(--ink-3); margin-top: 2px; }}

    .tr-strip {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 14px;
      padding: 9px 12px; border: 1px solid var(--line); border-radius: 6px;
      background: var(--bg-subtle); margin-bottom: 14px; font-size: 0.81rem;
    }}
    .tr-empty-box {{
      padding: 14px 16px; border: 1px dashed var(--line-strong); border-radius: 6px;
      background: var(--bg-subtle); color: var(--ink-2); font-size: 0.84rem;
      margin-bottom: 16px; max-width: 720px;
    }}
    .eq-inline-note {{
      font-size: 0.8rem; color: var(--ink-3); margin-bottom: 18px;
    }}

    .hist-controls {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
      margin-bottom: 10px;
    }}
    .hist-mobile-list {{ display: none; }}
    .empty-state {{ padding: 40px 20px; text-align: center; color: var(--ink-2); font-size: 0.88rem; }}
    .empty-banner {{
      padding: 28px 20px; text-align: center; color: var(--ink-2); font-size: 0.88rem;
      display: flex; flex-direction: column; align-items: center; gap: 12px;
    }}
    .empty-actions {{ display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; }}

    .toast {{
      position: fixed; bottom: 18px; right: 20px; z-index: 90;
      background: var(--inv-bg); color: var(--inv-ink);
      padding: 8px 14px; border-radius: 6px; font-size: 0.82rem; font-weight: 500;
      opacity: 0; pointer-events: none; transition: opacity 0.15s;
    }}
    .toast.show {{ opacity: 1; }}

    /* History Trade Autopsy Drawer */
    .hist-backdrop {{
      position: fixed; inset: 0; z-index: 75;
      background: rgba(15, 23, 42, 0.28);
      opacity: 0; pointer-events: none; transition: opacity 0.16s;
    }}
    .hist-backdrop.open {{ opacity: 1; pointer-events: auto; }}
    .hist-drawer {{
      position: fixed; top: 0; right: 0; bottom: 0; z-index: 80;
      width: min(460px, 100vw);
      background: var(--bg); border-left: 1px solid var(--line);
      transform: translateX(100%); transition: transform 0.2s ease;
      display: flex; flex-direction: column; overflow: hidden;
    }}
    .hist-drawer.open {{ transform: translateX(0); }}
    .hist-drawer-bar {{
      position: sticky; top: 0; z-index: 5;
      height: 46px; padding: 0 16px;
      border-bottom: 1px solid var(--line); background: var(--bg);
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      flex-shrink: 0;
    }}
    .hist-drawer-body {{
      flex: 1; overflow-y: auto; -webkit-overflow-scrolling: touch;
      padding: 16px 18px calc(28px + env(safe-area-inset-bottom, 0px));
      display: flex; flex-direction: column; gap: 16px;
    }}
    #histTbody tr {{ cursor: pointer; }}
    .hist-hint {{ font-size: 0.78rem; color: var(--ink-3); }}

    .track-wrap {{ position: relative; height: 42px; margin: 6px 0 10px; }}
    .track-rail {{ position: absolute; left: 0; right: 0; top: 20px; height: 2px; background: var(--line-strong); }}
    .track-risk {{ position: absolute; top: 19px; height: 4px; background: var(--neg); }}
    .track-reward {{ position: absolute; top: 19px; height: 4px; background: var(--pos); }}
    .track-mark {{ position: absolute; top: 16px; transform: translateX(-50%); }}
    .track-tick {{ width: 2px; height: 10px; background: var(--ink); margin: 0 auto; }}
    .track-lbl {{ position: absolute; left: 50%; transform: translateX(-50%); font-size: 0.71rem; white-space: nowrap; }}
    .track-lbl.top {{ bottom: 13px; }}
    .track-lbl.bot {{ top: 13px; }}

    .mobile-list {{ display: none; }}
    body.sheet-open {{ overflow: hidden; }}

    @media (max-width: 1024px) {{
      .split-desk {{ grid-template-columns: 1fr; height: auto; min-height: 0; }}
      .list-pane {{ border-right: none; height: auto; overflow: visible; }}
      .detail-pane {{
        position: fixed; inset: 0; z-index: 70;
        transform: translateX(100%); transition: transform 0.2s ease;
        -webkit-overflow-scrolling: touch;
      }}
      .detail-pane.mobile-open {{ transform: translateX(0); }}
      .detail-mobile-bar {{ display: flex; }}
      .detail-inner {{
        padding: 14px 14px calc(28px + env(safe-area-inset-bottom, 0px));
      }}
      .charts-2col {{ grid-template-columns: 1fr; }}
    }}

    @media (max-width: 768px) {{
      .topbar {{ height: auto; padding: 0; flex-wrap: wrap; gap: 0; }}
      .topbar-left {{ display: contents; }}
      .wordmark {{ order: 1; padding: 10px 0 10px 14px; font-size: 0.94rem; }}
      .topbar-right {{ order: 2; padding: 8px 14px 8px 0; gap: 8px; margin-left: auto; }}
      .btc-readout .faint {{ display: none; }}
      #scanTimestamp {{ display: none; }}
      .nav-tabs {{
        order: 3; width: 100%; height: 40px;
        border-top: 1px solid var(--line); padding: 0 6px; gap: 0;
      }}
      .nav-tab {{ flex: 1; justify-content: center; font-size: 0.84rem; padding: 0 4px; }}

      .filter-header {{ padding: 10px 12px; }}
      .bucket-tabs {{ width: 100%; }}
      .bucket-tabs button {{ flex: 1; justify-content: center; padding: 0 6px; font-size: 0.82rem; }}
      .search-input {{ flex: 1 1 100%; height: 34px; font-size: 16px; }}
      .ctrl-select {{ flex: 1 1 44%; height: 34px; font-size: 14px; }}

      .table-scroll {{ display: none; }}
      .mobile-list {{ display: block; }}
      .m-row {{
        width: 100%; text-align: left;
        padding: 12px 14px; border-bottom: 1px solid var(--line);
        display: flex; align-items: flex-start; justify-content: space-between; gap: 10px;
        background: var(--bg);
      }}
      .m-row:active {{ background: var(--bg-hover); }}
      .m-row.selected {{ background: var(--bg-selected); box-shadow: inset 3px 0 0 var(--ink); }}
      .m-row-l {{ min-width: 0; flex: 1; }}
      .m-row-top {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
      .m-sym {{ font-size: 0.96rem; font-weight: 600; }}
      .m-sub {{ margin-top: 4px; font-size: 0.78rem; color: var(--ink-2); display: flex; flex-wrap: wrap; gap: 4px 10px; }}
      .m-row-r {{ text-align: right; flex-shrink: 0; }}

      .order-grid {{ grid-template-columns: 1fr 1fr; gap: 8px 10px; }}
      .order-highlights {{ grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }}
      .hl-box {{ padding: 7px 6px; }}
      .hl-v {{ font-size: 0.92rem; }}
      .sizing-grid {{ grid-template-columns: 1fr; }}
      .num-input {{ font-size: 16px; height: 34px; }}

      .page-sheet {{ padding: 16px 12px 44px; }}
      .stat-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .stat-cell {{ padding: 10px 8px; border-right: 1px solid var(--line); border-bottom: 1px solid var(--line); }}
      .stat-cell:nth-child(even) {{ border-right: none; }}
      .stat-cell:nth-child(odd) {{ padding-left: 0; }}
      .stat-cell:nth-last-child(-n+2) {{ border-bottom: none; }}
      #histTableWrap {{ display: none; }}
      .hist-mobile-list {{ display: block; border-top: 1px solid var(--line); }}
      .ledger-2col {{ grid-template-columns: 1fr; }}
      .pillar-row {{ grid-template-columns: 98px minmax(0, 1fr) 42px; }}
      .toast {{ left: 14px; right: 14px; bottom: calc(14px + env(safe-area-inset-bottom, 0px)); text-align: center; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-left">
      <div class="wordmark">Strategy Screener</div>
      <nav class="nav-tabs" role="tablist">
        <button class="nav-tab active" role="tab" aria-selected="true" data-view="signals" type="button">
          Setups <span class="nav-count tnum" id="navCountSignals">0</span>
        </button>
        <button class="nav-tab" role="tab" aria-selected="false" data-view="history" type="button">
          History <span class="nav-count tnum" id="navCountHist">0</span>
        </button>
        <button class="nav-tab" role="tab" aria-selected="false" data-view="backtest" type="button">
          Backtests <span class="nav-count tnum" id="navCountBt">0</span>
        </button>
        <button class="nav-tab" role="tab" aria-selected="false" data-view="polymarket" type="button">
          Polymarket <span class="nav-count tnum" id="navCountPm">0</span>
        </button>
      </nav>
    </div>
    <div class="topbar-right">
      <div class="btc-readout tnum" id="btcReadout">Loading...</div>
      <span class="faint tnum" id="scanTimestamp"></span>
      <button class="theme-btn" id="themeToggle" type="button">Dark</button>
    </div>
  </header>

  <!-- VIEW 1: SETUPS SPLIT DESK -->
  <section class="view active" id="view-signals">
    <div class="split-desk">
      <!-- Left List Pane -->
      <div class="list-pane">
        <div class="filter-header">
          <!-- Row 1: Primary status tabs + search + direction -->
          <div class="filter-row">
            <div class="bucket-tabs" id="bucketSeg" role="tablist" aria-label="Status setup">
              <button type="button" class="active" data-bucket="valid">Valid <span class="b-cnt tnum" id="cntBucketValid">(0)</span></button>
              <button type="button" data-bucket="watchlist">Watchlist <span class="b-cnt tnum" id="cntBucketWatch">(0)</span></button>
              <button type="button" data-bucket="no_trade">No Trade <span class="b-cnt tnum" id="cntBucketNoTrade">(0)</span></button>
            </div>
            <input class="search-input" id="searchInput" type="text" placeholder="Cari pair (mis. BTC, LINK)..." aria-label="Cari pair" />
            <div class="seg-inline" id="dirSeg">
              <button type="button" class="active" data-dir="all">Semua</button>
              <button type="button" data-dir="long">Long</button>
              <button type="button" data-dir="short">Short</button>
            </div>
          </div>

          <!-- Row 2: Compact secondary filters -->
          <div class="filter-row">
            <select class="ctrl-select" id="levClassFilter" aria-label="Leverage class">
              <option value="all">Leverage: Semua</option>
              <option value="swing_5x_15x">Swing 5–15x (1h)</option>
              <option value="sniper_20x_35x">Sniper 20–35x (15m)</option>
              <option value="scalp_50x">Scalp 50x (5m)</option>
              <option value="ultra_100x">100x Limit (eksperimen)</option>
            </select>
            <select class="ctrl-select" id="strategyFilter" aria-label="Strategi">
              <option value="all">Strategi: Semua</option>
            </select>
            <select class="ctrl-select" id="sortSelect" aria-label="Urutkan">
              <option value="confidence">Urut: Skor</option>
              <option value="rr">Urut: Net R:R</option>
              <option value="tp_usd">Urut: Profit TP2 ($)</option>
              <option value="bt_wr">Urut: Backtest WR</option>
            </select>
            <div class="list-meta tnum">
              <span id="resultsCount">0 / 0</span>
              <button class="text-link" id="clearFiltersBtn" type="button" style="display:none">Reset</button>
            </div>
          </div>
        </div>

        <div class="table-scroll">
          <table class="desk-table">
            <thead>
              <tr>
                <th>Pair &amp; Arah</th>
                <th>Status</th>
                <th class="num">Entry</th>
                <th class="num">SL / TP1</th>
                <th class="num">SL / TP2 ($)</th>
                <th class="num">Net R:R</th>
              </tr>
            </thead>
            <tbody id="signalsTbody"></tbody>
          </table>
        </div>
        <div class="mobile-list" id="mobileList"></div>
      </div>

      <!-- Right Pinned Inspector (3-Tier Progressive Disclosure) -->
      <aside class="detail-pane" id="detailPane" aria-label="Detail rencana order">
        <div class="detail-mobile-bar">
          <button class="detail-mobile-back" id="mobileBackBtn" type="button">&larr; Back</button>
          <span class="detail-mobile-sym" id="mobileDetailSym">Setup</span>
          <button class="btn-flat btn-primary" style="height:30px;padding:0 10px" type="button" onclick="copySelectedPlan()">Copy</button>
        </div>
        <div class="detail-inner">
          <div id="detailTop">
            <div class="empty-state">Pilih setup di sebelah kiri untuk melihat Rencana Order.</div>
          </div>

          <!-- Persistent Sizing Saya block (stays mounted so inputs never lose focus) -->
          <div class="sizing-card" id="sizingSayaPanel" style="display:none">
            <div class="sizing-head">
              <span class="sizing-title">Sizing Saya</span>
              <div class="seg-inline" id="sizingModeSeg">
                <button type="button" class="active" data-mode="risk">Risk % Equity</button>
                <button type="button" data-mode="margin">Margin ($)</button>
              </div>
            </div>

            <div class="sizing-grid">
              <div class="sz-field">
                <label for="equityInput">Account equity ($)</label>
                <input class="num-input tnum" id="equityInput" type="number" inputmode="decimal" min="1" max="10000000" step="1" value="10" style="width:100%" />
                <span class="sz-hint">Isi sesuai saldo akun real kamu</span>
              </div>

              <div class="sz-field">
                <label for="levSelect">Leverage</label>
                <select class="ctrl-select" id="levSelect" style="height:30px;width:100%">
                  <option value="0">Auto (rekomendasi screener)</option>
                  <option value="5">5x</option>
                  <option value="10">10x</option>
                  <option value="20">20x</option>
                  <option value="50">50x</option>
                  <option value="100">100x (eksperimen)</option>
                </select>
                <span class="sz-hint" id="levHintText">Mengikuti leverage aman setup</span>
              </div>

              <div class="sz-field full" id="riskGroup">
                <label for="riskPctInput">Risk per trade (% equity)</label>
                <div class="sz-row">
                  <div class="seg-inline" id="riskPresets">
                    <button type="button" data-r="1">1%</button>
                    <button type="button" class="active" data-r="2">2%</button>
                    <button type="button" data-r="3">3%</button>
                    <button type="button" data-r="5">5%</button>
                  </div>
                  <input class="num-input tnum" id="riskPctInput" type="number" inputmode="decimal" min="0.1" max="50" step="0.5" value="2" style="width:68px" />
                </div>
              </div>

              <div class="sz-field full" id="marginGroup" style="display:none">
                <label for="marginInput">Margin per posisi ($)</label>
                <div class="sz-row">
                  <div class="seg-inline" id="marginPresets">
                    <button type="button" data-m="1">$1</button>
                    <button type="button" class="active" data-m="2">$2</button>
                    <button type="button" data-m="5">$5</button>
                  </div>
                  <input class="num-input tnum" id="marginInput" type="number" inputmode="decimal" min="0.5" max="1000000" step="0.5" value="2" style="width:76px" />
                </div>
              </div>
            </div>
          </div>

          <div class="acc-stack" id="detailAccordions"></div>
        </div>
      </aside>
    </div>
  </section>

  <!-- VIEW 2: BACKTESTS -->
  <section class="view" id="view-backtest">
    <div class="page-sheet">
      <h1 class="sheet-title">Walk-forward backtests (Historis)</h1>
      <p class="sheet-sub">Simulasi walk-forward historis Binance — terpisah dari Out-of-Sample Track Record di tab History. Asumsi konservatif: biaya 0.08%; konflik intrabar SL-first (worst-case); TP1 (partial 40–50%, BE after candle close) menggeser SL ke BE mulai candle berikutnya; time-stop (MR 1h 8j, MR 15m 4j, Scalp 5m 1.5j) keluar sebagai TIME_EXIT.</p>

      <div class="charts-2col">
        <div class="chart-wrap">
          <div class="sec-head"><span>Win rate dan profit factor</span><span>Baseline 1x</span></div>
          <div class="chart-box"><canvas id="perfChart"></canvas></div>
        </div>
        <div class="chart-wrap">
          <div class="sec-head"><span>Setup aktif per arah</span><span>Scan terbaru</span></div>
          <div class="chart-box"><canvas id="signalsChart"></canvas></div>
        </div>
      </div>

      <div class="sec-head"><span>Skor strategi</span><span>Top 40 pair (1h), 30 (15m), 25 (5m)</span></div>
      <div class="sheet-table-wrap">
        <table class="sheet-table">
          <thead>
            <tr>
              <th>Strategi</th>
              <th>TF</th>
              <th class="num">Koin</th>
              <th class="num">Trades</th>
              <th class="num">Win rate</th>
              <th class="num">Expectancy</th>
              <th class="num">PF</th>
              <th class="num">Max DD</th>
            </tr>
          </thead>
          <tbody id="btTbody"></tbody>
        </table>
      </div>

      <div class="sec-head"><span>Stress test likuidasi (5x – 100x)</span><span>Isolated 5% equity per trade</span></div>
      <div class="sheet-table-wrap">
        <table class="sheet-table">
          <thead>
            <tr>
              <th>Strategi</th>
              <th>TF</th>
              <th class="num">5x ret / liq</th>
              <th class="num">10x ret / liq</th>
              <th class="num">20x ret / liq</th>
              <th class="num">50x ret / liq</th>
              <th class="num">100x ret / liq</th>
              <th class="num">50x / 100x surv.</th>
            </tr>
          </thead>
          <tbody id="levBtTbody"></tbody>
        </table>
      </div>

      <div class="sheet-foot">
        <a href="signals.json" target="_blank" rel="noopener">signals.json</a>
        <a href="history.json" target="_blank" rel="noopener">history.json</a>
        <a href="performance.json" target="_blank" rel="noopener">performance.json</a>
        <a href="summary.json" target="_blank" rel="noopener">summary.json</a>
        <a href="architecture.html" target="_blank" rel="noopener">Architecture diagram</a>
        <a href="{repo_url}" target="_blank" rel="noopener">Repository</a>
      </div>
    </div>
  </section>

  <!-- VIEW 2B: LIVE SIGNAL HISTORY & OUT-OF-SAMPLE TRACK RECORD -->
  <section class="view" id="view-history">
    <div class="page-sheet">
      <h1 class="sheet-title">Riwayat sinyal &amp; Out-of-Sample Track Record</h1>
      <p class="sheet-sub">Jurnal paper otomatis khusus VALID_SETUP (fill realistis PENDING &rarr; OPEN di entry_range, fee+slippage dipotong, SL-first intrabar, TP1 (partial 40–50%, BE after candle close), time-stop MR/Scalp).</p>

      <div class="stat-strip tnum" id="histSummaryStrip"></div>
      <div class="tr-strip tnum" id="trackRecordStrip"></div>
      <div id="trackRecordBody"></div>

      <div id="eqSection" style="margin-bottom:20px">
        <div class="chart-wrap" id="eqChartWrap" style="display:none">
          <div class="sec-head"><span>Kurva ekuitas paper ($10)</span><span id="eqCurveMeta">Net setelah fee + slippage</span></div>
          <div class="chart-box"><canvas id="equityChart"></canvas></div>
        </div>
        <div class="eq-inline-note" id="eqInlineNote" style="display:none">Kurva ekuitas paper ($10): grafik otomatis tampil setelah trade VALID_SETUP pertama selesai.</div>
      </div>

      <div class="hist-controls">
        <div class="seg-inline" id="histStatusSeg">
          <button type="button" class="active" data-hs="all">Semua</button>
          <button type="button" data-hs="active">Aktif</button>
          <button type="button" data-hs="closed">Selesai</button>
        </div>
        <span class="hist-hint">Klik baris untuk melihat detail analisis &amp; autopsy trade.</span>
      </div>

      <div class="sheet-table-wrap" id="histTableWrap">
        <table class="sheet-table">
          <thead>
            <tr>
              <th>Pair / Arah</th>
              <th class="num">Entry</th>
              <th class="num">Exit / Now</th>
              <th>Hasil</th>
              <th class="num">Net PnL ($)</th>
              <th class="num">Waktu (UTC)</th>
            </tr>
          </thead>
          <tbody id="histTbody"></tbody>
        </table>
      </div>
      <div class="hist-mobile-list" id="histMobileList"></div>

      <div class="sheet-foot">
        <a href="history.json" target="_blank" rel="noopener">history.json</a>
        <a href="signals.json" target="_blank" rel="noopener">signals.json</a>
        <a href="architecture.html" target="_blank" rel="noopener">Architecture diagram</a>
        <a href="{repo_url}" target="_blank" rel="noopener">Repository</a>
      </div>
    </div>
  </section>

  <!-- VIEW 3: POLYMARKET -->
  <section class="view" id="view-polymarket">
    <div class="page-sheet">
      <h1 class="sheet-title">Polymarket mispricing</h1>
      <p class="sheet-sub">Pasar biner dengan selisih YES + NO dari 1.00 minimal 1.5%.</p>
      <div class="sheet-table-wrap">
        <table class="sheet-table">
          <thead>
            <tr>
              <th>Market</th>
              <th>Prices</th>
              <th class="num">Sum</th>
              <th class="num">Edge</th>
              <th>Action</th>
              <th class="num">24h vol</th>
              <th class="num">Liquidity</th>
            </tr>
          </thead>
          <tbody id="pmTbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- History Trade Autopsy Slide-Over Drawer -->
  <div class="hist-backdrop" id="histBackdrop"></div>
  <aside class="hist-drawer" id="histDrawer" role="dialog" aria-modal="true" aria-label="Trade autopsy">
    <div class="hist-drawer-bar">
      <button class="detail-mobile-back" id="closeHistDrawerBtn" type="button">Tutup</button>
      <span class="detail-mobile-sym" id="histDrawerTitle">Trade analysis</span>
      <a class="btn-flat" id="histDrawerTv" style="height:30px;padding:0 10px" href="#" target="_blank" rel="noopener">Chart</a>
    </div>
    <div class="hist-drawer-body" id="histDrawerBody"></div>
  </aside>

  <div class="toast" id="toast" role="status" aria-live="polite"></div>

  <script id="dashboard-data" type="application/json">{embedded_json}</script>
  <script>
    const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);
    const cryptoSignals = (DATA.signals || []).filter(s => s.strategy !== "polymarket_arb");
    const watchlistSignals = DATA.watchlist || [];
    const noTradeSignals = DATA.no_trade || [];
    const pmSignals = (DATA.signals || []).filter(s => s.strategy === "polymarket_arb");
    const histData = DATA.history || {{ summary: {{}}, records: [] }};
    const histRecords = histData.records || [];

    const state = {{
      view: "signals",
      bucket: "valid",
      levClass: "all",
      histStatus: "all",
      search: "",
      direction: "all",
      strategy: "all",
      sortBy: "confidence",
      sizingMode: "risk",
      equityUsd: 10,
      riskPct: 2,
      simMargin: 2,
      simLev: 0,
      selectedKey: null
    }};

    let visibleSignals = [];
    let openHistId = null;
    let lastRenderedSigKey = null;
    let chartInstances = [];
    let equityChartInstance = null;
    const livePrices = {{}};
    let liveLastUpdated = null;
    let liveFetchBusy = false;

    const CLASS_META = {{
      swing_5x_15x: {{ label: "Swing 5–15x (1h)", shortLabel: "5–15x", maxNative: 20 }},
      sniper_20x_35x: {{ label: "Sniper 20–35x (15m)", shortLabel: "20–35x", maxNative: 35 }},
      scalp_50x: {{ label: "Scalp 50x (5m)", shortLabel: "50x", maxNative: 50 }},
      ultra_100x: {{ label: "100x Limit (5m)", shortLabel: "100x", maxNative: 100 }}
    }};

    const GATE_LABEL = {{
      rr_min: "Net R:R",
      backtest_pf: "Backtest PF",
      backtest_sample: "Sampel Backtest",
      liquidation_safety: "Keamanan Liq",
      regime_mtf_alignment: "Regime / MTF",
      liquidity_spread: "Likuiditas / Spread",
      funding_crowding: "Funding 8h",
      non_experimental: "Eksperimen 100x",
      risk_min_notional: "Min Notional"
    }};

    function getLevClass(s) {{
      const c = s.metadata?.leverage_class || s.metadata?.futures?.leverage_class;
      if (c) return c;
      if (s.strategy === "ultra_100x") return "ultra_100x";
      if (s.strategy === "scalp_50x") return "scalp_50x";
      if (s.strategy === "high_lev_sniper") return "sniper_20x_35x";
      return "swing_5x_15x";
    }}

    function sigKey(s) {{ return `${{s.symbol}}|${{s.strategy}}|${{s.direction}}`; }}
    function esc(v) {{
      return String(v ?? "").replace(/[&<>"']/g, m => ({{
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }}[m]));
    }}
    function fmtPrice(v) {{
      const n = Number(v || 0);
      if (!Number.isFinite(n) || n <= 0) return "—";
      if (n >= 1000) return "$" + n.toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
      if (n >= 1) return "$" + n.toFixed(4);
      if (n >= 0.01) return "$" + n.toFixed(6);
      return "$" + n.toFixed(8);
    }}
    function fmtRawPrice(v) {{
      const n = Number(v || 0);
      if (!Number.isFinite(n) || n <= 0) return "0";
      if (n >= 1000) return n.toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
      if (n >= 1) return n.toFixed(4);
      if (n >= 0.01) return n.toFixed(6);
      return n.toFixed(8);
    }}
    function fmtQty(qty, stepSize) {{
      const n = Number(qty || 0);
      if (!Number.isFinite(n) || n <= 0) return "0";
      if (stepSize > 0) {{
        const s = stepSize.toFixed(10).replace(/0+$/, "");
        const decs = (s.split(".")[1] || "").length;
        return n.toFixed(Math.min(8, decs));
      }}
      return n < 1 ? n.toFixed(5).replace(/0+$/, "").replace(/\\.$/, "") : n < 100 ? n.toFixed(3).replace(/0+$/, "").replace(/\\.$/, "") : n.toFixed(1);
    }}
    function fmtUsd(v) {{
      const n = Number(v || 0);
      if (n >= 1e9) return "$" + (n / 1e9).toFixed(2) + "B";
      if (n >= 1e6) return "$" + (n / 1e6).toFixed(2) + "M";
      if (n >= 1e3) return "$" + (n / 1e3).toFixed(1) + "K";
      return n > 0 ? "$" + n.toFixed(0) : "—";
    }}
    function fmtStrat(s) {{
      return String(s || "").replace(/_/g, " ").replace(/\\b\\w/g, c => c.toUpperCase());
    }}
    function fmtShortUtc(iso) {{
      if (!iso) return "—";
      const d = new Date(iso);
      if (Number.isNaN(d.getTime())) return String(iso).slice(5, 16).replace("T", " ");
      const months = ["Jan","Feb","Mar","Apr","Mei","Jun","Jul","Agu","Sep","Okt","Nov","Des"];
      const dd = String(d.getUTCDate()).padStart(2, "0");
      const mon = months[d.getUTCMonth()];
      const hh = String(d.getUTCHours()).padStart(2, "0");
      const mm = String(d.getUTCMinutes()).padStart(2, "0");
      return `${{dd}} ${{mon}} ${{hh}}:${{mm}}`;
    }}
    function toast(msg) {{
      const el = document.getElementById("toast");
      el.textContent = msg;
      el.classList.add("show");
      clearTimeout(window.__t);
      window.__t = setTimeout(() => el.classList.remove("show"), 1800);
    }}

    function floorToStep(val, step) {{
      if (!Number.isFinite(val) || val <= 0) return 0;
      if (!Number.isFinite(step) || step <= 0) return val;
      if (val < step) return 0;
      const steps = Math.floor((val / step) + 1e-12);
      if (steps <= 0) return 0;
      const stepStr = step.toFixed(10).replace(/0+$/, "");
      const decs = (stepStr.split(".")[1] || "").length;
      return Number((steps * step).toFixed(Math.min(8, decs)));
    }}

    function getTp1Price(s) {{
      const plan = s.metadata?.trade_plan;
      if (plan && Number(plan.tp1) > 0) return Number(plan.tp1);
      const entry = Number(s.entry_price || 0);
      const sl = Number(s.stop_loss || 0);
      const dist = Math.abs(entry - sl) * 0.95;
      return s.direction === "short" ? Math.max(0, entry - dist) : entry + dist;
    }}

    function computeExactNetRR(s) {{
      const entry = Number(s.entry_price || 0);
      const sl = Number(s.stop_loss || 0);
      const tp = Number(s.take_profit || 0);
      const plan = s.metadata?.trade_plan || {{}};
      const fut = s.metadata?.futures || {{}};
      if (entry <= 0) return Number(plan.net_rr ?? s.risk_reward ?? 0);
      const slDist = Math.abs(entry - sl) / entry;
      const tpDist = Math.abs(tp - entry) / entry;
      const feeRtPct = Number(plan.fee_round_trip_pct ?? fut.fee_round_trip_pct ?? 0.09);
      const slipPct = Number(plan.slippage_est_pct ?? s.metadata?.slippage_est_pct ?? 0.03);
      const costDec = (feeRtPct + slipPct) / 100.0;
      if (slDist + costDec <= 0) return Number(plan.net_rr ?? s.risk_reward ?? 0);
      return Math.max(0, tpDist - costDec) / (slDist + costDec);
    }}

    function fmtNetRrDisplay(s) {{
      const plan = s.metadata?.trade_plan || {{}};
      const exact = computeExactNetRR(s);
      const raw = Number(plan.net_rr ?? s.risk_reward ?? exact);
      const val = Number.isFinite(exact) && exact > 0 ? exact : raw;
      const text = (val < 1.5 && Number(val.toFixed(2)) >= 1.5) ? val.toFixed(3) : val.toFixed(2);
      return {{ val, text, isOk: val >= 1.5 }};
    }}

    function fmtGateDetail(g, s) {{
      const detail = String(g.detail || "");
      if (g.gate === "rr_min") {{
        const m = detail.match(/Net R:R\\s+([0-9.]+):1\\s*<\\s*([0-9.]+):1/);
        if (m) {{
          const thresh = Number(m[2]);
          const exact = computeExactNetRR(s);
          if (m[1] === m[2] || Math.abs(exact - thresh) < 0.005) {{
            return detail.replace(m[0], `Net R:R ${{exact.toFixed(3)}} < ${{thresh.toFixed(2)}}`);
          }}
          return detail.replace(m[0], `Net R:R ${{Number(m[1]).toFixed(2)}} < ${{thresh.toFixed(2)}}`);
        }}
      }}
      return detail;
    }}

    function computeSim(s, overrideLev, overrideMarginUsd) {{
      const entry = Number(s.entry_price || 0);
      const sl = Number(s.stop_loss || 0);
      const tp = Number(s.take_profit || 0);
      const tp1 = getTp1Price(s);
      const dir = s.direction === "short" ? "short" : "long";
      const meta = s.metadata || {{}};
      const fut = meta.futures || {{}};
      const plan = meta.trade_plan || {{}};
      const mmr = Number(fut.margin?.maintenance_pct || 0.5) / 100.0;
      const suggested = Math.max(1, Number(fut.leverage?.suggested || plan.safe_leverage || 5));
      const maxSafe = Math.max(1, Number(fut.leverage?.max_safe || plan.max_safe_leverage || suggested));
      const lev = overrideLev > 0 ? overrideLev : suggested;

      const slDist = entry > 0 ? Math.abs(entry - sl) / entry : 0.01;
      const tp1Dist = entry > 0 ? Math.abs(tp1 - entry) / entry : slDist * 0.95;
      const tpDist = entry > 0 ? Math.abs(tp - entry) / entry : slDist * 1.5;

      const liqPrice = dir === "long"
        ? Math.max(0, entry * (1 - 1 / lev + mmr))
        : entry * (1 + 1 / lev - mmr);
      const bufPct = sl > 0
        ? (dir === "long" ? ((sl - liqPrice) / sl) * 100 : ((liqPrice - sl) / sl) * 100)
        : 0;
      const slBeforeLiq = bufPct > 0;
      const safeLev2x = Math.max(1, Math.min(100, Math.floor(1 / Math.max(2 * slDist + mmr, 1e-4))));

      const minNotional = Number(
        fut.min_notional_usd || plan.exchange_filters?.min_notional_usd ||
        (s.symbol === "BTCUSDT" ? 50 : s.symbol === "ETHUSDT" ? 20 : (s.symbol === "SOLUSDT" || s.symbol === "BNBUSDT") ? 10 : 5)
      );
      const stepSize = Number(fut.step_size || plan.exchange_filters?.step_size || 0);
      const effectiveMinNotional = entry > 0 ? Math.max(minNotional, stepSize * entry) : minNotional;
      const feeRtPct = Number(plan.fee_round_trip_pct ?? fut.fee_round_trip_pct ?? 0.09);
      const slipPct = Number(plan.slippage_est_pct ?? meta.slippage_est_pct ?? 0.03);
      const costDec = (feeRtPct + slipPct) / 100.0;
      const equity = Math.max(0.01, Number(state.equityUsd || 10));
      const riskPctVal = Math.max(0.01, Number(state.riskPct || 2));

      let notional = 0;
      let rawNotional = 0;
      let qty = 0;
      let marginUsed = 0;
      let minEquityNeeded = 0;

      if (state.sizingMode === "risk") {{
        const riskUsd = equity * (riskPctVal / 100.0);
        rawNotional = (slDist + costDec) > 0 ? riskUsd / (slDist + costDec) : 0;
        const rawQty = entry > 0 ? rawNotional / entry : 0;
        qty = stepSize > 0 ? floorToStep(rawQty, stepSize) : rawQty;
        notional = stepSize > 0 ? qty * entry : rawNotional;
        marginUsed = lev > 0 ? notional / lev : 0;
        minEquityNeeded = (effectiveMinNotional * (slDist + costDec)) / (riskPctVal / 100.0);
      }} else {{
        marginUsed = Math.max(0.01, Number(overrideMarginUsd || state.simMargin || 2));
        rawNotional = marginUsed * lev;
        const rawQty = entry > 0 ? rawNotional / entry : 0;
        qty = stepSize > 0 ? floorToStep(rawQty, stepSize) : rawQty;
        notional = stepSize > 0 ? qty * entry : rawNotional;
      }}

      const belowMinNotional = (notional < minNotional) || (stepSize > 0 && qty <= 0);
      const marginExceedsEquity = marginUsed > equity;
      const totalCostUsd = notional * costDec;
      const grossTpUsd = notional * tpDist;
      const grossSlUsd = slBeforeLiq ? Math.min(marginUsed, notional * slDist) : marginUsed;
      const netTpUsd = notional > 0 ? (grossTpUsd - totalCostUsd) : 0;
      const netSlUsd = marginUsed > 0 ? -Math.min(marginUsed, grossSlUsd + totalCostUsd) : 0;
      const slRiskPct = marginUsed > 0 ? (Math.abs(netSlUsd) / marginUsed) * 100 : 0;
      const eqRiskPct = equity > 0 ? (Math.abs(netSlUsd) / equity) * 100 : 0;

      let invalidReason = "";
      if (marginExceedsEquity) {{
        invalidReason = `Margin dibutuhkan ($${{marginUsed.toFixed(2)}}) melebihi Account equity ($${{equity.toFixed(2)}}).`;
      }} else if (belowMinNotional) {{
        invalidReason = state.sizingMode === "risk"
          ? `Size di bawah min notional untuk risk ${{riskPctVal}}% equity ini (notional $${{notional.toFixed(2)}} < minNot efektif $${{effectiveMinNotional.toFixed(2)}}; butuh notional >= $${{effectiveMinNotional.toFixed(2)}} atau equity >= $${{minEquityNeeded.toFixed(2)}}).`
          : `Notional $${{notional.toFixed(2)}} di bawah min notional efektif $${{effectiveMinNotional.toFixed(2)}}.`;
      }}

      const isOver = marginExceedsEquity || eqRiskPct > 5.0 || !slBeforeLiq || belowMinNotional;
      const overReason = marginExceedsEquity
        ? "Margin > equity"
        : !slBeforeLiq
        ? "Liq lebih dekat dari SL"
        : belowMinNotional
        ? "Notional < minNot"
        : eqRiskPct > 5.0
        ? "Rugi SL > 5% equity"
        : "";

      const levClass = getLevClass(s);
      const clsInfo = CLASS_META[levClass] || CLASS_META.swing_5x_15x;

      return {{
        lev, suggested, maxSafe, safeLev2x, liqPrice, bufPct, slBeforeLiq,
        notional, rawNotional, qty, stepSize, marginUsed, equity, riskPctVal,
        minNotional, effectiveMinNotional, minEquityNeeded,
        belowMinNotional, marginExceedsEquity, invalidReason, isOver, overReason,
        totalCostUsd, feeRtPct, slipPct,
        netTpUsd, netSlUsd, slRiskPct, eqRiskPct,
        slDistPct: slDist * 100, tp1DistPct: tp1Dist * 100, tpDistPct: tpDist * 100,
        tp1Price: tp1,
        isolatedWarning: lev >= 20,
        levClass, clsLabel: clsInfo.label, clsShort: clsInfo.shortLabel
      }};
    }}

    function getActiveBucketSignals() {{
      if (state.bucket === "watchlist") return watchlistSignals;
      if (state.bucket === "no_trade") return noTradeSignals;
      return cryptoSignals;
    }}

    function hasActiveFilters() {{
      return Boolean(state.search.trim() || state.direction !== "all" || state.levClass !== "all" || state.strategy !== "all" || state.sortBy !== "confidence");
    }}

    function renderTopChrome() {{
      const reg = DATA.market_regime || {{}};
      const chg = Number(reg.btc_24h_pct || 0);
      const btcNow = livePrices["BTCUSDT"] || reg.btc_price;
      document.getElementById("btcReadout").innerHTML = btcNow
        ? `<span>BTC</span> <strong>$${{Number(btcNow).toLocaleString("en-US", {{ maximumFractionDigits: 0 }})}}</strong> <span class="${{chg >= 0 ? "pos" : "neg"}}">${{chg >= 0 ? "+" : ""}}${{chg.toFixed(1)}}%</span> <span class="faint">${{esc(reg.regime || "")}}</span>`
        : esc(reg.regime || "");

      if (liveLastUpdated) {{
        const hh = String(liveLastUpdated.getHours()).padStart(2, "0");
        const mm = String(liveLastUpdated.getMinutes()).padStart(2, "0");
        const ss = String(liveLastUpdated.getSeconds()).padStart(2, "0");
        document.getElementById("scanTimestamp").innerHTML = `<span class="pos">Live</span> ${{hh}}:${{mm}}:${{ss}}`;
      }} else {{
        const ts = DATA.timestamp ? new Date(DATA.timestamp) : new Date();
        document.getElementById("scanTimestamp").textContent = ts.toISOString().slice(11, 16) + " UTC";
      }}

      document.getElementById("navCountSignals").textContent = cryptoSignals.length;
      document.getElementById("navCountHist").textContent = histRecords.length;
      document.getElementById("navCountBt").textContent = Object.keys(DATA.strategy_summary || {{}}).length;
      document.getElementById("navCountPm").textContent = pmSignals.length;

      document.getElementById("cntBucketValid").textContent = `(${{cryptoSignals.length}})`;
      document.getElementById("cntBucketWatch").textContent = `(${{watchlistSignals.length}})`;
      document.getElementById("cntBucketNoTrade").textContent = `(${{noTradeSignals.length}})`;
    }}

    window.setBucket = function(bucket) {{
      state.bucket = bucket;
      document.querySelectorAll("#bucketSeg button").forEach(b => b.classList.toggle("active", b.dataset.bucket === bucket));
      renderList();
    }};

    function syncSizingInputs() {{
      const isRisk = state.sizingMode === "risk";
      document.querySelectorAll("#sizingModeSeg button").forEach(b => b.classList.toggle("active", b.dataset.mode === state.sizingMode));
      document.getElementById("riskGroup").style.display = isRisk ? "flex" : "none";
      document.getElementById("marginGroup").style.display = isRisk ? "none" : "flex";

      const eqIn = document.getElementById("equityInput");
      if (document.activeElement !== eqIn) eqIn.value = state.equityUsd;
      const rIn = document.getElementById("riskPctInput");
      if (document.activeElement !== rIn) rIn.value = state.riskPct;
      const mIn = document.getElementById("marginInput");
      if (document.activeElement !== mIn) mIn.value = state.simMargin;
      document.getElementById("levSelect").value = String(state.simLev);

      document.querySelectorAll("#riskPresets button").forEach(b => b.classList.toggle("active", Number(b.dataset.r) === Number(state.riskPct)));
      document.querySelectorAll("#marginPresets button").forEach(b => b.classList.toggle("active", Number(b.dataset.m) === Number(state.simMargin)));
    }}

    function populateStrategySelect() {{
      const sel = document.getElementById("strategyFilter");
      const allSigs = [...cryptoSignals, ...watchlistSignals, ...noTradeSignals];
      [...new Set(allSigs.map(s => s.strategy))].sort().forEach(st => {{
        const opt = document.createElement("option");
        opt.value = st;
        opt.textContent = fmtStrat(st);
        sel.appendChild(opt);
      }});
    }}

    function statusBadgeHtml(setupStatus, compact) {{
      if (setupStatus === "VALID_SETUP") return `<span class="badge badge-valid">${{compact ? "VALID" : "VALID SETUP"}}</span>`;
      if (setupStatus === "WATCHLIST") return `<span class="badge badge-watch">WATCHLIST</span>`;
      return `<span class="badge badge-notrade">NO TRADE</span>`;
    }}

    function renderList() {{
      const pool = getActiveBucketSignals();
      const q = state.search.trim().toLowerCase();
      let list = pool.filter(s => {{
        if (state.levClass !== "all" && getLevClass(s) !== state.levClass) return false;
        if (state.direction !== "all" && s.direction !== state.direction) return false;
        if (state.strategy !== "all" && s.strategy !== state.strategy) return false;
        if (q) {{
          const hay = `${{s.symbol}} ${{s.strategy}} ${{s.metadata?.timeframe || ""}}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      list.sort((a, b) => {{
        if (state.sortBy === "rr") return Number(b.metadata?.trade_plan?.net_rr ?? b.risk_reward ?? 0) - Number(a.metadata?.trade_plan?.net_rr ?? a.risk_reward ?? 0);
        if (state.sortBy === "tp_usd") return computeSim(b, state.simLev, state.simMargin).netTpUsd - computeSim(a, state.simLev, state.simMargin).netTpUsd;
        if (state.sortBy === "bt_wr") return Number(b.metadata?.backtest?.win_rate || 0) - Number(a.metadata?.backtest?.win_rate || 0);
        return Number(b.metadata?.confidence_score ?? b.confidence * 100) - Number(a.metadata?.confidence_score ?? a.confidence * 100);
      }});

      visibleSignals = list;
      document.getElementById("resultsCount").textContent = `${{list.length}} / ${{pool.length}}`;
      document.getElementById("clearFiltersBtn").style.display = hasActiveFilters() ? "inline" : "none";

      const tbody = document.getElementById("signalsTbody");
      const mList = document.getElementById("mobileList");

      if (!list.length) {{
        const regName = DATA.market_regime?.regime || "kondisi pasar saat ini";
        const emptyHtml = (state.bucket === "valid" && pool.length === 0)
          ? `<div class="empty-banner">
               <div><strong>Belum ada setup Valid</strong> yang lolos semua gate pada ${{esc(regName)}}.</div>
               <div class="empty-actions">
                 <button class="btn-flat" type="button" onclick="setBucket('watchlist')">Lihat Watchlist (${{watchlistSignals.length}})</button>
                 <button class="btn-flat" type="button" onclick="setBucket('no_trade')">Lihat No Trade (${{noTradeSignals.length}})</button>
               </div>
             </div>`
          : `<div class="empty-state">Tidak ada setup yang cocok dengan filter ini. <button class="text-link" type="button" onclick="resetFilters()">Reset filter</button></div>`;
        tbody.innerHTML = `<tr><td colspan="6">${{emptyHtml}}</td></tr>`;
        if (mList) mList.innerHTML = emptyHtml;
        state.selectedKey = null;
        renderDetail();
        return;
      }}

      if (!state.selectedKey || !list.some(s => sigKey(s) === state.selectedKey)) {{
        state.selectedKey = sigKey(list[0]);
      }}

      tbody.innerHTML = list.map((s, idx) => {{
        const meta = s.metadata || {{}};
        const plan = meta.trade_plan || {{}};
        const tf = meta.timeframe || "1h";
        const isLong = s.direction === "long";
        const isLimit = (meta.entry_type || meta.futures?.entry_type) === "limit";
        const sim = computeSim(s, state.simLev, state.simMargin);
        const base = s.symbol.replace(/(USDT|USDC)$/, "");
        const selected = sigKey(s) === state.selectedKey;
        const setupStatus = meta.setup_status || (state.bucket === "watchlist" ? "WATCHLIST" : state.bucket === "no_trade" ? "NO_TRADE" : "VALID_SETUP");
        const score = meta.confidence_score != null ? Number(meta.confidence_score) : Math.round(Number(s.confidence || 0) * 100);
        const netRrObj = fmtNetRrDisplay(s);
        const nowP = Number(livePrices[s.symbol] || meta.current_market_price || 0);
        const distPct = nowP > 0 && Number(s.entry_price || 0) > 0
          ? Math.abs(Number(s.entry_price) - nowP) / nowP * 100
          : Number(meta.limit_distance_pct || 0);
        const entrySub = isLimit
          ? (distPct > 0 ? `Limit · ${{distPct.toFixed(2)}}%` : "Limit")
          : "Market";

        const pnlCell = (sim.belowMinNotional || sim.marginExceedsEquity)
          ? `<div class="neg" style="font-weight:600">OVER</div><div class="cell-sub">Min $${{sim.effectiveMinNotional.toFixed(0)}}</div>`
          : `<div class="neg">-$${{Math.abs(sim.netSlUsd).toFixed(2)}}</div><div class="pos" style="font-size:.78rem">+$${{sim.netTpUsd.toFixed(2)}}</div>`;

        return `
          <tr class="${{selected ? "selected" : ""}}" onclick="selectRow(${{idx}}, true)">
            <td>
              <div class="cell-main">
                <span>${{esc(base)}}</span>
                <span class="badge ${{isLong ? "badge-long" : "badge-short"}}">${{isLong ? "LONG" : "SHORT"}}</span>
              </div>
              <div class="cell-sub">${{esc(tf)}} · ${{esc(fmtStrat(s.strategy))}}</div>
            </td>
            <td>
              <div>${{statusBadgeHtml(setupStatus, true)}}</div>
              <div class="cell-sub tnum">${{score}}/100</div>
            </td>
            <td class="num tnum">
              <div style="font-weight:500">${{fmtPrice(s.entry_price)}}</div>
              <div class="cell-sub">${{esc(entrySub)}}</div>
            </td>
            <td class="num tnum">
              <div class="neg">SL ${{fmtPrice(s.stop_loss)}} <span class="faint">(-${{sim.slDistPct.toFixed(2)}}%)</span></div>
              <div class="pos" style="font-size:.78rem">TP1 ${{fmtPrice(sim.tp1Price)}} <span class="faint">(+${{sim.tp1DistPct.toFixed(2)}}%)</span></div>
            </td>
            <td class="num tnum">${{pnlCell}}</td>
            <td class="num tnum" style="font-weight:600">
              <span class="${{netRrObj.isOk ? "pos" : "warn"}}">${{netRrObj.text}}</span>
            </td>
          </tr>
        `;
      }}).join("");

      if (mList) {{
        mList.innerHTML = list.map((s, idx) => {{
          const meta = s.metadata || {{}};
          const plan = meta.trade_plan || {{}};
          const tf = meta.timeframe || "1h";
          const isLong = s.direction === "long";
          const sim = computeSim(s, state.simLev, state.simMargin);
          const base = s.symbol.replace(/(USDT|USDC)$/, "");
          const selected = sigKey(s) === state.selectedKey;
          const setupStatus = meta.setup_status || (state.bucket === "watchlist" ? "WATCHLIST" : state.bucket === "no_trade" ? "NO_TRADE" : "VALID_SETUP");
          const score = meta.confidence_score != null ? Number(meta.confidence_score) : Math.round(Number(s.confidence || 0) * 100);
          const netRrObj = fmtNetRrDisplay(s);
          return `
            <button type="button" class="m-row ${{selected ? "selected" : ""}}" onclick="selectRow(${{idx}}, true)">
              <div class="m-row-l">
                <div class="m-row-top">
                  <span class="m-sym">${{esc(base)}}</span>
                  <span class="badge ${{isLong ? "badge-long" : "badge-short"}}">${{isLong ? "LONG" : "SHORT"}}</span>
                  ${{statusBadgeHtml(setupStatus, true)}}
                  <span class="faint tnum" style="font-size:.76rem">${{score}}/100</span>
                </div>
                <div class="m-sub tnum">
                  <span>${{esc(tf)}} · ${{esc(fmtStrat(s.strategy))}}</span>
                  <span>Entry ${{fmtPrice(s.entry_price)}}</span>
                  <span>SL ${{fmtPrice(s.stop_loss)}}</span>
                </div>
              </div>
              <div class="m-row-r tnum">
                <div class="neg" style="font-size:.86rem;font-weight:600">-${{Math.abs(sim.netSlUsd).toFixed(2)}}</div>
                <div class="pos" style="font-size:.8rem">+$${{sim.netTpUsd.toFixed(2)}}</div>
                <div class="${{netRrObj.isOk ? "pos" : "warn"}}" style="font-size:.75rem;margin-top:2px">R:R ${{netRrObj.text}}</div>
              </div>
            </button>
          `;
        }}).join("");
      }}

      renderDetail();
    }}

    function buildCopyPlanText(s, sim) {{
      const meta = s.metadata || {{}};
      const plan = meta.trade_plan || {{}};
      const isLong = s.direction === "long";
      const isLimit = (meta.entry_type || meta.futures?.entry_type) === "limit";
      const tf = meta.timeframe || "1h";
      const setupStatus = meta.setup_status || "VALID_SETUP";
      const score = meta.confidence_score != null ? Number(meta.confidence_score) : Math.round(Number(s.confidence || 0) * 100);
      const base = s.symbol.replace(/(USDT|USDC)$/, "");
      const expiryLabel = tf === "5m" ? "2 jam" : tf === "15m" ? "6 jam" : "24 jam";
      const statusSuffix = setupStatus === "VALID_SETUP"
        ? `(VALID · ${{score}}/100)`
        : `(${{setupStatus === "WATCHLIST" ? "WATCHLIST" : "NO TRADE"}} · ${{score}}/100) — Jangan eksekusi sebagai Valid`;
      const orderStr = `${{isLimit ? "Limit" : "Market"}} ${{isLong ? "Buy" : "Sell"}} @ ${{fmtRawPrice(s.entry_price)}}`;
      const qtyLine = (sim.belowMinNotional || sim.marginExceedsEquity)
        ? `Ukuran tidak valid: ${{sim.invalidReason}}`
        : `Qty: ${{fmtQty(sim.qty, sim.stepSize)}} ${{base}} (Notional ~$${{sim.notional.toFixed(2)}}) | Leverage: ${{sim.lev}}x Isolated`;
      const riskLine = (sim.belowMinNotional || sim.marginExceedsEquity)
        ? `Margin: — | Risiko SL: — | Profit TP2: —`
        : `Margin: $${{sim.marginUsed.toFixed(2)}} | Risiko SL: -$${{Math.abs(sim.netSlUsd).toFixed(2)}} (${{sim.eqRiskPct.toFixed(1)}}% equity) | Profit TP2: +$${{sim.netTpUsd.toFixed(2)}}`;

      return [
        `${{s.symbol}} ${{isLong ? "LONG" : "SHORT"}} ${{statusSuffix}}`,
        `Strategi: ${{fmtStrat(s.strategy)}} · ${{tf}}`,
        `Order: ${{orderStr}}`,
        qtyLine,
        `SL: ${{fmtRawPrice(s.stop_loss)}} (-${{sim.slDistPct.toFixed(2)}}%)`,
        `TP1: ${{fmtRawPrice(sim.tp1Price)}} (+${{sim.tp1DistPct.toFixed(2)}}%, partial 40–50%, BE setelah candle close) | TP2: ${{fmtRawPrice(s.take_profit)}} (+${{sim.tpDistPct.toFixed(2)}}%)`,
        riskLine,
        `Est. Liq (Isolated): ${{fmtRawPrice(sim.liqPrice)}} | Net R:R: ${{Number(plan.net_rr ?? s.risk_reward ?? 0).toFixed(2)}}`,
        `Batal (PnL 0) jika SL/TP1 kena sebelum fill atau lewat ${{expiryLabel}} belum fill.`
      ].join("\\n");
    }}

    window.openScoreAccordion = function() {{
      const acc = document.getElementById("accScore");
      if (acc) {{
        acc.open = true;
        acc.scrollIntoView({{ behavior: "smooth", block: "nearest" }});
      }}
    }};

    function renderDetail() {{
      const topEl = document.getElementById("detailTop");
      const accEl = document.getElementById("detailAccordions");
      const szPanel = document.getElementById("sizingSayaPanel");
      const mSym = document.getElementById("mobileDetailSym");
      const s = visibleSignals.find(r => sigKey(r) === state.selectedKey);

      if (!s) {{
        if (mSym) mSym.textContent = "Setup";
        szPanel.style.display = "none";
        topEl.innerHTML = `<div class="empty-state">Pilih setup di sebelah kiri untuk melihat Rencana Order.</div>`;
        accEl.innerHTML = "";
        lastRenderedSigKey = null;
        return;
      }}

      const curKey = sigKey(s);
      const sameSig = (curKey === lastRenderedSigKey);
      const prevOpen = {{
        score: sameSig && Boolean(document.getElementById("accScore")?.open),
        sizing: sameSig && Boolean(document.getElementById("accSizing")?.open),
        context: sameSig && Boolean(document.getElementById("accContext")?.open),
        ind: sameSig && Boolean(document.getElementById("accAllInd")?.open)
      }};
      lastRenderedSigKey = curKey;

      if (mSym) mSym.textContent = s.symbol;
      szPanel.style.display = "flex";
      syncSizingInputs();

      const meta = s.metadata || {{}};
      const fut = meta.futures || {{}};
      const bt = meta.backtest || {{}};
      const mtf = meta.mtf || {{}};
      const fta = meta.full_ta || null;
      const plan = meta.trade_plan || {{}};
      const cb = meta.confidence_breakdown || null;
      const tf = meta.timeframe || "1h";
      const isLong = s.direction === "long";
      const isLimit = (meta.entry_type || fut.entry_type) === "limit";
      const base = s.symbol.replace(/(USDT|USDC)$/, "");
      const sim = computeSim(s, state.simLev, state.simMargin);

      const setupStatus = meta.setup_status || (state.bucket === "watchlist" ? "WATCHLIST" : state.bucket === "no_trade" ? "NO_TRADE" : "VALID_SETUP");
      const confScore = meta.confidence_score != null ? Number(meta.confidence_score) : Math.round(Number(s.confidence || 0) * 100);
      const confGrade = meta.confidence_grade || (confScore >= 80 ? "A" : confScore >= 65 ? "B" : confScore >= 50 ? "C" : "D");
      const failedGates = meta.failed_gates || plan.failed_gates || [];
      const passedGates = meta.passed_gates || plan.passed_gates || [];
      const netRrObj = fmtNetRrDisplay(s);
      const tvUrl = `https://www.tradingview.com/chart/?symbol=BINANCE:${{encodeURIComponent(s.symbol)}}&interval=${{tf === "5m" ? "5" : tf === "15m" ? "15" : "60"}}`;

      document.getElementById("levHintText").textContent = state.simLev === 0
        ? `Auto memakai ${{sim.suggested}}x (aman 2× SL: ${{sim.safeLev2x}}x)`
        : `Manual ${{sim.lev}}x · aman 2× SL: ${{sim.safeLev2x}}x`;

      // Short 2-line non-valid summary
      let nonValidHtml = "";
      if (setupStatus !== "VALID_SETUP") {{
        const gateNames = failedGates.slice(0, 3).map(g => GATE_LABEL[g.gate] || g.gate).join(" & ");
        const cls = setupStatus === "NO_TRADE" ? "danger" : "caution";
        const reasonTxt = failedGates.length
          ? `belum lolos ${{failedGates.length}} gate utama: <strong>${{esc(gateNames)}}</strong>.`
          : "skor belum mencapai batas Valid.";
        nonValidHtml = `<div class="notice ${{cls}}">Bukan sinyal Valid — ${{reasonTxt}} <button class="text-link" type="button" onclick="openScoreAccordion()">Lihat detail di Alasan Skor</button></div>`;
      }}

      // Single-line Isolated / Cross strip
      const isoHtml = sim.lev >= 20
        ? `<div class="iso-strip high-lev"><span class="badge badge-over">ISOLATED</span><span>Liq dihitung Isolated. Jika pakai Cross: SL wajib terpasang di server, kegagalan SL bisa mengenai seluruh saldo.</span></div>`
        : `<div class="iso-strip"><span class="badge badge-iso">Isolated</span><span>Est. Liq (Isolated): <strong class="tnum">${{fmtPrice(sim.liqPrice)}}</strong></span></div>`;

      // Entry zone subtext (only if range differs from single price)
      const er = Array.isArray(plan.entry_range) && plan.entry_range.length === 2 ? plan.entry_range : null;
      const zoneHtml = (er && Math.abs(er[1] - er[0]) > 1e-12)
        ? `<div class="og-sub tnum">zone ${{fmtPrice(er[0])}}–${{fmtPrice(er[1])}}</div>`
        : "";

      // Highlights vs invalid sizing banner
      const sizingOutcomeHtml = (sim.belowMinNotional || sim.marginExceedsEquity)
        ? `<div class="notice danger"><strong>Ukuran order tidak valid:</strong> ${{esc(sim.invalidReason)}}</div>`
        : `<div class="order-highlights tnum">
             <div class="hl-box">
               <div class="hl-k">Margin</div>
               <div class="hl-v">$${{sim.marginUsed.toFixed(2)}}</div>
               <div class="hl-sub">Risk % margin: ${{Math.min(100, sim.slRiskPct).toFixed(0)}}%</div>
             </div>
             <div class="hl-box">
               <div class="hl-k">Rugi di SL</div>
               <div class="hl-v neg">-$${{Math.abs(sim.netSlUsd).toFixed(2)}}</div>
               <div class="hl-sub">Risk % account equity: ${{sim.eqRiskPct.toFixed(1)}}%</div>
             </div>
             <div class="hl-box">
               <div class="hl-k">Profit di TP2</div>
               <div class="hl-v pos">+$${{sim.netTpUsd.toFixed(2)}}</div>
               <div class="hl-sub">Net setelah biaya</div>
             </div>
           </div>`;

      topEl.innerHTML = `
        <div class="det-head">
          <div>
            <div class="det-sym-row">
              <span class="det-sym">${{esc(s.symbol)}}</span>
              <span class="badge ${{isLong ? "badge-long" : "badge-short"}}">${{isLong ? "LONG" : "SHORT"}}</span>
              ${{statusBadgeHtml(setupStatus, false)}}
              <span class="tag-outline tnum">${{confScore}}/100 · ${{esc(confGrade)}}</span>
            </div>
            <div class="det-sub">
              <span>${{esc(fmtStrat(s.strategy))}}</span>
              <span>${{esc(tf)}}</span>
              <span>${{isLimit ? "Limit" : "Market"}}</span>
            </div>
          </div>
          <a class="btn-flat" href="${{tvUrl}}" target="_blank" rel="noopener">Chart</a>
        </div>

        ${{nonValidHtml}}
        ${{isoHtml}}

        <div class="order-card">
          <div class="order-card-head">
            <span class="order-card-title">Rencana Order</span>
            <span class="faint tnum" style="font-size:.77rem">${{sim.lev}}x Isolated${{state.simLev === 0 ? " · Auto" : ""}}</span>
          </div>

          <div class="order-grid tnum">
            <div class="og-item">
              <div class="og-k">Arah &amp; Tipe</div>
              <div class="og-v ${{isLong ? "pos" : "neg"}}">${{isLong ? "Buy / Long" : "Sell / Short"}} · ${{isLimit ? "Limit" : "Market"}}</div>
            </div>
            <div class="og-item">
              <div class="og-k">Harga Entry</div>
              <div class="og-v">${{fmtPrice(s.entry_price)}}</div>
              ${{zoneHtml}}
            </div>
            <div class="og-item">
              <div class="og-k">Jumlah (Qty)</div>
              <div class="og-v">${{fmtQty(sim.qty, sim.stepSize)}} ${{esc(base)}}</div>
              <div class="og-sub">Notional $${{sim.notional.toFixed(2)}}</div>
            </div>
            <div class="og-item">
              <div class="og-k">Leverage</div>
              <div class="og-v">${{sim.lev}}x Isolated</div>
              <div class="og-sub">Est. Liq (Isolated): ${{fmtPrice(sim.liqPrice)}}</div>
            </div>
            <div class="og-item">
              <div class="og-k">Stop Loss (SL)</div>
              <div class="og-v neg">${{fmtPrice(s.stop_loss)}} <span style="font-size:.8rem">(-${{sim.slDistPct.toFixed(2)}}%)</span></div>
              <div class="og-sub">Invalidasi — jangan geser SL melebar</div>
            </div>
            <div class="og-item">
              <div class="og-k">Net R:R (setelah biaya)</div>
              <div class="og-v ${{netRrObj.isOk ? "pos" : "warn"}}">${{netRrObj.text}}</div>
              <div class="og-sub">Biaya total ±${{(sim.feeRtPct + sim.slipPct).toFixed(2)}}% (fee + slippage)</div>
            </div>
            <div class="og-item full">
              <div class="og-k">Take Profit</div>
              <div class="og-v" style="font-size:.86rem;display:flex;flex-wrap:wrap;gap:2px 14px">
                <span class="pos">TP1 ${{fmtPrice(sim.tp1Price)}} (+${{sim.tp1DistPct.toFixed(2)}}%)</span>
                <span class="pos">TP2 ${{fmtPrice(s.take_profit)}} (+${{sim.tpDistPct.toFixed(2)}}%)</span>
              </div>
              <div class="og-sub"><span>TP1 (partial 40–50%, BE after candle close)</span></div>
            </div>
          </div>

          ${{sizingOutcomeHtml}}

          <button class="btn-flat btn-primary btn-copy-full" id="copyPlanBtn" type="button" onclick="copySelectedPlan()">Copy Rencana</button>
        </div>
      `;

      // === ACCORDION 1: Alasan Skor & Gate ===
      let scoreBody = "";
      if (cb && cb.pillars) {{
        const p = cb.pillars;
        const rows = [
          ["Regime / MTF", p.regime_mtf?.score ?? 0, p.regime_mtf?.max ?? 24],
          ["Backtest edge", p.backtest_edge?.score ?? 0, p.backtest_edge?.max ?? 24],
          ["Net R:R", p.risk_reward?.score ?? 0, p.risk_reward?.max ?? 16],
          ["Liq safety", p.liquidation_safety?.score ?? 0, p.liquidation_safety?.max ?? 14],
          ["Microstructure", p.microstructure?.score ?? 0, p.microstructure?.max ?? 12],
          ["Flow & Struct", p.structure_flow?.score ?? 0, p.structure_flow?.max ?? 10]
        ];
        const barsHtml = rows.map(([lbl, sc, mx]) => `
          <div class="pillar-row tnum">
            <span class="muted">${{lbl}}</span>
            <div class="pillar-bar"><div class="pillar-fill" style="width:${{Math.min(100, Math.round((sc / Math.max(1, mx)) * 100))}}%"></div></div>
            <span style="text-align:right;font-weight:500">${{sc}}/${{mx}}</span>
          </div>
        `).join("");
        const capHtml = cb.applied_cap
          ? `<div class="cell-sub warn">Dibatasi maks. ${{cb.applied_cap.cap}} (${{esc(cb.applied_cap.reason)}})</div>`
          : "";
        scoreBody += `
          <div class="pillar-list">${{barsHtml}}</div>
          <div class="cell-sub tnum">Skor mentah ${{cb.raw_subtotal}} · Penalti ${{cb.total_penalty}}</div>
          ${{capHtml}}
        `;
      }}
      const failChips = failedGates.map(g => {{
        const txt = fmtGateDetail(g, s);
        return `<span class="gate-chip fail" title="${{esc(g.requirement || txt)}}">✕ ${{esc(g.gate)}}: ${{esc(txt)}}</span>`;
      }}).join("");
      const passChips = passedGates.map(gid => `<span class="gate-chip pass">✓ ${{esc(gid)}}</span>`).join("");
      scoreBody += `<div class="gate-chips">${{failChips}}${{passChips}}</div>`;

      // === ACCORDION 2: Perbandingan Ukuran & Leverage (ONE unified table) ===
      const tierRows = [5, 10, 20, 50, 100].map(lv => {{
        const ts = computeSim(s, lv, state.simMargin);
        const stBadge = ts.isOver
          ? `<span class="badge badge-over" title="${{esc(ts.overReason)}}">OVER</span>`
          : `<span class="badge badge-safe">Aman</span>`;
        return `
          <tr class="${{sim.lev === lv ? "active-tier" : ""}}" onclick="setSimLeverage(${{lv}})">
            <td>${{lv}}x</td>
            <td>$${{ts.marginUsed.toFixed(2)}}</td>
            <td>${{fmtPrice(ts.liqPrice)}}</td>
            <td class="pos">+$${{ts.netTpUsd.toFixed(2)}}</td>
            <td class="neg">-$${{Math.abs(ts.netSlUsd).toFixed(2)}} (${{ts.eqRiskPct.toFixed(1)}}%)</td>
            <td>${{stBadge}}</td>
          </tr>
        `;
      }}).join("");
      const sizingTableBody = `
        <div class="mini-table-wrap">
          <table class="mini-table tnum">
            <thead>
              <tr>
                <th>Lev</th>
                <th>Margin ($)</th>
                <th>Est. Liq (Isolated)</th>
                <th>Net TP2 ($)</th>
                <th>Net SL ($ / % eq)</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>${{tierRows}}</tbody>
          </table>
        </div>
        <div class="sz-hint">Net TP2 / Net SL dihitung untuk notional posisi yang sama agar bisa dibandingkan secara setara. Klik baris untuk mengubah leverage.</div>
      `;

      // === ACCORDION 3: Konteks Pasar, Indikator & Aturan Batal ===
      const fundRate = Number(fut.funding?.rate_8h_pct || 0);
      const fundPay = fundRate > 0 ? " (Long bayar)" : fundRate < 0 ? " (Short bayar)" : "";
      const stObj = fta?.structure || {{}};
      const indObj = fta?.indicators || {{}};
      const vpObj = fta?.volume_profile || {{}};
      const fibObj = fta?.fibonacci || {{}};
      const btBadge = (bt.total_trades && bt.passes_filters === false)
        ? ` <span class="badge badge-over">Belum lolos filter</span>`
        : "";
      const tbrTxt = meta.taker_buy_ratio != null ? `${{(Number(meta.taker_buy_ratio) * 100).toFixed(0)}}%` : "—";
      const volRTxt = meta.volume_ratio != null ? `${{Number(meta.volume_ratio).toFixed(1)}}x` : "—";
      const expiryLabel = tf === "5m" ? "2 jam" : tf === "15m" ? "6 jam" : "24 jam";

      const contextHtml = `
        <div>
          <div class="sec-head"><span>Konteks Pasar</span><span>${{esc(DATA.market_regime?.regime || "—")}}</span></div>
          <div class="ledger-2col tnum">
            <div class="ledger-row"><span class="k">Trend 4H / 1D</span><span class="v">${{esc(mtf.tf_4h || "—")}} / ${{esc(mtf.tf_1d || "—")}}</span></div>
            <div class="ledger-row"><span class="k">Regime BTC</span><span class="v">${{esc(DATA.market_regime?.regime || "—")}}</span></div>
            <div class="ledger-row"><span class="k">RSI 14</span><span class="v">${{indObj.rsi_14 ?? "—"}}</span></div>
            <div class="ledger-row"><span class="k">Funding 8h</span><span class="v">${{fundRate >= 0 ? "+" : ""}}${{fundRate.toFixed(4)}}%${{fundPay}}</span></div>
            <div class="ledger-row"><span class="k">Taker buy / Vol</span><span class="v">${{tbrTxt}} / ${{volRTxt}}</span></div>
            <div class="ledger-row"><span class="k">Support / Res</span><span class="v">${{stObj.nearest_support ? fmtPrice(stObj.nearest_support) : "—"}} / ${{stObj.nearest_resistance ? fmtPrice(stObj.nearest_resistance) : "—"}}</span></div>
            <div class="ledger-row" style="grid-column:1 / -1"><span class="k">Backtest WR / PF</span><span class="v">${{bt.total_trades ? `${{(Number(bt.win_rate || 0) * 100).toFixed(0)}}% / ${{Number(bt.profit_factor || 0).toFixed(2)}} (${{bt.total_trades}}t)` : "—"}} ${{btBadge}}</span></div>
          </div>
        </div>

        <div>
          <div class="sec-head"><span>Aturan Batal (Penting)</span></div>
          <ul class="rule-list">
            <li>Batal otomatis (PnL $0) jika harga menyentuh SL atau TP1 sebelum entry terisi (<span class="faint">CANCELLED_SL_BEFORE_FILL / CANCELLED_TP_BEFORE_FILL</span>).</li>
            <li>Entry kedaluwarsa otomatis (PnL $0, <span class="faint">EXPIRED_NO_FILL</span>) jika belum terisi dalam ${{expiryLabel}}.</li>
            <li>Batalkan rencana jika BTC bergerak &gt;2% dalam 1 jam melawan arah posisi atau adverse funding melebihi 0.05%/8h.</li>
          </ul>
          <div class="sz-hint" style="margin-top:6px">Aturan BE: SL baru digeser ke breakeven pada candle berikutnya setelah candle ${{esc(tf)}} close melewati TP1 (<span>TP1 (partial 40–50%, BE after candle close)</span>).</div>
        </div>

        ${{fta ? `
        <details class="sub-acc" id="accAllInd" ${{prevOpen.ind ? "open" : ""}}>
          <summary>Semua indikator teknikal (TA ${{fta.score}}/100 · ${{esc(fta.rating)}})</summary>
          <div class="ledger-2col tnum" style="margin-top:6px">
            <div class="ledger-row"><span class="k">Supertrend</span><span class="v ${{indObj.supertrend === "bull" ? "pos" : "neg"}}">${{esc(indObj.supertrend || "—")}}</span></div>
            <div class="ledger-row"><span class="k">Ichimoku</span><span class="v">${{esc(String(indObj.ichimoku || "—").replace(/_/g, " "))}}</span></div>
            <div class="ledger-row"><span class="k">MFI 14</span><span class="v">${{indObj.mfi_14 ?? "—"}}</span></div>
            <div class="ledger-row"><span class="k">ADX / CCI</span><span class="v">${{indObj.adx_14 ?? "—"}} / ${{indObj.cci_14 ?? "—"}}</span></div>
            <div class="ledger-row"><span class="k">PSAR / OBV</span><span class="v">${{esc(indObj.psar || "—")}} / ${{esc(indObj.obv_bias || "—")}}</span></div>
            <div class="ledger-row"><span class="k">KDJ</span><span class="v">${{esc(indObj.kdj || "—")}}</span></div>
            <div class="ledger-row"><span class="k">VP POC</span><span class="v">${{vpObj.poc ? fmtPrice(vpObj.poc) : "—"}}</span></div>
            <div class="ledger-row"><span class="k">Fib 0.618</span><span class="v">${{fibObj.fib_618 ? fmtPrice(fibObj.fib_618) : "—"}}</span></div>
            <div class="ledger-row"><span class="k">Structure</span><span class="v">${{esc(stObj.structure || "—")}}</span></div>
            <div class="ledger-row"><span class="k">Signal</span><span class="v">${{esc((stObj.wyckoff && stObj.wyckoff !== "none" ? stObj.wyckoff : stObj.bos && stObj.bos !== "none" ? stObj.bos : stObj.divergence && stObj.divergence !== "none" ? stObj.divergence : stObj.candle_pattern || "—").replace(/_/g, " "))}}</span></div>
          </div>
        </details>
        ` : ""}}
      `;

      accEl.innerHTML = `
        <details class="acc" id="accScore" ${{prevOpen.score ? "open" : ""}}>
          <summary>Alasan Skor &amp; Gate (${{confScore}}/100)</summary>
          <div class="acc-body">${{scoreBody}}</div>
        </details>
        <details class="acc" id="accSizing" ${{prevOpen.sizing ? "open" : ""}}>
          <summary>Perbandingan Ukuran &amp; Leverage</summary>
          <div class="acc-body">${{sizingTableBody}}</div>
        </details>
        <details class="acc" id="accContext" ${{prevOpen.context ? "open" : ""}}>
          <summary>Konteks Pasar, Indikator &amp; Aturan Batal</summary>
          <div class="acc-body">${{contextHtml}}</div>
        </details>
      `;
    }}

    window.selectRow = function(idx, openMobile) {{
      const s = visibleSignals[idx];
      if (!s) return;
      state.selectedKey = sigKey(s);
      document.querySelectorAll("#signalsTbody tr").forEach((tr, i) => tr.classList.toggle("selected", i === idx));
      document.querySelectorAll("#mobileList .m-row").forEach((el, i) => el.classList.toggle("selected", i === idx));
      renderDetail();
      if (openMobile && window.innerWidth <= 1024) {{
        const pane = document.getElementById("detailPane");
        pane.scrollTop = 0;
        pane.classList.add("mobile-open");
        document.body.classList.add("sheet-open");
      }}
    }};

    function closeMobileSheet() {{
      document.getElementById("detailPane").classList.remove("mobile-open");
      document.body.classList.remove("sheet-open");
    }}

    window.setSizingMode = function(mode) {{
      state.sizingMode = mode === "margin" ? "margin" : "risk";
      syncSizingInputs();
      renderList();
    }};

    window.setSimLeverage = function(lv) {{
      state.simLev = Math.max(0, Math.min(100, Number(lv) || 0));
      syncSizingInputs();
      renderList();
    }};

    window.copySelectedPlan = function() {{
      const s = visibleSignals.find(r => sigKey(r) === state.selectedKey);
      if (!s) return;
      const sim = computeSim(s, state.simLev, state.simMargin);
      const txt = buildCopyPlanText(s, sim);
      window.__lastCopiedPlan = txt;
      if (navigator.clipboard && navigator.clipboard.writeText) {{
        navigator.clipboard.writeText(txt).then(() => toast("Tersalin!")).catch(() => toast("Tersalin!"));
      }} else {{
        toast("Tersalin!");
      }}
    }};

    window.resetFilters = function() {{
      state.levClass = "all";
      state.search = "";
      state.direction = "all";
      state.strategy = "all";
      state.sortBy = "confidence";
      document.getElementById("searchInput").value = "";
      document.getElementById("levClassFilter").value = "all";
      document.getElementById("strategyFilter").value = "all";
      document.getElementById("sortSelect").value = "confidence";
      document.querySelectorAll("#dirSeg button").forEach(b => b.classList.toggle("active", b.dataset.dir === "all"));
      renderList();
    }};

    function renderBacktests() {{
      const entries = Object.entries(DATA.strategy_summary || {{}}).sort((a, b) => (b[1].avg_pf || 0) - (a[1].avg_pf || 0));
      document.getElementById("btTbody").innerHTML = entries.length
        ? entries.map(([name, st]) => `
            <tr class="tnum">
              <td style="font-weight:500">${{esc(fmtStrat(name))}}</td>
              <td class="muted">${{esc(st.timeframe || "1h")}}</td>
              <td class="num">${{st.count}}</td>
              <td class="num">${{st.total_trades || 0}}</td>
              <td class="num">${{(Number(st.avg_wr || 0) * 100).toFixed(1)}}%</td>
              <td class="num ${{Number(st.avg_exp || 0) >= 0 ? "pos" : "neg"}}">${{Number(st.avg_exp || 0) >= 0 ? "+" : ""}}${{(Number(st.avg_exp || 0) * 100).toFixed(2)}}%</td>
              <td class="num" style="font-weight:600">${{Number(st.avg_pf || 0).toFixed(2)}}</td>
              <td class="num neg">${{(Number(st.avg_dd || 0) * 100).toFixed(1)}}%</td>
            </tr>
          `).join("")
        : `<tr><td colspan="8" class="empty-state">Belum ada hasil backtest.</td></tr>`;

      function cellLev(obj) {{
        if (!obj) return `<span class="faint">—</span>`;
        const ret = Number(obj.avg_ret_pct || 0);
        const liqs = Number(obj.total_liqs || 0);
        const pct = (Number(obj.liq_rate || 0) * 100).toFixed(1);
        return `<div class="${{ret >= 0 ? "pos" : "neg"}}">${{ret >= 0 ? "+" : ""}}${{ret.toFixed(1)}}%</div><div style="font-size:.74rem;color:${{liqs > 0 ? "var(--neg)" : "var(--ink-3)"}}">${{liqs}} liq (${{pct}}%)</div>`;
      }}

      document.getElementById("levBtTbody").innerHTML = entries.length
        ? entries.map(([name, st]) => {{
            const ls = st.leverage_sim || {{}};
            const s50 = ls["50x"] ? Math.round(Number(ls["50x"].survival_rate || 0) * 100) + "%" : "—";
            const s100 = ls["100x"] ? Math.round(Number(ls["100x"].survival_rate || 0) * 100) + "%" : "—";
            return `
              <tr class="tnum">
                <td style="font-weight:500">${{esc(fmtStrat(name))}}</td>
                <td class="muted">${{esc(st.timeframe || "1h")}}</td>
                <td class="num">${{cellLev(ls["5x"])}}</td>
                <td class="num">${{cellLev(ls["10x"])}}</td>
                <td class="num">${{cellLev(ls["20x"])}}</td>
                <td class="num">${{cellLev(ls["50x"])}}</td>
                <td class="num">${{cellLev(ls["100x"])}}</td>
                <td class="num" style="font-weight:500">${{s50}} / ${{s100}}</td>
              </tr>
            `;
          }}).join("")
        : `<tr><td colspan="8" class="empty-state">Belum ada data stress test leverage.</td></tr>`;
    }}

    function renderHistory() {{
      const s = histData.summary || {{}};
      const startBal = Number(s.start_balance_usd ?? 10);
      const curBal = Number(s.current_balance_usd ?? startBal);
      const netPnl = Number(s.net_pnl_usd ?? (curBal - startBal));
      const retPct = Number(s.total_return_pct ?? 0);
      const tr = s.track_record || {{
        overall: {{
          n: Number(s.total_closed ?? 0),
          win_rate_pct: Number(s.win_rate_pct ?? 0),
          profit_factor: Number(s.profit_factor ?? 0),
          expectancy_usd: Number(s.expectancy_usd ?? 0),
          expectancy_r: Number(s.expectancy_r ?? 0),
          max_drawdown_pct: Number(s.max_drawdown_pct ?? 0),
          max_drawdown_r: Number(s.max_drawdown_r ?? 0),
          outcomes: {{ tp2: Number(s.wins || 0), tp1_be: Number(s.breakevens || 0), sl: Number(s.losses || 0), liq: Number(s.liquidations || 0), time_exit: Number(s.time_exits || 0) }},
          sample_sufficient: Number(s.total_closed ?? 0) >= 30,
          sample_warning: Number(s.total_closed ?? 0) < 30 ? `Sampel live belum cukup (${{Number(s.total_closed ?? 0)}}/30) — bukan bukti edge` : ""
        }},
        by_strategy: {{}},
        by_class: {{}}
      }};
      const ov = tr.overall || {{}};
      const ovN = Number(ov.n || 0);
      const wr = Number(ov.win_rate_pct ?? s.win_rate_pct ?? 0);
      const pf = Number(ov.profit_factor ?? s.profit_factor ?? 0);
      const maxDd = Number(ov.max_drawdown_pct ?? s.max_drawdown_pct ?? 0);
      const maxDdR = Number(ov.max_drawdown_r ?? s.max_drawdown_r ?? 0);

      // Exactly 4 top KPI cards (no duplicated KPI block)
      document.getElementById("histSummaryStrip").innerHTML = `
        <div class="stat-cell">
          <div class="stat-k">Saldo Paper ($)</div>
          <div class="stat-v ${{curBal >= startBal ? "pos" : "neg"}}">$${{curBal.toFixed(2)}}</div>
          <div class="stat-s">${{netPnl >= 0 ? "+" : ""}}$${{netPnl.toFixed(2)}} (${{retPct >= 0 ? "+" : ""}}${{retPct.toFixed(1)}}%)</div>
        </div>
        <div class="stat-cell">
          <div class="stat-k">Win Rate (trade selesai)</div>
          <div class="stat-v">${{ovN ? wr.toFixed(1) + "%" : "—"}}</div>
          <div class="stat-s">${{ovN}} trade selesai</div>
        </div>
        <div class="stat-cell">
          <div class="stat-k">Profit Factor (net)</div>
          <div class="stat-v">${{ovN ? pf.toFixed(2) : "—"}}</div>
          <div class="stat-s">Sudah termasuk fee + slippage</div>
        </div>
        <div class="stat-cell">
          <div class="stat-k">Max Drawdown</div>
          <div class="stat-v ${{maxDd > 0 ? "neg" : ""}}">-${{maxDd.toFixed(1)}}%</div>
          <div class="stat-s">${{maxDdR.toFixed(2)}}R</div>
        </div>
      `;

      // Single thin Out-of-Sample Track Record strip
      const warnBadge = ovN < 30
        ? `<span class="tag-outline tag-warn">${{esc(ov.sample_warning || `Sampel live belum cukup (${{ovN}}/30) — bukan bukti edge`)}}</span>`
        : `<span class="badge badge-safe">Sampel cukup (${{ovN}} trade)</span>`;
      const expBit = ovN > 0
        ? `<span class="${{Number(ov.expectancy_usd || 0) >= 0 ? "pos" : "neg"}}" style="font-weight:600">Expectancy: ${{Number(ov.expectancy_usd || 0) >= 0 ? "+" : ""}}$${{Number(ov.expectancy_usd || 0).toFixed(2)}} (${{Number(ov.expectancy_r || 0) >= 0 ? "+" : ""}}${{Number(ov.expectancy_r || 0).toFixed(2)}}R)</span>`
        : "";
      document.getElementById("trackRecordStrip").innerHTML = `
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <strong>Out-of-Sample Track Record (Live VALID_SETUP)</strong>
          ${{warnBadge}}
          ${{expBit}}
        </div>
        <span class="faint" style="font-size:.76rem">Valid Setup saja · tidak termasuk PENDING / CANCELLED / EXPIRED</span>
      `;

      // Conditional Track Record tables: hidden completely when n === 0
      const trBody = document.getElementById("trackRecordBody");
      const eqWrap = document.getElementById("eqChartWrap");
      const eqNote = document.getElementById("eqInlineNote");
      const curve = (s.equity_curve) || [];

      if (ovN === 0) {{
        trBody.innerHTML = `<div class="tr-empty-box">Belum ada trade VALID_SETUP yang tertutup. Rincian performa per strategi dan leverage otomatis muncul setelah trade Valid pertama selesai.</div>`;
        eqWrap.style.display = "none";
        eqNote.style.display = "block";
      }} else {{
        function buildTrTable(title, colLabel, groupMap, labelFn) {{
          const entries = Object.entries(groupMap || {{}});
          if (!entries.length) return "";
          const rows = entries.map(([k, g]) => {{
            const o = g.outcomes || {{}};
            const n = Number(g.n || 0);
            const badge = n < 30
              ? `<span class="tag-outline tag-warn">${{n}}/30</span>`
              : `<span class="badge badge-safe">n=${{n}}</span>`;
            return `
              <tr class="tnum">
                <td style="font-weight:500">${{esc(labelFn(k))}}</td>
                <td class="num">${{n}}</td>
                <td class="num">${{Number(g.win_rate_pct || 0).toFixed(1)}}%</td>
                <td class="num" style="font-weight:600">${{Number(g.profit_factor || 0).toFixed(2)}}</td>
                <td class="num ${{Number(g.expectancy_usd || 0) >= 0 ? "pos" : "neg"}}">${{Number(g.expectancy_usd || 0) >= 0 ? "+" : ""}}$${{Number(g.expectancy_usd || 0).toFixed(2)}} (${{Number(g.expectancy_r || 0) >= 0 ? "+" : ""}}${{Number(g.expectancy_r || 0).toFixed(2)}}R)</td>
                <td class="num neg">-${{Number(g.max_drawdown_pct || 0).toFixed(1)}}% (${{Number(g.max_drawdown_r || 0).toFixed(2)}}R)</td>
                <td>${{o.tp2 || 0}} / ${{o.tp1_be || 0}} / ${{(o.sl || 0) + (o.liq || 0)}} / ${{o.time_exit || 0}}</td>
                <td>${{badge}}</td>
              </tr>
            `;
          }}).join("");
          return `
            <div style="margin-bottom:14px">
              <div class="sec-head"><span>${{title}}</span><span>Net PnL setelah fee + slippage</span></div>
              <div class="sheet-table-wrap" style="margin-bottom:0">
                <table class="sheet-table">
                  <thead>
                    <tr>
                      <th>${{colLabel}}</th>
                      <th class="num">Selesai (n)</th>
                      <th class="num">WR %</th>
                      <th class="num">PF (net)</th>
                      <th class="num">Expectancy ($ / R)</th>
                      <th class="num">Max DD (% / R)</th>
                      <th>TP2 / BE / SL / TE</th>
                      <th>Sampel</th>
                    </tr>
                  </thead>
                  <tbody>${{rows}}</tbody>
                </table>
              </div>
            </div>
          `;
        }}
        trBody.innerHTML = `
          <details class="acc" open style="margin-bottom:16px">
            <summary>Rincian Performa (Per Strategi &amp; Per Kelas Leverage)</summary>
            <div class="acc-body">
              ${{buildTrTable("Per Strategi", "Strategi", tr.by_strategy, fmtStrat)}}
              ${{buildTrTable("Per Kelas Leverage", "Kelas Leverage", tr.by_class, k => (CLASS_META[k]?.label || k))}}
            </div>
          </details>
        `;
        if (curve.length >= 2) {{
          eqWrap.style.display = "block";
          eqNote.style.display = "none";
        }} else {{
          eqWrap.style.display = "none";
          eqNote.style.display = "block";
        }}
      }}

      const ACTIVE_ST = ["OPEN", "PENDING", "PENDING_LIMIT"];
      const CLOSED_ST = ["WIN", "BE", "LOSS", "LIQ", "TIME_EXIT"];
      const CANCELLED_ST = ["CANCELLED_SL_BEFORE_FILL", "CANCELLED_TP_BEFORE_FILL", "EXPIRED_NO_FILL", "EXPIRED"];

      const filtered = histRecords.filter(r => {{
        const st = r.status || "OPEN";
        if (state.histStatus === "active") return ACTIVE_ST.includes(st);
        if (state.histStatus === "closed") return CLOSED_ST.includes(st) || CANCELLED_ST.includes(st);
        return true;
      }});

      const fmtStatus = st => {{
        if (st === "WIN") return `<span class="badge badge-valid">WIN</span>`;
        if (st === "BE") return `<span class="badge badge-watch">BE</span>`;
        if (st === "TIME_EXIT") return `<span class="badge badge-iso">TIME EXIT</span>`;
        if (st === "LOSS") return `<span class="badge badge-over">LOSS</span>`;
        if (st === "LIQ") return `<span class="badge badge-over">LIQ</span>`;
        if (st === "OPEN") return `<span class="badge badge-long">OPEN</span>`;
        if (st === "PENDING" || st === "PENDING_LIMIT") return `<span class="badge badge-iso">PENDING</span>`;
        if (st === "CANCELLED_SL_BEFORE_FILL" || st === "CANCELLED_TP_BEFORE_FILL") return `<span class="badge badge-notrade">Batal</span>`;
        return `<span class="badge badge-notrade">Expired</span>`;
      }};

      const tbody = document.getElementById("histTbody");
      const mList = document.getElementById("histMobileList");
      if (!filtered.length) {{
        tbody.innerHTML = `<tr><td colspan="6" class="empty-state">Belum ada riwayat posisi untuk filter ini.</td></tr>`;
        if (mList) mList.innerHTML = `<div class="empty-state">Belum ada riwayat posisi untuk filter ini.</div>`;
        return;
      }}

      const marginFrac = Number(s.margin_fraction_pct ?? 15) / 100.0;
      const estMargin = curBal * marginFrac;

      function liveMetricsFor(r) {{
        const isLong = r.direction === "long";
        const isClosed = CLOSED_ST.includes(r.status);
        const isPending = r.status === "PENDING" || r.status === "PENDING_LIMIT";
        const isCancelled = CANCELLED_ST.includes(r.status);
        const entry = Number(r.entry_price || 0);
        const lev = Math.max(1, Number(r.native_leverage || 5));
        const feePct = Number(r.fee_round_trip_pct || 0.09);
        const slipPct = Number(r.slippage_pct ?? r.analysis?.slippage_pct ?? r.analysis?.slippage_est_pct ?? 0.03);
        const liveP = (!isClosed && !isCancelled) && livePrices[r.symbol] ? Number(livePrices[r.symbol]) : null;
        const exitOrNow = isClosed ? r.exit_price : (liveP || r.last_price);

        let roe = isClosed ? Number(r.realized_lev_roe_pct || 0) : Number(r.unrealized_lev_roe_pct || 0);
        let pnlUsd = isClosed ? Number(r.paper_pnl_usd || 0) : (isCancelled ? 0 : null);
        let liveHint = "";

        if (!isClosed && !isCancelled && liveP && entry > 0) {{
          if (r.status === "OPEN") {{
            const spotPct = (isLong ? (liveP - entry) : (entry - liveP)) / entry * 100.0;
            roe = Math.max(-100.0, (spotPct - feePct - slipPct) * lev);
            pnlUsd = Math.max(-estMargin, estMargin * (roe / 100.0));
          }} else if (isPending) {{
            const dist = Math.abs(entry - liveP) / liveP * 100.0;
            liveHint = `${{dist.toFixed(2)}}% lagi`;
          }}
        }}
        return {{ isLong, isClosed, isPending, isCancelled, exitOrNow, roe, pnlUsd, liveHint }};
      }}

      tbody.innerHTML = filtered.map(r => {{
        const base = String(r.symbol || "").replace(/(USDT|USDC)$/, "");
        const m = liveMetricsFor(r);
        const rid = esc(r.id);
        const tsIso = r.closed_at || r.created_at || "";
        const pnlTop = m.isClosed
          ? `<div class="${{m.pnlUsd >= 0 ? "pos" : "neg"}}" style="font-weight:600">${{m.pnlUsd >= 0 ? "+" : ""}}$${{m.pnlUsd.toFixed(2)}}</div>`
          : (r.status === "OPEN" && m.pnlUsd !== null)
          ? `<div class="${{m.pnlUsd >= 0 ? "pos" : "neg"}}">${{m.pnlUsd >= 0 ? "+" : ""}}$${{m.pnlUsd.toFixed(2)}}</div>`
          : `<div class="faint">—</div>`;
        const pnlSub = m.isPending
          ? `<div class="cell-sub">${{esc(m.liveHint || "menunggu")}}</div>`
          : m.isCancelled
          ? `<div class="cell-sub">$0.00</div>`
          : `<div class="cell-sub ${{m.roe >= 0 ? "pos" : "neg"}}">${{m.roe >= 0 ? "+" : ""}}${{m.roe.toFixed(1)}}% ROE</div>`;

        return `
          <tr class="tnum" data-id="${{rid}}" onclick="openHistoryDetailById('${{rid}}')">
            <td>
              <div class="cell-main">
                <span>${{esc(base)}}</span>
                <span class="badge ${{m.isLong ? "badge-long" : "badge-short"}}">${{m.isLong ? "LONG" : "SHORT"}}</span>
              </div>
              <div class="cell-sub">${{esc(fmtStrat(r.strategy))}} · ${{r.native_leverage}}x ${{esc(r.timeframe)}}</div>
            </td>
            <td class="num">${{fmtPrice(r.entry_price)}}</td>
            <td class="num">${{m.exitOrNow ? fmtPrice(m.exitOrNow) : "—"}}</td>
            <td>${{fmtStatus(r.status)}}</td>
            <td class="num">${{pnlTop}}${{pnlSub}}</td>
            <td class="num faint" title="${{esc(tsIso)}}">${{fmtShortUtc(tsIso)}}</td>
          </tr>
        `;
      }}).join("");

      if (mList) {{
        mList.innerHTML = filtered.map(r => {{
          const base = String(r.symbol || "").replace(/(USDT|USDC)$/, "");
          const m = liveMetricsFor(r);
          const rid = esc(r.id);
          const tsIso = r.closed_at || r.created_at || "";
          const subR = m.isClosed
            ? `${{m.pnlUsd >= 0 ? "+" : ""}}$${{m.pnlUsd.toFixed(2)}} (${{m.roe >= 0 ? "+" : ""}}${{m.roe.toFixed(0)}}%)`
            : r.status === "OPEN"
            ? `${{m.roe >= 0 ? "+" : ""}}${{m.roe.toFixed(1)}}%`
            : (m.liveHint || "$0.00");
          return `
            <button type="button" class="m-row" data-id="${{rid}}" onclick="openHistoryDetailById('${{rid}}')">
              <div class="m-row-l">
                <div class="m-row-top">
                  <span class="m-sym">${{esc(base)}}</span>
                  <span class="badge ${{m.isLong ? "badge-long" : "badge-short"}}">${{m.isLong ? "LONG" : "SHORT"}}</span>
                  ${{fmtStatus(r.status)}}
                </div>
                <div class="m-sub tnum">
                  <span>${{esc(fmtStrat(r.strategy))}} · ${{r.native_leverage}}x</span>
                  <span>In ${{fmtPrice(r.entry_price)}}</span>
                </div>
              </div>
              <div class="m-row-r tnum">
                <div class="${{m.isPending || m.isCancelled ? "faint" : (m.roe >= 0 ? "pos" : "neg")}}" style="font-size:.84rem;font-weight:600">${{esc(subR)}}</div>
                <div class="faint" style="font-size:.73rem;margin-top:2px">${{fmtShortUtc(tsIso)}}</div>
              </div>
            </button>
          `;
        }}).join("");
      }}

      if (openHistId) renderHistoryDetailById(openHistId);
    }}

    function fmtDuration(mins) {{
      const m = Number(mins || 0);
      if (!m) return "—";
      if (m < 60) return `${{m}}m`;
      const h = Math.floor(m / 60);
      const rem = m % 60;
      return rem ? `${{h}}j ${{rem}}m` : `${{h}}j`;
    }}

    function renderHistTrack(r, exitOrNow) {{
      const entry = Number(r.entry_price || 0);
      const sl = Number(r.stop_loss || 0);
      const tp = Number(r.take_profit || 0);
      const liq = Number(r.liq_price || 0);
      const cur = Number(exitOrNow || entry);
      const pts = [entry, sl, tp, liq, cur].filter(x => x > 0);
      const minP = Math.min(...pts);
      const maxP = Math.max(...pts);
      const span = Math.max(maxP - minP, entry * 0.004);
      const padMin = minP - span * 0.08;
      const padSpan = span * 1.16;
      const pos = p => Math.max(4, Math.min(96, ((p - padMin) / padSpan) * 100));
      const pE = pos(entry), pS = pos(sl), pT = pos(tp), pC = pos(cur);
      const isClosed = ["WIN", "BE", "LOSS", "LIQ", "TIME_EXIT"].includes(r.status);
      return `
        <div class="track-wrap tnum">
          <div class="track-rail"></div>
          <div class="track-risk" style="left:${{Math.min(pE, pS)}}%;width:${{Math.abs(pE - pS)}}%"></div>
          <div class="track-reward" style="left:${{Math.min(pE, pT)}}%;width:${{Math.abs(pE - pT)}}%"></div>
          <div class="track-mark" style="left:${{pS}}%"><div class="track-tick" style="background:var(--neg)"></div><div class="track-lbl bot neg">SL</div></div>
          <div class="track-mark" style="left:${{pE}}%"><div class="track-lbl top">Entry</div><div class="track-tick"></div></div>
          <div class="track-mark" style="left:${{pT}}%"><div class="track-tick" style="background:var(--pos)"></div><div class="track-lbl bot pos">TP</div></div>
          ${{cur > 0 ? `<div class="track-mark" style="left:${{pC}}%"><div class="track-lbl top" style="font-weight:600">${{isClosed ? "Exit" : "Now"}}</div><div class="track-tick" style="width:3px;height:14px;background:var(--ink)"></div></div>` : ""}}
        </div>
      `;
    }}

    function renderHistoryDetailById(rid) {{
      const r = histRecords.find(x => String(x.id) === String(rid));
      if (!r) return;
      const isLong = r.direction === "long";
      const isClosed = ["WIN", "BE", "LOSS", "LIQ", "TIME_EXIT"].includes(r.status);
      const isNonTrade = ["PENDING", "PENDING_LIMIT", "EXPIRED", "EXPIRED_NO_FILL", "CANCELLED_SL_BEFORE_FILL", "CANCELLED_TP_BEFORE_FILL"].includes(r.status);
      const liveP = !isClosed && !isNonTrade && livePrices[r.symbol] ? Number(livePrices[r.symbol]) : null;
      const exitOrNow = isClosed ? r.exit_price : (liveP || r.last_price);
      const entry = Number(r.entry_price || 0);
      const sl = Number(r.stop_loss || 0);
      const tp = Number(r.take_profit || 0);
      const lev = Math.max(1, Number(r.native_leverage || 5));
      const feePct = Number(r.fee_round_trip_pct || 0.09);
      const slipPct = Number(r.slippage_pct ?? r.analysis?.slippage_pct ?? r.analysis?.slippage_est_pct ?? 0.03);
      const slDist = entry > 0 ? Math.abs(entry - sl) / entry * 100 : 0;
      const tpDist = entry > 0 ? Math.abs(tp - entry) / entry * 100 : 0;

      let roe = isClosed ? Number(r.realized_lev_roe_pct || 0) : Number(r.unrealized_lev_roe_pct || 0);
      let spotPct = isClosed ? Number(r.realized_spot_pct || 0) : Number(r.unrealized_spot_pct || 0);
      if (!isClosed && liveP && entry > 0 && r.status === "OPEN") {{
        spotPct = (isLong ? (liveP - entry) : (entry - liveP)) / entry * 100;
        roe = Math.max(-100, (spotPct - feePct - slipPct) * lev);
      }}
      const pnlUsd = isClosed ? Number(r.paper_pnl_usd || 0) : null;
      const tf = r.timeframe || "1h";

      document.getElementById("histDrawerTitle").textContent = `${{r.symbol}} (${{r.status}})`;
      document.getElementById("histDrawerTv").href =
        `https://www.tradingview.com/chart/?symbol=BINANCE:${{encodeURIComponent(r.symbol)}}&interval=${{tf === "5m" ? "5" : tf === "15m" ? "15" : "60"}}`;

      const summaryText = r.outcome_summary || `Status: ${{r.status}} (${{roe >= 0 ? "+" : ""}}${{roe.toFixed(1)}}% net ROE).`;
      const noticeCls = r.status === "LOSS" || r.status === "LIQ" ? "danger" : r.status === "BE" ? "caution" : "";
      const an = r.analysis || null;
      const mfePct = Number(r.max_favorable_pct || 0);
      const mfeR = Number(r.max_favorable_r || 0);
      const maePct = Number(r.max_adverse_pct || 0);

      let analysisHtml = "";
      if (an) {{
        const ind = an.ta_indicators || {{}};
        const reasons = (an.reasons || []).map(x => `<li>${{esc(x)}}</li>`).join("");
        analysisHtml = `
          <div>
            <div class="sec-head">
              <span>Analisis saat entry</span>
              <span class="tnum">${{an.ta_score != null ? `TA ${{an.ta_score}}/100 (${{esc(an.ta_rating)}})` : esc(fmtStrat(r.strategy))}}</span>
            </div>
            ${{reasons ? `<ul class="rule-list" style="margin-bottom:8px">${{reasons}}</ul>` : ""}}
            <div class="ledger-2col tnum">
              <div class="ledger-row"><span class="k">Regime BTC</span><span class="v">${{esc(an.btc_regime || "—")}}</span></div>
              <div class="ledger-row"><span class="k">4H / 1D MTF</span><span class="v">${{esc(an.mtf_4h || "—")}} / ${{esc(an.mtf_1d || "—")}}</span></div>
              <div class="ledger-row"><span class="k">Backtest WR/PF</span><span class="v">${{an.bt_trades ? `${{(Number(an.bt_win_rate || 0) * 100).toFixed(0)}}% / ${{Number(an.bt_profit_factor || 0).toFixed(2)}} (${{an.bt_trades}}t)` : "—"}}</span></div>
              <div class="ledger-row"><span class="k">Funding 8h</span><span class="v">${{Number(an.funding_8h_pct || 0) >= 0 ? "+" : ""}}${{Number(an.funding_8h_pct || 0).toFixed(4)}}%</span></div>
              <div class="ledger-row"><span class="k">RSI 14 / ADX</span><span class="v">${{ind.rsi_14 ?? "—"}} / ${{ind.adx_14 ?? "—"}}</span></div>
              <div class="ledger-row"><span class="k">Structure</span><span class="v">${{esc(ind.structure || "—")}}</span></div>
            </div>
          </div>
        `;
      }}

      document.getElementById("histDrawerBody").innerHTML = `
        <div class="det-head" style="padding-bottom:10px">
          <div>
            <div class="det-sym">${{esc(r.symbol)}}</div>
            <div class="det-sub">
              <span class="badge ${{isLong ? "badge-long" : "badge-short"}}">${{isLong ? "LONG" : "SHORT"}}</span>
              <span>${{esc(fmtStrat(r.strategy))}}</span>
              <span>${{lev}}x ${{esc(tf)}}</span>
            </div>
          </div>
          <div style="text-align:right" class="tnum">
            <div style="font-size:.95rem;font-weight:600">${{esc(r.status)}}</div>
            ${{!isNonTrade ? `<div class="${{roe >= 0 ? "pos" : "neg"}}" style="font-size:.82rem">${{roe >= 0 ? "+" : ""}}${{roe.toFixed(1)}}% ROE</div>` : ""}}
          </div>
        </div>

        <div class="notice ${{noticeCls}}">${{esc(summaryText)}}</div>

        <div>
          <div class="sec-head"><span>Peta eksekusi</span><span class="tnum">R:R ${{Number(r.risk_reward || 0).toFixed(2)}}</span></div>
          ${{renderHistTrack(r, exitOrNow)}}
          <div class="ledger tnum">
            <div class="ledger-row"><span class="k">Entry</span><span class="v">${{fmtPrice(entry)}}</span></div>
            <div class="ledger-row"><span class="k">${{isClosed ? "Exit" : "Harga sekarang"}}</span><span class="v">${{exitOrNow ? fmtPrice(exitOrNow) : "—"}}</span></div>
            <div class="ledger-row"><span class="k">Stop loss</span><span class="v neg">${{fmtPrice(sl)}} (-${{slDist.toFixed(2)}}%)</span></div>
            <div class="ledger-row"><span class="k">TP1 (partial 40–50%, BE after candle close)</span><span class="v warn">${{r.tp1_price || r.be_trigger_price ? fmtPrice(r.tp1_price || r.be_trigger_price) : "—"}} ${{r.be_armed ? "(BE aktif)" : ""}}</span></div>
            <div class="ledger-row"><span class="k">TP2</span><span class="v pos">${{fmtPrice(tp)}} (+${{tpDist.toFixed(2)}}%)</span></div>
            <div class="ledger-row"><span class="k">Est. Liq (Isolated)</span><span class="v">${{fmtPrice(r.liq_price)}}</span></div>
          </div>
        </div>

        <div>
          <div class="sec-head"><span>Hasil paper</span><span class="tnum">Durasi ${{fmtDuration(r.duration_min)}}</span></div>
          <div class="ledger-2col tnum">
            <div class="ledger-row"><span class="k">MFE / MAE</span><span class="v">+${{mfePct.toFixed(2)}}% (${{mfeR.toFixed(2)}}R) / -${{maePct.toFixed(2)}}%</span></div>
            <div class="ledger-row"><span class="k">Paper PnL / R</span><span class="v ${{pnlUsd !== null ? (pnlUsd >= 0 ? "pos" : "neg") : ""}}">${{pnlUsd !== null ? `${{pnlUsd >= 0 ? "+" : ""}}$${{pnlUsd.toFixed(2)}}${{r.paper_r_multiple != null ? " (" + (Number(r.paper_r_multiple) >= 0 ? "+" : "") + Number(r.paper_r_multiple).toFixed(2) + "R)" : ""}}` : isNonTrade ? "$0.00" : "Open"}}</span></div>
            <div class="ledger-row"><span class="k">Biaya</span><span class="v">${{feePct.toFixed(2)}}% + ${{slipPct.toFixed(2)}}% RT</span></div>
            <div class="ledger-row"><span class="k">Waktu (UTC)</span><span class="v">${{fmtShortUtc(r.closed_at || r.created_at)}}</span></div>
          </div>
        </div>

        ${{analysisHtml}}
      `;
    }}

    window.openHistoryDetailById = function(rid) {{
      openHistId = rid;
      renderHistoryDetailById(rid);
      document.getElementById("histBackdrop").classList.add("open");
      document.getElementById("histDrawer").classList.add("open");
      document.body.classList.add("sheet-open");
    }};

    function closeHistDrawer() {{
      openHistId = null;
      document.getElementById("histBackdrop").classList.remove("open");
      document.getElementById("histDrawer").classList.remove("open");
      document.body.classList.remove("sheet-open");
    }}

    function initHistoryChart(force) {{
      const curve = (histData.summary && histData.summary.equity_curve) || [];
      if (curve.length < 2) return;
      if ((equityChartInstance && !force) || typeof Chart === "undefined") return;
      if (equityChartInstance) {{
        equityChartInstance.destroy();
        equityChartInstance = null;
      }}

      const cs = getComputedStyle(document.documentElement);
      const ink2 = cs.getPropertyValue("--ink-2").trim() || "#536471";
      const line = cs.getPropertyValue("--line").trim() || "#e4e6eb";
      const pos = cs.getPropertyValue("--pos").trim() || "#137333";
      const neg = cs.getPropertyValue("--neg").trim() || "#c5221f";
      const startBal = Number(histData.summary?.start_balance_usd ?? 10);
      const endBal = Number(curve[curve.length - 1]?.balance ?? startBal);
      const stroke = endBal >= startBal ? pos : neg;

      equityChartInstance = new Chart(document.getElementById("equityChart"), {{
        type: "line",
        data: {{
          labels: curve.map((p, i) => i === 0 ? "Start" : `${{String(p.symbol || "").replace(/(USDT|USDC)$/, "")}} (${{p.status}})`),
          datasets: [
            {{
              label: "Saldo paper ($)",
              data: curve.map(p => Number(p.balance)),
              borderColor: stroke,
              backgroundColor: "transparent",
              borderWidth: 2,
              pointRadius: 3,
              pointBackgroundColor: stroke,
              tension: 0.15
            }},
            {{
              label: "Modal awal",
              data: curve.map(() => startBal),
              borderColor: ink2,
              borderDash: [4, 4],
              borderWidth: 1,
              pointRadius: 0
            }}
          ]
        }},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          plugins: {{ legend: {{ display: true, labels: {{ color: ink2, boxWidth: 14 }} }} }},
          scales: {{
            x: {{ ticks: {{ color: ink2, maxTicksLimit: 8 }}, grid: {{ display: false }} }},
            y: {{ ticks: {{ color: ink2, callback: v => "$" + Number(v).toFixed(2) }}, grid: {{ color: line }} }}
          }}
        }}
      }});
    }}

    function renderPolymarket() {{
      const tbody = document.getElementById("pmTbody");
      if (!pmSignals.length) {{
        tbody.innerHTML = `<tr><td colspan="7" class="empty-state">Tidak ada mispricing biner (&ge; 1.5% edge) pada scan ini.</td></tr>`;
        return;
      }}
      tbody.innerHTML = pmSignals.map(s => {{
        const m = s.metadata || {{}};
        const url = m.slug ? `https://polymarket.com/event/${{encodeURIComponent(m.slug)}}` : "https://polymarket.com";
        const prices = Object.entries(m.prices || {{}}).map(([k, v]) => `${{k}} ${{Number(v).toFixed(3)}}`).join(" / ");
        return `
          <tr class="tnum">
            <td style="white-space:normal;max-width:340px"><a class="text-link" style="color:var(--ink);font-weight:500" href="${{url}}" target="_blank" rel="noopener">${{esc(m.market_question || s.symbol)}}</a></td>
            <td>${{esc(prices)}}</td>
            <td class="num">${{Number(m.prob_sum || 0).toFixed(4)}}</td>
            <td class="num pos" style="font-weight:600">+${{Number(m.edge_pct || 0).toFixed(2)}}%</td>
            <td>${{esc(String(s.direction || "").replace(/_/g, " "))}}</td>
            <td class="num">${{fmtUsd(m.volume_24h)}}</td>
            <td class="num">${{fmtUsd(m.liquidity)}}</td>
          </tr>
        `;
      }}).join("");
    }}

    function initCharts(force) {{
      if ((chartInstances.length && !force) || typeof Chart === "undefined") return;
      chartInstances.forEach(c => c.destroy());
      chartInstances = [];
      const cs = getComputedStyle(document.documentElement);
      const ink = cs.getPropertyValue("--ink").trim() || "#14171a";
      const ink2 = cs.getPropertyValue("--ink-2").trim() || "#536471";
      const line = cs.getPropertyValue("--line").trim() || "#e4e6eb";
      const pos = cs.getPropertyValue("--pos").trim() || "#137333";
      const neg = cs.getPropertyValue("--neg").trim() || "#c5221f";

      Chart.defaults.color = ink2;
      Chart.defaults.borderColor = line;

      const entries = Object.entries(DATA.strategy_summary || {{}});
      if (entries.length) {{
        chartInstances.push(new Chart(document.getElementById("perfChart"), {{
          type: "bar",
          data: {{
            labels: entries.map(([k]) => fmtStrat(k)),
            datasets: [
              {{ label: "Win rate (%)", data: entries.map(([, v]) => Number((v.avg_wr * 100).toFixed(1))), backgroundColor: ink, borderRadius: 2 }},
              {{ label: "Profit factor (x20)", data: entries.map(([, v]) => Number(Math.min(100, v.avg_pf * 20).toFixed(1))), backgroundColor: pos, borderRadius: 2 }}
            ]
          }},
          options: {{ responsive: true, maintainAspectRatio: false, scales: {{ y: {{ beginAtZero: true, max: 100, grid: {{ color: line }} }}, x: {{ grid: {{ display: false }} }} }} }}
        }}));
      }}

      const strats = [...new Set(cryptoSignals.map(s => s.strategy))];
      if (strats.length) {{
        chartInstances.push(new Chart(document.getElementById("signalsChart"), {{
          type: "bar",
          data: {{
            labels: strats.map(fmtStrat),
            datasets: [
              {{ label: "Long", data: strats.map(st => cryptoSignals.filter(s => s.strategy === st && s.direction === "long").length), backgroundColor: pos, borderRadius: 2 }},
              {{ label: "Short", data: strats.map(st => cryptoSignals.filter(s => s.strategy === st && s.direction === "short").length), backgroundColor: neg, borderRadius: 2 }}
            ]
          }},
          options: {{ responsive: true, maintainAspectRatio: false, scales: {{ x: {{ stacked: true, grid: {{ display: false }} }}, y: {{ stacked: true, beginAtZero: true, ticks: {{ precision: 0 }}, grid: {{ color: line }} }} }} }}
        }}));
      }}
    }}

    // Navigation & Theme
    document.querySelectorAll(".nav-tab").forEach(btn => {{
      btn.addEventListener("click", () => {{
        const target = btn.dataset.view;
        state.view = target;
        document.querySelectorAll(".nav-tab").forEach(b => {{
          const active = b.dataset.view === target;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        }});
        document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + target));
        if (target === "backtest") initCharts(false);
        if (target === "history") {{ renderHistory(); initHistoryChart(false); }}
      }});
    }});

    function applyTheme(theme) {{
      document.documentElement.setAttribute("data-theme", theme);
      document.getElementById("themeToggle").textContent = theme === "dark" ? "Light" : "Dark";
      localStorage.setItem("screener-theme", theme);
      if (chartInstances.length) initCharts(true);
      if (equityChartInstance) initHistoryChart(true);
    }}
    applyTheme(localStorage.getItem("screener-theme") === "dark" ? "dark" : "light");
    document.getElementById("themeToggle").addEventListener("click", () => {{
      applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
    }});

    // Sizing Saya controls (persistent DOM — never recreated during renderDetail)
    document.querySelectorAll("#sizingModeSeg button").forEach(b => {{
      b.addEventListener("click", () => window.setSizingMode(b.dataset.mode));
    }});
    document.getElementById("equityInput").addEventListener("input", e => {{
      const val = Number(e.target.value);
      if (Number.isFinite(val) && val > 0) {{
        state.equityUsd = Math.max(1, Math.min(10000000, val));
        syncSizingInputs();
        renderList();
      }}
    }});
    document.querySelectorAll("#riskPresets button").forEach(b => {{
      b.addEventListener("click", () => {{
        state.riskPct = Number(b.dataset.r) || 2;
        syncSizingInputs();
        renderList();
      }});
    }});
    document.getElementById("riskPctInput").addEventListener("input", e => {{
      const val = Number(e.target.value);
      if (Number.isFinite(val) && val > 0) {{
        state.riskPct = Math.max(0.1, Math.min(50, val));
        syncSizingInputs();
        renderList();
      }}
    }});
    document.querySelectorAll("#marginPresets button").forEach(b => {{
      b.addEventListener("click", () => {{
        state.simMargin = Number(b.dataset.m) || 2;
        syncSizingInputs();
        renderList();
      }});
    }});
    document.getElementById("marginInput").addEventListener("input", e => {{
      const val = Number(e.target.value);
      if (Number.isFinite(val) && val >= 0.5) {{
        state.simMargin = Math.max(0.5, Math.min(1000000, val));
        syncSizingInputs();
        renderList();
      }}
    }});
    document.getElementById("levSelect").addEventListener("change", e => {{
      window.setSimLeverage(Number(e.target.value));
    }});

    // Compact Filter Bar controls
    document.querySelectorAll("#bucketSeg button").forEach(b => {{
      b.addEventListener("click", () => window.setBucket(b.dataset.bucket));
    }});
    document.getElementById("searchInput").addEventListener("input", e => {{ state.search = e.target.value; renderList(); }});
    document.getElementById("levClassFilter").addEventListener("change", e => {{ state.levClass = e.target.value; renderList(); }});
    document.getElementById("strategyFilter").addEventListener("change", e => {{ state.strategy = e.target.value; renderList(); }});
    document.getElementById("sortSelect").addEventListener("change", e => {{ state.sortBy = e.target.value; renderList(); }});
    document.querySelectorAll("#dirSeg button").forEach(b => {{
      b.addEventListener("click", () => {{
        state.direction = b.dataset.dir;
        document.querySelectorAll("#dirSeg button").forEach(x => x.classList.toggle("active", x === b));
        renderList();
      }});
    }});
    document.getElementById("clearFiltersBtn").addEventListener("click", window.resetFilters);
    document.getElementById("mobileBackBtn").addEventListener("click", closeMobileSheet);
    document.getElementById("closeHistDrawerBtn").addEventListener("click", closeHistDrawer);
    document.getElementById("histBackdrop").addEventListener("click", closeHistDrawer);

    // History 3-pill filter
    document.querySelectorAll("#histStatusSeg button").forEach(b => {{
      b.addEventListener("click", () => {{
        state.histStatus = b.dataset.hs;
        document.querySelectorAll("#histStatusSeg button").forEach(x => x.classList.toggle("active", x === b));
        renderHistory();
      }});
    }});

    // Keyboard navigation
    document.addEventListener("keydown", e => {{
      if (e.key === "Escape") {{
        closeHistDrawer();
        closeMobileSheet();
        return;
      }}
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.key === "/") {{
        e.preventDefault();
        document.getElementById("searchInput").focus();
        return;
      }}
      if (state.view === "signals" && visibleSignals.length) {{
        const curIdx = visibleSignals.findIndex(s => sigKey(s) === state.selectedKey);
        if (e.key === "ArrowDown" || e.key === "j") {{
          e.preventDefault();
          selectRow(Math.min(visibleSignals.length - 1, Math.max(0, curIdx + 1)), false);
        }} else if (e.key === "ArrowUp" || e.key === "k") {{
          e.preventDefault();
          selectRow(Math.max(0, curIdx - 1), false);
        }}
      }}
    }});

    // Real-time 10-second Binance ticker price updater (pauses when tab hidden)
    async function refreshLivePrices() {{
      if (liveFetchBusy || document.hidden) return;
      const symSet = new Set(["BTCUSDT"]);
      histRecords.forEach(r => {{
        if ((r.status === "OPEN" || r.status === "PENDING" || r.status === "PENDING_LIMIT") && r.symbol) symSet.add(r.symbol);
      }});
      [...cryptoSignals, ...watchlistSignals].forEach(s => {{
        if (s.symbol) symSet.add(s.symbol);
      }});
      const syms = [...symSet].filter(s => /^[A-Z0-9]+$/.test(s)).slice(0, 80);
      if (!syms.length) return;

      liveFetchBusy = true;
      const qs = encodeURIComponent(JSON.stringify(syms));
      const urls = [
        `https://data-api.binance.vision/api/v3/ticker/price?symbols=${{qs}}`,
        `https://api.binance.com/api/v3/ticker/price?symbols=${{qs}}`
      ];
      try {{
        let arr = null;
        for (const u of urls) {{
          try {{
            const resp = await fetch(u, {{ cache: "no-store" }});
            if (resp.ok) {{
              arr = await resp.json();
              break;
            }}
          }} catch (_) {{}}
        }}
        if (Array.isArray(arr) && arr.length) {{
          arr.forEach(item => {{
            const p = Number(item.price);
            if (item.symbol && Number.isFinite(p) && p > 0) livePrices[item.symbol] = p;
          }});
          liveLastUpdated = new Date();
          renderTopChrome();
          if (state.view === "history") renderHistory();
          else if (state.view === "signals") renderDetail();
        }}
      }} finally {{
        liveFetchBusy = false;
      }}
    }}

    renderTopChrome();
    syncSizingInputs();
    populateStrategySelect();
    renderList();
    renderHistory();
    renderBacktests();
    renderPolymarket();

    refreshLivePrices();
    setInterval(refreshLivePrices, 10000);
    document.addEventListener("visibilitychange", () => {{
      if (!document.hidden) refreshLivePrices();
    }});

    setTimeout(() => location.reload(), {update_min} * 60 * 1000);
  </script>
</body>
</html>
"""
