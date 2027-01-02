"""Dashboard Generator - Flat Native Split-Pane Desk UI"""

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
    """Build a flat, native desktop split-pane trade desk (crisp sheet light + graphite dark)."""
    title = html_lib.escape(str(payload.get("title", "Strategy Screener")))
    repo_url = html_lib.escape(str(payload.get("repo_url", "https://github.com")))
    update_min = int(payload.get("update_interval_min", 30))
    embedded_json = safe_json_dumps(payload, indent=None).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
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
      --ink-3: #83919e;

      --inv-bg: #14171a;
      --inv-ink: #ffffff;

      --pos: #137333;
      --neg: #c5221f;
      --warn: #a65c00;

      --warn-bg: #fdf6ec;
      --neg-bg: #fceeee;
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
      --ink-3: #6c7480;

      --inv-bg: #ebedf0;
      --inv-ink: #16181c;

      --pos: #34c759;
      --neg: #ff5a52;
      --warn: #f0a83c;

      --warn-bg: #292218;
      --neg-bg: #2a1c1c;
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

    /* Top Navigation Bar (46px flat) */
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

    .topbar-right {{ display: flex; align-items: center; gap: 16px; font-size: 0.84rem; white-space: nowrap; }}
    .btc-readout {{ display: flex; align-items: center; gap: 8px; color: var(--ink-2); }}
    .btc-readout strong {{ color: var(--ink); font-weight: 600; }}
    .theme-btn {{
      padding: 4px 9px; border: 1px solid var(--line); border-radius: 5px;
      font-size: 0.8rem; color: var(--ink-2);
    }}
    .theme-btn:hover {{ border-color: var(--line-strong); color: var(--ink); }}

    /* Views */
    .view {{ display: none; }}
    .view.active {{ display: block; }}

    /* Leverage & Sizing Bar (under topbar on Setups view) */
    .desk-bar {{
      padding: 0 20px;
      min-height: 44px;
      border-bottom: 1px solid var(--line);
      background: var(--bg-subtle);
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    }}
    .lev-tabs {{ display: flex; align-items: stretch; gap: 2px; overflow-x: auto; }}
    .lev-tab {{
      height: 44px; padding: 0 12px;
      font-size: 0.86rem; font-weight: 500; color: var(--ink-2);
      border-bottom: 2px solid transparent;
      display: inline-flex; align-items: center; gap: 6px;
      white-space: nowrap;
    }}
    .lev-tab:hover {{ color: var(--ink); }}
    .lev-tab.active {{ color: var(--ink); border-bottom-color: var(--ink); font-weight: 600; }}
    .lev-tab .sl-hint {{ font-size: 0.76rem; color: var(--ink-3); font-weight: 400; }}
    .lev-tab .cnt {{ font-size: 0.78rem; color: var(--ink-3); }}

    /* Inline Position Sizing Controls */
    .sizing-bar {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
      padding: 6px 0; font-size: 0.82rem;
    }}
    .sz-group {{ display: inline-flex; align-items: center; gap: 6px; }}
    .sz-label {{ color: var(--ink-2); font-weight: 500; }}
    .seg-inline {{
      display: inline-flex; border: 1px solid var(--line-strong); border-radius: 5px;
      overflow: hidden; background: var(--bg);
    }}
    .seg-inline button {{
      height: 26px; padding: 0 8px; font-size: 0.8rem; color: var(--ink-2);
      border-right: 1px solid var(--line);
    }}
    .seg-inline button:last-child {{ border-right: none; }}
    .seg-inline button:hover {{ color: var(--ink); background: var(--bg-hover); }}
    .seg-inline button.active {{ background: var(--inv-bg); color: var(--inv-ink); font-weight: 500; }}

    .num-input {{
      width: 68px; height: 26px; padding: 0 7px;
      border: 1px solid var(--line-strong); border-radius: 5px;
      background: var(--bg); text-align: right; font-size: 0.82rem; font-weight: 500;
    }}
    .lev-range {{ width: 76px; accent-color: var(--ink); cursor: pointer; }}

    /* Split-Pane Trade Desk */
    .split-desk {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 440px;
      height: calc(100vh - 91px);
      min-height: 540px;
    }}

    /* Left Pane: Filter Row + Scannable List */
    .list-pane {{
      display: flex; flex-direction: column;
      border-right: 1px solid var(--line);
      min-width: 0; height: 100%; overflow: hidden;
    }}
    .filter-strip {{
      padding: 8px 16px;
      border-bottom: 1px solid var(--line);
      background: var(--bg);
      display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    }}
    .search-input {{
      flex: 1 1 170px; min-width: 140px; height: 30px; padding: 0 9px;
      border: 1px solid var(--line); border-radius: 5px; background: var(--bg-subtle);
      font-size: 0.84rem;
    }}
    .search-input:focus {{ background: var(--bg); border-color: var(--line-strong); outline: none; }}
    .ctrl-select {{
      height: 30px; padding: 0 8px; border: 1px solid var(--line); border-radius: 5px;
      background: var(--bg); font-size: 0.82rem; color: var(--ink);
    }}
    .toggle-btn {{
      height: 28px; padding: 0 9px; border: 1px solid var(--line); border-radius: 5px;
      font-size: 0.8rem; color: var(--ink-2); background: var(--bg);
    }}
    .toggle-btn:hover {{ border-color: var(--line-strong); color: var(--ink); }}
    .toggle-btn.active {{ background: var(--inv-bg); color: var(--inv-ink); border-color: var(--inv-bg); }}
    .list-meta {{
      margin-left: auto; font-size: 0.78rem; color: var(--ink-3);
      display: inline-flex; align-items: center; gap: 8px;
    }}
    .text-link {{ color: var(--ink-2); text-decoration: underline; text-underline-offset: 2px; font-size: 0.78rem; }}
    .text-link:hover {{ color: var(--ink); }}

    .table-scroll {{ flex: 1; overflow-y: auto; }}
    table.desk-table {{ width: 100%; border-collapse: collapse; }}
    table.desk-table thead th {{
      position: sticky; top: 0; z-index: 5;
      background: var(--bg-subtle);
      border-bottom: 1px solid var(--line);
      padding: 7px 12px;
      font-size: 0.78rem; font-weight: 500; color: var(--ink-2);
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
      box-shadow: inset 2px 0 0 var(--ink);
    }}
    table.desk-table tbody td {{
      padding: 9px 12px; vertical-align: middle; white-space: nowrap;
    }}

    .cell-main {{ font-weight: 600; font-size: 0.9rem; color: var(--ink); }}
    .cell-sub {{ font-size: 0.78rem; color: var(--ink-2); margin-top: 1px; }}
    .tag-outline {{
      display: inline-block; padding: 0 5px; margin-left: 5px;
      border: 1px solid var(--line-strong); border-radius: 3px;
      font-size: 0.71rem; font-weight: 500; color: var(--ink-2); vertical-align: middle;
    }}
    .tag-warn {{ border-color: var(--neg); color: var(--neg); }}

    /* Right Pane: Pinned Inspector */
    .detail-pane {{
      height: 100%; overflow-y: auto;
      background: var(--bg);
      display: flex; flex-direction: column;
    }}
    .detail-mobile-back {{
      display: none; padding: 10px 16px; border-bottom: 1px solid var(--line);
      font-size: 0.86rem; font-weight: 500; color: var(--ink); text-align: left;
    }}
    .detail-inner {{ padding: 18px 20px 28px; display: flex; flex-direction: column; gap: 20px; }}

    .det-head {{
      display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
      padding-bottom: 14px; border-bottom: 1px solid var(--line);
    }}
    .det-sym {{ font-size: 1.25rem; font-weight: 600; letter-spacing: -0.02em; }}
    .det-sub {{ font-size: 0.84rem; color: var(--ink-2); margin-top: 2px; display: flex; gap: 10px; flex-wrap: wrap; }}
    .det-actions {{ display: flex; gap: 6px; flex-shrink: 0; }}
    .btn-flat {{
      height: 30px; padding: 0 11px; border-radius: 5px;
      border: 1px solid var(--line-strong); background: var(--bg); color: var(--ink);
      font-size: 0.82rem; font-weight: 500; display: inline-flex; align-items: center;
    }}
    .btn-flat:hover {{ background: var(--bg-hover); }}
    .btn-primary {{
      background: var(--inv-bg); color: var(--inv-ink); border-color: var(--inv-bg);
    }}
    .btn-primary:hover {{ opacity: 0.88; background: var(--inv-bg); }}

    .notice {{
      padding: 9px 12px; font-size: 0.82rem;
      border-left: 2px solid var(--ink); background: var(--info-bg);
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
    }}
    .notice.danger {{ border-left-color: var(--neg); background: var(--neg-bg); color: var(--neg); }}
    .notice.caution {{ border-left-color: var(--warn); background: var(--warn-bg); color: var(--warn); }}

    .sec-head {{
      font-size: 0.84rem; font-weight: 600; color: var(--ink);
      display: flex; justify-content: space-between; align-items: baseline;
      margin-bottom: 8px;
    }}
    .sec-head span:last-child {{ font-size: 0.78rem; font-weight: 400; color: var(--ink-2); }}

    /* Razor-Sharp Proportional Price Track */
    .track-wrap {{ position: relative; height: 42px; margin: 6px 0 12px; }}
    .track-rail {{ position: absolute; left: 0; right: 0; top: 20px; height: 2px; background: var(--line-strong); }}
    .track-risk {{ position: absolute; top: 19px; height: 4px; background: var(--neg); }}
    .track-reward {{ position: absolute; top: 19px; height: 4px; background: var(--pos); }}
    .track-mark {{ position: absolute; top: 16px; transform: translateX(-50%); }}
    .track-tick {{ width: 2px; height: 10px; background: var(--ink); margin: 0 auto; }}
    .track-lbl {{ position: absolute; left: 50%; transform: translateX(-50%); font-size: 0.72rem; white-space: nowrap; }}
    .track-lbl.top {{ bottom: 13px; }}
    .track-lbl.bot {{ top: 13px; }}

    /* Key-Value Ledger */
    .ledger {{ border-top: 1px solid var(--line); }}
    .ledger-row {{
      display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
      padding: 6px 0; border-bottom: 1px solid var(--line); font-size: 0.85rem;
    }}
    .ledger-row .k {{ color: var(--ink-2); }}
    .ledger-row .v {{ font-weight: 500; text-align: right; }}

    .ledger-2col {{
      display: grid; grid-template-columns: 1fr 1fr; gap: 0 18px;
      border-top: 1px solid var(--line);
    }}

    /* Compact Tier Table */
    table.mini-table {{ width: 100%; border-collapse: collapse; font-size: 0.81rem; border-top: 1px solid var(--line); }}
    table.mini-table th {{
      padding: 6px 6px; text-align: right; font-weight: 500; color: var(--ink-2);
      border-bottom: 1px solid var(--line); font-size: 0.76rem;
    }}
    table.mini-table th:first-child, table.mini-table td:first-child {{ text-align: left; padding-left: 0; }}
    table.mini-table th:last-child, table.mini-table td:last-child {{ padding-right: 0; }}
    table.mini-table td {{ padding: 6px 6px; text-align: right; border-bottom: 1px solid var(--line); cursor: pointer; }}
    table.mini-table tbody tr:hover {{ background: var(--bg-hover); }}
    table.mini-table tbody tr.active-tier {{ background: var(--bg-selected); font-weight: 600; }}

    .reason-list {{
      list-style: none; display: flex; flex-direction: column; gap: 4px;
      font-size: 0.82rem; color: var(--ink-2); padding-top: 4px;
    }}
    .reason-list li::before {{ content: "– "; color: var(--ink-3); }}

    /* Full-Page Views (Backtests & Polymarket) */
    .page-sheet {{ max-width: 1180px; margin: 0 auto; padding: 24px 20px 56px; }}
    .sheet-title {{ font-size: 1.2rem; font-weight: 600; letter-spacing: -0.02em; margin-bottom: 4px; }}
    .sheet-sub {{ font-size: 0.86rem; color: var(--ink-2); margin-bottom: 20px; }}
    .charts-2col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-bottom: 28px; }}
    .chart-wrap {{ border-top: 1px solid var(--line); padding-top: 12px; }}
    .chart-box {{ height: 220px; position: relative; margin-top: 8px; }}

    .sheet-table-wrap {{ overflow-x: auto; margin-bottom: 28px; border-top: 1px solid var(--line); }}
    table.sheet-table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    table.sheet-table th {{
      padding: 8px 10px; border-bottom: 1px solid var(--line-strong);
      font-size: 0.78rem; font-weight: 500; color: var(--ink-2);
      text-align: left; background: var(--bg-subtle); white-space: nowrap;
    }}
    table.sheet-table th.num, table.sheet-table td.num {{ text-align: right; }}
    table.sheet-table td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
    table.sheet-table tbody tr:hover {{ background: var(--bg-hover); }}

    .sheet-foot {{
      margin-top: 28px; padding-top: 14px; border-top: 1px solid var(--line);
      font-size: 0.78rem; color: var(--ink-3); display: flex; flex-wrap: wrap; gap: 14px;
    }}
    .sheet-foot a:hover {{ color: var(--ink); text-decoration: underline; }}

    /* History Summary Strip & Ledger */
    .stat-strip {{
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
      border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
      margin-bottom: 22px;
    }}
    .stat-cell {{
      padding: 12px 14px 12px 0;
      border-right: 1px solid var(--line);
      padding-left: 14px;
    }}
    .stat-cell:first-child {{ padding-left: 0; }}
    .stat-cell:last-child {{ border-right: none; }}
    .stat-k {{ font-size: 0.78rem; color: var(--ink-2); }}
    .stat-v {{ font-size: 1.2rem; font-weight: 600; margin-top: 2px; letter-spacing: -0.02em; }}
    .stat-s {{ font-size: 0.76rem; color: var(--ink-3); margin-top: 2px; }}

    .hist-controls {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
      margin-bottom: 12px;
    }}
    .hist-mobile-list {{ display: none; }}
    .eq-empty {{
      height: 120px; display: flex; align-items: center; justify-content: center;
      text-align: center; padding: 16px; color: var(--ink-2); font-size: 0.85rem;
      background: var(--bg-subtle); border: 1px solid var(--line); margin-top: 8px;
    }}

    .empty-state {{ padding: 48px 20px; text-align: center; color: var(--ink-2); font-size: 0.9rem; }}

    .toast {{
      position: fixed; bottom: 18px; right: 20px; z-index: 90;
      background: var(--inv-bg); color: var(--inv-ink);
      padding: 7px 13px; border-radius: 5px; font-size: 0.82rem; font-weight: 500;
      opacity: 0; pointer-events: none; transition: opacity 0.15s;
    }}
    .toast.show {{ opacity: 1; }}

    /* Mobile-only helpers (hidden on desktop) */
    .mobile-ctrl-bar {{ display: none; }}
    .mobile-list {{ display: none; }}
    .detail-mobile-bar {{
      display: none;
      position: sticky; top: 0; z-index: 15;
      height: 46px; padding: 0 14px;
      background: var(--bg); border-bottom: 1px solid var(--line);
      align-items: center; justify-content: space-between; gap: 10px;
    }}
    .detail-mobile-back {{
      font-size: 0.9rem; font-weight: 500; color: var(--ink);
      padding: 6px 4px; min-height: 36px; display: inline-flex; align-items: center; gap: 4px;
    }}
    .detail-mobile-sym {{ font-size: 0.92rem; font-weight: 600; }}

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
      display: flex; flex-direction: column; gap: 18px;
    }}
    #histTbody tr {{ cursor: pointer; }}
    .hist-hint {{ font-size: 0.78rem; color: var(--ink-3); margin-bottom: 8px; }}

    body.sheet-open {{ overflow: hidden; }}

    @media (max-width: 960px) {{
      .topbar {{ padding: 0 14px; }}
      .desk-bar {{ padding: 0 14px; }}
      .lev-tabs {{
        width: 100%;
        scrollbar-width: none;
        -webkit-overflow-scrolling: touch;
      }}
      .lev-tabs::-webkit-scrollbar {{ display: none; }}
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
        padding: 14px 16px calc(28px + env(safe-area-inset-bottom, 0px));
        gap: 18px;
      }}
      .charts-2col {{ grid-template-columns: 1fr; }}
    }}

    @media (max-width: 768px) {{
      /* 2-row clean native mobile header: zero clipping */
      .topbar {{
        height: auto; padding: 0;
        flex-wrap: wrap; gap: 0;
      }}
      .topbar-left {{
        display: contents;
      }}
      .wordmark {{
        order: 1; padding: 10px 0 10px 14px; font-size: 0.95rem;
      }}
      .topbar-right {{
        order: 2; padding: 8px 14px 8px 0; gap: 10px; margin-left: auto;
      }}
      .btc-readout .faint {{ display: none; }}
      #scanTimestamp {{ display: none; }}
      .nav-tabs {{
        order: 3; width: 100%; height: 40px;
        border-top: 1px solid var(--line);
        padding: 0 8px; gap: 0;
      }}
      .nav-tab {{
        flex: 1; justify-content: center; font-size: 0.86rem; padding: 0 4px;
      }}

      /* Compact mobile leverage + collapsible sizing/filter controls */
      .desk-bar {{ padding: 0; gap: 0; }}
      .lev-tabs {{ padding: 0 10px; border-bottom: 1px solid var(--line); }}
      .lev-tab {{ height: 40px; padding: 0 10px; font-size: 0.84rem; }}
      .lev-tab .sl-hint {{ display: none; }}

      .mobile-ctrl-bar {{
        width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 8px;
        padding: 8px 14px; background: var(--bg);
      }}
      .m-ctrl-btn {{
        height: 34px; padding: 0 10px; border: 1px solid var(--line-strong); border-radius: 5px;
        background: var(--bg-subtle); color: var(--ink); font-size: 0.82rem; font-weight: 500;
        display: inline-flex; align-items: center; gap: 6px;
      }}
      .m-ctrl-btn.open {{ background: var(--inv-bg); color: var(--inv-ink); border-color: var(--inv-bg); }}

      .sizing-bar {{
        display: none; width: 100%; padding: 10px 14px 12px;
        background: var(--bg-subtle); border-top: 1px solid var(--line);
        flex-direction: column; align-items: stretch; gap: 10px;
      }}
      .sizing-bar.mobile-open {{ display: flex; }}
      .sz-group {{ width: 100%; flex-wrap: wrap; justify-content: space-between; gap: 8px; }}
      .seg-inline {{ flex: 1; min-width: 0; }}
      .seg-inline button {{ flex: 1; height: 34px; padding: 0 6px; font-size: 0.82rem; white-space: nowrap; }}
      .hist-controls {{ flex-direction: column; align-items: stretch; gap: 8px; }}
      #histStatusSeg {{
        flex: none; width: 100%;
        overflow-x: auto; -webkit-overflow-scrolling: touch;
        scrollbar-width: none;
      }}
      #histStatusSeg::-webkit-scrollbar {{ display: none; }}
      #histStatusSeg button {{
        flex: 0 0 auto; height: 36px; padding: 0 13px;
        font-size: 0.84rem; white-space: nowrap;
      }}
      #histClassFilter {{ width: 100%; flex: none; height: 36px; font-size: 14px; }}
      .num-input {{ width: 76px; height: 34px; font-size: 16px; }}
      .lev-range {{ flex: 1; width: auto; height: 28px; }}

      .filter-strip {{
        display: none; padding: 10px 14px 12px;
        background: var(--bg-subtle);
      }}
      .filter-strip.mobile-open {{ display: flex; }}
      .search-input {{ flex: 1 1 100%; height: 36px; font-size: 16px; background: var(--bg); }}
      .ctrl-select {{ flex: 1 1 46%; height: 36px; font-size: 14px; }}
      .toggle-btn {{ height: 34px; padding: 0 11px; font-size: 0.82rem; }}
      .list-meta {{ width: 100%; justify-content: space-between; padding-top: 2px; }}

      /* Native 2-line mobile watchlist instead of cramped 6-col table */
      .table-scroll {{ display: none; }}
      .mobile-list {{ display: block; }}
      .m-row {{
        width: 100%; text-align: left;
        padding: 12px 14px; border-bottom: 1px solid var(--line);
        display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
        background: var(--bg);
      }}
      .m-row:active {{ background: var(--bg-hover); }}
      .m-row.selected {{ background: var(--bg-selected); box-shadow: inset 2px 0 0 var(--ink); }}
      .m-row-l {{ min-width: 0; flex: 1; }}
      .m-row-top {{ display: flex; align-items: baseline; gap: 6px; flex-wrap: wrap; }}
      .m-sym {{ font-size: 0.96rem; font-weight: 600; color: var(--ink); }}
      .m-dir {{ font-size: 0.84rem; font-weight: 600; }}
      .m-tf {{ font-size: 0.78rem; color: var(--ink-3); }}
      .m-sub {{
        margin-top: 3px; font-size: 0.8rem; color: var(--ink-2);
        display: flex; flex-wrap: wrap; gap: 4px 10px;
      }}
      .m-row-r {{ text-align: right; flex-shrink: 0; }}
      .m-pnl {{ font-size: 0.92rem; font-weight: 600; }}
      .m-sl {{ font-size: 0.78rem; margin-top: 1px; }}
      .m-status {{ font-size: 0.76rem; margin-top: 2px; font-weight: 500; }}

      /* Backtests & Polymarket sticky first column on mobile */
      .page-sheet {{ padding: 16px 14px 44px; }}
      .stat-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .stat-cell {{ padding: 10px 10px; border-right: 1px solid var(--line); border-bottom: 1px solid var(--line); }}
      .stat-cell:nth-child(even) {{ border-right: none; }}
      .stat-cell:nth-child(odd) {{ padding-left: 0; }}
      .stat-cell:nth-last-child(-n+2) {{ border-bottom: none; }}
      #histTableWrap {{ display: none; }}
      .hist-mobile-list {{ display: block; border-top: 1px solid var(--line); }}
      .sheet-table-wrap {{ -webkit-overflow-scrolling: touch; }}
      table.sheet-table th:first-child,
      table.sheet-table td:first-child {{
        position: sticky; left: 0; z-index: 2;
        background: var(--bg);
        border-right: 1px solid var(--line);
      }}
      table.sheet-table th:first-child {{ background: var(--bg-subtle); }}

      .notice {{ flex-direction: column; align-items: flex-start; gap: 8px; }}
      .toast {{ left: 14px; right: 14px; bottom: calc(14px + env(safe-area-inset-bottom, 0px)); text-align: center; }}
    }}

    @media (max-width: 480px) {{
      .nav-tab {{ font-size: 0.8rem; gap: 3px; }}
      .nav-count {{ font-size: 0.72rem; }}
      .ledger-2col {{ grid-template-columns: 1fr; }}
      .det-head {{ flex-direction: column; gap: 10px; }}
      .det-actions {{ width: 100%; }}
      .det-actions .btn-flat {{ flex: 1; justify-content: center; height: 36px; }}
      table.mini-table {{ font-size: 0.77rem; }}
      table.mini-table td, table.mini-table th {{ padding: 7px 4px; }}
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
    <div class="desk-bar">
      <div class="lev-tabs" id="levClassStrip" role="tablist" aria-label="Leverage analysis classes">
        <button class="lev-tab active" data-cls="all" type="button">All <span class="cnt tnum" id="cntClsAll">0</span></button>
        <button class="lev-tab" data-cls="swing_5x_15x" type="button">5x–15x Swing <span class="sl-hint">1h</span> <span class="cnt tnum" id="cntClsSwing">0</span></button>
        <button class="lev-tab" data-cls="sniper_20x_35x" type="button">20x–35x Sniper <span class="sl-hint">15m</span> <span class="cnt tnum" id="cntClsSniper">0</span></button>
        <button class="lev-tab" data-cls="scalp_50x" type="button">50x Scalp <span class="sl-hint">5m</span> <span class="cnt tnum" id="cntCls50">0</span></button>
        <button class="lev-tab" data-cls="ultra_100x" type="button">100x Limit <span class="sl-hint">5m</span> <span class="cnt tnum" id="cntCls100">0</span></button>
      </div>

      <div class="mobile-ctrl-bar">
        <button class="m-ctrl-btn tnum" id="mobileSizingBtn" type="button">Risk 2% ($10) / Auto</button>
        <div style="display:flex;align-items:center;gap:8px">
          <span class="faint tnum" id="mobileCount" style="font-size:.8rem">0</span>
          <button class="m-ctrl-btn" id="mobileFilterBtn" type="button">Filters</button>
        </div>
      </div>

      <div class="sizing-bar" id="sizingBar">
        <div class="sz-group">
          <span class="sz-label">Mode</span>
          <div class="seg-inline" id="sizingModeSeg">
            <button type="button" class="active" data-mode="risk">Risk % Equity</button>
            <button type="button" data-mode="margin">Margin ($)</button>
          </div>
        </div>

        <div class="sz-group">
          <span class="sz-label">Account equity ($)</span>
          <input class="num-input tnum" id="equityInput" type="number" inputmode="decimal" min="1" max="10000000" step="1" value="10" aria-label="Account equity in USD" />
        </div>

        <div class="sz-group" id="riskGroup">
          <span class="sz-label">Risk per trade (% equity)</span>
          <div class="seg-inline" id="riskPresets">
            <button type="button" data-r="1">1%</button>
            <button type="button" class="active" data-r="2">2%</button>
            <button type="button" data-r="3">3%</button>
            <button type="button" data-r="5">5%</button>
          </div>
          <input class="num-input tnum" id="riskPctInput" type="number" inputmode="decimal" min="0.1" max="50" step="0.5" value="2" aria-label="Risk per trade percent of equity" style="width:58px" />
        </div>

        <div class="sz-group" id="marginGroup" style="display:none">
          <span class="sz-label">Margin</span>
          <div class="seg-inline" id="marginPresets">
            <button type="button" data-m="2">$2</button>
            <button type="button" class="active" data-m="5">$5</button>
            <button type="button" data-m="10">$10</button>
            <button type="button" data-m="50">$50</button>
          </div>
          <input class="num-input tnum" id="marginInput" type="number" inputmode="decimal" min="1" max="1000000" step="0.5" value="5" aria-label="Margin in USD" />
        </div>

        <div class="sz-group">
          <span class="sz-label">Leverage</span>
          <div class="seg-inline" id="levPresets">
            <button type="button" class="active" data-l="0">Auto</button>
            <button type="button" data-l="5">5x</button>
            <button type="button" data-l="10">10x</button>
            <button type="button" data-l="20">20x</button>
            <button type="button" data-l="50">50x</button>
            <button type="button" data-l="100">100x</button>
          </div>
          <input class="lev-range" id="levSlider" type="range" min="0" max="100" step="1" value="0" aria-label="Leverage slider" />
          <span class="tnum" id="levReadout" style="min-width:34px;font-weight:500">Auto</span>
          <span class="tag-outline">ISOLATED only</span>
        </div>
      </div>
    </div>

    <div class="split-desk">
      <!-- Left List -->
      <div class="list-pane">
        <div class="filter-strip" id="filterStrip">
          <div class="seg-inline" id="bucketSeg">
            <button type="button" class="active" data-bucket="valid">Valid <span class="faint tnum" id="cntBucketValid">0</span></button>
            <button type="button" data-bucket="watchlist">Watchlist <span class="faint tnum" id="cntBucketWatch">0</span></button>
            <button type="button" data-bucket="no_trade">No Trade <span class="faint tnum" id="cntBucketNoTrade">0</span></button>
          </div>
          <input class="search-input" id="searchInput" type="text" placeholder="Filter pair, strategy, or pattern (/)" aria-label="Filter setups" />
          <div class="seg-inline" id="dirSeg">
            <button type="button" class="active" data-dir="all">All</button>
            <button type="button" data-dir="long">Long</button>
            <button type="button" data-dir="short">Short</button>
          </div>
          <select class="ctrl-select" id="strategyFilter" aria-label="Strategy">
            <option value="all">All strategies</option>
          </select>
          <select class="ctrl-select" id="sortSelect" aria-label="Sort by">
            <option value="confidence">Confidence</option>
            <option value="rr">Risk / Reward</option>
            <option value="ta_score">TA score</option>
            <option value="tp_usd">Net TP ($)</option>
            <option value="bt_wr">Backtest WR</option>
          </select>
          <button class="toggle-btn" id="microChip" type="button">&lt;$10 entry</button>
          <button class="toggle-btn" id="safeChip" type="button">SL &lt; Liq</button>
          <button class="toggle-btn" id="posBtChip" type="button">Pos. backtest</button>
          <button class="toggle-btn" id="confChip" type="button">2x+ conf.</button>
          <div class="list-meta tnum">
            <span id="resultsCount">0</span>
            <button class="text-link" id="clearFiltersBtn" type="button">Reset</button>
          </div>
        </div>

        <div class="table-scroll">
          <table class="desk-table">
            <thead>
              <tr>
                <th>Pair</th>
                <th>Setup</th>
                <th class="num">Entry</th>
                <th class="num">SL / TP</th>
                <th class="num">Net PnL</th>
                <th class="num">Status</th>
              </tr>
            </thead>
            <tbody id="signalsTbody"></tbody>
          </table>
        </div>
        <div class="mobile-list" id="mobileList"></div>
      </div>

      <!-- Right Pinned Inspector -->
      <aside class="detail-pane" id="detailPane" aria-label="Selected setup details">
        <div class="detail-mobile-bar">
          <button class="detail-mobile-back" id="mobileBackBtn" type="button">Back</button>
          <span class="detail-mobile-sym" id="mobileDetailSym">Setup</span>
          <button class="btn-flat btn-primary" style="height:30px;padding:0 10px" type="button" onclick="copySelectedPlan()">Copy</button>
        </div>
        <div class="detail-inner" id="detailBody">
          <div class="empty-state">Select a setup on the left to inspect levels, sizing, and technicals.</div>
        </div>
      </aside>
    </div>
  </section>

  <!-- VIEW 2: BACKTESTS -->
  <section class="view" id="view-backtest">
    <div class="page-sheet">
      <h1 class="sheet-title">Walk-forward backtests (Historical)</h1>
      <p class="sheet-sub">Historical Binance walk-forward simulation — structurally separate from the Out-of-Sample Live Paper Track Record in the History tab. Conservative assumptions: 0.08% fee modeling; worst-case SL-first intrabar conflict rule (when one candle touches both SL and TP, SL is assumed hit first); TP1 (partial 40–50%, BE after candle close) moves SL to BE starting on the next bar only after a setup-TF candle closes past TP1; time-stops (MR 1h 8h, MR 15m 4h, Scalp 5m 1.5h) exit as TIME_EXIT (excluded from full TP wins).</p>

      <div class="charts-2col">
        <div class="chart-wrap">
          <div class="sec-head"><span>Win rate and profit factor</span><span>1x baseline</span></div>
          <div class="chart-box"><canvas id="perfChart"></canvas></div>
        </div>
        <div class="chart-wrap">
          <div class="sec-head"><span>Active setups by direction</span><span>Current scan</span></div>
          <div class="chart-box"><canvas id="signalsChart"></canvas></div>
        </div>
      </div>

      <div class="sec-head"><span>Strategy scorecard</span><span>Top 40 pairs (1h), 30 (15m), 25 (5m)</span></div>
      <div class="sheet-table-wrap">
        <table class="sheet-table">
          <thead>
            <tr>
              <th>Strategy</th>
              <th>TF</th>
              <th class="num">Coins</th>
              <th class="num">Trades</th>
              <th class="num">Win rate</th>
              <th class="num">Expectancy</th>
              <th class="num">Profit factor</th>
              <th class="num">Max DD</th>
            </tr>
          </thead>
          <tbody id="btTbody"></tbody>
        </table>
      </div>

      <div class="sec-head"><span>Liquidation stress test (5x to 100x)</span><span>Isolated 5% equity per trade</span></div>
      <div class="sheet-table-wrap">
        <table class="sheet-table">
          <thead>
            <tr>
              <th>Strategy</th>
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

  <!-- VIEW 2B: LIVE SIGNAL HISTORY & $10 PAPER EQUITY -->
  <section class="view" id="view-history">
    <div class="page-sheet">
      <h1 class="sheet-title">Live signal history &amp; Out-of-Sample Track Record</h1>
      <p class="sheet-sub">Live paper journal (Valid Setup only, realistic PENDING &rarr; OPEN zone fills, CANCELLED_SL/TP_BEFORE_FILL &amp; per-TF expiry excluded from WR/PF, fee+slippage deducted on all PnL, worst-case SL-first intrabar, TP1 (partial 40–50%, BE after candle close), and MR/Scalp time-stops). Separated from historical Walk-Forward Backtests.</p>

      <div class="stat-strip tnum" id="histSummaryStrip"></div>

      <!-- Dedicated Out-of-Sample Live Paper Track Record Panel (Per Strategy & Per Leverage Class) -->
      <div id="trackRecordPanel" style="margin-bottom:24px;padding:14px 16px;border:1px solid var(--line);background:var(--bg-subtle)">
        <div class="sec-head" style="margin-bottom:10px">
          <span>Out-of-Sample Track Record (Live Paper &middot; Valid Setups Only)</span>
          <span id="trSampleBadge"></span>
        </div>
        <div class="stat-strip tnum" id="trOverallStrip" style="margin-bottom:14px;background:var(--bg)"></div>
        <div class="sec-head"><span>By Strategy (Closed / TIME_EXIT)</span><span>Net PnL after fee + slippage</span></div>
        <div class="sheet-table-wrap" style="margin-bottom:16px;background:var(--bg)">
          <table class="sheet-table">
            <thead>
              <tr>
                <th>Strategy</th>
                <th class="num">Closed (n)</th>
                <th class="num">WR %</th>
                <th class="num">PF (net)</th>
                <th class="num">Expectancy ($ / R)</th>
                <th class="num">Max DD (% / R)</th>
                <th>Outcomes (TP2 / BE / SL / TE)</th>
                <th>Sample</th>
              </tr>
            </thead>
            <tbody id="trStrategyTbody"></tbody>
          </table>
        </div>
        <div class="sec-head"><span>By Leverage Class (Closed / TIME_EXIT)</span><span>ISOLATED only</span></div>
        <div class="sheet-table-wrap" style="margin-bottom:0;background:var(--bg)">
          <table class="sheet-table">
            <thead>
              <tr>
                <th>Leverage Class</th>
                <th class="num">Closed (n)</th>
                <th class="num">WR %</th>
                <th class="num">PF (net)</th>
                <th class="num">Expectancy ($ / R)</th>
                <th class="num">Max DD (% / R)</th>
                <th>Outcomes (TP2 / BE / SL / TE)</th>
                <th>Sample</th>
              </tr>
            </thead>
            <tbody id="trClassTbody"></tbody>
          </table>
        </div>
      </div>

      <div class="chart-wrap" style="margin-bottom:24px">
        <div class="sec-head"><span>$10 micro paper equity curve</span><span id="eqCurveMeta">15% compounding margin per trade (net of fee+slippage)</span></div>
        <div class="chart-box" id="eqChartBox"><canvas id="equityChart"></canvas></div>
        <div class="eq-empty" id="eqEmptyNote" style="display:none">Live tracking is active. Signals start as PENDING until entry_range is touched and the equity curve plots once VALID_SETUP trades close at TP2, BE, SL, or TIME_EXIT.</div>
      </div>

      <div class="hist-controls">
        <div class="seg-inline" id="histStatusSeg">
          <button type="button" class="active" data-hs="all">All</button>
          <button type="button" data-hs="active">Open / Pending</button>
          <button type="button" data-hs="closed">Closed</button>
          <button type="button" data-hs="WIN">Win</button>
          <button type="button" data-hs="BE">BE</button>
          <button type="button" data-hs="TIME_EXIT">Time Exit</button>
          <button type="button" data-hs="LOSS">Loss</button>
          <button type="button" data-hs="CANCELLED">Cancelled / Exp.</button>
        </div>
        <select class="ctrl-select" id="histClassFilter" aria-label="Filter history leverage class">
          <option value="all">All leverage classes</option>
          <option value="swing_5x_15x">5x–15x Swing (1h)</option>
          <option value="sniper_20x_35x">20x–35x Sniper (15m)</option>
          <option value="scalp_50x">50x Scalp (5m)</option>
          <option value="ultra_100x">100x Limit (5m)</option>
        </select>
      </div>

      <div class="hist-hint">Select any row to inspect the full setup analysis, indicators, and outcome breakdown.</div>
      <div class="sheet-table-wrap" id="histTableWrap">
        <table class="sheet-table">
          <thead>
            <tr>
              <th>Pair</th>
              <th>Setup</th>
              <th class="num">Entry</th>
              <th class="num">Exit / Now</th>
              <th>Outcome</th>
              <th class="num">Net PnL ($)</th>
              <th class="num">ROE</th>
              <th class="num">Time (UTC)</th>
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
      <p class="sheet-sub">Binary markets where YES + NO diverges from 1.00 by at least 1.5%.</p>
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
      <button class="detail-mobile-back" id="closeHistDrawerBtn" type="button">Close</button>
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
      histClass: "all",
      search: "",
      direction: "all",
      strategy: "all",
      sortBy: "confidence",
      microOnly: false,
      safeOnly: false,
      posBtOnly: false,
      confOnly: false,
      sizingMode: "risk",
      equityUsd: 10,
      riskPct: 2,
      simMargin: 5,
      simLev: 0,
      selectedKey: null
    }};

    let visibleSignals = [];
    let visibleHistRecords = [];
    let openHistId = null;
    let chartInstances = [];
    let equityChartInstance = null;
    const livePrices = {{}};
    let liveLastUpdated = null;
    let liveFetchBusy = false;

    const CLASS_META = {{
      swing_5x_15x: {{ label: "5x–15x Swing (1h)", shortLabel: "5x–15x", maxNative: 20 }},
      sniper_20x_35x: {{ label: "20x–35x Sniper (15m)", shortLabel: "20x–35x", maxNative: 35 }},
      scalp_50x: {{ label: "50x Scalp (5m)", shortLabel: "50x", maxNative: 50 }},
      ultra_100x: {{ label: "100x Limit (5m)", shortLabel: "100x", maxNative: 100 }}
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
      if (n >= 1000) return "$" + n.toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
      if (n >= 1) return "$" + n.toFixed(4);
      if (n >= 0.01) return "$" + n.toFixed(6);
      return "$" + n.toFixed(8);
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

    function computeSim(s, overrideLev, marginUsd) {{
      const entry = Number(s.entry_price || 0);
      const sl = Number(s.stop_loss || 0);
      const tp = Number(s.take_profit || 0);
      const dir = s.direction === "short" ? "short" : "long";
      const meta = s.metadata || {{}};
      const fut = meta.futures || {{}};
      const plan = meta.trade_plan || {{}};
      const mmr = Number(fut.margin?.maintenance_pct || 0.5) / 100.0;
      const suggested = Number(fut.leverage?.suggested || 1);
      const maxSafe = Number(fut.leverage?.max_safe || 1);
      const lev = overrideLev > 0 ? overrideLev : suggested;

      const slDist = entry > 0 ? Math.abs(entry - sl) / entry : 0.03;
      const tpDist = entry > 0 ? Math.abs(tp - entry) / entry : 0.06;
      const liqPrice = dir === "long"
        ? Math.max(0, entry * (1 - 1 / lev + mmr))
        : entry * (1 + 1 / lev - mmr);
      const bufPct = sl > 0
        ? (dir === "long" ? ((sl - liqPrice) / sl) * 100 : ((liqPrice - sl) / sl) * 100)
        : 0;
      const slBeforeLiq = bufPct > 0;
      const status = !slBeforeLiq ? "rekt" : bufPct < 1.0 ? "tight" : "safe";
      const safeLev2x = Math.max(1, Math.min(100, Math.floor(1 / Math.max(2 * slDist + mmr, 1e-4))));

      const minNotional = Number(
        fut.min_notional_usd || plan.exchange_filters?.min_notional_usd ||
        (s.symbol === "BTCUSDT" ? 50 : s.symbol === "ETHUSDT" ? 20 : (s.symbol === "SOLUSDT" || s.symbol === "BNBUSDT") ? 10 : 5)
      );
      const stepSize = Number(fut.step_size || plan.exchange_filters?.step_size || 0);
      const feeRtPct = Number(fut.fee_round_trip_pct ?? plan.fee_round_trip_pct ?? 0.09);
      const slipPct = Number(meta.slippage_est_pct ?? plan.slippage_est_pct ?? 0.03);
      const costDec = (feeRtPct + slipPct) / 100.0;
      const equity = Math.max(0.01, Number(state.equityUsd || 10));
      const riskPctVal = Math.max(0.01, Number(state.riskPct || 2));

      let notional = 0;
      let rawNotional = 0;
      let qty = 0;
      let marginUsed = 0;
      let riskUsd = 0;
      let minEquityNeeded = 0;

      if (state.sizingMode === "risk") {{
        riskUsd = equity * (riskPctVal / 100.0);
        rawNotional = (slDist + costDec) > 0 ? riskUsd / (slDist + costDec) : 0;
        const rawQty = entry > 0 ? rawNotional / entry : 0;
        qty = stepSize > 0 ? floorToStep(rawQty, stepSize) : rawQty;
        notional = stepSize > 0 ? qty * entry : rawNotional;
        marginUsed = lev > 0 ? notional / lev : 0;
        minEquityNeeded = (minNotional * (slDist + costDec)) / (riskPctVal / 100.0);
      }} else {{
        marginUsed = Math.max(0.01, Number(marginUsd || state.simMargin || 5));
        rawNotional = marginUsed * lev;
        const rawQty = entry > 0 ? rawNotional / entry : 0;
        qty = stepSize > 0 ? floorToStep(rawQty, stepSize) : rawQty;
        notional = stepSize > 0 ? qty * entry : rawNotional;
        riskUsd = Math.min(marginUsed, notional * (slDist + costDec));
      }}

      const belowMinNotional = (notional < minNotional) || (stepSize > 0 && qty <= 0);
      const marginExceedsEquity = marginUsed > equity;
      const meetsMinOrder = !belowMinNotional;

      const feeUsd = notional * (feeRtPct / 100.0);
      const slipUsd = notional * (slipPct / 100.0);
      const totalCostUsd = feeUsd + slipUsd;
      const grossTpUsd = notional * tpDist;
      const grossSlUsd = slBeforeLiq ? Math.min(marginUsed, notional * slDist) : marginUsed;
      const netTpUsd = notional > 0 ? (grossTpUsd - totalCostUsd) : 0;
      const netSlUsd = marginUsed > 0 ? -Math.min(marginUsed, grossSlUsd + totalCostUsd) : 0;
      const tpRoiPct = marginUsed > 0 ? (netTpUsd / marginUsed) * 100 : 0;
      const slRiskPct = marginUsed > 0 ? (Math.abs(netSlUsd) / marginUsed) * 100 : 0;
      const eqRiskPct = equity > 0 ? (Math.abs(netSlUsd) / equity) * 100 : 0;

      const levClass = getLevClass(s);
      const clsInfo = CLASS_META[levClass] || CLASS_META.swing_5x_15x;
      const isMismatch = overrideLev > 0 && (overrideLev > clsInfo.maxNative || !slBeforeLiq);

      return {{
        lev, suggested, maxSafe, safeLev2x, liqPrice, bufPct, slBeforeLiq, status,
        notional, rawNotional, qty, stepSize, marginUsed, equity, riskPctVal, riskUsd,
        minNotional, minEquityNeeded, belowMinNotional, marginExceedsEquity, meetsMinOrder,
        feeUsd, slipUsd, totalCostUsd, feeRtPct, slipPct,
        netTpUsd, netSlUsd, tpRoiPct, slRiskPct, eqRiskPct,
        slDistPct: slDist * 100, tpDistPct: tpDist * 100,
        isolatedWarning: lev >= 20,
        levClass, clsLabel: clsInfo.label, clsShort: clsInfo.shortLabel, isMismatch
      }};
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

      const cV = document.getElementById("cntBucketValid");
      const cW = document.getElementById("cntBucketWatch");
      const cN = document.getElementById("cntBucketNoTrade");
      if (cV) cV.textContent = cryptoSignals.length;
      if (cW) cW.textContent = watchlistSignals.length;
      if (cN) cN.textContent = noTradeSignals.length;

      const activePool = getActiveBucketSignals();
      document.getElementById("cntClsAll").textContent = activePool.length;
      document.getElementById("cntClsSwing").textContent = activePool.filter(s => getLevClass(s) === "swing_5x_15x").length;
      document.getElementById("cntClsSniper").textContent = activePool.filter(s => getLevClass(s) === "sniper_20x_35x").length;
      document.getElementById("cntCls50").textContent = activePool.filter(s => getLevClass(s) === "scalp_50x").length;
      document.getElementById("cntCls100").textContent = activePool.filter(s => getLevClass(s) === "ultra_100x").length;
    }}

    function getActiveBucketSignals() {{
      if (state.bucket === "watchlist") return watchlistSignals;
      if (state.bucket === "no_trade") return noTradeSignals;
      return cryptoSignals;
    }}

    window.setBucket = function(bucket) {{
      state.bucket = bucket;
      document.querySelectorAll("#bucketSeg button").forEach(b => b.classList.toggle("active", b.dataset.bucket === bucket));
      renderTopChrome();
      renderList();
    }};

    function syncSizingBar() {{
      const isRisk = state.sizingMode === "risk";
      document.querySelectorAll("#sizingModeSeg button").forEach(b => {{
        b.classList.toggle("active", b.dataset.mode === state.sizingMode);
      }});
      const rg = document.getElementById("riskGroup");
      const mg = document.getElementById("marginGroup");
      if (rg) rg.style.display = isRisk ? "inline-flex" : "none";
      if (mg) mg.style.display = isRisk ? "none" : "inline-flex";

      const eqIn = document.getElementById("equityInput");
      if (eqIn && document.activeElement !== eqIn) eqIn.value = state.equityUsd;
      const rIn = document.getElementById("riskPctInput");
      if (rIn && document.activeElement !== rIn) rIn.value = state.riskPct;
      const mIn = document.getElementById("marginInput");
      if (mIn && document.activeElement !== mIn) mIn.value = state.simMargin;

      document.getElementById("levSlider").value = state.simLev;
      document.getElementById("levReadout").textContent = state.simLev === 0 ? "Auto" : state.simLev + "x";
      const mBtn = document.getElementById("mobileSizingBtn");
      if (mBtn) {{
        const levStr = state.simLev === 0 ? "Auto" : state.simLev + "x";
        mBtn.textContent = isRisk
          ? `Risk ${{state.riskPct}}% ($${{state.equityUsd}}) / ${{levStr}}`
          : `Margin $${{state.simMargin}} / ${{levStr}}`;
      }}

      document.querySelectorAll("#riskPresets button").forEach(b => {{
        b.classList.toggle("active", Number(b.dataset.r) === Number(state.riskPct));
      }});
      document.querySelectorAll("#marginPresets button").forEach(b => {{
        b.classList.toggle("active", Number(b.dataset.m) === Number(state.simMargin));
      }});
      document.querySelectorAll("#levPresets button").forEach(b => {{
        b.classList.toggle("active", Number(b.dataset.l) === Number(state.simLev));
      }});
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

    function renderList() {{
      const pool = getActiveBucketSignals();
      const q = state.search.trim().toLowerCase();
      let list = pool.filter(s => {{
        if (state.levClass !== "all" && getLevClass(s) !== state.levClass) return false;
        if (state.direction !== "all" && s.direction !== state.direction) return false;
        if (state.strategy !== "all" && s.strategy !== state.strategy) return false;
        if (state.microOnly && !s.metadata?.futures?.micro_plan?.eligible_under_10) return false;
        if (state.posBtOnly && !s.metadata?.positive_backtest) return false;
        if (state.confOnly && ((s.metadata?.confluence?.independent_count ?? s.metadata?.confluence?.count) || 1) < 2) return false;
        if (state.safeOnly && !computeSim(s, state.simLev, state.simMargin).slBeforeLiq) return false;
        if (q) {{
          const hay = `${{s.symbol}} ${{s.strategy}} ${{s.metadata?.timeframe || ""}} ${{(s.metadata?.reasons || []).join(" ")}} ${{s.metadata?.full_ta?.rating || ""}}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      list.sort((a, b) => {{
        if (state.sortBy === "rr") return Number(b.risk_reward || 0) - Number(a.risk_reward || 0);
        if (state.sortBy === "ta_score") {{
          return Math.abs(Number(b.metadata?.full_ta?.score ?? 50) - 50) - Math.abs(Number(a.metadata?.full_ta?.score ?? 50) - 50);
        }}
        if (state.sortBy === "tp_usd") {{
          return computeSim(b, state.simLev, state.simMargin).netTpUsd - computeSim(a, state.simLev, state.simMargin).netTpUsd;
        }}
        if (state.sortBy === "bt_wr") {{
          return Number(b.metadata?.backtest?.win_rate || 0) - Number(a.metadata?.backtest?.win_rate || 0);
        }}
        return Number(b.metadata?.confidence_score ?? b.confidence * 100) - Number(a.metadata?.confidence_score ?? a.confidence * 100);
      }});

      visibleSignals = list;
      document.getElementById("resultsCount").textContent = `${{list.length}} / ${{pool.length}}`;
      const mCount = document.getElementById("mobileCount");
      if (mCount) mCount.textContent = `${{list.length}} ${{state.bucket === "valid" ? "valid" : state.bucket === "watchlist" ? "watch" : "no-trade"}}`;
      const activeFilters = (state.search ? 1 : 0) + (state.direction !== "all" ? 1 : 0) + (state.strategy !== "all" ? 1 : 0) + (state.microOnly ? 1 : 0) + (state.safeOnly ? 1 : 0) + (state.posBtOnly ? 1 : 0) + (state.confOnly ? 1 : 0);
      const mfBtn = document.getElementById("mobileFilterBtn");
      if (mfBtn) mfBtn.textContent = activeFilters ? `Filters (${{activeFilters}})` : "Filters";
      const tbody = document.getElementById("signalsTbody");
      const mList = document.getElementById("mobileList");

      if (!list.length) {{
        const regName = DATA.market_regime?.regime || "current market";
        const noTradeMsg = (state.bucket === "valid" && pool.length === 0)
          ? `<strong>NO TRADE</strong> — 0 Valid Setups passed all v4 quality gates in ${{esc(regName)}} (need Score &ge;65, Net R:R &ge;1.5, PF &gt;1.2, sample &ge;15, safe Liq, aligned regime or confirmed reversal).<br><div style="margin-top:10px;display:inline-flex;gap:10px;flex-wrap:wrap;justify-content:center">${{watchlistSignals.length ? `<button class="btn-flat" type="button" onclick="setBucket('watchlist')">View Watchlist (${{watchlistSignals.length}})</button>` : ""}}${{noTradeSignals.length ? `<button class="btn-flat" type="button" onclick="setBucket('no_trade')">View No-Trade Log (${{noTradeSignals.length}})</button>` : ""}}</div>`
          : `No setups match these filters. <button class="text-link" type="button" onclick="resetFilters()">Reset filters</button>`;
        tbody.innerHTML = `<tr><td colspan="6" class="empty-state">${{noTradeMsg}}</td></tr>`;
        if (mList) mList.innerHTML = `<div class="empty-state">${{noTradeMsg}}</div>`;
        state.selectedKey = null;
        renderDetail();
        return;
      }}

      if (!state.selectedKey || !list.some(s => sigKey(s) === state.selectedKey)) {{
        state.selectedKey = sigKey(list[0]);
      }}

      tbody.innerHTML = list.map((s, idx) => {{
        const meta = s.metadata || {{}};
        const bt = meta.backtest || {{}};
        const tf = meta.timeframe || "1h";
        const chg = Number(meta.change_24h_pct || 0);
        const isLong = s.direction === "long";
        const isLimit = (meta.entry_type || meta.futures?.entry_type) === "limit";
        const sim = computeSim(s, state.simLev, state.simMargin);
        const base = s.symbol.replace(/(USDT|USDC)$/, "");
        const selected = sigKey(s) === state.selectedKey;

        const statusCell = sim.marginExceedsEquity
          ? `<div class="neg" style="font-weight:500">NO TRADE</div><div class="cell-sub">Margin &gt; eq</div>`
          : sim.isMismatch
          ? `<div class="neg" style="font-weight:500">Mismatch</div><div class="cell-sub">Built ${{esc(sim.clsShort)}}</div>`
          : !sim.meetsMinOrder
          ? `<div class="warn" style="font-weight:500">Min $${{sim.minNotional}}</div><div class="cell-sub">${{sim.lev}}x ($${{sim.notional.toFixed(0)}})</div>`
          : sim.status === "safe"
          ? `<div class="pos" style="font-weight:500">${{sim.lev}}x safe</div><div class="cell-sub">${{sim.eqRiskPct.toFixed(1)}}% eq / ${{Math.min(100, sim.slRiskPct).toFixed(0)}}% mrg</div>`
          : sim.status === "tight"
          ? `<div class="warn" style="font-weight:500">${{sim.lev}}x tight</div><div class="cell-sub">${{sim.eqRiskPct.toFixed(1)}}% eq / ${{Math.min(100, sim.slRiskPct).toFixed(0)}}% mrg</div>`
          : `<div class="neg" style="font-weight:500">${{sim.lev}}x liq &lt; SL</div><div class="cell-sub">Reckless</div>`;

        return `
          <tr class="${{selected ? "selected" : ""}}" onclick="selectRow(${{idx}}, true)">
            <td>
              <div class="cell-main">${{esc(base)}} <span class="faint" style="font-weight:400;font-size:.78rem">${{chg >= 0 ? "+" : ""}}${{chg.toFixed(1)}}%</span></div>
              <div class="cell-sub">${{bt.total_trades ? (Number(bt.win_rate || 0) * 100).toFixed(0) + "% WR" : "No BT"}} ${{meta.full_ta ? " TA " + meta.full_ta.score : ""}}</div>
            </td>
            <td>
              <div>
                <span class="${{isLong ? "pos" : "neg"}}" style="font-weight:600">${{isLong ? "Long" : "Short"}}</span>
                <span class="faint" style="margin-left:6px">${{esc(tf)}}</span>
                ${{isLimit ? `<span class="tag-outline">Limit</span>` : ""}}
              </div>
              <div class="cell-sub">${{esc(fmtStrat(s.strategy))}}</div>
            </td>
            <td class="num tnum">
              <div style="font-weight:500">${{fmtPrice(s.entry_price)}}</div>
              <div class="cell-sub">R:R ${{Number(s.risk_reward || 0).toFixed(1)}}:1</div>
            </td>
            <td class="num tnum">
              <div class="neg">-${{sim.slDistPct.toFixed(2)}}%</div>
              <div class="pos" style="font-size:.78rem">+${{sim.tpDistPct.toFixed(2)}}%</div>
            </td>
            <td class="num tnum">
              <div class="pos" style="font-weight:500">${{sim.netTpUsd >= 0 ? "+" : ""}}$${{sim.netTpUsd.toFixed(2)}}</div>
              <div class="neg" style="font-size:.78rem">-$${{Math.abs(sim.netSlUsd).toFixed(2)}}</div>
            </td>
            <td class="num tnum">${{statusCell}}</td>
          </tr>
        `;
      }}).join("");

      if (mList) {{
        mList.innerHTML = list.map((s, idx) => {{
          const meta = s.metadata || {{}};
          const tf = meta.timeframe || "1h";
          const chg = Number(meta.change_24h_pct || 0);
          const isLong = s.direction === "long";
          const isLimit = (meta.entry_type || meta.futures?.entry_type) === "limit";
          const sim = computeSim(s, state.simLev, state.simMargin);
          const base = s.symbol.replace(/(USDT|USDC)$/, "");
          const selected = sigKey(s) === state.selectedKey;
          const stText = sim.isMismatch
            ? `<span class="neg">Mismatch (${{esc(sim.clsShort)}})</span>`
            : !sim.meetsMinOrder
            ? `<span class="warn">Min $${{sim.minNotional}}</span>`
            : sim.status === "safe"
            ? `<span class="pos">${{sim.lev}}x safe</span>`
            : sim.status === "tight"
            ? `<span class="warn">${{sim.lev}}x tight</span>`
            : `<span class="neg">${{sim.lev}}x liq &lt; SL</span>`;
          return `
            <button type="button" class="m-row ${{selected ? "selected" : ""}}" onclick="selectRow(${{idx}}, true)">
              <div class="m-row-l">
                <div class="m-row-top">
                  <span class="m-sym">${{esc(base)}}</span>
                  <span class="m-dir ${{isLong ? "pos" : "neg"}}">${{isLong ? "Long" : "Short"}}</span>
                  <span class="m-tf">${{esc(tf)}}</span>
                  ${{isLimit ? `<span class="tag-outline">Limit</span>` : ""}}
                  <span class="m-tf tnum">${{chg >= 0 ? "+" : ""}}${{chg.toFixed(1)}}%</span>
                </div>
                <div class="m-sub tnum">
                  <span>${{esc(fmtStrat(s.strategy))}}</span>
                  <span>Entry ${{fmtPrice(s.entry_price)}}</span>
                  <span>SL -${{sim.slDistPct.toFixed(2)}}%</span>
                </div>
              </div>
              <div class="m-row-r tnum">
                <div class="m-pnl pos">${{sim.netTpUsd >= 0 ? "+" : ""}}$${{sim.netTpUsd.toFixed(2)}}</div>
                <div class="m-sl neg">-$${{Math.abs(sim.netSlUsd).toFixed(2)}}</div>
                <div class="m-status">${{stText}}</div>
              </div>
            </button>
          `;
        }}).join("");
      }}

      renderDetail();
    }}

    function renderTrackHtml(s, sim) {{
      const entry = Number(s.entry_price || 0);
      const sl = Number(s.stop_loss || 0);
      const tp = Number(s.take_profit || 0);
      const liq = Number(sim.liqPrice || 0);

      const pts = [entry, sl, tp, liq].filter(x => x > 0);
      const minP = Math.min(...pts);
      const maxP = Math.max(...pts);
      const span = Math.max(maxP - minP, entry * 0.004);
      const padMin = minP - span * 0.08;
      const padSpan = span * 1.16;
      const pos = p => Math.max(4, Math.min(96, ((p - padMin) / padSpan) * 100));

      const pE = pos(entry), pS = pos(sl), pT = pos(tp), pL = pos(liq);
      return `
        <div class="track-wrap tnum">
          <div class="track-rail"></div>
          <div class="track-risk" style="left:${{Math.min(pE, pS)}}%;width:${{Math.abs(pE - pS)}}%"></div>
          <div class="track-reward" style="left:${{Math.min(pE, pT)}}%;width:${{Math.abs(pE - pT)}}%"></div>
          <div class="track-mark" style="left:${{pL}}%"><div class="track-lbl top ${{sim.slBeforeLiq ? "warn" : "neg"}}">Est. Liq (Iso)</div><div class="track-tick" style="background:${{sim.slBeforeLiq ? "var(--warn)" : "var(--neg)"}}"></div></div>
          <div class="track-mark" style="left:${{pS}}%"><div class="track-tick" style="background:var(--neg)"></div><div class="track-lbl bot neg">SL</div></div>
          <div class="track-mark" style="left:${{pE}}%"><div class="track-lbl top">Entry</div><div class="track-tick"></div></div>
          <div class="track-mark" style="left:${{pT}}%"><div class="track-tick" style="background:var(--pos)"></div><div class="track-lbl bot pos">TP</div></div>
        </div>
      `;
    }}

    function renderDetail() {{
      const box = document.getElementById("detailBody");
      const s = visibleSignals.find(r => sigKey(r) === state.selectedKey);
      const mSym = document.getElementById("mobileDetailSym");
      if (!s) {{
        if (mSym) mSym.textContent = "Setup";
        box.innerHTML = `<div class="empty-state">Select a setup on the left to inspect levels, sizing, and technicals.</div>`;
        return;
      }}
      if (mSym) mSym.textContent = s.symbol;

      const meta = s.metadata || {{}};
      const fut = meta.futures || {{}};
      const bt = meta.backtest || {{}};
      const mtf = meta.mtf || {{}};
      const fta = meta.full_ta || null;
      const mp = fut.micro_plan || null;
      const tf = meta.timeframe || "1h";
      const isLong = s.direction === "long";
      const isLimit = (meta.entry_type || fut.entry_type) === "limit";
      const nowP = Number(livePrices[s.symbol] || meta.current_market_price || 0);
      const limitDist = nowP > 0 && Number(s.entry_price || 0) > 0
        ? Math.abs(Number(s.entry_price) - nowP) / nowP * 100
        : Number(meta.limit_distance_pct || 0);
      const sim = computeSim(s, state.simLev, state.simMargin);

      const entry = Number(s.entry_price || 0);
      const sl = Number(s.stop_loss || 0);
      const bePrice = isLong ? entry + Math.abs(entry - sl) * 0.95 : entry - Math.abs(entry - sl) * 0.95;
      const liveMovePct = nowP > 0 && entry > 0 ? ((isLong ? (nowP - entry) : (entry - nowP)) / entry) * 100 : null;
      const tvUrl = `https://www.tradingview.com/chart/?symbol=BINANCE:${{encodeURIComponent(s.symbol)}}&interval=${{tf === "5m" ? "5" : tf === "15m" ? "15" : "60"}}`;

      const targetTab = sim.lev >= 75 ? "ultra_100x" : sim.lev >= 40 ? "scalp_50x" : "sniper_20x_35x";
      const targetTabLabel = targetTab === "ultra_100x" ? "100x Limit" : targetTab === "scalp_50x" ? "50x Scalp" : "20x–35x Sniper";

      const notices = [];
      const setupStatus = meta.setup_status || "VALID_SETUP";
      const failedGates = meta.failed_gates || [];
      const plan = meta.trade_plan || null;
      const cb = meta.confidence_breakdown || null;
      const confScore = meta.confidence_score != null ? Number(meta.confidence_score) : Math.round(Number(s.confidence || 0) * 100);
      const confGrade = meta.confidence_grade || (confScore >= 80 ? "A" : confScore >= 65 ? "B" : confScore >= 50 ? "C" : "D");

      if (setupStatus === "NO_TRADE") {{
        const reqs = failedGates.map(g => `${{g.detail}}`).join(" · ");
        notices.push(`<div class="notice danger"><span><strong>NO TRADE</strong> (${{confScore}}/100 · Grade ${{esc(confGrade)}}): ${{esc(reqs || "Insufficient statistical edge")}}</span></div>`);
      }} else if (setupStatus === "WATCHLIST") {{
        const reqs = failedGates.map(g => `${{g.detail}}`).join(" · ");
        notices.push(`<div class="notice caution"><span><strong>WATCHLIST ONLY</strong> (${{confScore}}/100 · Grade ${{esc(confGrade)}}): ${{esc(reqs || "Waiting for remaining gate confirmation")}}</span></div>`);
      }}
      if (sim.isolatedWarning) {{
        notices.push(`<div class="notice danger"><span><strong>ISOLATED only (${{sim.lev}}x):</strong> Cross margin dapat menggerus seluruh saldo akun; estimasi Liq di sini mengasumsikan ISOLATED.</span></div>`);
      }}
      if (sim.marginExceedsEquity) {{
        notices.push(`<div class="notice danger"><span><strong>NO TRADE:</strong> Margin dibutuhkan ($${{sim.marginUsed.toFixed(2)}}) melebihi Account equity ($${{sim.equity.toFixed(2)}}).</span></div>`);
      }}
      if (sim.isMismatch) {{
        notices.push(`<div class="notice danger"><span>This setup was analyzed for <strong>${{esc(sim.clsLabel)}}</strong> (SL ${{sim.slDistPct.toFixed(2)}}%). Do not trade it at ${{sim.lev}}x.</span><button class="btn-flat" type="button" onclick="selectLevClass('${{targetTab}}')">Open ${{targetTabLabel}}</button></div>`);
      }}
      if (isLimit) {{
        notices.push(`<div class="notice"><span>Place a <strong>Limit ${{isLong ? "buy" : "sell"}}</strong> at ${{fmtPrice(entry)}}${{nowP ? ` (market ${{fmtPrice(nowP)}}, ${{limitDist.toFixed(2)}}% away)` : ""}}</span></div>`);
      }}
      if (!sim.meetsMinOrder) {{
        if (state.sizingMode === "risk") {{
          notices.push(`<div class="notice caution"><span><strong>WATCHLIST / NO_TRADE live:</strong> size di bawah min notional untuk risk ${{sim.riskPctVal}}% equity ini (notional $${{sim.notional.toFixed(2)}} &lt; minNot $${{sim.minNotional}}; butuh min notional $${{sim.minNotional}} atau equity &ge; $${{sim.minEquityNeeded.toFixed(2)}}). Size/leverage tidak dinaikkan otomatis.</span></div>`);
        }} else {{
          notices.push(`<div class="notice caution"><span>Order size $${{sim.notional.toFixed(1)}} is below exchange minimum $${{sim.minNotional}}.</span>${{mp ? `<button class="btn-flat" type="button" onclick="applyMicroPlan()">Use $${{mp.recommended_margin_usd}} @ ${{mp.recommended_leverage}}x</button>` : ""}}</div>`);
        }}
      }} else if (!sim.slBeforeLiq && !sim.isMismatch) {{
        notices.push(`<div class="notice danger"><span>Est. Liq (Isolated) at ${{fmtPrice(sim.liqPrice)}} occurs before stop loss.</span></div>`);
      }}

      const tierRows = [5, 10, 20, 50, 100].map(lv => {{
        const ts = computeSim(s, lv, state.simMargin);
        const st = ts.marginExceedsEquity
          ? `<span class="neg">Margin &gt; eq</span>`
          : !ts.meetsMinOrder
          ? `<span class="warn">&lt;$${{ts.minNotional}}</span>`
          : ts.status === "safe" ? `<span class="pos">Safe</span>`
          : ts.status === "tight" ? `<span class="warn">Tight</span>`
          : `<span class="neg">Liq &lt; SL</span>`;
        return `
          <tr class="${{sim.lev === lv ? "active-tier" : ""}}" onclick="setMarginAndLev(state.simMargin, ${{lv}})">
            <td>${{lv}}x${{lv >= 20 ? ` <span class="neg" title="ISOLATED only">!</span>` : ""}}</td>
            <td>${{fmtPrice(ts.liqPrice)}}</td>
            <td class="pos">+$${{ts.netTpUsd.toFixed(2)}}</td>
            <td class="neg">-$${{Math.abs(ts.netSlUsd).toFixed(2)}} (${{Math.min(100, ts.slRiskPct).toFixed(0)}}% mrg / ${{ts.eqRiskPct.toFixed(1)}}% eq)</td>
            <td>${{st}}</td>
          </tr>
        `;
      }}).join("");

      let taHtml = "";
      if (fta && fta.indicators) {{
        const ind = fta.indicators || {{}};
        const vp = fta.volume_profile || {{}};
        const fib = fta.fibonacci || {{}};
        const st = fta.structure || {{}};
        const cats = fta.category_scores || {{}};
        taHtml = `
          <div>
            <div class="sec-head">
              <span>Technical analysis</span>
              <span class="tnum">${{esc(fta.rating)}} (${{fta.score}}/100)</span>
            </div>
            <div class="ledger-2col tnum">
              <div class="ledger-row"><span class="k">Trend / Struct</span><span class="v">${{cats.trend ?? "—"}} / ${{cats.structure ?? "—"}}</span></div>
              <div class="ledger-row"><span class="k">Mom / Vol</span><span class="v">${{cats.momentum ?? "—"}} / ${{cats.volume ?? "—"}}</span></div>
              <div class="ledger-row"><span class="k">Supertrend</span><span class="v ${{ind.supertrend === "bull" ? "pos" : "neg"}}">${{esc(ind.supertrend)}}</span></div>
              <div class="ledger-row"><span class="k">Ichimoku</span><span class="v">${{esc(String(ind.ichimoku || "").replace(/_/g, " "))}}</span></div>
              <div class="ledger-row"><span class="k">RSI 14 / MFI</span><span class="v">${{ind.rsi_14}} / ${{ind.mfi_14}}</span></div>
              <div class="ledger-row"><span class="k">ADX / CCI</span><span class="v">${{ind.adx_14}} / ${{ind.cci_14}}</span></div>
              <div class="ledger-row"><span class="k">PSAR / OBV</span><span class="v">${{esc(ind.psar)}} / ${{esc(ind.obv_bias)}}</span></div>
              <div class="ledger-row"><span class="k">KDJ</span><span class="v">${{esc(ind.kdj)}}</span></div>
              <div class="ledger-row"><span class="k">VP POC</span><span class="v">${{fmtPrice(vp.poc)}}</span></div>
              <div class="ledger-row"><span class="k">Fib 0.618</span><span class="v">${{fmtPrice(fib.fib_618)}}</span></div>
              <div class="ledger-row"><span class="k">Support</span><span class="v">${{fmtPrice(st.nearest_support)}}</span></div>
              <div class="ledger-row"><span class="k">Resistance</span><span class="v">${{fmtPrice(st.nearest_resistance)}}</span></div>
              <div class="ledger-row"><span class="k">Structure</span><span class="v">${{esc(st.structure || "—")}}</span></div>
              <div class="ledger-row"><span class="k">Signal</span><span class="v">${{esc((st.wyckoff !== "none" ? st.wyckoff : st.bos !== "none" ? st.bos : st.divergence !== "none" ? st.divergence : st.candle_pattern || "—").replace(/_/g, " "))}}</span></div>
            </div>
          </div>
        `;
      }}

      const fundRate = Number(fut.funding?.rate_8h_pct || 0);
      const fundLive = String(fut.funding?.source || "").startsWith("live:");
      const reasons = (meta.reasons || []).map(r => `<li>${{esc(r)}}</li>`).join("");

      let evidenceHtml = "";
      if (cb && cb.pillars) {{
        const p = cb.pillars;
        const penHtml = (cb.penalties || []).length
          ? `<ul class="reason-list">${{cb.penalties.map(x => `<li class="neg">${{esc(x.reason)}} (${{x.points}} pts)</li>`).join("")}}</ul>`
          : "";
        const capHtml = cb.applied_cap
          ? `<div class="cell-sub warn" style="margin-top:6px">Cap applied: max ${{cb.applied_cap.cap}}/100 (${{esc(cb.applied_cap.reason)}})</div>`
          : "";
        evidenceHtml = `
          <div>
            <div class="sec-head">
              <span>Evidence calibration (${{confScore}}/100 · Grade ${{esc(confGrade)}})</span>
              <span class="tnum">Raw ${{cb.raw_subtotal}} / Penalty ${{cb.total_penalty}}</span>
            </div>
            <div class="ledger-2col tnum">
              <div class="ledger-row"><span class="k">Regime / MTF</span><span class="v">${{p.regime_mtf?.score ?? 0}} / ${{p.regime_mtf?.max ?? 24}}</span></div>
              <div class="ledger-row"><span class="k">Backtest edge</span><span class="v">${{p.backtest_edge?.score ?? 0}} / ${{p.backtest_edge?.max ?? 24}}</span></div>
              <div class="ledger-row"><span class="k">Net R:R</span><span class="v">${{p.risk_reward?.score ?? 0}} / ${{p.risk_reward?.max ?? 16}}</span></div>
              <div class="ledger-row"><span class="k">Liq safety</span><span class="v">${{p.liquidation_safety?.score ?? 0}} / ${{p.liquidation_safety?.max ?? 14}}</span></div>
              <div class="ledger-row"><span class="k">Microstructure</span><span class="v">${{p.microstructure?.score ?? 0}} / ${{p.microstructure?.max ?? 12}}</span></div>
              <div class="ledger-row"><span class="k">Flow &amp; Struct</span><span class="v">${{p.structure_flow?.score ?? 0}} / ${{p.structure_flow?.max ?? 10}}</span></div>
            </div>
            ${{penHtml}}
            ${{capHtml}}
          </div>
        `;
      }}

      let marginTableHtml = "";
      if (plan && Array.isArray(plan.margin_sizing) && plan.margin_sizing.length) {{
        const mRows = plan.margin_sizing.map(row => `
          <tr class="${{Number(state.simMargin) === Number(row.margin_usd) ? "active-tier" : ""}}" onclick="setMarginAndLev(${{row.margin_usd}}, ${{row.leverage}})">
            <td>$${{row.margin_usd}}</td>
            <td>$${{row.notional_usd.toFixed(0)}}</td>
            <td class="pos">+$${{row.net_tp1_usd.toFixed(2)}} / +$${{row.net_tp2_usd.toFixed(2)}}</td>
            <td class="neg">-$${{Math.abs(row.net_sl_usd).toFixed(2)}}</td>
            <td>${{row.meets_min_notional ? `<span class="pos">OK</span>` : `<span class="warn">&lt;$${{row.min_notional_usd}}</span>`}}</td>
          </tr>
        `).join("");
        marginTableHtml = `
          <div>
            <div class="sec-head">
              <span>Executable sizing ($2 / $5 / $10 / $50)</span>
              <span class="tnum">${{plan.safe_leverage}}x · cost ${{plan.total_cost_pct}}% (fee+slip)</span>
            </div>
            <table class="mini-table tnum">
              <thead><tr><th>Margin</th><th>Size</th><th>Net TP1 / TP2</th><th>Net SL</th><th>Min</th></tr></thead>
              <tbody>${{mRows}}</tbody>
            </table>
          </div>
        `;
      }}

      const cancelHtml = plan && Array.isArray(plan.cancel_conditions) && plan.cancel_conditions.length
        ? `<div><div class="sec-head"><span>Cancel &amp; invalidation rules</span><span>Strict discipline</span></div><ul class="reason-list">${{plan.cancel_conditions.map(c => `<li>${{esc(c)}}</li>`).join("")}}</ul></div>`
        : "";

      const statusBadge = setupStatus === "VALID_SETUP"
        ? `<span class="tag-outline pos" style="border-color:var(--pos)">VALID</span>`
        : setupStatus === "WATCHLIST"
        ? `<span class="tag-outline warn" style="border-color:var(--warn)">WATCHLIST</span>`
        : `<span class="tag-outline tag-warn">NO TRADE</span>`;

      box.innerHTML = `
        <div class="det-head">
          <div>
            <div class="det-sym">${{esc(s.symbol)}} ${{statusBadge}}</div>
            <div class="det-sub">
              <span class="${{isLong ? "pos" : "neg"}}" style="font-weight:600">${{isLong ? "Long" : "Short"}}</span>
              <span>${{esc(fmtStrat(s.strategy))}}</span>
              <span>${{esc(tf)}}</span>
              <span class="tnum">${{confScore}}/100 (${{esc(confGrade)}})</span>
            </div>
          </div>
          <div class="det-actions">
            <a class="btn-flat" href="${{tvUrl}}" target="_blank" rel="noopener">Chart</a>
            <button class="btn-flat btn-primary" type="button" onclick="copySelectedPlan()">Copy plan</button>
          </div>
        </div>

        ${{notices.join("")}}

        <div>
          <div class="sec-head">
            <span>Executable trade plan</span>
            <span class="tnum">Net R:R ${{Number(plan?.net_rr ?? s.risk_reward ?? 0).toFixed(2)}}:1 (gross ${{Number(plan?.gross_rr ?? s.risk_reward ?? 0).toFixed(2)}}:1)</span>
          </div>
          ${{renderTrackHtml(s, sim)}}
          <div class="ledger tnum">
            ${{nowP > 0 ? `<div class="ledger-row"><span class="k">Live market price</span><span class="v">${{fmtPrice(nowP)}}${{liveMovePct !== null && !isLimit ? ` <span class="${{liveMovePct >= 0 ? "pos" : "neg"}}">(${{liveMovePct >= 0 ? "+" : ""}}${{liveMovePct.toFixed(2)}}%)</span>` : ""}}</span></div>` : ""}}
            <div class="ledger-row"><span class="k">${{isLimit ? "Limit entry" : "Entry price"}}</span><span class="v">${{fmtPrice(entry)}}${{plan?.entry_range ? ` <span class="faint">(${{fmtPrice(plan.entry_range[0])}}–${{fmtPrice(plan.entry_range[1])}})</span>` : ""}}</span></div>
            <div class="ledger-row"><span class="k">Stop loss (Invalidation)</span><span class="v neg">${{fmtPrice(sl)}} (-${{sim.slDistPct.toFixed(2)}}%)</span></div>
            <div class="ledger-row"><span class="k">TP1 (partial 40–50%, BE after candle close)</span><span class="v warn">${{fmtPrice(plan?.tp1 || bePrice)}} (+${{Number(plan?.tp1_pct ?? (sim.slDistPct * 0.95)).toFixed(2)}}%)</span></div>
            <div class="ledger-row"><span class="k">TP2 (Full target)</span><span class="v pos">${{fmtPrice(s.take_profit)}} (+${{sim.tpDistPct.toFixed(2)}}%)</span></div>
            <div class="ledger-row"><span class="k">Est. fee + slippage</span><span class="v">${{Number(plan?.fee_round_trip_pct ?? sim.feeRtPct).toFixed(2)}}% + ${{Number(plan?.slippage_est_pct ?? 0.03).toFixed(2)}}% (spread ${{Number(plan?.spread_pct ?? meta.spread_pct ?? 0).toFixed(3)}}%)</span></div>
          </div>
        </div>

        ${{evidenceHtml}}
        ${{marginTableHtml}}

        <div>
          <div class="sec-head">
            <span>Position sizing (${{state.sizingMode === "risk" ? `Risk ${{sim.riskPctVal}}% of $${{sim.equity}}` : `Margin $${{sim.marginUsed.toFixed(2)}}`}}) <span class="tag-outline">ISOLATED only</span></span>
            <span class="tnum">${{sim.lev}}x · Safe lev (2× SL): ${{sim.safeLev2x}}x</span>
          </div>
          <div class="ledger tnum">
            <div class="ledger-row"><span class="k">Notional / Qty (stepSize ${{sim.stepSize || "auto"}})</span><span class="v">$${{sim.notional.toFixed(2)}} / ${{sim.qty > 0 ? sim.qty.toFixed(sim.qty < 1 ? 6 : 3) : "0"}} (min $${{sim.minNotional}})</span></div>
            <div class="ledger-row"><span class="k">Margin required / est. cost</span><span class="v">$${{sim.marginUsed.toFixed(2)}} / $${{sim.totalCostUsd.toFixed(4)}} (${{(sim.feeRtPct + sim.slipPct).toFixed(2)}}%)</span></div>
            <div class="ledger-row"><span class="k">Est. Liq (Isolated)</span><span class="v ${{sim.slBeforeLiq ? "" : "neg"}}">${{fmtPrice(sim.liqPrice)}} (${{sim.bufPct >= 0 ? "+" : ""}}${{sim.bufPct.toFixed(1)}}% past SL)</span></div>
            <div class="ledger-row"><span class="k">Risk % margin / Risk % account equity</span><span class="v neg">${{Math.min(100, sim.slRiskPct).toFixed(1)}}% margin &middot; ${{sim.eqRiskPct.toFixed(2)}}% account equity</span></div>
            <div class="ledger-row"><span class="k">Net profit at TP2</span><span class="v pos">${{sim.netTpUsd >= 0 ? "+" : ""}}$${{sim.netTpUsd.toFixed(2)}} (+${{sim.tpRoiPct.toFixed(0)}}% ROI)</span></div>
            <div class="ledger-row"><span class="k">Net loss at SL</span><span class="v neg">-$${{Math.abs(sim.netSlUsd).toFixed(2)}}</span></div>
          </div>
        </div>

        <div>
          <div class="sec-head">
            <span>Leverage comparison <span class="tag-outline">ISOLATED only</span></span>
            <span>Risk % margin vs Risk % account equity</span>
          </div>
          <table class="mini-table tnum">
            <thead><tr><th>Lev</th><th>Est. Liq (Isolated)</th><th>Net TP</th><th>Net SL (Mrg / Eq %)</th><th>Check</th></tr></thead>
            <tbody>${{tierRows}}</tbody>
          </table>
        </div>

        ${{taHtml}}

        <div>
          <div class="sec-head"><span>Market context</span><span>Perpetuals and history</span></div>
          <div class="ledger-2col tnum">
            <div class="ledger-row"><span class="k">Funding 8h</span><span class="v">${{fundRate >= 0 ? "+" : ""}}${{fundRate.toFixed(4)}}%${{fundLive ? " live" : ""}}</span></div>
            <div class="ledger-row"><span class="k">Open interest</span><span class="v">${{fmtUsd(fut.open_interest_usd)}}</span></div>
            ${{meta.taker_buy_ratio != null ? `<div class="ledger-row"><span class="k">Taker buy flow</span><span class="v ${{Number(meta.taker_buy_ratio) >= 0.52 ? "pos" : Number(meta.taker_buy_ratio) <= 0.48 ? "neg" : ""}}">${{(Number(meta.taker_buy_ratio) * 100).toFixed(1)}}%</span></div><div class="ledger-row"><span class="k">24h volume</span><span class="v">${{fmtUsd(meta.volume_24h_usd)}}</span></div>` : ""}}
            <div class="ledger-row"><span class="k">4h / 1d trend</span><span class="v">${{esc(mtf.tf_4h || "—")}} / ${{esc(mtf.tf_1d || "—")}}</span></div>
            <div class="ledger-row"><span class="k">Backtest</span><span class="v">${{bt.total_trades ? (Number(bt.win_rate || 0) * 100).toFixed(1) + "% (" + bt.total_trades + ")" : "—"}}</span></div>
          </div>
          ${{reasons ? `<ul class="reason-list">${{reasons}}</ul>` : ""}}
        </div>

        ${{cancelHtml}}
      `;
    }}

    window.selectRow = function(idx, openMobile) {{
      const s = visibleSignals[idx];
      if (!s) return;
      state.selectedKey = sigKey(s);
      document.querySelectorAll("#signalsTbody tr").forEach((tr, i) => tr.classList.toggle("selected", i === idx));
      document.querySelectorAll("#mobileList .m-row").forEach((el, i) => el.classList.toggle("selected", i === idx));
      renderDetail();
      if (openMobile && window.innerWidth <= 960) {{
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
      syncSizingBar();
      renderList();
    }};

    window.setMarginAndLev = function(margin, lev) {{
      state.simMargin = Math.max(1, Math.min(1000000, Number(margin) || 5));
      state.simLev = Math.max(0, Math.min(100, Number(lev) || 0));
      syncSizingBar();
      renderList();
    }};

    window.selectLevClass = function(cls) {{
      state.levClass = cls;
      document.querySelectorAll("#levClassStrip .lev-tab").forEach(t => t.classList.toggle("active", t.dataset.cls === cls));
      if (cls === "ultra_100x") state.simLev = 100;
      else if (cls === "scalp_50x") state.simLev = 50;
      else if (cls === "sniper_20x_35x") state.simLev = 25;
      else state.simLev = 0;
      syncSizingBar();
      renderList();
      closeMobileSheet();
    }};

    window.applyMicroPlan = function() {{
      const s = visibleSignals.find(r => sigKey(r) === state.selectedKey);
      const mp = s?.metadata?.futures?.micro_plan;
      if (!mp) return;
      state.sizingMode = "margin";
      setMarginAndLev(mp.recommended_margin_usd, mp.recommended_leverage);
      toast(`Applied $${{mp.recommended_margin_usd}} at ${{mp.recommended_leverage}}x`);
    }};

    window.copySelectedPlan = function() {{
      const s = visibleSignals.find(r => sigKey(r) === state.selectedKey);
      if (!s) return;
      const sim = computeSim(s, state.simLev, state.simMargin);
      const isLimit = (s.metadata?.entry_type || s.metadata?.futures?.entry_type) === "limit";
      const txt = `${{s.direction.toUpperCase()}} ${{s.symbol}} (${{isLimit ? "LIMIT" : "MARKET"}} ${{s.strategy}}) | Entry ${{fmtPrice(s.entry_price)}} | SL ${{fmtPrice(s.stop_loss)}} | TP ${{fmtPrice(s.take_profit)}} | $${{state.simMargin}} @ ${{sim.lev}}x (Liq ${{fmtPrice(sim.liqPrice)}})`;
      navigator.clipboard?.writeText(txt).then(() => toast("Copied trade plan"));
    }};

    window.resetFilters = function() {{
      state.levClass = "all";
      state.simLev = 0;
      state.search = "";
      state.direction = "all";
      state.strategy = "all";
      state.microOnly = false;
      state.safeOnly = false;
      state.posBtOnly = false;
      state.confOnly = false;
      document.querySelectorAll("#levClassStrip .lev-tab").forEach(t => t.classList.toggle("active", t.dataset.cls === "all"));
      document.getElementById("searchInput").value = "";
      document.getElementById("strategyFilter").value = "all";
      document.querySelectorAll("#dirSeg button").forEach(b => b.classList.toggle("active", b.dataset.dir === "all"));
      ["microChip", "safeChip", "posBtChip", "confChip"].forEach(id => document.getElementById(id).classList.remove("active"));
      syncSizingBar();
      renderList();
      closeMobileSheet();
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
        : `<tr><td colspan="8" class="empty-state">No backtest results yet.</td></tr>`;

      function cellLev(obj) {{
        if (!obj) return `<span class="faint">—</span>`;
        const ret = Number(obj.avg_ret_pct || 0);
        const liqs = Number(obj.total_liqs || 0);
        const pct = (Number(obj.liq_rate || 0) * 100).toFixed(1);
        return `<div class="${{ret >= 0 ? "pos" : "neg"}}">${{ret >= 0 ? "+" : ""}}${{ret.toFixed(1)}}%</div><div style="font-size:.75rem;color:${{liqs > 0 ? "var(--neg)" : "var(--ink-3)"}}">${{liqs}} liq (${{pct}}%)</div>`;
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
        : `<tr><td colspan="8" class="empty-state">No leveraged backtest data yet.</td></tr>`;
    }}

    function renderHistory() {{
      const s = histData.summary || {{}};
      const startBal = Number(s.start_balance_usd ?? 10);
      const curBal = Number(s.current_balance_usd ?? startBal);
      const retPct = Number(s.total_return_pct ?? 0);
      const closed = Number(s.total_closed ?? 0);
      const wins = Number(s.wins ?? 0);
      const bes = Number(s.breakevens ?? 0);
      const timeExits = Number(s.time_exits ?? 0);
      const losses = Number(s.losses ?? 0) + Number(s.liquidations ?? 0);
      const openN = Number(s.open_count ?? 0);
      const pendN = Number(s.pending_count ?? 0);
      const wr = Number(s.win_rate_pct ?? 0);
      const nonLoss = Number(s.non_loss_rate_pct ?? 0);
      const maxDd = Number(s.max_drawdown_pct ?? 0);
      const maxDdR = Number(s.max_drawdown_r ?? 0);

      document.getElementById("histSummaryStrip").innerHTML = `
        <div class="stat-cell">
          <div class="stat-k">Paper balance ($10 start)</div>
          <div class="stat-v ${{curBal >= startBal ? "pos" : "neg"}}">$${{curBal.toFixed(2)}}</div>
          <div class="stat-s">${{retPct >= 0 ? "+" : ""}}${{retPct.toFixed(1)}}% net (${{Number(s.margin_fraction_pct ?? 15).toFixed(0)}}% compounding)</div>
        </div>
        <div class="stat-cell">
          <div class="stat-k">Forward win rate (excl. TIME_EXIT)</div>
          <div class="stat-v">${{closed ? wr.toFixed(1) + "%" : "—"}}</div>
          <div class="stat-s">${{closed ? nonLoss.toFixed(1) + "% non-loss (Win+BE)" : "Waiting for first close"}}</div>
        </div>
        <div class="stat-cell">
          <div class="stat-k">Graded outcomes</div>
          <div class="stat-v">${{wins}}W / ${{bes}}BE / ${{timeExits}}TE / ${{losses}}L</div>
          <div class="stat-s">${{openN}} open, ${{pendN}} pending</div>
        </div>
        <div class="stat-cell">
          <div class="stat-k">Max drawdown</div>
          <div class="stat-v ${{maxDd > 0 ? "neg" : ""}}">-${{maxDd.toFixed(1)}}% (${{maxDdR.toFixed(2)}}R)</div>
          <div class="stat-s">${{histRecords.length}} total logged</div>
        </div>
      `;

      // Out-of-Sample Live Paper Track Record panel (strictly CLOSED / TIME_EXIT VALID_SETUP trades)
      const tr = s.track_record || {{ overall: {{ n: closed, win_rate_pct: wr, profit_factor: Number(s.profit_factor || 0), expectancy_usd: Number(s.expectancy_usd || 0), expectancy_r: Number(s.expectancy_r || 0), max_drawdown_pct: maxDd, max_drawdown_r: maxDdR, outcomes: {{ tp2: wins, tp1_be: bes, sl: Number(s.losses || 0), liq: Number(s.liquidations || 0), time_exit: timeExits }}, sample_sufficient: closed >= 30, sample_warning: closed < 30 ? `Sampel live belum cukup (${{closed}}/30) — bukan bukti edge` : "" }}, by_strategy: {{}}, by_class: {{}} }};
      const ov = tr.overall || {{}};
      const ovN = Number(ov.n || 0);
      const trBadge = document.getElementById("trSampleBadge");
      if (trBadge) {{
        trBadge.innerHTML = ovN < 30
          ? `<span class="tag-outline tag-warn">${{esc(ov.sample_warning || `Sampel live belum cukup (${{ovN}}/30) — bukan bukti edge`)}}</span>`
          : `<span class="tag-outline pos" style="border-color:var(--pos)">Sample OK (${{ovN}} closed)</span>`;
      }}
      const ovOut = ov.outcomes || {{}};
      const trStrip = document.getElementById("trOverallStrip");
      if (trStrip) {{
        trStrip.innerHTML = `
          <div class="stat-cell">
            <div class="stat-k">Closed trades (n)</div>
            <div class="stat-v">${{ovN}}</div>
            <div class="stat-s">Valid Setup only (excl. Pending/Cancel)</div>
          </div>
          <div class="stat-cell">
            <div class="stat-k">Net PF / WR %</div>
            <div class="stat-v">${{ovN ? Number(ov.profit_factor || 0).toFixed(2) : "—"}} / ${{ovN ? Number(ov.win_rate_pct || 0).toFixed(1) + "%" : "—"}}</div>
            <div class="stat-s">Net PnL after fee + slippage</div>
          </div>
          <div class="stat-cell">
            <div class="stat-k">Expectancy ($ / R)</div>
            <div class="stat-v ${{Number(ov.expectancy_usd || 0) >= 0 ? "pos" : "neg"}}">${{ovN ? `${{Number(ov.expectancy_usd || 0) >= 0 ? "+" : ""}}$${{Number(ov.expectancy_usd || 0).toFixed(2)}} (${{Number(ov.expectancy_r || 0) >= 0 ? "+" : ""}}${{Number(ov.expectancy_r || 0).toFixed(2)}}R)` : "—"}}</div>
            <div class="stat-s">Max DD -${{Number(ov.max_drawdown_pct || 0).toFixed(1)}}% / ${{Number(ov.max_drawdown_r || 0).toFixed(2)}}R</div>
          </div>
          <div class="stat-cell">
            <div class="stat-k">Outcome breakdown</div>
            <div class="stat-v" style="font-size:1rem">TP2:${{ovOut.tp2 || 0}} · BE:${{ovOut.tp1_be || 0}} · SL:${{(ovOut.sl || 0) + (ovOut.liq || 0)}} · TE:${{ovOut.time_exit || 0}}</div>
            <div class="stat-s">TP1 reached: ${{ovOut.tp1_reached || 0}}</div>
          </div>
        `;
      }}

      function renderTrRows(tbodyId, groupMap, labelFn) {{
        const el = document.getElementById(tbodyId);
        if (!el) return;
        const entries = Object.entries(groupMap || {{}});
        if (!entries.length) {{
          el.innerHTML = `<tr><td colspan="8" class="empty-state" style="padding:18px">No closed VALID_SETUP paper trades recorded yet.</td></tr>`;
          return;
        }}
        el.innerHTML = entries.map(([k, g]) => {{
          const o = g.outcomes || {{}};
          const n = Number(g.n || 0);
          const badge = n < 30
            ? `<span class="tag-outline tag-warn">Sampel live belum cukup (${{n}}/30)</span>`
            : `<span class="tag-outline pos" style="border-color:var(--pos)">n=${{n}}</span>`;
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
      }}
      renderTrRows("trStrategyTbody", tr.by_strategy, fmtStrat);
      renderTrRows("trClassTbody", tr.by_class, k => (CLASS_META[k]?.label || k));

      const CLOSED_ST = ["WIN", "BE", "LOSS", "LIQ", "TIME_EXIT"];
      const PENDING_ST = ["PENDING", "PENDING_LIMIT"];
      const CANCELLED_ST = ["CANCELLED_SL_BEFORE_FILL", "CANCELLED_TP_BEFORE_FILL", "EXPIRED_NO_FILL", "EXPIRED"];

      const filtered = histRecords.filter(r => {{
        if (state.histClass !== "all" && r.leverage_class !== state.histClass) return false;
        const st = r.status || "OPEN";
        if (state.histStatus === "active" && !["OPEN", ...PENDING_ST].includes(st)) return false;
        if (state.histStatus === "closed" && !CLOSED_ST.includes(st)) return false;
        if (state.histStatus === "LOSS" && !["LOSS", "LIQ"].includes(st)) return false;
        if (state.histStatus === "CANCELLED" && !CANCELLED_ST.includes(st)) return false;
        if (["WIN", "BE", "TIME_EXIT"].includes(state.histStatus) && st !== state.histStatus) return false;
        return true;
      }});

      const fmtStatus = st => {{
        if (st === "WIN") return `<span class="pos" style="font-weight:600">WIN</span>`;
        if (st === "BE") return `<span class="warn" style="font-weight:600">BE</span>`;
        if (st === "TIME_EXIT") return `<span class="muted" style="font-weight:600">TIME EXIT</span>`;
        if (st === "LOSS") return `<span class="neg" style="font-weight:600">LOSS</span>`;
        if (st === "LIQ") return `<span class="neg" style="font-weight:600">LIQ</span>`;
        if (st === "OPEN") return `<span style="font-weight:600">OPEN</span>`;
        if (st === "PENDING" || st === "PENDING_LIMIT") return `<span class="muted">PENDING</span>`;
        if (st === "CANCELLED_SL_BEFORE_FILL") return `<span class="faint">CANCEL SL</span>`;
        if (st === "CANCELLED_TP_BEFORE_FILL") return `<span class="faint">CANCEL TP</span>`;
        return `<span class="faint">EXPIRED</span>`;
      }};

      const fmtShortTime = iso => iso ? String(iso).slice(5, 16).replace("T", " ") : "—";

      const tbody = document.getElementById("histTbody");
      const mList = document.getElementById("histMobileList");
      if (!filtered.length) {{
        tbody.innerHTML = `<tr><td colspan="8" class="empty-state">No history entries match this filter yet.</td></tr>`;
        if (mList) mList.innerHTML = `<div class="empty-state">No history entries match this filter yet.</div>`;
        return;
      }}

      const marginFrac = Number(s.margin_fraction_pct ?? 15) / 100.0;
      const estMargin = curBal * marginFrac;

      function liveMetricsFor(r) {{
        const isLong = r.direction === "long";
        const isClosed = CLOSED_ST.includes(r.status);
        const isPending = PENDING_ST.includes(r.status);
        const isCancelled = CANCELLED_ST.includes(r.status);
        const entry = Number(r.entry_price || 0);
        const sl = Number(r.stop_loss || 0);
        const tp = Number(r.take_profit || 0);
        const beTrig = Number(r.tp1_price || r.be_trigger_price || 0);
        const lev = Math.max(1, Number(r.native_leverage || 5));
        const feePct = Number(r.fee_round_trip_pct || 0.09);
        const slipPct = Number(r.slippage_pct ?? r.analysis?.slippage_pct ?? r.analysis?.slippage_est_pct ?? 0.03);
        const costPct = feePct + slipPct;
        const liveP = (!isClosed && !isCancelled) && livePrices[r.symbol] ? Number(livePrices[r.symbol]) : null;
        const exitOrNow = isClosed ? r.exit_price : (liveP || r.last_price);

        let roe = isClosed ? Number(r.realized_lev_roe_pct || 0) : Number(r.unrealized_lev_roe_pct || 0);
        let pnlUsd = isClosed ? Number(r.paper_pnl_usd || 0) : (isCancelled ? 0 : null);
        let liveHint = "";

        if (!isClosed && !isCancelled && liveP && entry > 0) {{
          if (r.status === "OPEN") {{
            const spotPct = (isLong ? (liveP - entry) : (entry - liveP)) / entry * 100.0;
            roe = Math.max(-100.0, (spotPct - costPct) * lev);
            pnlUsd = Math.max(-estMargin, estMargin * (roe / 100.0));
            if ((isLong && liveP >= tp) || (!isLong && liveP <= tp)) liveHint = "TP zone";
            else if ((isLong && liveP <= sl) || (!isLong && liveP >= sl)) liveHint = "SL zone";
            else if (!r.be_armed && beTrig > 0 && ((isLong && liveP >= beTrig) || (!isLong && liveP <= beTrig))) liveHint = "TP1 zone";
          }} else if (isPending) {{
            const dist = Math.abs(entry - liveP) / liveP * 100.0;
            liveHint = dist <= 0.15 ? "Near fill" : `${{dist.toFixed(2)}}% away`;
          }}
        }}
        return {{ isLong, isClosed, isPending, isCancelled, exitOrNow, roe, pnlUsd, liveHint, isLive: Boolean(liveP) }};
      }}

      visibleHistRecords = filtered;
      tbody.innerHTML = filtered.map((r, idx) => {{
        const base = String(r.symbol || "").replace(/(USDT|USDC)$/, "");
        const m = liveMetricsFor(r);
        const pnlCell = m.isClosed
          ? `<span class="${{m.pnlUsd >= 0 ? "pos" : "neg"}}" style="font-weight:500">${{m.pnlUsd >= 0 ? "+" : ""}}$${{m.pnlUsd.toFixed(2)}}</span>`
          : (r.status === "OPEN" && m.pnlUsd !== null)
          ? `<span class="${{m.pnlUsd >= 0 ? "pos" : "neg"}}">${{m.pnlUsd >= 0 ? "+" : ""}}$${{m.pnlUsd.toFixed(2)}}</span>`
          : r.status === "OPEN"
          ? `<span class="faint">live</span>`
          : `<span class="faint">—</span>`;
        const roeCell = m.isPending
          ? `<span class="faint">${{esc(m.liveHint || "waiting")}}</span>`
          : m.isCancelled
          ? `<span class="faint">—</span>`
          : `<span class="${{m.roe >= 0 ? "pos" : "neg"}}">${{m.roe >= 0 ? "+" : ""}}${{m.roe.toFixed(1)}}%</span>`;

        const tagHtml = r.be_armed && r.status === "OPEN"
          ? `<span class="tag-outline">BE locked</span>`
          : (m.liveHint && r.status === "OPEN" ? `<span class="tag-outline">${{esc(m.liveHint)}}</span>` : "");

        return `
          <tr class="tnum" onclick="openHistoryDetail(${{idx}})">
            <td style="font-weight:600">${{esc(base)}}</td>
            <td>
              <span class="${{m.isLong ? "pos" : "neg"}}" style="font-weight:600">${{m.isLong ? "Long" : "Short"}}</span>
              <span class="muted" style="margin-left:6px">${{esc(fmtStrat(r.strategy))}}</span>
              <span class="faint" style="margin-left:5px">${{r.native_leverage}}x ${{esc(r.timeframe)}}</span>
              ${{r.entry_type === "limit" ? `<span class="tag-outline">Limit</span>` : ""}}
            </td>
            <td class="num">${{fmtPrice(r.entry_price)}}</td>
            <td class="num">${{m.exitOrNow ? fmtPrice(m.exitOrNow) : "—"}}</td>
            <td>${{fmtStatus(r.status)}} ${{tagHtml}}</td>
            <td class="num">${{pnlCell}}</td>
            <td class="num">${{roeCell}}</td>
            <td class="num faint">${{fmtShortTime(r.closed_at || r.created_at)}}</td>
          </tr>
        `;
      }}).join("");

      if (mList) {{
        mList.innerHTML = filtered.map((r, idx) => {{
          const base = String(r.symbol || "").replace(/(USDT|USDC)$/, "");
          const m = liveMetricsFor(r);
          const subR = m.isClosed
            ? `${{m.pnlUsd >= 0 ? "+" : ""}}$${{m.pnlUsd.toFixed(2)}} (${{m.roe >= 0 ? "+" : ""}}${{m.roe.toFixed(0)}}%)`
            : r.status === "OPEN"
            ? `${{m.roe >= 0 ? "+" : ""}}${{m.roe.toFixed(1)}}%${{m.pnlUsd !== null ? " (" + (m.pnlUsd >= 0 ? "+" : "") + "$" + m.pnlUsd.toFixed(2) + ")" : ""}}`
            : (m.liveHint || "—");
          return `
            <button type="button" class="m-row" onclick="openHistoryDetail(${{idx}})">
              <div class="m-row-l">
                <div class="m-row-top">
                  <span class="m-sym">${{esc(base)}}</span>
                  <span class="m-dir ${{m.isLong ? "pos" : "neg"}}">${{m.isLong ? "Long" : "Short"}}</span>
                  <span class="m-tf">${{r.native_leverage}}x ${{esc(r.timeframe)}}</span>
                  ${{r.entry_type === "limit" ? `<span class="tag-outline">Limit</span>` : ""}}
                </div>
                <div class="m-sub tnum">
                  <span>${{esc(fmtStrat(r.strategy))}}</span>
                  <span>In ${{fmtPrice(r.entry_price)}}</span>
                  ${{m.exitOrNow ? `<span>${{m.isClosed ? "Out" : "Now"}} ${{fmtPrice(m.exitOrNow)}}</span>` : ""}}
                </div>
              </div>
              <div class="m-row-r tnum">
                <div style="font-size:.86rem">${{fmtStatus(r.status)}}</div>
                <div class="${{m.isPending || m.isCancelled ? "faint" : (m.roe >= 0 ? "pos" : "neg")}}" style="font-size:.82rem;font-weight:500;margin-top:2px">
                  ${{esc(subR)}}
                </div>
                <div class="faint" style="font-size:.73rem;margin-top:1px">${{fmtShortTime(r.closed_at || r.created_at)}}</div>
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
      return rem ? `${{h}}h ${{rem}}m` : `${{h}}h`;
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
      const r = histRecords.find(x => x.id === rid);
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

      const fallbackSummary = r.status === "WIN"
        ? `Hit Take Profit at ${{fmtPrice(r.exit_price)}} (${{spotPct >= 0 ? "+" : ""}}${{spotPct.toFixed(2)}}% spot, ${{roe >= 0 ? "+" : ""}}${{roe.toFixed(1)}}% net ROE at ${{lev}}x).`
        : r.status === "BE"
        ? `Armed breakeven lock after candle closed past TP1, then closed near entry (${{spotPct >= 0 ? "+" : ""}}${{spotPct.toFixed(2)}}% spot).`
        : r.status === "TIME_EXIT"
        ? `Time-stop reached before TP1; exited at ${{fmtPrice(r.exit_price)}} (${{spotPct >= 0 ? "+" : ""}}${{spotPct.toFixed(2)}}% spot, ${{roe >= 0 ? "+" : ""}}${{roe.toFixed(1)}}% net ROE).`
        : r.status === "LOSS"
        ? `Stopped out at ${{fmtPrice(r.exit_price)}} (-${{Math.abs(spotPct).toFixed(2)}}% spot, ${{roe.toFixed(1)}}% net ROE at ${{lev}}x).`
        : r.status === "LIQ"
        ? `Liquidated at ${{fmtPrice(r.exit_price)}} before stop loss.`
        : r.status === "CANCELLED_SL_BEFORE_FILL"
        ? `Cancelled: price hit SL before entry_range was filled (PnL $0, excluded from WR/PF).`
        : r.status === "CANCELLED_TP_BEFORE_FILL"
        ? `Cancelled: price reached TP1 before entry_range was filled (PnL $0, excluded from WR/PF).`
        : (r.status === "EXPIRED" || r.status === "EXPIRED_NO_FILL")
        ? `Entry zone expired unfilled (PnL $0, excluded from WR/PF).`
        : (r.status === "PENDING" || r.status === "PENDING_LIMIT")
        ? `Pending: waiting for price to touch entry zone ${{fmtPrice(entry)}}.`
        : `Position currently OPEN at ${{lev}}x (live ${{roe >= 0 ? "+" : ""}}${{roe.toFixed(1)}}% net ROE).`;

      const summaryText = r.outcome_summary || fallbackSummary;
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
              <span>Setup analysis at entry</span>
              <span class="tnum">${{an.ta_score != null ? `TA ${{an.ta_score}}/100 (${{esc(an.ta_rating)}})` : esc(fmtStrat(r.strategy))}}</span>
            </div>
            ${{reasons ? `<ul class="reason-list" style="margin-bottom:10px">${{reasons}}</ul>` : ""}}
            <div class="ledger-2col tnum">
              <div class="ledger-row"><span class="k">BTC regime</span><span class="v">${{esc(an.btc_regime || "—")}}</span></div>
              <div class="ledger-row"><span class="k">BTC at entry</span><span class="v">${{an.btc_price ? fmtPrice(an.btc_price) + " (" + (an.btc_24h_pct >= 0 ? "+" : "") + Number(an.btc_24h_pct || 0).toFixed(1) + "%)" : "—"}}</span></div>
              <div class="ledger-row"><span class="k">4h / 1d MTF</span><span class="v">${{esc(an.mtf_4h || "—")}} / ${{esc(an.mtf_1d || "—")}}</span></div>
              <div class="ledger-row"><span class="k">Confluence</span><span class="v">${{an.confluence_count || 1}}x</span></div>
              <div class="ledger-row"><span class="k">Backtest WR/PF</span><span class="v">${{an.bt_trades ? `${{(Number(an.bt_win_rate || 0) * 100).toFixed(0)}}% / ${{Number(an.bt_profit_factor || 0).toFixed(2)}} (${{an.bt_trades}}t)` : "—"}}</span></div>
              <div class="ledger-row"><span class="k">Funding 8h</span><span class="v">${{Number(an.funding_8h_pct || 0) >= 0 ? "+" : ""}}${{Number(an.funding_8h_pct || 0).toFixed(4)}}%</span></div>
              ${{an.taker_buy_ratio != null ? `<div class="ledger-row"><span class="k">Taker buy flow</span><span class="v">${{(Number(an.taker_buy_ratio) * 100).toFixed(1)}}%</span></div><div class="ledger-row"><span class="k">24h volume</span><span class="v">${{fmtUsd(an.volume_24h_usd)}}</span></div>` : ""}}
              <div class="ledger-row"><span class="k">Supertrend</span><span class="v">${{esc(ind.supertrend || "—")}}</span></div>
              <div class="ledger-row"><span class="k">Ichimoku</span><span class="v">${{esc(String(ind.ichimoku || "—").replace(/_/g, " "))}}</span></div>
              <div class="ledger-row"><span class="k">RSI 14 / ADX</span><span class="v">${{ind.rsi_14 ?? "—"}} / ${{ind.adx_14 ?? "—"}}</span></div>
              <div class="ledger-row"><span class="k">OBV / MFI</span><span class="v">${{esc(ind.obv_bias || "—")}} / ${{ind.mfi_14 ?? "—"}}</span></div>
              <div class="ledger-row"><span class="k">VP POC</span><span class="v">${{ind.poc ? fmtPrice(ind.poc) : "—"}}</span></div>
              <div class="ledger-row"><span class="k">Fib 0.618</span><span class="v">${{ind.fib_618 ? fmtPrice(ind.fib_618) : "—"}}</span></div>
              <div class="ledger-row"><span class="k">Structure</span><span class="v">${{esc(ind.structure || "—")}}</span></div>
              <div class="ledger-row"><span class="k">Pattern</span><span class="v">${{esc(String(ind.pattern || "—").replace(/_/g, " "))}}</span></div>
            </div>
          </div>
        `;
      }} else {{
        analysisHtml = `
          <div>
            <div class="sec-head"><span>Setup analysis at entry</span><span>Legacy record</span></div>
            <div class="notice"><span>Full indicator &amp; reason snapshot is recorded automatically for all newly logged trades from this update onward.</span></div>
          </div>
        `;
      }}

      document.getElementById("histDrawerBody").innerHTML = `
        <div class="det-head" style="padding-bottom:12px">
          <div>
            <div class="det-sym">${{esc(r.symbol)}}</div>
            <div class="det-sub">
              <span class="${{isLong ? "pos" : "neg"}}" style="font-weight:600">${{isLong ? "Long" : "Short"}}</span>
              <span>${{esc(fmtStrat(r.strategy))}}</span>
              <span>${{lev}}x ${{esc(tf)}}</span>
              <span>${{r.entry_type === "limit" ? "Limit" : "Market"}}</span>
              <span class="tnum">${{Math.round(Number(r.confidence || 0) * 100)}}% conf</span>
            </div>
          </div>
          <div style="text-align:right" class="tnum">
            <div style="font-size:.95rem;font-weight:600" class="${{r.status === "WIN" ? "pos" : r.status === "LOSS" || r.status === "LIQ" ? "neg" : r.status === "BE" ? "warn" : ""}}">${{esc(r.status)}}</div>
            ${{!isNonTrade ? `<div class="${{roe >= 0 ? "pos" : "neg"}}" style="font-size:.84rem;font-weight:500">${{roe >= 0 ? "+" : ""}}${{roe.toFixed(1)}}% ROE</div>` : ""}}
          </div>
        </div>

        <div class="notice ${{noticeCls}}"><span>${{esc(summaryText)}}</span></div>

        <div>
          <div class="sec-head">
            <span>Execution map</span>
            <span class="tnum">R:R ${{Number(r.risk_reward || 0).toFixed(2)}}:1</span>
          </div>
          ${{renderHistTrack(r, exitOrNow)}}
          <div class="ledger tnum">
            <div class="ledger-row"><span class="k">${{r.entry_type === "limit" ? "Limit entry" : "Entry price"}}</span><span class="v">${{fmtPrice(entry)}}</span></div>
            <div class="ledger-row"><span class="k">${{isClosed ? "Exit price" : "Current price"}}</span><span class="v">${{exitOrNow ? fmtPrice(exitOrNow) : "—"}}</span></div>
            <div class="ledger-row"><span class="k">Stop loss</span><span class="v neg">${{fmtPrice(sl)}} (-${{slDist.toFixed(2)}}%)</span></div>
            <div class="ledger-row"><span class="k">TP1 (partial 40–50%, BE after candle close)</span><span class="v warn">${{r.tp1_price || r.be_trigger_price ? fmtPrice(r.tp1_price || r.be_trigger_price) : "—"}} ${{r.be_armed ? "(BE Armed)" : ""}}</span></div>
            <div class="ledger-row"><span class="k">Take profit (TP2)</span><span class="v pos">${{fmtPrice(tp)}} (+${{tpDist.toFixed(2)}}%)</span></div>
            <div class="ledger-row"><span class="k">Est. Liq (Isolated) <span class="tag-outline">ISOLATED only</span></span><span class="v">${{fmtPrice(r.liq_price)}}</span></div>
          </div>
        </div>

        <div>
          <div class="sec-head"><span>Excursion &amp; paper result</span><span class="tnum">Hold ${{fmtDuration(r.duration_min)}}</span></div>
          <div class="ledger-2col tnum">
            <div class="ledger-row"><span class="k">Peak profit (MFE)</span><span class="v pos">+${{mfePct.toFixed(2)}}% (${{mfeR.toFixed(2)}}R)</span></div>
            <div class="ledger-row"><span class="k">Max drawdown (MAE)</span><span class="v neg">-${{maePct.toFixed(2)}}%</span></div>
            <div class="ledger-row"><span class="k">Paper margin</span><span class="v">${{r.paper_margin_usd != null ? "$" + Number(r.paper_margin_usd).toFixed(2) : `${{Number(histData.summary?.margin_fraction_pct ?? 15).toFixed(0)}}% eq`}}</span></div>
            <div class="ledger-row"><span class="k">Paper PnL / R</span><span class="v ${{pnlUsd !== null ? (pnlUsd >= 0 ? "pos" : "neg") : ""}}">${{pnlUsd !== null ? `${{pnlUsd >= 0 ? "+" : ""}}$${{pnlUsd.toFixed(2)}}${{r.paper_r_multiple != null ? " (" + (Number(r.paper_r_multiple) >= 0 ? "+" : "") + Number(r.paper_r_multiple).toFixed(2) + "R)" : ""}}` : isNonTrade ? "$0.00" : "Open"}}</span></div>
            <div class="ledger-row"><span class="k">Balance after</span><span class="v">${{r.paper_balance_after != null ? "$" + Number(r.paper_balance_after).toFixed(2) : "—"}}</span></div>
            <div class="ledger-row"><span class="k">Fee + slippage</span><span class="v">${{feePct.toFixed(2)}}% + ${{slipPct.toFixed(2)}}% RT</span></div>
            <div class="ledger-row"><span class="k">Opened (UTC)</span><span class="v">${{r.created_at ? String(r.created_at).slice(5, 16).replace("T", " ") : "—"}}</span></div>
            <div class="ledger-row"><span class="k">Closed (UTC)</span><span class="v">${{r.closed_at ? String(r.closed_at).slice(5, 16).replace("T", " ") : "Active"}}</span></div>
          </div>
        </div>

        ${{analysisHtml}}
      `;
    }}

    window.openHistoryDetail = function(idx) {{
      const r = visibleHistRecords[idx];
      if (!r) return;
      openHistId = r.id;
      renderHistoryDetailById(r.id);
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
      const box = document.getElementById("eqChartBox");
      const empty = document.getElementById("eqEmptyNote");
      if (curve.length < 2) {{
        box.style.display = "none";
        empty.style.display = "flex";
        return;
      }}
      box.style.display = "block";
      empty.style.display = "none";
      if ((equityChartInstance && !force) || typeof Chart === "undefined") return;
      if (equityChartInstance) {{
        equityChartInstance.destroy();
        equityChartInstance = null;
      }}

      const cs = getComputedStyle(document.documentElement);
      const ink = cs.getPropertyValue("--ink").trim() || "#14171a";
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
          labels: curve.map((p, i) => i === 0 ? "Start" : `${{p.symbol.replace(/(USDT|USDC)$/, "")}} (${{p.status}})`),
          datasets: [
            {{
              label: "Paper balance ($)",
              data: curve.map(p => Number(p.balance)),
              borderColor: stroke,
              backgroundColor: "transparent",
              borderWidth: 2,
              pointRadius: 3,
              pointBackgroundColor: stroke,
              tension: 0.15
            }},
            {{
              label: "$10 baseline",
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
        tbody.innerHTML = `<tr><td colspan="7" class="empty-state">No binary mispricings (&ge; 1.5% edge) detected in this scan.</td></tr>`;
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
    const savedTheme = localStorage.getItem("screener-theme");
    applyTheme(savedTheme === "dark" ? "dark" : "light");
    document.getElementById("themeToggle").addEventListener("click", () => {{
      applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
    }});

    // Leverage Class Tabs + Sizing Auto-Sync
    document.querySelectorAll("#levClassStrip .lev-tab").forEach(tab => {{
      tab.addEventListener("click", () => selectLevClass(tab.dataset.cls));
    }});
    document.querySelectorAll("#sizingModeSeg button").forEach(b => {{
      b.addEventListener("click", () => window.setSizingMode(b.dataset.mode));
    }});
    document.getElementById("equityInput").addEventListener("input", e => {{
      const val = Number(e.target.value);
      if (Number.isFinite(val) && val > 0) {{
        state.equityUsd = Math.max(1, Math.min(10000000, val));
        syncSizingBar();
        renderList();
      }}
    }});
    document.querySelectorAll("#riskPresets button").forEach(b => {{
      b.addEventListener("click", () => {{
        state.riskPct = Number(b.dataset.r) || 2;
        syncSizingBar();
        renderList();
      }});
    }});
    document.getElementById("riskPctInput").addEventListener("input", e => {{
      const val = Number(e.target.value);
      if (Number.isFinite(val) && val > 0) {{
        state.riskPct = Math.max(0.1, Math.min(50, val));
        syncSizingBar();
        renderList();
      }}
    }});
    document.querySelectorAll("#marginPresets button").forEach(b => {{
      b.addEventListener("click", () => setMarginAndLev(Number(b.dataset.m), state.simLev));
    }});
    document.getElementById("marginInput").addEventListener("input", e => {{
      const val = Number(e.target.value);
      if (Number.isFinite(val) && val >= 0.5) {{
        state.simMargin = Math.max(1, Math.min(1000000, val));
        syncSizingBar();
        renderList();
      }}
    }});
    document.querySelectorAll("#levPresets button").forEach(b => {{
      b.addEventListener("click", () => {{
        const lv = Number(b.dataset.l);
        if (lv === 100) selectLevClass("ultra_100x");
        else if (lv === 50) selectLevClass("scalp_50x");
        else if (lv === 20) {{
          state.levClass = "sniper_20x_35x";
          document.querySelectorAll("#levClassStrip .lev-tab").forEach(t => t.classList.toggle("active", t.dataset.cls === "sniper_20x_35x"));
          setMarginAndLev(state.simMargin, 20);
        }} else if (lv === 5 || lv === 10) {{
          state.levClass = "swing_5x_15x";
          document.querySelectorAll("#levClassStrip .lev-tab").forEach(t => t.classList.toggle("active", t.dataset.cls === "swing_5x_15x"));
          setMarginAndLev(state.simMargin, lv);
        }} else {{
          selectLevClass("all");
        }}
      }});
    }});
    document.getElementById("levSlider").addEventListener("input", e => {{
      setMarginAndLev(state.simMargin, Number(e.target.value));
    }});

    // Filters
    document.querySelectorAll("#bucketSeg button").forEach(b => {{
      b.addEventListener("click", () => window.setBucket(b.dataset.bucket));
    }});
    document.getElementById("searchInput").addEventListener("input", e => {{ state.search = e.target.value; renderList(); }});
    document.getElementById("strategyFilter").addEventListener("change", e => {{ state.strategy = e.target.value; renderList(); }});
    document.getElementById("sortSelect").addEventListener("change", e => {{ state.sortBy = e.target.value; renderList(); }});
    document.querySelectorAll("#dirSeg button").forEach(b => {{
      b.addEventListener("click", () => {{
        state.direction = b.dataset.dir;
        document.querySelectorAll("#dirSeg button").forEach(x => x.classList.toggle("active", x === b));
        renderList();
      }});
    }});
    function wireToggle(id, prop, extra) {{
      document.getElementById(id).addEventListener("click", e => {{
        state[prop] = !state[prop];
        e.currentTarget.classList.toggle("active", state[prop]);
        if (extra) extra();
        renderList();
      }});
    }}
    wireToggle("microChip", "microOnly", () => {{ if (state.microOnly && state.simMargin >= 10) setMarginAndLev(5, state.simLev); }});
    wireToggle("safeChip", "safeOnly");
    wireToggle("posBtChip", "posBtOnly");
    wireToggle("confChip", "confOnly");
    document.getElementById("clearFiltersBtn").addEventListener("click", window.resetFilters);
    document.getElementById("mobileBackBtn").addEventListener("click", closeMobileSheet);
    document.getElementById("closeHistDrawerBtn").addEventListener("click", closeHistDrawer);
    document.getElementById("histBackdrop").addEventListener("click", closeHistDrawer);

    const mobileSizingBtn = document.getElementById("mobileSizingBtn");
    const mobileFilterBtn = document.getElementById("mobileFilterBtn");
    if (mobileSizingBtn) {{
      mobileSizingBtn.addEventListener("click", () => {{
        const sb = document.getElementById("sizingBar");
        const fs = document.getElementById("filterStrip");
        const open = sb.classList.toggle("mobile-open");
        mobileSizingBtn.classList.toggle("open", open);
        if (open && fs) {{
          fs.classList.remove("mobile-open");
          mobileFilterBtn?.classList.remove("open");
        }}
      }});
    }}
    if (mobileFilterBtn) {{
      mobileFilterBtn.addEventListener("click", () => {{
        const fs = document.getElementById("filterStrip");
        const sb = document.getElementById("sizingBar");
        const open = fs.classList.toggle("mobile-open");
        mobileFilterBtn.classList.toggle("open", open);
        if (open && sb) {{
          sb.classList.remove("mobile-open");
          mobileSizingBtn?.classList.remove("open");
        }}
      }});
    }}

    // Keyboard navigation: Esc closes drawers, Up/Down or j/k to scan setups, / to search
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

    document.querySelectorAll("#histStatusSeg button").forEach(b => {{
      b.addEventListener("click", () => {{
        state.histStatus = b.dataset.hs;
        document.querySelectorAll("#histStatusSeg button").forEach(x => x.classList.toggle("active", x === b));
        renderHistory();
      }});
    }});
    document.getElementById("histClassFilter").addEventListener("change", e => {{
      state.histClass = e.target.value;
      renderHistory();
    }});

    // Real-time 10-second Binance ticker price & ROE updater (pauses when tab hidden)
    async function refreshLivePrices() {{
      if (liveFetchBusy || document.hidden) return;
      const symSet = new Set(["BTCUSDT"]);
      histRecords.forEach(r => {{
        if ((r.status === "OPEN" || r.status === "PENDING" || r.status === "PENDING_LIMIT") && r.symbol) symSet.add(r.symbol);
      }});
      cryptoSignals.forEach(s => {{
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
    syncSizingBar();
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
