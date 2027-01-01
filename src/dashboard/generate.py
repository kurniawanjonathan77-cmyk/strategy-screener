"""Dashboard Generator - Refined Master-Detail Crypto Trading Desk + Live 1x-100x Workbench"""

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
):
    """Generate static interactive HTML dashboard and RFC-valid JSON API files."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    now_iso = datetime.now(timezone.utc).isoformat()
    signals_data = sanitize_for_json([s.to_dict() for s in signals])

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
                "market_regime": regime,
                "signals": signals_data,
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
        "backtests": backtests_data,
        "strategy_summary": strategy_summary,
    }

    html_doc = generate_html(payload)
    (output_path / "index.html").write_text(html_doc, encoding="utf-8")
    print(f"Dashboard generated in {output_path}")


def generate_html(payload: Dict) -> str:
    """Build a calm, high-contrast Master-Detail trading desk UI (no AI gradient slop)."""
    title = html_lib.escape(str(payload.get("title", "Strategy Screener")))
    repo_url = html_lib.escape(str(payload.get("repo_url", "https://github.com")))
    update_min = int(payload.get("update_interval_min", 30))
    embedded_json = safe_json_dumps(payload, indent=None).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #0c0e12;
      --surface: #13161c;
      --surface-alt: #181c24;
      --surface-hover: #1d222c;
      --surface-active: #212734;
      --border: #252b37;
      --border-strong: #343d4e;
      --ink: #f1f3f7;
      --ink-secondary: #98a2b3;
      --ink-muted: #667085;
      --accent: #e5a93c;
      --accent-soft: rgba(229, 169, 60, 0.14);
      --long: #22c55e;
      --long-soft: rgba(34, 197, 94, 0.13);
      --short: #ef4444;
      --short-soft: rgba(239, 68, 68, 0.13);
      --warn: #f59e0b;
      --warn-soft: rgba(245, 158, 11, 0.14);
      --font-sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
      --radius-sm: 6px;
      --radius-md: 10px;
      --radius-lg: 12px;
      --focus-ring: 0 0 0 2px var(--bg), 0 0 0 4px var(--accent);
    }}

    [data-theme="light"] {{
      --bg: #f6f7f9;
      --surface: #ffffff;
      --surface-alt: #f0f2f5;
      --surface-hover: #f3f5f8;
      --surface-active: #ebeef3;
      --border: #e2e6ee;
      --border-strong: #cbd2df;
      --ink: #111827;
      --ink-secondary: #475467;
      --ink-muted: #667085;
      --accent: #b47a10;
      --accent-soft: rgba(180, 122, 16, 0.12);
      --long: #15803d;
      --long-soft: rgba(21, 128, 61, 0.10);
      --short: #dc2626;
      --short-soft: rgba(220, 38, 38, 0.10);
      --warn: #b45309;
      --warn-soft: rgba(180, 83, 9, 0.11);
    }}

    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html {{ font-size: 15px; -webkit-font-smoothing: antialiased; }}
    body {{
      font-family: var(--font-sans);
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
      min-height: 100vh;
    }}
    button, input, select {{ font: inherit; color: inherit; }}
    button {{ cursor: pointer; }}
    a {{ color: inherit; text-decoration: none; }}
    :focus-visible {{ outline: none; box-shadow: var(--focus-ring); border-radius: var(--radius-sm); }}
    @media (prefers-reduced-motion: reduce) {{
      *, *::before, *::after {{ transition: none !important; animation: none !important; }}
    }}

    .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
    .pos {{ color: var(--long); }}
    .neg {{ color: var(--short); }}
    .warn {{ color: var(--warn); }}
    .muted {{ color: var(--ink-secondary); }}

    /* Top Navigation Bar */
    .navbar {{
      position: sticky; top: 0; z-index: 40;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
    }}
    .navbar-inner {{
      max-width: 1560px; margin: 0 auto; padding: 0 20px;
      height: 58px; display: flex; align-items: center; justify-content: space-between; gap: 16px;
    }}
    .brand {{ display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1rem; letter-spacing: -0.02em; }}
    .brand-mark {{
      width: 26px; height: 26px; border-radius: 6px;
      background: var(--accent); color: #0c0e12;
      display: grid; place-items: center; flex-shrink: 0;
    }}
    .nav-tabs {{
      display: flex; align-items: center; gap: 4px;
      background: var(--bg); padding: 4px; border-radius: 8px; border: 1px solid var(--border);
    }}
    .nav-tab {{
      border: none; background: transparent; color: var(--ink-secondary);
      padding: 6px 13px; border-radius: 6px; font-size: 0.85rem; font-weight: 600;
      display: inline-flex; align-items: center; gap: 6px; transition: background 0.15s, color 0.15s;
    }}
    .nav-tab:hover {{ color: var(--ink); }}
    .nav-tab.active {{ background: var(--surface-active); color: var(--ink); }}
    .nav-count {{
      font-family: var(--font-mono); font-size: 0.72rem; padding: 1px 6px;
      border-radius: 99px; background: var(--surface); color: var(--ink-secondary);
      border: 1px solid var(--border);
    }}

    .nav-right {{ display: flex; align-items: center; gap: 10px; }}
    .btc-ticker {{
      display: inline-flex; align-items: center; gap: 8px;
      padding: 5px 11px; border-radius: 8px;
      background: var(--bg); border: 1px solid var(--border);
      font-size: 0.82rem;
    }}
    .regime-dot {{ width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }}
    .regime-dot.bull {{ background: var(--long); }}
    .regime-dot.bear {{ background: var(--short); }}
    .regime-dot.neutral {{ background: var(--warn); }}
    .theme-btn {{
      width: 34px; height: 34px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--bg); color: var(--ink-secondary);
      display: grid; place-items: center; transition: color 0.15s, border-color 0.15s;
    }}
    .theme-btn:hover {{ color: var(--ink); border-color: var(--border-strong); }}

    /* Compact Status Strip */
    .status-strip {{
      border-bottom: 1px solid var(--border);
      background: var(--bg);
    }}
    .status-inner {{
      max-width: 1560px; margin: 0 auto; padding: 9px 20px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
      font-size: 0.8rem; color: var(--ink-secondary);
    }}
    .status-metrics {{ display: flex; flex-wrap: wrap; align-items: center; gap: 18px; }}
    .status-item strong {{ color: var(--ink); font-weight: 600; }}
    .kbd-hint {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.76rem; color: var(--ink-muted); }}
    kbd {{
      font-family: var(--font-mono); font-size: 0.7rem;
      padding: 1px 5px; border-radius: 4px;
      background: var(--surface); border: 1px solid var(--border); color: var(--ink-secondary);
    }}

    /* Main Container & Views */
    .page {{ max-width: 1560px; margin: 0 auto; padding: 18px 20px 44px; }}
    .view {{ display: none; }}
    .view.active {{ display: block; }}

    /* Master-Detail Workspace (Signals View) */
    .desk {{
      display: grid;
      grid-template-columns: minmax(0, 1.65fr) minmax(350px, 1fr);
      gap: 18px;
      align-items: start;
    }}

    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
    }}

    /* Filter Bar */
    .filters-head {{
      padding: 14px 16px;
      border-bottom: 1px solid var(--border);
      display: flex; flex-direction: column; gap: 10px;
    }}
    .filters-row {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    }}
    .search-box {{
      position: relative; flex: 1; min-width: 200px;
    }}
    .search-box svg {{
      position: absolute; left: 10px; top: 50%; transform: translateY(-50%);
      color: var(--ink-muted); pointer-events: none;
    }}
    .search-box input {{
      width: 100%; height: 36px; padding: 0 12px 0 33px;
      background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
      font-size: 0.85rem; color: var(--ink);
    }}
    .search-box input::placeholder {{ color: var(--ink-muted); }}
    .search-box input:focus {{ border-color: var(--accent); outline: none; }}

    .seg-group {{
      display: inline-flex; background: var(--bg); padding: 3px;
      border-radius: 8px; border: 1px solid var(--border);
    }}
    .seg-btn {{
      border: none; background: transparent; color: var(--ink-secondary);
      padding: 4px 10px; border-radius: 5px; font-size: 0.8rem; font-weight: 600;
    }}
    .seg-btn.active {{ background: var(--surface-active); color: var(--ink); }}

    .select-input {{
      height: 36px; padding: 0 10px; border-radius: 8px;
      background: var(--bg); border: 1px solid var(--border);
      font-size: 0.82rem; color: var(--ink);
    }}

    .chip {{
      height: 30px; padding: 0 10px; border-radius: 7px;
      border: 1px solid var(--border); background: transparent;
      color: var(--ink-secondary); font-size: 0.78rem; font-weight: 600;
      display: inline-flex; align-items: center; gap: 5px;
      transition: background 0.15s, border-color 0.15s, color 0.15s;
    }}
    .chip:hover {{ border-color: var(--border-strong); color: var(--ink); }}
    .chip.active {{ background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }}
    .chip.safe-chip.active {{ background: var(--long-soft); border-color: var(--long); color: var(--long); }}

    .reset-link {{
      margin-left: auto; border: none; background: transparent;
      font-size: 0.78rem; color: var(--ink-muted); font-weight: 500;
    }}
    .reset-link:hover {{ color: var(--ink); text-decoration: underline; }}

    /* Clean 6-Column Signals Table */
    .table-scroll {{ width: 100%; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; }}
    thead th {{
      padding: 10px 14px; text-align: left;
      font-size: 0.75rem; font-weight: 600; color: var(--ink-muted);
      border-bottom: 1px solid var(--border);
      background: var(--surface); white-space: nowrap; user-select: none;
    }}
    thead th.num, tbody td.num {{ text-align: right; }}
    thead th.sortable {{ cursor: pointer; }}
    thead th.sortable:hover {{ color: var(--ink); }}
    thead th.sorted {{ color: var(--accent); }}

    tbody tr {{
      border-bottom: 1px solid var(--border);
      transition: background 0.12s;
      cursor: pointer;
    }}
    tbody tr:last-child {{ border-bottom: none; }}
    tbody tr:hover {{ background: var(--surface-hover); }}
    tbody tr.selected {{
      background: var(--surface-active);
      box-shadow: inset 3px 0 0 var(--accent);
    }}
    tbody td {{ padding: 12px 14px; font-size: 0.85rem; vertical-align: middle; white-space: nowrap; }}

    .pair-name {{ font-weight: 700; color: var(--ink); display: flex; align-items: center; gap: 6px; }}
    .pair-sub {{ font-size: 0.75rem; color: var(--ink-secondary); margin-top: 2px; display: flex; align-items: center; gap: 6px; }}

    .tag {{
      display: inline-flex; align-items: center; gap: 4px;
      padding: 2px 7px; border-radius: 5px; font-size: 0.72rem; font-weight: 600;
    }}
    .tag-long {{ background: var(--long-soft); color: var(--long); }}
    .tag-short {{ background: var(--short-soft); color: var(--short); }}
    .tag-neutral {{ background: var(--surface-alt); color: var(--ink-secondary); border: 1px solid var(--border); }}
    .tag-accent {{ background: var(--accent-soft); color: var(--accent); }}
    .tag-warn {{ background: var(--warn-soft); color: var(--warn); }}
    .tag-rekt {{ background: var(--short-soft); color: var(--short); }}

    .conf-meter {{ display: inline-flex; align-items: center; gap: 7px; justify-content: flex-end; }}
    .conf-track {{ width: 46px; height: 5px; border-radius: 99px; background: var(--border); overflow: hidden; }}
    .conf-bar {{ height: 100%; border-radius: 99px; }}

    /* Sticky Right Workbench Panel */
    .workbench {{
      position: sticky; top: 74px;
      display: flex; flex-direction: column;
    }}
    .wb-header {{
      padding: 16px 18px;
      border-bottom: 1px solid var(--border);
      display: flex; justify-content: space-between; align-items: flex-start; gap: 12px;
    }}
    .wb-symbol {{ font-size: 1.25rem; font-weight: 700; letter-spacing: -0.02em; display: flex; align-items: center; gap: 8px; }}
    .wb-meta {{ font-size: 0.8rem; color: var(--ink-secondary); margin-top: 3px; }}
    .wb-actions {{ display: flex; gap: 6px; flex-shrink: 0; }}
    .btn {{
      height: 32px; padding: 0 11px; border-radius: 7px;
      border: 1px solid var(--border); background: var(--bg);
      color: var(--ink); font-size: 0.78rem; font-weight: 600;
      display: inline-flex; align-items: center; gap: 5px;
      transition: border-color 0.15s, background 0.15s;
    }}
    .btn:hover {{ border-color: var(--border-strong); background: var(--surface-hover); }}
    .btn-primary {{ background: var(--accent); color: #0c0e12; border-color: var(--accent); }}
    .btn-primary:hover {{ opacity: 0.92; background: var(--accent); }}

    .wb-section {{ padding: 15px 18px; border-bottom: 1px solid var(--border); }}
    .wb-section:last-child {{ border-bottom: none; }}
    .wb-label {{ font-size: 0.78rem; font-weight: 600; color: var(--ink-secondary); margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; }}

    /* Visual Price Ladder (SL / Entry / TP / Liq) */
    .ladder {{
      background: var(--bg); border: 1px solid var(--border); border-radius: var(--radius-md);
      padding: 14px 14px 12px;
    }}
    .ladder-bar-wrap {{ position: relative; height: 48px; margin: 10px 0 8px; }}
    .ladder-rail {{
      position: absolute; left: 0; right: 0; top: 22px; height: 4px;
      background: var(--border); border-radius: 99px;
    }}
    .ladder-risk-zone {{
      position: absolute; top: 22px; height: 4px; background: var(--short); opacity: 0.7;
    }}
    .ladder-reward-zone {{
      position: absolute; top: 22px; height: 4px; background: var(--long); opacity: 0.75;
    }}
    .ladder-pin {{
      position: absolute; top: 19px; transform: translateX(-50%);
      display: flex; flex-direction: column; align-items: center;
    }}
    .ladder-dot {{ width: 10px; height: 10px; border-radius: 50%; border: 2px solid var(--bg); }}
    .ladder-pin-label {{
      position: absolute;
      font-family: var(--font-mono); font-size: 0.68rem; font-weight: 600;
      white-space: nowrap;
    }}
    .ladder-pin-label.above {{ bottom: 13px; }}
    .ladder-pin-label.below {{ top: 13px; }}
    .price-grid {{
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 12px;
    }}
    .price-cell {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
      padding: 8px 10px;
    }}
    .price-cell-k {{ font-size: 0.72rem; color: var(--ink-muted); }}
    .price-cell-v {{ font-family: var(--font-mono); font-size: 0.85rem; font-weight: 600; margin-top: 2px; }}

    /* Leverage Simulator inside Workbench */
    .lev-controls {{ display: flex; flex-direction: column; gap: 10px; }}
    .lev-presets {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 5px; }}
    .lev-btn {{
      height: 29px; border-radius: 6px; border: 1px solid var(--border);
      background: var(--bg); color: var(--ink-secondary);
      font-family: var(--font-mono); font-size: 0.75rem; font-weight: 600;
    }}
    .lev-btn:hover {{ color: var(--ink); border-color: var(--border-strong); }}
    .lev-btn.active {{ background: var(--accent); color: #0c0e12; border-color: var(--accent); }}
    .lev-btn.danger.active {{ background: var(--short); color: #fff; border-color: var(--short); }}

    .slider-row {{ display: flex; align-items: center; gap: 12px; }}
    .slider-row input[type="range"] {{ flex: 1; accent-color: var(--accent); cursor: pointer; }}
    .margin-input-wrap {{
      display: flex; align-items: center; gap: 6px;
      background: var(--bg); border: 1px solid var(--border); border-radius: 7px;
      padding: 0 9px; height: 32px;
    }}
    .margin-input-wrap input {{
      width: 68px; border: none; background: transparent; outline: none;
      font-family: var(--font-mono); font-size: 0.82rem; font-weight: 600;
    }}

    .margin-presets {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 5px; }}
    .micro-status {{
      padding: 8px 11px; border-radius: 8px; font-size: 0.78rem;
      background: var(--bg); border: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      color: var(--ink-secondary);
    }}
    .micro-status.blocked {{ border-color: rgba(245,158,11,0.45); background: var(--warn-soft); color: var(--warn); }}
    .micro-apply-btn {{
      border: 1px solid var(--border-strong); background: var(--surface);
      color: var(--ink); border-radius: 6px; padding: 3px 8px; font-size: 0.72rem; font-weight: 600;
      white-space: nowrap;
    }}
    .micro-apply-btn:hover {{ border-color: var(--accent); color: var(--accent); }}

    .sim-outcome {{
      display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 4px;
    }}
    .outcome-box {{
      background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
      padding: 9px 11px;
    }}
    .outcome-k {{ font-size: 0.72rem; color: var(--ink-muted); }}
    .outcome-v {{ font-family: var(--font-mono); font-size: 0.92rem; font-weight: 700; margin-top: 2px; }}
    .outcome-sub {{ font-family: var(--font-mono); font-size: 0.72rem; color: var(--ink-secondary); }}

    .safety-banner {{
      padding: 9px 11px; border-radius: 8px; font-size: 0.8rem;
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      border: 1px solid transparent;
    }}
    .safety-banner.safe {{ background: var(--long-soft); border-color: rgba(34,197,94,0.3); color: var(--long); }}
    .safety-banner.tight {{ background: var(--warn-soft); border-color: rgba(245,158,11,0.35); color: var(--warn); }}
    .safety-banner.rekt {{ background: var(--short-soft); border-color: rgba(239,68,68,0.4); color: var(--short); }}

    /* Compact Tier Comparison Table inside Workbench */
    .tier-mini {{ width: 100%; border-collapse: collapse; font-size: 0.76rem; }}
    .tier-mini th {{ padding: 6px 6px; font-size: 0.7rem; color: var(--ink-muted); border-bottom: 1px solid var(--border); font-weight: 600; text-align: right; }}
    .tier-mini th:first-child, .tier-mini td:first-child {{ text-align: left; }}
    .tier-mini td {{ padding: 6px 6px; border-bottom: 1px solid var(--border); text-align: right; font-family: var(--font-mono); cursor: pointer; }}
    .tier-mini tr:last-child td {{ border-bottom: none; }}
    .tier-mini tbody tr:hover {{ background: var(--surface-hover); }}

    .kv-list {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px 14px; font-size: 0.8rem; }}
    .kv-item {{ display: flex; justify-content: space-between; gap: 8px; }}
    .kv-item span:first-child {{ color: var(--ink-muted); }}
    .ta-score-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-bottom: 10px; }}
    .ta-mini {{
      background: var(--bg); border: 1px solid var(--border); border-radius: 7px;
      padding: 6px 8px; text-align: center;
    }}
    .ta-mini-k {{ font-size: 0.68rem; color: var(--ink-muted); }}
    .ta-mini-v {{ font-family: var(--font-mono); font-size: 0.84rem; font-weight: 700; margin-top: 1px; }}
    .ta-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 8px; font-size: 0.74rem; }}
    .ta-cell {{
      background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
      padding: 5px 7px; display: flex; justify-content: space-between; gap: 4px;
    }}
    .ta-cell span:first-child {{ color: var(--ink-muted); }}
    .reasons-list {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
    .reason-pill {{
      font-size: 0.74rem; padding: 3px 8px; border-radius: 6px;
      background: var(--bg); border: 1px solid var(--border); color: var(--ink-secondary);
    }}

    /* Backtest Lab View */
    .lab-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; margin-bottom: 18px; }}
    .section-head {{
      padding: 14px 18px; border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    }}
    .section-head h2 {{ font-size: 0.96rem; font-weight: 700; }}
    .section-sub {{ font-size: 0.78rem; color: var(--ink-muted); }}
    .chart-pad {{ padding: 16px 18px; height: 270px; }}

    .empty-state {{
      padding: 44px 20px; text-align: center; color: var(--ink-secondary);
    }}
    .empty-state p {{ margin-bottom: 12px; font-size: 0.88rem; }}

    footer {{
      max-width: 1560px; margin: 0 auto; padding: 18px 20px 32px;
      border-top: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
      font-size: 0.78rem; color: var(--ink-muted);
    }}
    footer a {{ color: var(--ink-secondary); }}
    footer a:hover {{ color: var(--accent); }}
    .footer-links {{ display: flex; gap: 14px; flex-wrap: wrap; }}

    .toast {{
      position: fixed; bottom: 20px; right: 20px; z-index: 60;
      background: var(--ink); color: var(--bg);
      padding: 9px 14px; border-radius: 8px; font-size: 0.82rem; font-weight: 600;
      opacity: 0; pointer-events: none; transition: opacity 0.2s;
    }}
    .toast.show {{ opacity: 1; }}

    @media (max-width: 1120px) {{
      .desk {{ grid-template-columns: 1fr; }}
      .workbench {{ position: static; }}
      .lab-grid {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 680px) {{
      .navbar-inner {{ height: auto; padding: 10px 14px; flex-wrap: wrap; }}
      .btc-ticker {{ display: none; }}
      .kbd-hint {{ display: none; }}
      .page {{ padding: 12px 12px 32px; }}
      .lev-presets {{ grid-template-columns: repeat(3, 1fr); }}
    }}
  </style>
</head>
<body>
  <header class="navbar">
    <div class="navbar-inner">
      <div class="brand">
        <span class="brand-mark" aria-hidden="true">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>
        </span>
        <span>Strategy Screener</span>
      </div>

      <nav class="nav-tabs" role="tablist" aria-label="Dashboard sections">
        <button class="nav-tab active" role="tab" aria-selected="true" data-view="signals" type="button">
          Signals <span class="nav-count" id="tabCountSignals">0</span>
        </button>
        <button class="nav-tab" role="tab" aria-selected="false" data-view="backtest" type="button">
          Backtest &amp; Leverage Lab <span class="nav-count" id="tabCountBt">0</span>
        </button>
        <button class="nav-tab" role="tab" aria-selected="false" data-view="polymarket" type="button">
          Polymarket <span class="nav-count" id="tabCountPm">0</span>
        </button>
      </nav>

      <div class="nav-right">
        <div class="btc-ticker" id="btcTicker">
          <span class="regime-dot neutral" id="regimeDot" aria-hidden="true"></span>
          <span id="regimeText">Loading</span>
        </div>
        <button class="theme-btn" id="themeToggle" type="button" aria-label="Switch color theme" title="Switch light / dark theme">
          <svg id="themeIcon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>
        </button>
      </div>
    </div>
  </header>

  <div class="status-strip">
    <div class="status-inner">
      <div class="status-metrics" id="statusMetrics"></div>
      <div class="kbd-hint">
        <span>Navigate</span> <kbd>↑</kbd><kbd>↓</kbd>
        <span>Search</span> <kbd>/</kbd>
        <span>Copy</span> <kbd>C</kbd>
      </div>
    </div>
  </div>

  <main class="page">
    <!-- VIEW 1: SIGNALS MASTER-DETAIL WORKSPACE -->
    <section class="view active" id="view-signals">
      <div class="desk">
        <div class="card">
          <div class="filters-head">
            <div class="filters-row">
              <div class="search-box">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
                <input type="text" id="searchInput" placeholder="Filter by coin, strategy, or trigger..." aria-label="Filter signals" />
              </div>

              <div class="seg-group" role="group" aria-label="Filter direction">
                <button class="seg-btn active" data-dir="all" type="button">All</button>
                <button class="seg-btn" data-dir="long" type="button">Long</button>
                <button class="seg-btn" data-dir="short" type="button">Short</button>
              </div>

              <select class="select-input" id="strategyFilter" aria-label="Filter by strategy">
                <option value="all">All strategies</option>
              </select>
            </div>

            <div class="filters-row">
              <button class="chip" id="microChip" type="button">Micro &lt;$10</button>
              <button class="chip" id="sniperChip" type="button">15m Sniper</button>
              <button class="chip safe-chip" id="safeLevChip" type="button">Safe at selected lev</button>
              <button class="chip" id="posBtChip" type="button">Positive backtest</button>
              <button class="chip" id="confChip" type="button">2x+ Confluence</button>
              <button class="chip" id="mtfChip" type="button">MTF aligned</button>
              <button class="reset-link" id="resetFiltersBtn" type="button">Reset</button>
            </div>
          </div>

          <div class="table-scroll">
            <table>
              <thead>
                <tr>
                  <th class="sortable" data-sort="symbol">Pair</th>
                  <th class="sortable" data-sort="strategy">Setup</th>
                  <th class="sortable num" data-sort="entry">Entry / SL</th>
                  <th class="sortable num" data-sort="confidence">Conf &amp; R:R</th>
                  <th class="sortable num" data-sort="max_safe">Safe Lev</th>
                  <th class="sortable num" data-sort="bt_exp">Backtest</th>
                </tr>
              </thead>
              <tbody id="signalsTbody"></tbody>
            </table>
          </div>
        </div>

        <!-- Sticky Trade Inspector & Live Leverage Workbench -->
        <aside class="card workbench" id="workbench" aria-label="Trade inspector">
          <div class="empty-state"><p>Select a signal to inspect levels and simulate leverage.</p></div>
        </aside>
      </div>
    </section>

    <!-- VIEW 2: BACKTEST & LEVERAGE LAB -->
    <section class="view" id="view-backtest">
      <div class="lab-grid">
        <div class="card">
          <div class="section-head">
            <h2>Strategy Win Rate &amp; Profit Factor</h2>
            <span class="section-sub">Walk-forward 1x baseline</span>
          </div>
          <div class="chart-pad"><canvas id="perfChart"></canvas></div>
        </div>

        <div class="card">
          <div class="section-head">
            <h2>Active Setups by Strategy</h2>
            <span class="section-sub">Long vs Short distribution</span>
          </div>
          <div class="chart-pad"><canvas id="signalsChart"></canvas></div>
        </div>
      </div>

      <div class="card" style="margin-bottom:18px">
        <div class="section-head">
          <h2>Walk-Forward Backtest Results</h2>
          <span class="section-sub" id="btSubLabel">Normalized % return net of 0.08% fee</span>
        </div>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Strategy</th>
                <th>TF</th>
                <th class="num">Coins</th>
                <th class="num">Trades</th>
                <th class="num">Avg Win Rate</th>
                <th class="num">Expectancy / Trade</th>
                <th class="num">Profit Factor</th>
                <th class="num">Sharpe</th>
                <th class="num">Max DD</th>
              </tr>
            </thead>
            <tbody id="btTbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="section-head">
          <h2>High-Leverage Survival Simulation (Isolated Margin)</h2>
          <span class="section-sub">Intra-candle adverse excursion liquidation check at 5% equity/trade</span>
        </div>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Strategy</th>
                <th>TF</th>
                <th class="num">5x Return &amp; Liqs</th>
                <th class="num">10x Return &amp; Liqs</th>
                <th class="num">20x Return &amp; Liqs</th>
                <th class="num">50x Return &amp; Liqs</th>
                <th class="num">50x Survival</th>
              </tr>
            </thead>
            <tbody id="levBtTbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- VIEW 3: POLYMARKET ARBITRAGE -->
    <section class="view" id="view-polymarket">
      <div class="card">
        <div class="section-head">
          <h2>Polymarket Binary Mispricing Scanner</h2>
          <span class="section-sub">Flags liquid binary markets where YES + NO diverges from 1.00 by &ge; 1.5%</span>
        </div>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Market</th>
                <th>Prices</th>
                <th class="num">Sum</th>
                <th class="num">Edge</th>
                <th>Action</th>
                <th class="num">24h Vol</th>
                <th class="num">Liquidity</th>
              </tr>
            </thead>
            <tbody id="pmTbody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <footer>
    <div>Auto-updated every {update_min} minutes via GitHub Actions. Educational research tool, not financial advice.</div>
    <div class="footer-links">
      <a href="signals.json" target="_blank" rel="noopener">signals.json</a>
      <a href="performance.json" target="_blank" rel="noopener">performance.json</a>
      <a href="summary.json" target="_blank" rel="noopener">summary.json</a>
      <a href="{repo_url}" target="_blank" rel="noopener">Source on GitHub</a>
    </div>
  </footer>

  <div class="toast" id="toast" role="status" aria-live="polite"></div>

  <script id="dashboard-data" type="application/json">{embedded_json}</script>
  <script>
    const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);
    const cryptoSignals = (DATA.signals || []).filter(s => s.strategy !== "polymarket_arb");
    const pmSignals = (DATA.signals || []).filter(s => s.strategy === "polymarket_arb");

    const state = {{
      view: "signals",
      search: "",
      direction: "all",
      strategy: "all",
      microOnly: false,
      sniperOnly: false,
      safeLevOnly: false,
      positiveBtOnly: false,
      confluenceOnly: false,
      mtfOnly: false,
      sortBy: "confidence",
      sortDir: "desc",
      selectedKey: null,
      simLev: 0,       // 0 = Auto Safe per setup, 1..100 = user leverage
      simMargin: 5     // Default $5 isolated margin (micro-capital <$10 friendly)
    }};

    let renderedRows = [];
    let chartsInitialized = false;

    function sigKey(s) {{ return `${{s.symbol}}|${{s.strategy}}|${{s.direction}}`; }}

    function esc(str) {{
      return String(str ?? "").replace(/[&<>"']/g, m => ({{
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

    function fmtStrat(name) {{
      return String(name || "").replace(/_/g, " ").replace(/\\b\\w/g, c => c.toUpperCase());
    }}

    function showToast(msg) {{
      const el = document.getElementById("toast");
      el.textContent = msg;
      el.classList.add("show");
      clearTimeout(window.__toastT);
      window.__toastT = setTimeout(() => el.classList.remove("show"), 2000);
    }}

    function computeSim(s, overrideLev, marginUsd) {{
      const entry = Number(s.entry_price || 0);
      const sl = Number(s.stop_loss || 0);
      const tp = Number(s.take_profit || 0);
      const dir = s.direction === "short" ? "short" : "long";
      const fut = s.metadata?.futures || {{}};
      const mmr = Number(fut.margin?.maintenance_pct || 0.5) / 100.0;
      const suggested = Number(fut.leverage?.suggested || 1);
      const maxSafe = Number(fut.leverage?.max_safe || 1);
      const lev = overrideLev > 0 ? overrideLev : suggested;

      const slDist = entry > 0 ? Math.abs(entry - sl) / entry : 0.05;
      const tpDist = entry > 0 ? Math.abs(tp - entry) / entry : 0.10;
      const liqPrice = dir === "long"
        ? Math.max(0, entry * (1 - 1 / lev + mmr))
        : entry * (1 + 1 / lev - mmr);
      const liqDistPct = entry > 0 ? (Math.abs(entry - liqPrice) / entry) * 100 : 0;
      const bufPct = sl > 0
        ? (dir === "long" ? ((sl - liqPrice) / sl) * 100 : ((liqPrice - sl) / sl) * 100)
        : 0;

      const slBeforeLiq = bufPct > 0;
      const status = !slBeforeLiq ? "rekt" : bufPct < 1.0 ? "tight" : "safe";
      const roeTpPct = tpDist * lev * 100;
      const roeSlPct = slBeforeLiq ? Math.max(-100, -slDist * lev * 100) : -100;
      const tpUsd = marginUsd * (roeTpPct / 100);
      const slUsd = marginUsd * (roeSlPct / 100);
      const notional = marginUsd * lev;
      const minNotional = Number(fut.min_notional_usd || (s.symbol === "BTCUSDT" ? 100 : s.symbol === "ETHUSDT" ? 20 : (s.symbol === "SOLUSDT" || s.symbol === "BNBUSDT") ? 10 : 5));
      const feeUsd = notional * 0.0009; // ~0.09% round-trip taker fee
      const netTpUsd = tpUsd - feeUsd;
      const netSlUsd = -Math.min(marginUsd, Math.abs(slUsd) + feeUsd);
      const meetsMinOrder = notional >= minNotional;

      return {{
        lev, suggested, maxSafe, liqPrice, liqDistPct, bufPct, slBeforeLiq, status,
        roeTpPct, roeSlPct, tpUsd, slUsd, netTpUsd, netSlUsd, feeUsd,
        notional, minNotional, meetsMinOrder,
        slDistPct: slDist * 100, tpDistPct: tpDist * 100
      }};
    }}

    function renderChrome() {{
      const reg = DATA.market_regime || {{}};
      const label = reg.regime || "Unknown";
      const dot = document.getElementById("regimeDot");
      dot.className = "regime-dot " + (label.includes("BULL") ? "bull" : label.includes("BEAR") ? "bear" : "neutral");
      const btcChg = Number(reg.btc_24h_pct || 0);
      const chgCls = btcChg >= 0 ? "pos" : "neg";
      document.getElementById("regimeText").innerHTML = reg.btc_price
        ? `<span class="mono">BTC $${{Number(reg.btc_price).toLocaleString("en-US", {{ maximumFractionDigits: 0 }})}}</span> <span class="mono ${{chgCls}}">${{btcChg >= 0 ? "+" : ""}}${{btcChg.toFixed(1)}}%</span> <span class="muted">${{esc(label)}}</span>`
        : esc(label);

      document.getElementById("tabCountSignals").textContent = cryptoSignals.length;
      document.getElementById("tabCountBt").textContent = Object.keys(DATA.strategy_summary || {{}}).length;
      document.getElementById("tabCountPm").textContent = pmSignals.length;

      const longs = cryptoSignals.filter(s => s.direction === "long").length;
      const shorts = cryptoSignals.filter(s => s.direction === "short").length;
      const posBt = cryptoSignals.filter(s => s.metadata?.positive_backtest).length;
      const microReady = cryptoSignals.filter(s => s.metadata?.futures?.micro_plan?.eligible_under_10).length;
      const ts = DATA.timestamp ? new Date(DATA.timestamp) : new Date();
      const updatedStr = ts.toISOString().replace("T", " ").slice(0, 16) + " UTC";

      document.getElementById("statusMetrics").innerHTML = `
        <span class="status-item">Scanned <strong>${{DATA.discovered_count || 0}}</strong> pairs</span>
        <span class="status-item">Entry &lt;$10 <strong>${{microReady}}</strong></span>
        <span class="status-item">Bias <strong class="pos">${{longs}}L</strong> / <strong class="neg">${{shorts}}S</strong></span>
        <span class="status-item">Positive backtest <strong>${{posBt}}</strong></span>
        <span class="status-item">Updated <strong class="mono">${{updatedStr}}</strong></span>
      `;
    }}

    function populateStrategySelect() {{
      const sel = document.getElementById("strategyFilter");
      const strats = [...new Set(cryptoSignals.map(s => s.strategy))].sort();
      strats.forEach(st => {{
        const opt = document.createElement("option");
        opt.value = st;
        opt.textContent = fmtStrat(st);
        sel.appendChild(opt);
      }});
    }}

    function getSortVal(s, key) {{
      const bt = s.metadata?.backtest || {{}};
      const fut = s.metadata?.futures || {{}};
      switch (key) {{
        case "symbol": return s.symbol;
        case "strategy": return s.strategy;
        case "entry": return Number(s.entry_price || 0);
        case "confidence": return Number(s.confidence || 0);
        case "max_safe": return Number(fut.leverage?.max_safe || 1);
        case "bt_exp": return Number(bt.expectancy ?? -999);
        default: return Number(s.confidence || 0);
      }}
    }}

    function renderSignalsList(skipWorkbench) {{
      const q = state.search.trim().toLowerCase();
      let rows = cryptoSignals.filter(s => {{
        if (state.direction !== "all" && s.direction !== state.direction) return false;
        if (state.strategy !== "all" && s.strategy !== state.strategy) return false;
        if (state.microOnly && !s.metadata?.futures?.micro_plan?.eligible_under_10) return false;
        if (state.sniperOnly && s.strategy !== "high_lev_sniper") return false;
        if (state.positiveBtOnly && !s.metadata?.positive_backtest) return false;
        if (state.confluenceOnly && ((s.metadata?.confluence?.count) || 1) < 2) return false;
        if (state.mtfOnly && !String(s.metadata?.mtf?.alignment || "").startsWith("aligned")) return false;
        if (state.safeLevOnly && !computeSim(s, state.simLev, state.simMargin).slBeforeLiq) return false;
        if (q) {{
          const hay = `${{s.symbol}} ${{s.strategy}} ${{s.metadata?.timeframe || ""}} ${{(s.metadata?.reasons || []).join(" ")}}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      rows.sort((a, b) => {{
        const va = getSortVal(a, state.sortBy);
        const vb = getSortVal(b, state.sortBy);
        if (typeof va === "string") return state.sortDir === "asc" ? va.localeCompare(vb) : vb.localeCompare(va);
        return state.sortDir === "asc" ? va - vb : vb - va;
      }});

      renderedRows = rows;
      if (!rows.some(r => sigKey(r) === state.selectedKey)) {{
        state.selectedKey = rows.length ? sigKey(rows[0]) : null;
      }}

      document.querySelectorAll("thead th.sortable").forEach(th => {{
        th.classList.toggle("sorted", th.dataset.sort === state.sortBy);
      }});

      const tbody = document.getElementById("signalsTbody");
      if (!rows.length) {{
        tbody.innerHTML = `<tr><td colspan="6"><div class="empty-state"><p>No setups match the active filters.</p><button class="btn" type="button" onclick="resetFilters()">Clear filters</button></div></td></tr>`;
        renderWorkbench();
        return;
      }}

      tbody.innerHTML = rows.map((s, idx) => {{
        const meta = s.metadata || {{}};
        const bt = meta.backtest || {{}};
        const mtf = meta.mtf || {{}};
        const conf = meta.confluence || {{ count: 1 }};
        const tf = meta.timeframe || "1h";
        const chg = Number(meta.change_24h_pct || 0);
        const sim = computeSim(s, state.simLev, state.simMargin);
        const confPct = Math.round(Number(s.confidence || 0) * 100);
        const confColor = confPct >= 75 ? "var(--long)" : confPct >= 60 ? "var(--accent)" : "var(--ink-muted)";
        const isSel = sigKey(s) === state.selectedKey;
        const mtfAligned = String(mtf.alignment || "").startsWith("aligned");

        const mp = meta.futures?.micro_plan;
        const microSub = mp
          ? (mp.eligible_under_10 ? `Min $${{mp.min_margin_usd}}` : `Min $${{mp.min_margin_usd}}`)
          : `Rec ${{sim.suggested}}x`;
        const levTag = state.simLev > 0
          ? (sim.status === "safe"
              ? `<span class="tag tag-long mono">${{sim.lev}}x Safe</span><div class="pair-sub mono" style="justify-content:flex-end">${{sim.meetsMinOrder ? "$" + sim.notional.toFixed(0) + " size" : "Min $" + sim.minNotional}}</div>`
              : sim.status === "tight"
              ? `<span class="tag tag-warn mono">${{sim.lev}}x Tight</span><div class="pair-sub mono" style="justify-content:flex-end">${{sim.meetsMinOrder ? "$" + sim.notional.toFixed(0) + " size" : "Min $" + sim.minNotional}}</div>`
              : `<span class="tag tag-rekt mono">${{sim.lev}}x Liq&lt;SL</span>`)
          : `<span class="mono" style="font-weight:600">${{sim.maxSafe}}x</span><div class="pair-sub mono" style="justify-content:flex-end">${{microSub}}</div>`;

        const btHtml = bt.total_trades
          ? `<div class="mono" style="font-weight:600">${{(Number(bt.win_rate || 0) * 100).toFixed(0)}}% WR</div>
             <div class="mono pair-sub ${{Number(bt.expectancy || 0) > 0 ? "pos" : "neg"}}" style="justify-content:flex-end">${{Number(bt.expectancy || 0) >= 0 ? "+" : ""}}${{(Number(bt.expectancy || 0) * 100).toFixed(2)}}%</div>`
          : `<span class="muted">—</span>`;

        return `
          <tr class="${{isSel ? "selected" : ""}}" data-idx="${{idx}}" onclick="selectRow(${{idx}})">
            <td>
              <div class="pair-name">
                <span>${{esc(s.symbol.replace(/USDT$/, ""))}}</span>
                <span class="muted" style="font-weight:500;font-size:.76rem">/USDT</span>
                ${{conf.count >= 2 ? `<span class="tag tag-accent">${{conf.count}}x</span>` : ""}}
              </div>
              <div class="pair-sub mono">
                <span class="${{chg >= 0 ? "pos" : "neg"}}">${{chg >= 0 ? "+" : ""}}${{chg.toFixed(1)}}%</span>
                <span>24h</span>
              </div>
            </td>
            <td>
              <div style="display:flex;align-items:center;gap:6px">
                <span class="tag ${{s.direction === "long" ? "tag-long" : "tag-short"}}">${{s.direction === "long" ? "Long" : "Short"}}</span>
                <span style="font-weight:600">${{esc(fmtStrat(s.strategy))}}</span>
              </div>
              <div class="pair-sub">
                <span class="mono">${{esc(tf)}}</span>
                ${{mtfAligned ? `<span class="pos">MTF aligned</span>` : mtf.tf_4h ? `<span>4h ${{esc(mtf.tf_4h)}}</span>` : ""}}
              </div>
            </td>
            <td class="num">
              <div class="mono" style="font-weight:600">${{fmtPrice(s.entry_price)}}</div>
              <div class="pair-sub mono" style="justify-content:flex-end">SL -${{sim.slDistPct.toFixed(1)}}%</div>
            </td>
            <td class="num">
              <div class="conf-meter">
                <div class="conf-track"><div class="conf-bar" style="width:${{confPct}}%;background:${{confColor}}"></div></div>
                <span class="mono" style="font-weight:600">${{confPct}}%</span>
              </div>
              <div class="pair-sub mono" style="justify-content:flex-end">${{Number(s.risk_reward || 0).toFixed(1)}}:1 R:R</div>
            </td>
            <td class="num">${{levTag}}</td>
            <td class="num">${{btHtml}}</td>
          </tr>
        `;
      }}).join("");

      if (!skipWorkbench) renderWorkbench();
    }}

    function renderPriceLadder(s, sim) {{
      const entry = Number(s.entry_price || 0);
      const sl = Number(s.stop_loss || 0);
      const tp = Number(s.take_profit || 0);
      const liq = Number(sim.liqPrice || 0);
      const beTrigger = s.direction === "long"
        ? entry + Math.abs(entry - sl) * 0.9
        : entry - Math.abs(entry - sl) * 0.9;
      const pts = [entry, sl, tp, liq].filter(x => x > 0);
      const minP = Math.min(...pts);
      const maxP = Math.max(...pts);
      const span = Math.max(maxP - minP, entry * 0.005);
      const padMin = minP - span * 0.08;
      const padSpan = span * 1.16;
      const posOf = p => Math.max(4, Math.min(96, ((p - padMin) / padSpan) * 100));

      const pEntry = posOf(entry);
      const pSl = posOf(sl);
      const pTp = posOf(tp);
      const pLiq = posOf(liq);

      const riskLeft = Math.min(pEntry, pSl);
      const riskWidth = Math.abs(pEntry - pSl);
      const rewLeft = Math.min(pEntry, pTp);
      const rewWidth = Math.abs(pEntry - pTp);

      return `
        <div class="ladder">
          <div style="display:flex;justify-content:space-between;font-size:.74rem;color:var(--ink-secondary)">
            <span>Price map (${{s.direction === "long" ? "Long" : "Short"}})</span>
            <span class="mono">R:R ${{Number(s.risk_reward || 0).toFixed(1)}}:1</span>
          </div>
          <div class="ladder-bar-wrap">
            <div class="ladder-rail"></div>
            <div class="ladder-risk-zone" style="left:${{riskLeft}}%;width:${{riskWidth}}%"></div>
            <div class="ladder-reward-zone" style="left:${{rewLeft}}%;width:${{rewWidth}}%"></div>

            <div class="ladder-pin" style="left:${{pLiq}}%">
              <div class="ladder-pin-label above" style="color:${{sim.slBeforeLiq ? "var(--warn)" : "var(--short)"}}">Liq</div>
              <div class="ladder-dot" style="background:${{sim.slBeforeLiq ? "var(--warn)" : "var(--short)"}}"></div>
            </div>
            <div class="ladder-pin" style="left:${{pSl}}%">
              <div class="ladder-dot" style="background:var(--short)"></div>
              <div class="ladder-pin-label below neg">SL</div>
            </div>
            <div class="ladder-pin" style="left:${{pEntry}}%">
              <div class="ladder-pin-label above">Entry</div>
              <div class="ladder-dot" style="background:var(--ink)"></div>
            </div>
            <div class="ladder-pin" style="left:${{pTp}}%">
              <div class="ladder-dot" style="background:var(--long)"></div>
              <div class="ladder-pin-label below pos">TP</div>
            </div>
          </div>

          <div class="price-grid" style="grid-template-columns:repeat(2,1fr)">
            <div class="price-cell">
              <div class="price-cell-k">Entry</div>
              <div class="price-cell-v">${{fmtPrice(entry)}}</div>
            </div>
            <div class="price-cell">
              <div class="price-cell-k">Stop Loss (-${{sim.slDistPct.toFixed(2)}}%)</div>
              <div class="price-cell-v neg">${{fmtPrice(sl)}}</div>
            </div>
            <div class="price-cell">
              <div class="price-cell-k">TP1 · Move SL to BE (0.9R)</div>
              <div class="price-cell-v warn">${{fmtPrice(beTrigger)}}</div>
            </div>
            <div class="price-cell">
              <div class="price-cell-k">TP2 · Final Target (+${{sim.tpDistPct.toFixed(2)}}%)</div>
              <div class="price-cell-v pos">${{fmtPrice(tp)}}</div>
            </div>
          </div>
        </div>
      `;
    }}

    function renderWorkbench() {{
      const wb = document.getElementById("workbench");
      const s = renderedRows.find(r => sigKey(r) === state.selectedKey);
      if (!s) {{
        wb.innerHTML = `<div class="empty-state"><p>Select a signal from the list to inspect levels, backtest stats, and simulate 1x–100x leverage.</p></div>`;
        return;
      }}

      const meta = s.metadata || {{}};
      const fut = meta.futures || {{}};
      const bt = meta.backtest || {{}};
      const mtf = meta.mtf || {{}};
      const conf = meta.confluence || {{ count: 1, strategies: [] }};
      const tf = meta.timeframe || "1h";
      const sim = computeSim(s, state.simLev, state.simMargin);
      const tvUrl = `https://www.tradingview.com/chart/?symbol=BINANCE:${{encodeURIComponent(s.symbol)}}&interval=${{tf === "15m" ? "15" : "60"}}`;

      const safetyCopy = sim.status === "safe"
        ? `Stop loss triggers safely before liquidation (+${{sim.bufPct.toFixed(2)}}% buffer)`
        : sim.status === "tight"
        ? `Tight buffer: liquidation sits only +${{sim.bufPct.toFixed(2)}}% past stop loss`
        : `Danger: liquidated at ${{fmtPrice(sim.liqPrice)}} before stop loss triggers`;

      const presets = [
        {{ v: 0, label: "Auto" }},
        {{ v: 5, label: "5x" }},
        {{ v: 10, label: "10x" }},
        {{ v: 20, label: "20x" }},
        {{ v: 50, label: "50x" }},
        {{ v: 100, label: "100x", danger: true }}
      ];
      const marginPresets = [2, 5, 8, 20, 100];
      const mp = fut.micro_plan || null;

      function buildMicroStatusHtml(simObj) {{
        if (!simObj.meetsMinOrder) {{
          return `
            <div class="micro-status blocked" id="wbMicroStatus">
              <span>Size <strong>$${{simObj.notional.toFixed(1)}}</strong> &lt; exchange min <strong>$${{simObj.minNotional}}</strong>. Raise margin or lev.</span>
              ${{mp ? `<button type="button" class="micro-apply-btn" onclick="applyMicroPlan()">Use $${{mp.recommended_margin_usd}} @ ${{mp.recommended_leverage}}x</button>` : ""}}
            </div>
          `;
        }}
        const feePctOfTp = simObj.tpUsd > 0 ? (simObj.feeUsd / simObj.tpUsd * 100) : 0;
        const feeNote = feePctOfTp > 20 ? ` · <span class="warn">Fee eats ${{feePctOfTp.toFixed(0)}}% of TP</span>` : "";
        return `
          <div class="micro-status" id="wbMicroStatus">
            <span>Min order $${{simObj.minNotional}} OK · Est. fee <span class="mono">$${{simObj.feeUsd.toFixed(3)}}</span>${{feeNote}}</span>
            ${{mp && mp.eligible_under_10 ? `<button type="button" class="micro-apply-btn" onclick="applyMicroPlan()">Micro $${{mp.recommended_margin_usd}} @ ${{mp.recommended_leverage}}x</button>` : ""}}
          </div>
        `;
      }}

      const tierList = [5, 10, 20, 50, 100];
      const tierRowsHtml = tierList.map(lv => {{
        const ts = computeSim(s, lv, state.simMargin);
        const stTag = !ts.meetsMinOrder
          ? `<span class="warn">&lt;$${{ts.minNotional}}</span>`
          : ts.status === "safe"
          ? `<span class="pos">Safe</span>`
          : ts.status === "tight"
          ? `<span class="warn">Tight</span>`
          : `<span class="neg">Liq&lt;SL</span>`;
        return `
          <tr onclick="setWorkbenchLev(${{lv}})" title="Click to apply ${{lv}}x">
            <td><strong>${{lv}}x</strong></td>
            <td>${{fmtPrice(ts.liqPrice)}}</td>
            <td class="pos">+$${{ts.netTpUsd.toFixed(2)}}</td>
            <td class="neg">-$${{Math.abs(ts.netSlUsd).toFixed(2)}}</td>
            <td>${{stTag}}</td>
          </tr>
        `;
      }}).join("");

      const fundRate = Number(fut.funding?.rate_8h_pct || 0);
      const fundLive = String(fut.funding?.source || "").startsWith("live:");
      const reasons = (meta.reasons || []).map(r => `<span class="reason-pill">${{esc(r)}}</span>`).join("");

      const fta = meta.full_ta || null;
      let fullTaSectionHtml = "";
      if (fta && fta.indicators) {{
        const cats = fta.category_scores || {{}};
        const ind = fta.indicators || {{}};
        const vp = fta.volume_profile || {{}};
        const fib = fta.fibonacci || {{}};
        const st = fta.structure || {{}};
        const score = Number(fta.score || 50);
        const ratingCls = score >= 58 ? "tag-long" : score <= 42 ? "tag-short" : "tag-neutral";
        const scColor = v => v >= 58 ? "pos" : v <= 42 ? "neg" : "";

        const eventTags = [];
        if (st.bos && st.bos !== "none") eventTags.push(`<span class="tag ${{st.bos.includes("bull") ? "tag-long" : "tag-short"}}">${{esc(st.bos.replace(/_/g, " "))}}</span>`);
        if (st.wyckoff && st.wyckoff !== "none") eventTags.push(`<span class="tag ${{st.wyckoff.includes("bull") ? "tag-long" : "tag-short"}}">Wyckoff ${{esc(st.wyckoff.replace(/_/g, " "))}}</span>`);
        if (st.divergence && st.divergence !== "none") eventTags.push(`<span class="tag ${{st.divergence.includes("bull") ? "tag-long" : "tag-short"}}">${{esc(st.divergence.replace(/_/g, " "))}}</span>`);
        if (st.candle_pattern && st.candle_pattern !== "none") eventTags.push(`<span class="tag tag-accent">${{esc(st.candle_pattern.replace(/_/g, " "))}}</span>`);
        if (fib.in_golden_pocket) eventTags.push(`<span class="tag tag-accent">Fib Golden Pocket</span>`);

        fullTaSectionHtml = `
          <div class="wb-section">
            <div class="wb-label">
              <span>Full technical &amp; structure analysis</span>
              <span class="tag ${{ratingCls}} mono">${{esc(fta.rating)}} · ${{score}}/100</span>
            </div>
            <div class="ta-score-grid">
              <div class="ta-mini"><div class="ta-mini-k">Trend</div><div class="ta-mini-v ${{scColor(cats.trend)}}">${{cats.trend ?? "—"}}</div></div>
              <div class="ta-mini"><div class="ta-mini-k">Structure</div><div class="ta-mini-v ${{scColor(cats.structure)}}">${{cats.structure ?? "—"}}</div></div>
              <div class="ta-mini"><div class="ta-mini-k">Momentum</div><div class="ta-mini-v ${{scColor(cats.momentum)}}">${{cats.momentum ?? "—"}}</div></div>
              <div class="ta-mini"><div class="ta-mini-k">Volume</div><div class="ta-mini-v ${{scColor(cats.volume)}}">${{cats.volume ?? "—"}}</div></div>
            </div>

            <div class="ta-grid mono">
              <div class="ta-cell"><span>Supertrend</span><span class="${{ind.supertrend === "bull" ? "pos" : "neg"}}">${{esc(ind.supertrend)}}</span></div>
              <div class="ta-cell"><span>Ichimoku</span><span class="${{ind.ichimoku === "above_cloud" ? "pos" : ind.ichimoku === "below_cloud" ? "neg" : "warn"}}">${{ind.ichimoku === "above_cloud" ? "Above" : ind.ichimoku === "below_cloud" ? "Below" : "Cloud"}}</span></div>
              <div class="ta-cell"><span>PSAR</span><span class="${{ind.psar === "bull" ? "pos" : "neg"}}">${{esc(ind.psar)}}</span></div>
              <div class="ta-cell"><span>RSI 14</span><span>${{ind.rsi_14}}</span></div>
              <div class="ta-cell"><span>MFI 14</span><span>${{ind.mfi_14}}</span></div>
              <div class="ta-cell"><span>ADX 14</span><span>${{ind.adx_14}}</span></div>
              <div class="ta-cell"><span>KDJ</span><span>${{esc(ind.kdj)}}</span></div>
              <div class="ta-cell"><span>CCI</span><span>${{ind.cci_14}}</span></div>
              <div class="ta-cell"><span>OBV</span><span class="${{ind.obv_bias === "bull" ? "pos" : "neg"}}">${{esc(ind.obv_bias)}}</span></div>
            </div>

            <div class="kv-list" style="margin-top:10px">
              <div class="kv-item"><span>Vol Profile POC</span><span class="mono">${{fmtPrice(vp.poc)}}</span></div>
              <div class="kv-item"><span>VAH / VAL</span><span class="mono">${{fmtPrice(vp.vah)}} / ${{fmtPrice(vp.val)}}</span></div>
              <div class="kv-item"><span>Fib 0.618 / Zone</span><span class="mono">${{fmtPrice(fib.fib_618)}} (${{esc(fib.zone || "mid")}})</span></div>
              <div class="kv-item"><span>Market structure</span><span class="mono">${{esc(st.structure || "—")}}</span></div>
              <div class="kv-item"><span>Support / Res</span><span class="mono">${{fmtPrice(st.nearest_support)}} / ${{fmtPrice(st.nearest_resistance)}}</span></div>
              <div class="kv-item"><span>Aroon Up/Dn</span><span class="mono">${{esc(ind.aroon || "—")}}</span></div>
            </div>
            ${{eventTags.length ? `<div class="reasons-list">${{eventTags.join("")}}</div>` : ""}}
          </div>
        `;
      }}

      wb.innerHTML = `
        <div class="wb-header">
          <div>
            <div class="wb-symbol">
              <span>${{esc(s.symbol)}}</span>
              <span class="tag ${{s.direction === "long" ? "tag-long" : "tag-short"}}">${{s.direction === "long" ? "Long" : "Short"}}</span>
            </div>
            <div class="wb-meta">${{esc(fmtStrat(s.strategy))}} &middot; ${{esc(tf)}} timeframe${{conf.count >= 2 ? ` &middot; ${{conf.count}} strategies agree` : ""}}</div>
          </div>
          <div class="wb-actions">
            <a class="btn" href="${{tvUrl}}" target="_blank" rel="noopener">Chart ↗</a>
            <button class="btn btn-primary" type="button" onclick="copyCurrentSetup()">Copy setup</button>
          </div>
        </div>

        <div class="wb-section" id="wbLadderWrap">
          ${{renderPriceLadder(s, sim)}}
        </div>

        <div class="wb-section">
          <div class="wb-label">
            <span>Leverage &amp; risk simulator</span>
            <span class="mono" id="wbActiveLevLabel">Active: <strong>${{sim.lev}}x</strong> (Max safe ${{sim.maxSafe}}x)</span>
          </div>
          <div class="lev-controls">
            <div class="lev-presets" id="wbPresets">
              ${{presets.map(p => `<button type="button" data-lev="${{p.v}}" class="lev-btn ${{p.danger ? "danger" : ""}} ${{state.simLev === p.v ? "active" : ""}}" onclick="setWorkbenchLev(${{p.v}})">${{p.label}}</button>`).join("")}}
            </div>

            <div class="margin-presets" id="wbMarginPresets">
              ${{marginPresets.map(m => `<button type="button" data-margin="${{m}}" class="lev-btn ${{state.simMargin === m ? "active" : ""}}" onclick="setWorkbenchMargin(${{m}}, true)">$${{m}}</button>`).join("")}}
            </div>

            <div class="slider-row">
              <input id="wbLevSlider" type="range" min="0" max="100" step="1" value="${{state.simLev}}" aria-label="Leverage slider" oninput="setWorkbenchLev(Number(this.value), true)" />
              <label class="margin-input-wrap" title="Isolated margin per trade in USDT (supports $1+)">
                <span class="muted">$</span>
                <input id="wbMarginInput" type="number" min="1" max="1000000" step="0.5" value="${{state.simMargin}}" aria-label="Margin in USDT" oninput="setWorkbenchMargin(Number(this.value))" />
              </label>
            </div>

            ${{buildMicroStatusHtml(sim)}}

            <div class="safety-banner ${{sim.status}}" id="wbSafetyBanner">
              <span>${{safetyCopy}}</span>
              <span class="mono" style="font-weight:700">${{fmtPrice(sim.liqPrice)}}</span>
            </div>

            <div class="sim-outcome" id="wbOutcome">
              <div class="outcome-box">
                <div class="outcome-k">Net profit at TP (after fee)</div>
                <div class="outcome-v pos">${{sim.netTpUsd >= 0 ? "+" : ""}}$${{sim.netTpUsd.toFixed(2)}}</div>
                <div class="outcome-sub">+${{sim.roeTpPct.toFixed(1)}}% ROE &middot; $${{sim.notional.toFixed(1)}} size</div>
              </div>
              <div class="outcome-box">
                <div class="outcome-k">Net loss at SL (incl. fee)</div>
                <div class="outcome-v neg">-$${{Math.abs(sim.netSlUsd).toFixed(2)}}</div>
                <div class="outcome-sub">${{Math.min(100, (Math.abs(sim.netSlUsd) / Math.max(state.simMargin, 0.01) * 100)).toFixed(0)}}% of margin &middot; ${{fut.margin?.mode || "isolated"}}</div>
              </div>
            </div>
          </div>
        </div>

        <div class="wb-section">
          <div class="wb-label">
            <span>Tier comparison (click row to apply)</span>
            <span class="mono" id="wbTierMargin">$${{state.simMargin}} margin</span>
          </div>
          <table class="tier-mini">
            <thead>
              <tr><th>Lev</th><th>Liq price</th><th>TP ($)</th><th>SL ($)</th><th>Check</th></tr>
            </thead>
            <tbody id="wbTierTbody">${{tierRowsHtml}}</tbody>
          </table>
        </div>

        ${{fullTaSectionHtml}}

        <div class="wb-section">
          <div class="wb-label"><span>Market context &amp; historical edge</span></div>
          <div class="kv-list">
            <div class="kv-item"><span>Funding (8h)</span><span class="mono">${{fundRate >= 0 ? "+" : ""}}${{fundRate.toFixed(4)}}% ${{fundLive ? "(Live)" : ""}}</span></div>
            <div class="kv-item"><span>Open interest</span><span class="mono">${{fmtUsd(fut.open_interest_usd)}}</span></div>
            <div class="kv-item"><span>4h / 1d trend</span><span class="mono">${{esc(mtf.tf_4h || "—")}} / ${{esc(mtf.tf_1d || "—")}}</span></div>
            <div class="kv-item"><span>Backtest WR</span><span class="mono">${{bt.total_trades ? (Number(bt.win_rate || 0) * 100).toFixed(1) + "% (" + bt.total_trades + "t)" : "No history"}}</span></div>
            <div class="kv-item"><span>Expectancy</span><span class="mono ${{Number(bt.expectancy || 0) > 0 ? "pos" : "neg"}}">${{bt.total_trades ? (Number(bt.expectancy || 0) >= 0 ? "+" : "") + (Number(bt.expectancy || 0) * 100).toFixed(2) + "%" : "—"}}</span></div>
            <div class="kv-item"><span>Confluence</span><span class="mono">${{conf.count >= 2 ? esc((conf.strategies || []).join(", ")) : "Single strategy"}}</span></div>
          </div>
          ${{reasons ? `<div class="reasons-list">${{reasons}}</div>` : ""}}
        </div>
      `;
    }}

    function renderBacktestLab() {{
      const entries = Object.entries(DATA.strategy_summary || {{}})
        .sort((a, b) => (b[1].avg_exp || 0) - (a[1].avg_exp || 0));

      document.getElementById("btTbody").innerHTML = entries.length
        ? entries.map(([name, st]) => `
            <tr style="cursor:default">
              <td><strong>${{esc(fmtStrat(name))}}</strong></td>
              <td class="mono muted">${{esc(st.timeframe || "1h")}}</td>
              <td class="num mono">${{st.count}}</td>
              <td class="num mono">${{st.total_trades || 0}}</td>
              <td class="num mono">${{(Number(st.avg_wr || 0) * 100).toFixed(1)}}%</td>
              <td class="num mono ${{Number(st.avg_exp || 0) >= 0 ? "pos" : "neg"}}">${{Number(st.avg_exp || 0) >= 0 ? "+" : ""}}${{(Number(st.avg_exp || 0) * 100).toFixed(2)}}%</td>
              <td class="num mono">${{Number(st.avg_pf || 0).toFixed(2)}}</td>
              <td class="num mono">${{Number(st.avg_sharpe || 0).toFixed(2)}}</td>
              <td class="num mono neg">${{(Number(st.avg_dd || 0) * 100).toFixed(1)}}%</td>
            </tr>
          `).join("")
        : `<tr><td colspan="9"><div class="empty-state">No walk-forward backtests available yet.</div></td></tr>`;

      function cellLev(obj) {{
        if (!obj) return `<span class="muted">—</span>`;
        const ret = Number(obj.avg_ret_pct || 0);
        const liqs = Number(obj.total_liqs || 0);
        const pct = (Number(obj.liq_rate || 0) * 100).toFixed(1);
        return `
          <div class="mono ${{ret >= 0 ? "pos" : "neg"}}">${{ret >= 0 ? "+" : ""}}${{ret.toFixed(1)}}%</div>
          <div class="pair-sub mono" style="justify-content:flex-end;color:${{liqs > 0 ? "var(--short)" : "var(--long)"}}">${{liqs}} liq (${{pct}}%)</div>
        `;
      }}

      document.getElementById("levBtTbody").innerHTML = entries.length
        ? entries.map(([name, st]) => {{
            const ls = st.leverage_sim || {{}};
            const surv = ls["50x"] ? Math.round(Number(ls["50x"].survival_rate || 0) * 100) : null;
            const tagCls = surv === null ? "tag-neutral" : surv >= 70 ? "tag-long" : surv >= 40 ? "tag-warn" : "tag-rekt";
            return `
              <tr style="cursor:default">
                <td><strong>${{esc(fmtStrat(name))}}</strong></td>
                <td class="mono muted">${{esc(st.timeframe || "1h")}}</td>
                <td class="num">${{cellLev(ls["5x"])}}</td>
                <td class="num">${{cellLev(ls["10x"])}}</td>
                <td class="num">${{cellLev(ls["20x"])}}</td>
                <td class="num">${{cellLev(ls["50x"])}}</td>
                <td class="num"><span class="tag ${{tagCls}} mono">${{surv !== null ? surv + "%" : "—"}}</span></td>
              </tr>
            `;
          }}).join("")
        : `<tr><td colspan="7"><div class="empty-state">No leveraged backtest data available.</div></td></tr>`;
    }}

    function renderPolymarketView() {{
      const tbody = document.getElementById("pmTbody");
      if (!pmSignals.length) {{
        tbody.innerHTML = `<tr><td colspan="7"><div class="empty-state"><p>No active binary mispricings (&ge; 1.5% edge) detected in this scan.</p><span class="muted">Polymarket Gamma API is checked automatically every {update_min} minutes.</span></div></td></tr>`;
        return;
      }}
      tbody.innerHTML = pmSignals.map(s => {{
        const m = s.metadata || {{}};
        const url = m.slug ? `https://polymarket.com/event/${{encodeURIComponent(m.slug)}}` : "https://polymarket.com";
        const prices = Object.entries(m.prices || {{}}).map(([k, v]) => `${{k}} ${{Number(v).toFixed(3)}}`).join(" / ");
        return `
          <tr style="cursor:default">
            <td style="white-space:normal;max-width:340px"><a href="${{url}}" target="_blank" rel="noopener" style="font-weight:600">${{esc(m.market_question || s.symbol)}} ↗</a></td>
            <td class="mono">${{esc(prices)}}</td>
            <td class="num mono">${{Number(m.prob_sum || 0).toFixed(4)}}</td>
            <td class="num mono pos"><strong>+${{Number(m.edge_pct || 0).toFixed(2)}}%</strong></td>
            <td><span class="tag tag-long">${{esc(String(s.direction || "").replace(/_/g, " "))}}</span></td>
            <td class="num mono">${{fmtUsd(m.volume_24h)}}</td>
            <td class="num mono">${{fmtUsd(m.liquidity)}}</td>
          </tr>
        `;
      }}).join("");
    }}

    function initCharts() {{
      if (chartsInitialized || typeof Chart === "undefined") return;
      chartsInitialized = true;
      const style = getComputedStyle(document.documentElement);
      const muted = style.getPropertyValue("--ink-secondary").trim() || "#98a2b3";
      const grid = style.getPropertyValue("--border").trim() || "#252b37";
      Chart.defaults.color = muted;
      Chart.defaults.borderColor = grid;

      const entries = Object.entries(DATA.strategy_summary || {{}});
      if (entries.length) {{
        new Chart(document.getElementById("perfChart"), {{
          type: "bar",
          data: {{
            labels: entries.map(([k]) => fmtStrat(k)),
            datasets: [
              {{
                label: "Win Rate (%)",
                data: entries.map(([, v]) => Number((v.avg_wr * 100).toFixed(1))),
                backgroundColor: "#e5a93c",
                borderRadius: 4
              }},
              {{
                label: "Profit Factor (×20)",
                data: entries.map(([, v]) => Number(Math.min(100, v.avg_pf * 20).toFixed(1))),
                backgroundColor: "#22c55e",
                borderRadius: 4
              }}
            ]
          }},
          options: {{
            responsive: true,
            maintainAspectRatio: false,
            scales: {{ y: {{ beginAtZero: true, max: 100 }} }}
          }}
        }});
      }}

      const strats = [...new Set(cryptoSignals.map(s => s.strategy))];
      if (strats.length) {{
        new Chart(document.getElementById("signalsChart"), {{
          type: "bar",
          data: {{
            labels: strats.map(fmtStrat),
            datasets: [
              {{
                label: "Long",
                data: strats.map(st => cryptoSignals.filter(s => s.strategy === st && s.direction === "long").length),
                backgroundColor: "#22c55e",
                borderRadius: 4
              }},
              {{
                label: "Short",
                data: strats.map(st => cryptoSignals.filter(s => s.strategy === st && s.direction === "short").length),
                backgroundColor: "#ef4444",
                borderRadius: 4
              }}
            ]
          }},
          options: {{
            responsive: true,
            maintainAspectRatio: false,
            scales: {{ x: {{ stacked: true }}, y: {{ stacked: true, beginAtZero: true, ticks: {{ precision: 0 }} }} }}
          }}
        }});
      }}
    }}

    // Interactive Actions
    window.selectRow = function(idx) {{
      if (!renderedRows[idx]) return;
      state.selectedKey = sigKey(renderedRows[idx]);
      renderSignalsList();
    }};

    function updateWorkbenchLiveOutputs() {{
      const s = renderedRows.find(r => sigKey(r) === state.selectedKey);
      if (!s) return;
      const fut = s.metadata?.futures || {{}};
      const sim = computeSim(s, state.simLev, state.simMargin);

      const ladderWrap = document.getElementById("wbLadderWrap");
      if (ladderWrap) ladderWrap.innerHTML = renderPriceLadder(s, sim);

      const lbl = document.getElementById("wbActiveLevLabel");
      if (lbl) lbl.innerHTML = `Active: <strong>${{sim.lev}}x</strong> (Max safe ${{sim.maxSafe}}x)`;

      const slider = document.getElementById("wbLevSlider");
      if (slider && Number(slider.value) !== state.simLev) slider.value = state.simLev;

      document.querySelectorAll("#wbPresets .lev-btn").forEach(btn => {{
        btn.classList.toggle("active", Number(btn.dataset.lev) === state.simLev);
      }});
      document.querySelectorAll("#wbMarginPresets .lev-btn").forEach(btn => {{
        btn.classList.toggle("active", Number(btn.dataset.margin) === state.simMargin);
      }});
      const mInput = document.getElementById("wbMarginInput");
      if (mInput && document.activeElement !== mInput && Number(mInput.value) !== state.simMargin) {{
        mInput.value = state.simMargin;
      }}

      const mp = fut.micro_plan || null;
      const microEl = document.getElementById("wbMicroStatus");
      if (microEl) {{
        if (!sim.meetsMinOrder) {{
          microEl.className = "micro-status blocked";
          microEl.innerHTML = `<span>Size <strong>$${{sim.notional.toFixed(1)}}</strong> &lt; exchange min <strong>$${{sim.minNotional}}</strong>. Raise margin or lev.</span>` +
            (mp ? `<button type="button" class="micro-apply-btn" onclick="applyMicroPlan()">Use $${{mp.recommended_margin_usd}} @ ${{mp.recommended_leverage}}x</button>` : "");
        }} else {{
          const feePctOfTp = sim.tpUsd > 0 ? (sim.feeUsd / sim.tpUsd * 100) : 0;
          const feeNote = feePctOfTp > 20 ? ` · <span class="warn">Fee eats ${{feePctOfTp.toFixed(0)}}% of TP</span>` : "";
          microEl.className = "micro-status";
          microEl.innerHTML = `<span>Min order $${{sim.minNotional}} OK · Est. fee <span class="mono">$${{sim.feeUsd.toFixed(3)}}</span>${{feeNote}}</span>` +
            (mp && mp.eligible_under_10 ? `<button type="button" class="micro-apply-btn" onclick="applyMicroPlan()">Micro $${{mp.recommended_margin_usd}} @ ${{mp.recommended_leverage}}x</button>` : "");
        }}
      }}

      const safetyCopy = sim.status === "safe"
        ? `Stop loss triggers safely before liquidation (+${{sim.bufPct.toFixed(2)}}% buffer)`
        : sim.status === "tight"
        ? `Tight buffer: liquidation sits only +${{sim.bufPct.toFixed(2)}}% past stop loss`
        : `Danger: liquidated at ${{fmtPrice(sim.liqPrice)}} before stop loss triggers`;

      const banner = document.getElementById("wbSafetyBanner");
      if (banner) {{
        banner.className = `safety-banner ${{sim.status}}`;
        banner.innerHTML = `<span>${{safetyCopy}}</span><span class="mono" style="font-weight:700">${{fmtPrice(sim.liqPrice)}}</span>`;
      }}

      const outcome = document.getElementById("wbOutcome");
      if (outcome) {{
        outcome.innerHTML = `
          <div class="outcome-box">
            <div class="outcome-k">Net profit at TP (after fee)</div>
            <div class="outcome-v pos">${{sim.netTpUsd >= 0 ? "+" : ""}}$${{sim.netTpUsd.toFixed(2)}}</div>
            <div class="outcome-sub">+${{sim.roeTpPct.toFixed(1)}}% ROE &middot; $${{sim.notional.toFixed(1)}} size</div>
          </div>
          <div class="outcome-box">
            <div class="outcome-k">Net loss at SL (incl. fee)</div>
            <div class="outcome-v neg">-$${{Math.abs(sim.netSlUsd).toFixed(2)}}</div>
            <div class="outcome-sub">${{Math.min(100, (Math.abs(sim.netSlUsd) / Math.max(state.simMargin, 0.01) * 100)).toFixed(0)}}% of margin &middot; ${{fut.margin?.mode || "isolated"}}</div>
          </div>
        `;
      }}

      const tm = document.getElementById("wbTierMargin");
      if (tm) tm.textContent = `$${{state.simMargin}} margin`;

      const tierTbody = document.getElementById("wbTierTbody");
      if (tierTbody) {{
        tierTbody.innerHTML = [5, 10, 20, 50, 100].map(lv => {{
          const ts = computeSim(s, lv, state.simMargin);
          const stTag = !ts.meetsMinOrder
            ? `<span class="warn">&lt;$${{ts.minNotional}}</span>`
            : ts.status === "safe"
            ? `<span class="pos">Safe</span>`
            : ts.status === "tight"
            ? `<span class="warn">Tight</span>`
            : `<span class="neg">Liq&lt;SL</span>`;
          return `
            <tr onclick="setWorkbenchLev(${{lv}})" title="Click to apply ${{lv}}x">
              <td><strong>${{lv}}x</strong></td>
              <td>${{fmtPrice(ts.liqPrice)}}</td>
              <td class="pos">+$${{ts.netTpUsd.toFixed(2)}}</td>
              <td class="neg">-$${{Math.abs(ts.netSlUsd).toFixed(2)}}</td>
              <td>${{stTag}}</td>
            </tr>
          `;
        }}).join("");
      }}

      if (state.safeLevOnly) {{
        renderSignalsTableOnly();
      }} else {{
        document.querySelectorAll("#signalsTbody tr[data-idx]").forEach(tr => {{
          const rowSig = renderedRows[Number(tr.dataset.idx)];
          if (!rowSig) return;
          const rSim = computeSim(rowSig, state.simLev, state.simMargin);
          const rMp = rowSig.metadata?.futures?.micro_plan;
          const cell = tr.children[4];
          if (!cell) return;
          cell.innerHTML = state.simLev > 0
            ? (rSim.status === "safe"
                ? `<span class="tag tag-long mono">${{rSim.lev}}x Safe</span><div class="pair-sub mono" style="justify-content:flex-end">${{rSim.meetsMinOrder ? "$" + rSim.notional.toFixed(0) + " size" : "Min $" + rSim.minNotional}}</div>`
                : rSim.status === "tight"
                ? `<span class="tag tag-warn mono">${{rSim.lev}}x Tight</span><div class="pair-sub mono" style="justify-content:flex-end">${{rSim.meetsMinOrder ? "$" + rSim.notional.toFixed(0) + " size" : "Min $" + rSim.minNotional}}</div>`
                : `<span class="tag tag-rekt mono">${{rSim.lev}}x Liq&lt;SL</span>`)
            : `<span class="mono" style="font-weight:600">${{rSim.maxSafe}}x</span><div class="pair-sub mono" style="justify-content:flex-end">${{rMp ? "Min $" + rMp.min_margin_usd : "Rec " + rSim.suggested + "x"}}</div>`;
        }});
      }}
    }}

    function renderSignalsTableOnly() {{
      const prevKey = state.selectedKey;
      renderSignalsList(true);
      if (state.selectedKey !== prevKey) renderWorkbench();
    }}

    window.setWorkbenchLev = function(lev, fromSlider) {{
      state.simLev = Math.max(0, Math.min(100, Number(lev) || 0));
      updateWorkbenchLiveOutputs();
    }};

    window.setWorkbenchMargin = function(val, fromPreset) {{
      const parsed = Number(val);
      if (!Number.isFinite(parsed) || parsed < 0.5) return;
      state.simMargin = Math.max(1, Math.min(1000000, parsed));
      updateWorkbenchLiveOutputs();
    }};

    window.applyMicroPlan = function() {{
      const s = renderedRows.find(r => sigKey(r) === state.selectedKey);
      const mp = s?.metadata?.futures?.micro_plan;
      if (!mp) return;
      state.simMargin = mp.recommended_margin_usd;
      state.simLev = mp.recommended_leverage;
      updateWorkbenchLiveOutputs();
      showToast(`Applied micro setup: $${{mp.recommended_margin_usd}} @ ${{mp.recommended_leverage}}x`);
    }};

    window.copyCurrentSetup = function() {{
      const s = renderedRows.find(r => sigKey(r) === state.selectedKey);
      if (!s) return;
      const sim = computeSim(s, state.simLev, state.simMargin);
      const text = `${{s.direction.toUpperCase()}} ${{s.symbol}} (${{s.strategy}} ${{s.metadata?.timeframe || "1h"}}) | Entry ${{fmtPrice(s.entry_price)}} | SL ${{fmtPrice(s.stop_loss)}} | TP ${{fmtPrice(s.take_profit)}} | ${{sim.lev}}x (Liq ${{fmtPrice(sim.liqPrice)}}, ${{sim.status.toUpperCase()}}) | Margin $${{state.simMargin}}`;
      navigator.clipboard?.writeText(text).then(() => showToast("Setup copied to clipboard"));
    }};

    window.resetFilters = function() {{
      state.search = "";
      state.direction = "all";
      state.strategy = "all";
      state.microOnly = false;
      state.sniperOnly = false;
      state.safeLevOnly = false;
      state.positiveBtOnly = false;
      state.confluenceOnly = false;
      state.mtfOnly = false;
      document.getElementById("searchInput").value = "";
      document.getElementById("strategyFilter").value = "all";
      document.querySelectorAll(".seg-btn").forEach(b => b.classList.toggle("active", b.dataset.dir === "all"));
      ["microChip", "sniperChip", "safeLevChip", "posBtChip", "confChip", "mtfChip"].forEach(id => document.getElementById(id).classList.remove("active"));
      renderSignalsList();
    }};

    // View tabs
    document.querySelectorAll(".nav-tab").forEach(tab => {{
      tab.addEventListener("click", () => {{
        const target = tab.dataset.view;
        state.view = target;
        document.querySelectorAll(".nav-tab").forEach(t => {{
          const active = t.dataset.view === target;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", String(active));
        }});
        document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + target));
        if (target === "backtest") initCharts();
      }});
    }});

    // Theme toggle with localStorage persistence
    const savedTheme = localStorage.getItem("screener-theme");
    if (savedTheme === "light" || savedTheme === "dark") {{
      document.documentElement.setAttribute("data-theme", savedTheme);
    }}
    document.getElementById("themeToggle").addEventListener("click", () => {{
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("screener-theme", next);
    }});

    // Filter listeners
    document.getElementById("searchInput").addEventListener("input", e => {{ state.search = e.target.value; renderSignalsList(); }});
    document.getElementById("strategyFilter").addEventListener("change", e => {{ state.strategy = e.target.value; renderSignalsList(); }});
    document.querySelectorAll(".seg-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        state.direction = btn.dataset.dir;
        document.querySelectorAll(".seg-btn").forEach(b => b.classList.toggle("active", b === btn));
        renderSignalsList();
      }});
    }});
    function wireChip(id, prop) {{
      document.getElementById(id).addEventListener("click", e => {{
        state[prop] = !state[prop];
        e.currentTarget.classList.toggle("active", state[prop]);
        renderSignalsList();
      }});
    }}
    document.getElementById("microChip").addEventListener("click", e => {{
      state.microOnly = !state.microOnly;
      e.currentTarget.classList.toggle("active", state.microOnly);
      if (state.microOnly && state.simMargin >= 10) {{
        state.simMargin = 5;
      }}
      renderSignalsList();
    }});
    wireChip("sniperChip", "sniperOnly");
    wireChip("safeLevChip", "safeLevOnly");
    wireChip("posBtChip", "positiveBtOnly");
    wireChip("confChip", "confluenceOnly");
    wireChip("mtfChip", "mtfOnly");
    document.getElementById("resetFiltersBtn").addEventListener("click", window.resetFilters);

    document.querySelectorAll("thead th.sortable").forEach(th => {{
      th.addEventListener("click", () => {{
        const key = th.dataset.sort;
        if (state.sortBy === key) state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        else {{ state.sortBy = key; state.sortDir = "desc"; }}
        renderSignalsList();
      }});
    }});

    // Keyboard shortcuts (Arrow Up/Down, / for search, C for copy)
    document.addEventListener("keydown", e => {{
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.key === "/") {{
        e.preventDefault();
        document.getElementById("searchInput").focus();
      }} else if (state.view === "signals" && renderedRows.length) {{
        const curIdx = renderedRows.findIndex(r => sigKey(r) === state.selectedKey);
        if (e.key === "ArrowDown") {{
          e.preventDefault();
          selectRow(Math.min(renderedRows.length - 1, Math.max(0, curIdx + 1)));
        }} else if (e.key === "ArrowUp") {{
          e.preventDefault();
          selectRow(Math.max(0, curIdx - 1));
        }} else if (e.key.toLowerCase() === "c") {{
          copyCurrentSetup();
        }}
      }}
    }});

    renderChrome();
    populateStrategySelect();
    renderSignalsList();
    renderBacktestLab();
    renderPolymarketView();

    setTimeout(() => location.reload(), {update_min} * 60 * 1000);
  </script>
</body>
</html>
"""
