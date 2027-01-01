"""Dashboard Generator - Nordic Quant Studio UI (Card-Feed + Left Budget Rail + Slide-Over Blueprint Drawer)"""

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
    """Build a crisp Nordic Quant Studio interface — airy daylight default + midnight slate dark mode."""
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
  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=IBM+Plex+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #f6f8fb;
      --surface: #ffffff;
      --surface-subtle: #f0f3f8;
      --surface-hover: #f8fafd;
      --border: #e3e8f0;
      --border-strong: #cbd5e1;
      --ink: #0f172a;
      --ink-2: #475569;
      --ink-3: #64748b;
      --brand: #2563eb;
      --brand-hover: #1d4ed8;
      --brand-soft: #eff6ff;
      --brand-border: #bfdbfe;
      --long: #059669;
      --long-soft: #ecfdf5;
      --long-border: #a7f3d0;
      --short: #e11d48;
      --short-soft: #fff1f2;
      --short-border: #fecdd3;
      --warn: #d97706;
      --warn-soft: #fffbeb;
      --warn-border: #fde68a;
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
      --shadow-md: 0 8px 24px rgba(15, 23, 42, 0.08);
      --shadow-drawer: -12px 0 36px rgba(15, 23, 42, 0.14);
      --font-display: "Space Grotesk", -apple-system, BlinkMacSystemFont, sans-serif;
      --font-body: "DM Sans", -apple-system, BlinkMacSystemFont, sans-serif;
      --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, monospace;
      --radius-sm: 8px;
      --radius-md: 12px;
      --radius-lg: 16px;
      --ring: 0 0 0 2px var(--surface), 0 0 0 4px var(--brand);
    }}

    [data-theme="dark"] {{
      --bg: #0e1117;
      --surface: #151a23;
      --surface-subtle: #1c222e;
      --surface-hover: #1a202c;
      --border: #262e3d;
      --border-strong: #374357;
      --ink: #f1f5f9;
      --ink-2: #94a3b8;
      --ink-3: #64748b;
      --brand: #3b82f6;
      --brand-hover: #60a5fa;
      --brand-soft: rgba(59, 130, 246, 0.14);
      --brand-border: rgba(59, 130, 246, 0.35);
      --long: #10b981;
      --long-soft: rgba(16, 185, 129, 0.13);
      --long-border: rgba(16, 185, 129, 0.32);
      --short: #fb7185;
      --short-soft: rgba(251, 113, 133, 0.13);
      --short-border: rgba(251, 113, 133, 0.32);
      --warn: #f59e0b;
      --warn-soft: rgba(245, 158, 11, 0.14);
      --warn-border: rgba(245, 158, 11, 0.35);
      --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.25);
      --shadow-md: 0 10px 28px rgba(0, 0, 0, 0.38);
      --shadow-drawer: -14px 0 40px rgba(0, 0, 0, 0.55);
    }}

    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html {{ font-size: 15px; -webkit-font-smoothing: antialiased; }}
    body {{
      font-family: var(--font-body);
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
      min-height: 100vh;
    }}
    button, input, select {{ font: inherit; color: inherit; }}
    button {{ cursor: pointer; }}
    a {{ color: inherit; text-decoration: none; }}
    :focus-visible {{ outline: none; box-shadow: var(--ring); border-radius: var(--radius-sm); }}
    @media (prefers-reduced-motion: reduce) {{
      *, *::before, *::after {{ transition: none !important; animation: none !important; }}
    }}

    .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
    .pos {{ color: var(--long); }}
    .neg {{ color: var(--short); }}
    .warn {{ color: var(--warn); }}
    .muted {{ color: var(--ink-2); }}

    /* App Shell: Left Rail + Fluid Main Workspace */
    .shell {{
      display: grid;
      grid-template-columns: 248px minmax(0, 1fr);
      min-height: 100vh;
    }}

    /* Left Sidebar */
    .sidebar {{
      background: var(--surface);
      border-right: 1px solid var(--border);
      padding: 20px 16px;
      display: flex; flex-direction: column; gap: 22px;
      position: sticky; top: 0; height: 100vh; overflow-y: auto;
    }}
    .brand {{
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      padding: 0 4px;
    }}
    .brand-left {{ display: flex; align-items: center; gap: 10px; }}
    .brand-logo {{
      width: 30px; height: 30px; border-radius: 9px;
      background: var(--brand); color: #ffffff;
      display: grid; place-items: center; flex-shrink: 0;
    }}
    .brand-name {{
      font-family: var(--font-display); font-weight: 700; font-size: 1.02rem;
      letter-spacing: -0.025em; line-height: 1.15;
    }}
    .brand-tag {{ font-size: 0.72rem; color: var(--ink-3); }}

    .nav-list {{ display: flex; flex-direction: column; gap: 4px; }}
    .nav-item {{
      border: none; background: transparent; color: var(--ink-2);
      padding: 9px 11px; border-radius: 9px; font-size: 0.88rem; font-weight: 600;
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      transition: background 0.14s, color 0.14s;
      text-align: left;
    }}
    .nav-item-left {{ display: flex; align-items: center; gap: 9px; }}
    .nav-item:hover {{ background: var(--surface-subtle); color: var(--ink); }}
    .nav-item.active {{ background: var(--brand-soft); color: var(--brand); }}
    .nav-pill {{
      font-family: var(--font-mono); font-size: 0.72rem; padding: 1px 7px;
      border-radius: 99px; background: var(--surface-subtle); color: var(--ink-2);
    }}
    .nav-item.active .nav-pill {{ background: var(--surface); color: var(--brand); border: 1px solid var(--brand-border); }}

    /* Sidebar Quick Budget & Leverage Controller */
    .rail-box {{
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 13px;
      display: flex; flex-direction: column; gap: 11px;
    }}
    .rail-title {{
      font-family: var(--font-display); font-size: 0.8rem; font-weight: 700;
      color: var(--ink); display: flex; justify-content: space-between; align-items: center;
    }}
    .rail-sub {{ font-size: 0.73rem; color: var(--ink-3); }}
    .pill-grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; }}
    .pill-grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }}
    .mini-btn {{
      height: 28px; border-radius: 6px; border: 1px solid var(--border);
      background: var(--surface); color: var(--ink-2);
      font-family: var(--font-mono); font-size: 0.73rem; font-weight: 600;
      transition: all 0.14s;
    }}
    .mini-btn:hover {{ border-color: var(--border-strong); color: var(--ink); }}
    .mini-btn.active {{ background: var(--brand); color: #ffffff; border-color: var(--brand); }}
    .mini-btn.warn-btn.active {{ background: var(--short); color: #ffffff; border-color: var(--short); }}

    .custom-input-row {{
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
      padding: 5px 10px;
    }}
    .custom-input-row input {{
      width: 100%; border: none; background: transparent; outline: none;
      font-family: var(--font-mono); font-size: 0.84rem; font-weight: 600; text-align: right;
    }}
    .rail-slider {{ width: 100%; accent-color: var(--brand); cursor: pointer; }}

    .sidebar-foot {{
      margin-top: auto; padding-top: 14px; border-top: 1px solid var(--border);
      display: flex; flex-direction: column; gap: 8px; font-size: 0.76rem; color: var(--ink-3);
    }}
    .foot-links {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .foot-links a:hover {{ color: var(--brand); text-decoration: underline; }}

    /* Main Content Area */
    .main {{
      min-width: 0;
      padding: 24px 30px 56px;
      max-width: 1240px;
      width: 100%;
      margin: 0 auto;
    }}

    /* Top Header */
    .page-head {{
      display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
      gap: 14px; margin-bottom: 18px;
    }}
    .page-title {{
      font-family: var(--font-display); font-size: 1.55rem; font-weight: 700;
      letter-spacing: -0.03em; line-height: 1.2;
    }}
    .page-subtitle {{ font-size: 0.88rem; color: var(--ink-2); margin-top: 4px; }}
    .head-actions {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}

    .pulse-chip {{
      display: inline-flex; align-items: center; gap: 8px;
      padding: 7px 12px; border-radius: 99px;
      background: var(--surface); border: 1px solid var(--border);
      font-size: 0.8rem; box-shadow: var(--shadow-sm);
    }}

    /* Leverage-Native Class Switcher */
    .lev-class-strip {{
      display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px;
      margin-bottom: 14px;
    }}
    .lev-tab {{
      text-align: left; padding: 10px 12px; border-radius: var(--radius-md);
      background: var(--surface); border: 1px solid var(--border);
      display: flex; flex-direction: column; gap: 3px;
      transition: border-color 0.14s, background 0.14s, box-shadow 0.14s;
    }}
    .lev-tab:hover {{ border-color: var(--border-strong); background: var(--surface-hover); }}
    .lev-tab.active {{
      border-color: var(--brand); background: var(--brand-soft);
      box-shadow: 0 0 0 1px var(--brand);
    }}
    .lev-tab.active.danger-tab {{
      border-color: var(--short); background: var(--short-soft);
      box-shadow: 0 0 0 1px var(--short);
    }}
    .lev-tab-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
    .lev-tab-name {{ font-family: var(--font-display); font-size: 0.84rem; font-weight: 700; color: var(--ink); }}
    .lev-tab.active .lev-tab-name {{ color: var(--brand); }}
    .lev-tab.active.danger-tab .lev-tab-name {{ color: var(--short); }}
    .lev-tab-cnt {{
      font-family: var(--font-mono); font-size: 0.71rem; font-weight: 600;
      padding: 1px 6px; border-radius: 99px;
      background: var(--bg); color: var(--ink-2); border: 1px solid var(--border);
    }}
    .lev-tab-sub {{ font-size: 0.71rem; color: var(--ink-3); font-family: var(--font-mono); }}
    @media (max-width: 900px) {{
      .lev-class-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    .pulse-dot {{ width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }}
    .pulse-dot.bull {{ background: var(--long); }}
    .pulse-dot.bear {{ background: var(--short); }}
    .pulse-dot.neutral {{ background: var(--warn); }}

    .icon-toggle {{
      width: 36px; height: 36px; border-radius: 10px;
      border: 1px solid var(--border); background: var(--surface);
      color: var(--ink-2); display: grid; place-items: center;
      box-shadow: var(--shadow-sm); transition: color 0.14s, border-color 0.14s;
    }}
    .icon-toggle:hover {{ color: var(--ink); border-color: var(--border-strong); }}

    /* Filter Bar */
    .filter-panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 12px 14px;
      box-shadow: var(--shadow-sm);
      display: flex; flex-direction: column; gap: 10px;
      margin-bottom: 20px;
    }}
    .filter-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
    .search-wrap {{ position: relative; flex: 1; min-width: 210px; }}
    .search-wrap svg {{
      position: absolute; left: 11px; top: 50%; transform: translateY(-50%);
      color: var(--ink-3); pointer-events: none;
    }}
    .search-wrap input {{
      width: 100%; height: 38px; padding: 0 12px 0 35px;
      border-radius: 9px; border: 1px solid var(--border);
      background: var(--bg); font-size: 0.87rem;
    }}
    .search-wrap input:focus {{ border-color: var(--brand); outline: none; background: var(--surface); }}

    .seg {{
      display: inline-flex; padding: 3px; border-radius: 9px;
      background: var(--bg); border: 1px solid var(--border);
    }}
    .seg button {{
      border: none; background: transparent; color: var(--ink-2);
      padding: 5px 12px; border-radius: 6px; font-size: 0.82rem; font-weight: 600;
    }}
    .seg button.active {{ background: var(--surface); color: var(--ink); box-shadow: var(--shadow-sm); }}

    .select-clean {{
      height: 38px; padding: 0 11px; border-radius: 9px;
      background: var(--bg); border: 1px solid var(--border);
      font-size: 0.84rem; font-weight: 500;
    }}

    .chip {{
      height: 31px; padding: 0 11px; border-radius: 99px;
      border: 1px solid var(--border); background: var(--surface);
      color: var(--ink-2); font-size: 0.79rem; font-weight: 600;
      display: inline-flex; align-items: center; gap: 5px;
      transition: all 0.14s;
    }}
    .chip:hover {{ border-color: var(--border-strong); color: var(--ink); }}
    .chip.active {{ background: var(--brand-soft); border-color: var(--brand-border); color: var(--brand); }}
    .chip.green.active {{ background: var(--long-soft); border-color: var(--long-border); color: var(--long); }}
    .results-meta {{ margin-left: auto; font-size: 0.8rem; color: var(--ink-3); display: flex; align-items: center; gap: 10px; }}
    .clear-btn {{ border: none; background: transparent; color: var(--brand); font-weight: 600; font-size: 0.8rem; }}
    .clear-btn:hover {{ text-decoration: underline; }}

    /* 2-Column Opportunity Cards Grid */
    .cards-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }}

    .opp-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 18px 20px;
      box-shadow: var(--shadow-sm);
      display: flex; flex-direction: column; gap: 14px;
      cursor: pointer;
      transition: border-color 0.16s, box-shadow 0.16s;
      position: relative;
    }}
    .opp-card:hover {{
      border-color: var(--brand-border);
      box-shadow: var(--shadow-md);
    }}
    .opp-card.selected {{
      border-color: var(--brand);
      box-shadow: 0 0 0 1px var(--brand), var(--shadow-md);
    }}

    .card-top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }}
    .coin-title {{
      font-family: var(--font-display); font-size: 1.15rem; font-weight: 700;
      letter-spacing: -0.02em; display: flex; align-items: center; gap: 7px;
    }}
    .coin-quote {{ font-size: 0.8rem; font-weight: 500; color: var(--ink-3); }}
    .card-sub {{ font-size: 0.8rem; color: var(--ink-2); margin-top: 2px; display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }}

    .badge {{
      display: inline-flex; align-items: center; gap: 4px;
      padding: 3px 9px; border-radius: 99px; font-size: 0.74rem; font-weight: 600;
      border: 1px solid transparent; white-space: nowrap;
    }}
    .b-long {{ background: var(--long-soft); color: var(--long); border-color: var(--long-border); }}
    .b-short {{ background: var(--short-soft); color: var(--short); border-color: var(--short-border); }}
    .b-brand {{ background: var(--brand-soft); color: var(--brand); border-color: var(--brand-border); }}
    .b-warn {{ background: var(--warn-soft); color: var(--warn); border-color: var(--warn-border); }}
    .b-neutral {{ background: var(--surface-subtle); color: var(--ink-2); border-color: var(--border); }}

    /* Mini Price Map Strip inside Card */
    .card-levels {{
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 11px 13px;
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;
    }}
    .lvl-k {{ font-size: 0.71rem; color: var(--ink-3); }}
    .lvl-v {{ font-family: var(--font-mono); font-size: 0.86rem; font-weight: 600; margin-top: 1px; }}

    /* Live Simulated Payoff Strip */
    .payoff-row {{
      display: grid; grid-template-columns: 1fr 1fr; gap: 10px;
    }}
    .payoff-box {{
      border-radius: 10px; padding: 9px 12px;
      border: 1px solid var(--border); background: var(--surface-subtle);
      display: flex; flex-direction: column; gap: 1px;
    }}
    .payoff-box.gain {{ background: var(--long-soft); border-color: var(--long-border); }}
    .payoff-box.risk {{ background: var(--short-soft); border-color: var(--short-border); }}
    .payoff-k {{ font-size: 0.72rem; color: var(--ink-2); }}
    .payoff-v {{ font-family: var(--font-mono); font-size: 0.96rem; font-weight: 700; }}
    .payoff-sub {{ font-family: var(--font-mono); font-size: 0.72rem; color: var(--ink-2); }}

    .card-foot {{
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      padding-top: 10px; border-top: 1px solid var(--border);
      font-size: 0.78rem; color: var(--ink-2); flex-wrap: wrap;
    }}
    .card-foot-left {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .inspect-cta {{
      color: var(--brand); font-weight: 600; font-size: 0.8rem;
      display: inline-flex; align-items: center; gap: 4px;
    }}

    /* Views */
    .view {{ display: none; }}
    .view.active {{ display: block; }}

    /* Backtest & Polymarket Panels */
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-sm);
      margin-bottom: 18px;
      overflow: hidden;
    }}
    .panel-head {{
      padding: 16px 20px; border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    }}
    .panel-head h2 {{ font-family: var(--font-display); font-size: 1.02rem; font-weight: 700; }}
    .panel-sub {{ font-size: 0.8rem; color: var(--ink-3); }}
    .charts-row {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; margin-bottom: 18px; }}
    .chart-box {{ padding: 16px 20px; height: 260px; }}

    .table-wrap {{ width: 100%; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th, td {{ padding: 11px 16px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th {{ background: var(--bg); color: var(--ink-3); font-size: 0.74rem; font-weight: 600; }}
    th.num, td.num {{ text-align: right; }}
    tr:last-child td {{ border-bottom: none; }}
    tbody tr:hover {{ background: var(--surface-hover); }}

    /* Slide-Over Trade Blueprint Drawer */
    .drawer-backdrop {{
      position: fixed; inset: 0; z-index: 80;
      background: rgba(15, 23, 42, 0.38);
      backdrop-filter: blur(3px);
      opacity: 0; pointer-events: none; transition: opacity 0.18s;
    }}
    .drawer-backdrop.open {{ opacity: 1; pointer-events: auto; }}

    .drawer {{
      position: fixed; top: 0; right: 0; bottom: 0; z-index: 90;
      width: min(520px, 100vw);
      background: var(--surface);
      border-left: 1px solid var(--border);
      box-shadow: var(--shadow-drawer);
      transform: translateX(100%);
      transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1);
      display: flex; flex-direction: column;
    }}
    .drawer.open {{ transform: translateX(0); }}

    .drawer-head {{
      padding: 18px 22px; border-bottom: 1px solid var(--border);
      display: flex; justify-content: space-between; align-items: flex-start; gap: 12px;
      flex-shrink: 0;
    }}
    .drawer-title {{ font-family: var(--font-display); font-size: 1.28rem; font-weight: 700; display: flex; align-items: center; gap: 8px; }}
    .drawer-body {{ padding: 18px 22px 28px; overflow-y: auto; display: flex; flex-direction: column; gap: 18px; }}
    .drawer-foot {{
      padding: 14px 22px; border-top: 1px solid var(--border);
      display: flex; gap: 10px; flex-shrink: 0; background: var(--surface);
    }}
    .btn {{
      height: 38px; padding: 0 15px; border-radius: 9px;
      border: 1px solid var(--border); background: var(--surface);
      color: var(--ink); font-size: 0.84rem; font-weight: 600;
      display: inline-flex; align-items: center; justify-content: center; gap: 6px;
      flex: 1; transition: all 0.14s;
    }}
    .btn:hover {{ border-color: var(--border-strong); background: var(--surface-subtle); }}
    .btn-brand {{ background: var(--brand); color: #ffffff; border-color: var(--brand); }}
    .btn-brand:hover {{ background: var(--brand-hover); border-color: var(--brand-hover); }}
    .close-btn {{
      width: 34px; height: 34px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--bg); color: var(--ink-2);
      display: grid; place-items: center; flex-shrink: 0;
    }}
    .close-btn:hover {{ color: var(--ink); border-color: var(--border-strong); }}

    .block {{ display: flex; flex-direction: column; gap: 10px; }}
    .block-title {{
      font-family: var(--font-display); font-size: 0.84rem; font-weight: 700; color: var(--ink);
      display: flex; justify-content: space-between; align-items: center;
    }}

    /* Price Ladder */
    .ladder {{
      background: var(--bg); border: 1px solid var(--border); border-radius: var(--radius-md);
      padding: 14px 16px;
    }}
    .ladder-bar-wrap {{ position: relative; height: 48px; margin: 6px 0 8px; }}
    .ladder-rail {{ position: absolute; left: 0; right: 0; top: 22px; height: 5px; background: var(--border); border-radius: 99px; }}
    .ladder-risk {{ position: absolute; top: 22px; height: 5px; background: var(--short); opacity: 0.72; }}
    .ladder-reward {{ position: absolute; top: 22px; height: 5px; background: var(--long); opacity: 0.78; }}
    .ladder-pin {{ position: absolute; top: 19px; transform: translateX(-50%); display: flex; flex-direction: column; align-items: center; }}
    .ladder-dot {{ width: 11px; height: 11px; border-radius: 50%; border: 2px solid var(--surface); }}
    .ladder-lbl {{ position: absolute; font-family: var(--font-mono); font-size: 0.69rem; font-weight: 600; white-space: nowrap; }}
    .ladder-lbl.above {{ bottom: 14px; }}
    .ladder-lbl.below {{ top: 14px; }}

    .price-2x2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; }}
    .p-tile {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 9px;
      padding: 9px 11px;
    }}
    .p-tile-k {{ font-size: 0.72rem; color: var(--ink-3); }}
    .p-tile-v {{ font-family: var(--font-mono); font-size: 0.88rem; font-weight: 600; margin-top: 2px; }}

    /* Safety & Micro Callouts */
    .callout {{
      padding: 10px 13px; border-radius: 10px; font-size: 0.81rem;
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      border: 1px solid var(--border); background: var(--bg);
    }}
    .callout.safe {{ background: var(--long-soft); border-color: var(--long-border); color: var(--long); }}
    .callout.tight {{ background: var(--warn-soft); border-color: var(--warn-border); color: var(--warn); }}
    .callout.rekt {{ background: var(--short-soft); border-color: var(--short-border); color: var(--short); }}
    .apply-pill {{
      border: 1px solid var(--brand-border); background: var(--surface); color: var(--brand);
      border-radius: 7px; padding: 4px 9px; font-size: 0.74rem; font-weight: 600; white-space: nowrap;
    }}
    .apply-pill:hover {{ background: var(--brand); color: #fff; }}

    /* Full TA Meters & Grid */
    .ta-bars {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }}
    .ta-bar-card {{
      background: var(--bg); border: 1px solid var(--border); border-radius: 9px;
      padding: 8px 10px; text-align: center;
    }}
    .ta-bar-k {{ font-size: 0.71rem; color: var(--ink-3); }}
    .ta-bar-v {{ font-family: var(--font-display); font-size: 1rem; font-weight: 700; margin-top: 1px; }}
    .ta-cells {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
    .ta-cell {{
      background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
      padding: 6px 9px; font-size: 0.75rem; display: flex; justify-content: space-between; gap: 4px;
    }}
    .ta-cell span:first-child {{ color: var(--ink-3); }}
    .kv-2col {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px 14px; font-size: 0.81rem; }}
    .kv-row {{ display: flex; justify-content: space-between; gap: 8px; }}
    .kv-row span:first-child {{ color: var(--ink-3); }}
    .tags-wrap {{ display: flex; flex-wrap: wrap; gap: 6px; }}

    .tier-table {{ width: 100%; border-collapse: collapse; font-size: 0.78rem; }}
    .tier-table th {{ padding: 7px 8px; background: var(--bg); color: var(--ink-3); font-size: 0.71rem; text-align: right; }}
    .tier-table th:first-child, .tier-table td:first-child {{ text-align: left; }}
    .tier-table td {{ padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: right; font-family: var(--font-mono); cursor: pointer; }}
    .tier-table tr:last-child td {{ border-bottom: none; }}

    .empty-box {{
      background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);
      padding: 48px 24px; text-align: center; color: var(--ink-2);
    }}
    .empty-box p {{ margin-bottom: 14px; }}

    .toast {{
      position: fixed; bottom: 22px; left: 50%; transform: translateX(-50%); z-index: 120;
      background: var(--ink); color: var(--surface);
      padding: 9px 16px; border-radius: 99px; font-size: 0.82rem; font-weight: 600;
      opacity: 0; pointer-events: none; transition: opacity 0.18s;
      box-shadow: var(--shadow-md);
    }}
    .toast.show {{ opacity: 1; }}

    @media (max-width: 1024px) {{
      .shell {{ grid-template-columns: 1fr; }}
      .sidebar {{
        position: static; height: auto; border-right: none; border-bottom: 1px solid var(--border);
        padding: 14px 16px; gap: 14px;
      }}
      .nav-list {{ flex-direction: row; overflow-x: auto; }}
      .sidebar-foot {{ display: none; }}
      .main {{ padding: 18px 16px 40px; }}
      .charts-row {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 720px) {{
      .cards-grid {{ grid-template-columns: 1fr; }}
      .ta-cells {{ grid-template-columns: repeat(2, 1fr); }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <!-- Left Navigation & Live Budget Rail -->
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-left">
          <div class="brand-logo" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg>
          </div>
          <div>
            <div class="brand-name">Signal Studio</div>
            <div class="brand-tag">Quant Screener</div>
          </div>
        </div>
        <button class="icon-toggle" id="themeToggle" type="button" aria-label="Switch light or dark theme" title="Light / Dark mode">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
        </button>
      </div>

      <nav class="nav-list" role="tablist" aria-label="Views">
        <button class="nav-item active" role="tab" aria-selected="true" data-view="signals" type="button">
          <span class="nav-item-left">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg>
            Trade Setups
          </span>
          <span class="nav-pill" id="navCountSignals">0</span>
        </button>

        <button class="nav-item" role="tab" aria-selected="false" data-view="backtest" type="button">
          <span class="nav-item-left">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/></svg>
            Backtest Lab
          </span>
          <span class="nav-pill" id="navCountBt">0</span>
        </button>

        <button class="nav-item" role="tab" aria-selected="false" data-view="polymarket" type="button">
          <span class="nav-item-left">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M8 12h8"/><path d="M12 8v8"/></svg>
            Polymarket
          </span>
          <span class="nav-pill" id="navCountPm">0</span>
        </button>
      </nav>

      <!-- Live Budget & Leverage Simulator -->
      <div class="rail-box">
        <div class="rail-title">
          <span>Your Trade Budget</span>
          <span class="mono" style="color:var(--brand)" id="railBudgetSummary">$5 · Auto</span>
        </div>
        <div class="rail-sub">Margin per trade (isolated)</div>
        <div class="pill-grid-4" id="railMarginPresets">
          <button type="button" class="mini-btn" data-m="2">$2</button>
          <button type="button" class="mini-btn active" data-m="5">$5</button>
          <button type="button" class="mini-btn" data-m="10">$10</button>
          <button type="button" class="mini-btn" data-m="50">$50</button>
        </div>
        <label class="custom-input-row">
          <span class="rail-sub">Custom $</span>
          <input id="railMarginInput" type="number" min="1" max="1000000" step="0.5" value="5" aria-label="Margin per trade in USD" />
        </label>

        <div class="rail-sub" style="margin-top:2px">Leverage override (<span class="mono" id="railLevVal">Auto Safe</span>)</div>
        <div class="pill-grid-3" id="railLevPresets">
          <button type="button" class="mini-btn active" data-l="0">Auto</button>
          <button type="button" class="mini-btn" data-l="5">5x</button>
          <button type="button" class="mini-btn" data-l="10">10x</button>
          <button type="button" class="mini-btn" data-l="20">20x</button>
          <button type="button" class="mini-btn" data-l="50">50x</button>
          <button type="button" class="mini-btn warn-btn" data-l="100">100x</button>
        </div>
        <input class="rail-slider" id="railLevSlider" type="range" min="0" max="100" step="1" value="0" aria-label="Leverage slider" />
        <div class="rail-sub">Auto caps SL risk at &le;30% of margin.</div>
      </div>

      <div class="sidebar-foot">
        <div id="railScanInfo">Updated every {update_min}m</div>
        <div class="foot-links">
          <a href="signals.json" target="_blank" rel="noopener">signals.json</a>
          <a href="performance.json" target="_blank" rel="noopener">performance.json</a>
          <a href="summary.json" target="_blank" rel="noopener">summary.json</a>
          <a href="{repo_url}" target="_blank" rel="noopener">GitHub</a>
        </div>
      </div>
    </aside>

    <!-- Main Workspace -->
    <main class="main">
      <!-- VIEW 1: TRADE SETUPS FEED -->
      <section class="view active" id="view-signals">
        <div class="page-head">
          <div>
            <h1 class="page-title">Active Trade Setups</h1>
            <p class="page-subtitle" id="heroSubtitle">Scanning live Binance pairs with 20+ technical indicators, Volume Profile, and Fibonacci zones.</p>
          </div>
          <div class="head-actions">
            <div class="pulse-chip" id="regimeChip">
              <span class="pulse-dot neutral" id="regimeDot"></span>
              <span id="regimeText">Loading market...</span>
            </div>
          </div>
        </div>

        <div class="lev-class-strip" id="levClassStrip" role="tablist" aria-label="Leverage analysis classes">
          <button class="lev-tab active" data-cls="all" type="button">
            <div class="lev-tab-top"><span class="lev-tab-name">All Classes</span><span class="lev-tab-cnt" id="cntClsAll">0</span></div>
            <div class="lev-tab-sub">1h + 15m + 5m</div>
          </button>
          <button class="lev-tab" data-cls="swing_5x_15x" type="button">
            <div class="lev-tab-top"><span class="lev-tab-name">5x–15x Swing</span><span class="lev-tab-cnt" id="cntClsSwing">0</span></div>
            <div class="lev-tab-sub">1h · SL 1.5–3.5%</div>
          </button>
          <button class="lev-tab" data-cls="sniper_20x_35x" type="button">
            <div class="lev-tab-top"><span class="lev-tab-name">20x–35x Sniper</span><span class="lev-tab-cnt" id="cntClsSniper">0</span></div>
            <div class="lev-tab-sub">15m · SL 0.7–1.8%</div>
          </button>
          <button class="lev-tab" data-cls="scalp_50x" type="button">
            <div class="lev-tab-top"><span class="lev-tab-name">50x Scalp</span><span class="lev-tab-cnt" id="cntCls50">0</span></div>
            <div class="lev-tab-sub">5m · SL 0.50–0.95%</div>
          </button>
          <button class="lev-tab danger-tab" data-cls="ultra_100x" type="button">
            <div class="lev-tab-top"><span class="lev-tab-name">100x Limit Zone</span><span class="lev-tab-cnt" id="cntCls100">0</span></div>
            <div class="lev-tab-sub">5m Limit · SL 0.25–0.38%</div>
          </button>
        </div>

        <div class="filter-panel">
          <div class="filter-row">
            <div class="search-wrap">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
              <input id="searchInput" type="text" placeholder="Search coin, strategy, or pattern (press /)..." aria-label="Search setups" />
            </div>

            <div class="seg" role="group" aria-label="Direction">
              <button class="active" data-dir="all" type="button">All</button>
              <button data-dir="long" type="button">Long</button>
              <button data-dir="short" type="button">Short</button>
            </div>

            <select class="select-clean" id="strategyFilter" aria-label="Filter strategy">
              <option value="all">All strategies</option>
            </select>

            <select class="select-clean" id="sortSelect" aria-label="Sort setups">
              <option value="confidence">Sort: Confidence</option>
              <option value="rr">Sort: Risk / Reward</option>
              <option value="ta_score">Sort: TA Score</option>
              <option value="tp_usd">Sort: Net TP ($)</option>
              <option value="bt_wr">Sort: Backtest WR</option>
            </select>
          </div>

          <div class="filter-row">
            <button class="chip" id="microChip" type="button">Entry &lt;$10</button>
            <button class="chip" id="sniperChip" type="button">15m Sniper</button>
            <button class="chip green" id="safeChip" type="button">Safe SL &lt; Liq</button>
            <button class="chip" id="posBtChip" type="button">Positive backtest</button>
            <button class="chip" id="confChip" type="button">2x+ Confluence</button>
            <button class="chip" id="mtfChip" type="button">MTF aligned</button>
            <div class="results-meta">
              <span id="resultsCount">0 setups</span>
              <button class="clear-btn" id="clearFiltersBtn" type="button">Reset</button>
            </div>
          </div>
        </div>

        <div class="cards-grid" id="cardsGrid"></div>
      </section>

      <!-- VIEW 2: BACKTEST LAB -->
      <section class="view" id="view-backtest">
        <div class="page-head">
          <div>
            <h1 class="page-title">Backtest &amp; Leverage Lab</h1>
            <p class="page-subtitle">Walk-forward validation on real historical Binance candles with 0.08% fee modeling and 0.9R breakeven protection.</p>
          </div>
        </div>

        <div class="charts-row">
          <div class="panel" style="margin-bottom:0">
            <div class="panel-head">
              <h2>Win Rate &amp; Profit Factor</h2>
              <span class="panel-sub">1x baseline per strategy</span>
            </div>
            <div class="chart-box"><canvas id="perfChart"></canvas></div>
          </div>
          <div class="panel" style="margin-bottom:0">
            <div class="panel-head">
              <h2>Current Directional Balance</h2>
              <span class="panel-sub">Active Long vs Short setups</span>
            </div>
            <div class="chart-box"><canvas id="signalsChart"></canvas></div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <h2>Walk-Forward Strategy Scorecard</h2>
            <span class="panel-sub">Averaged across top 40 liquid pairs (30 pairs on 15m Sniper)</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>TF</th>
                  <th class="num">Coins</th>
                  <th class="num">Trades</th>
                  <th class="num">Win Rate</th>
                  <th class="num">Expectancy</th>
                  <th class="num">Profit Factor</th>
                  <th class="num">Max DD</th>
                </tr>
              </thead>
              <tbody id="btTbody"></tbody>
            </table>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <h2>High-Leverage Liquidation Stress Test</h2>
            <span class="panel-sub">Isolated 5% equity/trade with intra-candle MAE liquidation check</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>TF</th>
                  <th class="num">5x Ret / Liqs</th>
                  <th class="num">10x Ret / Liqs</th>
                  <th class="num">20x Ret / Liqs</th>
                  <th class="num">50x Ret / Liqs</th>
                  <th class="num">100x Ret / Liqs</th>
                  <th class="num">50x / 100x Surv</th>
                </tr>
              </thead>
              <tbody id="levBtTbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 3: POLYMARKET -->
      <section class="view" id="view-polymarket">
        <div class="page-head">
          <div>
            <h1 class="page-title">Polymarket Mispricing</h1>
            <p class="page-subtitle">Scans active binary prediction markets where YES + NO probability sum diverges from 1.00 by &ge; 1.5%.</p>
          </div>
        </div>
        <div class="panel">
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Market</th>
                  <th>Outcomes</th>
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
  </div>

  <!-- Slide-Over Trade Blueprint Drawer -->
  <div class="drawer-backdrop" id="drawerBackdrop"></div>
  <aside class="drawer" id="blueprintDrawer" role="dialog" aria-modal="true" aria-label="Trade blueprint">
    <div class="drawer-head">
      <div>
        <div class="drawer-title" id="drawerTitle">Trade Blueprint</div>
        <div class="card-sub" id="drawerSub"></div>
      </div>
      <button class="close-btn" id="closeDrawerBtn" type="button" aria-label="Close panel">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M18 6 6 18M6 6l12 12"/></svg>
      </button>
    </div>
    <div class="drawer-body" id="drawerBody"></div>
    <div class="drawer-foot">
      <a class="btn" id="drawerTvLink" href="#" target="_blank" rel="noopener">Open TradingView ↗</a>
      <button class="btn btn-brand" id="drawerCopyBtn" type="button">Copy Trade Plan</button>
    </div>
  </aside>

  <div class="toast" id="toast" role="status" aria-live="polite"></div>

  <script id="dashboard-data" type="application/json">{embedded_json}</script>
  <script>
    const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);
    const cryptoSignals = (DATA.signals || []).filter(s => s.strategy !== "polymarket_arb");
    const pmSignals = (DATA.signals || []).filter(s => s.strategy === "polymarket_arb");

    const state = {{
      view: "signals",
      levClass: "all",
      search: "",
      direction: "all",
      strategy: "all",
      sortBy: "confidence",
      microOnly: false,
      sniperOnly: false,
      safeOnly: false,
      posBtOnly: false,
      confOnly: false,
      mtfOnly: false,
      simMargin: 5,
      simLev: 0, // 0 = Auto Safe (native per leverage class)
      openKey: null
    }};

    function getLevClass(s) {{
      const c = s.metadata?.leverage_class || s.metadata?.futures?.leverage_class;
      if (c) return c;
      if (s.strategy === "ultra_100x") return "ultra_100x";
      if (s.strategy === "scalp_50x") return "scalp_50x";
      if (s.strategy === "high_lev_sniper") return "sniper_20x_35x";
      return "swing_5x_15x";
    }}

    const CLASS_META = {{
      swing_5x_15x: {{ label: "5x–15x Swing (1h)", maxNative: 20, defaultSim: 0 }},
      sniper_20x_35x: {{ label: "20x–35x Sniper (15m)", maxNative: 35, defaultSim: 25 }},
      scalp_50x: {{ label: "50x Scalp (5m)", maxNative: 50, defaultSim: 50 }},
      ultra_100x: {{ label: "100x Limit (5m)", maxNative: 100, defaultSim: 100 }}
    }};

    let visibleSignals = [];
    let chartInstances = [];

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
      window.__t = setTimeout(() => el.classList.remove("show"), 2000);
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

      const notional = marginUsd * lev;
      const minNotional = Number(fut.min_notional_usd || (s.symbol === "BTCUSDT" ? 100 : s.symbol === "ETHUSDT" ? 20 : (s.symbol === "SOLUSDT" || s.symbol === "BNBUSDT") ? 10 : 5));
      const feeRt = Number(fut.fee_round_trip_pct || 0.09) / 100.0;
      const feeUsd = notional * feeRt;
      const grossTpUsd = notional * tpDist;
      const grossSlUsd = slBeforeLiq ? Math.min(marginUsd, notional * slDist) : marginUsd;
      const netTpUsd = grossTpUsd - feeUsd;
      const netSlUsd = -Math.min(marginUsd, grossSlUsd + feeUsd);
      const tpRoiPct = marginUsd > 0 ? (netTpUsd / marginUsd) * 100 : 0;
      const slRiskPct = marginUsd > 0 ? (Math.abs(netSlUsd) / marginUsd) * 100 : 100;
      const meetsMinOrder = notional >= minNotional;

      const levClass = getLevClass(s);
      const clsInfo = CLASS_META[levClass] || CLASS_META.swing_5x_15x;
      const isMismatch = overrideLev > 0 && (overrideLev > clsInfo.maxNative || !slBeforeLiq);

      return {{
        lev, suggested, maxSafe, liqPrice, bufPct, slBeforeLiq, status,
        notional, minNotional, meetsMinOrder, feeUsd, feeRtPct: feeRt * 100,
        netTpUsd, netSlUsd, tpRoiPct, slRiskPct,
        slDistPct: slDist * 100, tpDistPct: tpDist * 100,
        levClass, clsLabel: clsInfo.label, isMismatch
      }};
    }}

    function renderChrome() {{
      const reg = DATA.market_regime || {{}};
      const label = reg.regime || "Unknown";
      const dot = document.getElementById("regimeDot");
      dot.className = "pulse-dot " + (label.includes("BULL") ? "bull" : label.includes("BEAR") ? "bear" : "neutral");
      const chg = Number(reg.btc_24h_pct || 0);
      document.getElementById("regimeText").innerHTML = reg.btc_price
        ? `<strong>BTC</strong> <span class="mono">$${{Number(reg.btc_price).toLocaleString("en-US", {{ maximumFractionDigits: 0 }})}}</span> <span class="mono ${{chg >= 0 ? "pos" : "neg"}}">${{chg >= 0 ? "+" : ""}}${{chg.toFixed(1)}}%</span> &middot; ${{esc(label)}}`
        : esc(label);

      document.getElementById("navCountSignals").textContent = cryptoSignals.length;
      document.getElementById("navCountBt").textContent = Object.keys(DATA.strategy_summary || {{}}).length;
      document.getElementById("navCountPm").textContent = pmSignals.length;

      document.getElementById("cntClsAll").textContent = cryptoSignals.length;
      document.getElementById("cntClsSwing").textContent = cryptoSignals.filter(s => getLevClass(s) === "swing_5x_15x").length;
      document.getElementById("cntClsSniper").textContent = cryptoSignals.filter(s => getLevClass(s) === "sniper_20x_35x").length;
      document.getElementById("cntCls50").textContent = cryptoSignals.filter(s => getLevClass(s) === "scalp_50x").length;
      document.getElementById("cntCls100").textContent = cryptoSignals.filter(s => getLevClass(s) === "ultra_100x").length;

      const ts = DATA.timestamp ? new Date(DATA.timestamp) : new Date();
      const updated = ts.toISOString().replace("T", " ").slice(0, 16) + " UTC";
      document.getElementById("railScanInfo").textContent = `Updated ${{updated}}`;
      const microCount = cryptoSignals.filter(s => s.metadata?.futures?.micro_plan?.eligible_under_10).length;
      document.getElementById("heroSubtitle").textContent =
        `Scanned ${{DATA.discovered_count || 0}} pairs + ${{DATA.live_futures_count || 0}} live perp feeds · ${{microCount}} setups ready for <$10 entry.`;
    }}

    function syncBudgetRail() {{
      document.getElementById("railBudgetSummary").textContent =
        `$${{state.simMargin}} · ${{state.simLev === 0 ? "Auto" : state.simLev + "x"}}`;
      document.getElementById("railLevVal").textContent = state.simLev === 0 ? "Auto Safe" : state.simLev + "x";
      document.getElementById("railLevSlider").value = state.simLev;
      const mIn = document.getElementById("railMarginInput");
      if (document.activeElement !== mIn) mIn.value = state.simMargin;

      document.querySelectorAll("#railMarginPresets .mini-btn").forEach(b => {{
        b.classList.toggle("active", Number(b.dataset.m) === state.simMargin);
      }});
      document.querySelectorAll("#railLevPresets .mini-btn").forEach(b => {{
        b.classList.toggle("active", Number(b.dataset.l) === state.simLev);
      }});
    }}

    function populateStrategySelect() {{
      const sel = document.getElementById("strategyFilter");
      [...new Set(cryptoSignals.map(s => s.strategy))].sort().forEach(st => {{
        const opt = document.createElement("option");
        opt.value = st;
        opt.textContent = fmtStrat(st);
        sel.appendChild(opt);
      }});
    }}

    function renderCards() {{
      const q = state.search.trim().toLowerCase();
      let list = cryptoSignals.filter(s => {{
        if (state.levClass !== "all" && getLevClass(s) !== state.levClass) return false;
        if (state.direction !== "all" && s.direction !== state.direction) return false;
        if (state.strategy !== "all" && s.strategy !== state.strategy) return false;
        if (state.microOnly && !s.metadata?.futures?.micro_plan?.eligible_under_10) return false;
        if (state.sniperOnly && !["high_lev_sniper", "scalp_50x", "ultra_100x"].includes(s.strategy)) return false;
        if (state.posBtOnly && !s.metadata?.positive_backtest) return false;
        if (state.confOnly && ((s.metadata?.confluence?.count) || 1) < 2) return false;
        if (state.mtfOnly && !String(s.metadata?.mtf?.alignment || "").startsWith("aligned")) return false;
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
          const sa = Math.abs(Number(a.metadata?.full_ta?.score ?? 50) - 50);
          const sb = Math.abs(Number(b.metadata?.full_ta?.score ?? 50) - 50);
          return sb - sa;
        }}
        if (state.sortBy === "tp_usd") {{
          return computeSim(b, state.simLev, state.simMargin).netTpUsd - computeSim(a, state.simLev, state.simMargin).netTpUsd;
        }}
        if (state.sortBy === "bt_wr") {{
          return Number(b.metadata?.backtest?.win_rate || 0) - Number(a.metadata?.backtest?.win_rate || 0);
        }}
        return Number(b.confidence || 0) - Number(a.confidence || 0);
      }});

      visibleSignals = list;
      document.getElementById("resultsCount").textContent = `${{list.length}} of ${{cryptoSignals.length}} setups`;
      const grid = document.getElementById("cardsGrid");

      if (!list.length) {{
        grid.innerHTML = `<div class="empty-box" style="grid-column:1/-1"><p>No trade setups match your current filters.</p><button class="btn" style="flex:none" type="button" onclick="resetFilters()">Reset filters</button></div>`;
        return;
      }}

      grid.innerHTML = list.map((s, idx) => {{
        const meta = s.metadata || {{}};
        const bt = meta.backtest || {{}};
        const fta = meta.full_ta || null;
        const conf = meta.confluence || {{ count: 1 }};
        const tf = meta.timeframe || "1h";
        const chg = Number(meta.change_24h_pct || 0);
        const sim = computeSim(s, state.simLev, state.simMargin);
        const isLong = s.direction === "long";
        const base = s.symbol.replace(/(USDT|USDC)$/, "");
        const quote = s.symbol.endsWith("USDC") ? "USDC" : "USDT";

        const isLimit = (meta.entry_type || meta.futures?.entry_type) === "limit";
        const limitDist = Number(meta.limit_distance_pct || 0);
        const nowP = Number(meta.current_market_price || 0);

        const taBadge = fta
          ? `<span class="badge ${{fta.score >= 58 ? "b-long" : fta.score <= 42 ? "b-short" : "b-neutral"}} mono">TA ${{fta.score}}/100</span>`
          : "";
        const orderBadge = isLimit
          ? `<span class="badge b-brand mono">LIMIT${{limitDist > 0 ? " " + limitDist.toFixed(2) + "%" : ""}}</span>`
          : "";
        const safetyBadge = sim.isMismatch
          ? `<span class="badge b-short mono">MISMATCH · Built ${{esc(sim.clsLabel.split(" ")[0])}}</span>`
          : !sim.meetsMinOrder
          ? `<span class="badge b-warn">Min $${{sim.minNotional}}</span>`
          : sim.status === "safe"
          ? `<span class="badge b-long mono">${{sim.lev}}x Safe</span>`
          : sim.status === "tight"
          ? `<span class="badge b-warn mono">${{sim.lev}}x Tight</span>`
          : `<span class="badge b-short mono">${{sim.lev}}x Liq&lt;SL</span>`;

        const btNote = bt.total_trades
          ? `BT <strong class="mono">${{(Number(bt.win_rate || 0) * 100).toFixed(0)}}% WR</strong>`
          : `New pair`;

        return `
          <article class="opp-card ${{sigKey(s) === state.openKey ? "selected" : ""}}" onclick="openBlueprint(${{idx}})" tabindex="0" onkeydown="if(event.key==='Enter')openBlueprint(${{idx}})">
            <div class="card-top">
              <div>
                <div class="coin-title">
                  <span>${{esc(base)}}</span><span class="coin-quote">/${{quote}}</span>
                  <span class="mono ${{chg >= 0 ? "pos" : "neg"}}" style="font-size:.78rem;font-weight:600">${{chg >= 0 ? "+" : ""}}${{chg.toFixed(1)}}%</span>
                </div>
                <div class="card-sub">
                  <span>${{esc(fmtStrat(s.strategy))}}</span>
                  <span class="mono">${{esc(tf)}}</span>
                  ${{orderBadge}}
                  ${{conf.count >= 2 ? `<span class="badge b-brand">${{conf.count}}x Confluence</span>` : ""}}
                </div>
              </div>
              <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;justify-content:flex-end">
                <span class="badge ${{isLong ? "b-long" : "b-short"}}">${{isLong ? "Long" : "Short"}} &middot; ${{Number(s.risk_reward || 0).toFixed(1)}}:1</span>
                ${{safetyBadge}}
              </div>
            </div>

            <div class="card-levels">
              <div>
                <div class="lvl-k">${{isLimit ? `Limit Entry${{nowP ? " (Now " + fmtPrice(nowP) + ")" : ""}}` : "Entry"}}</div>
                <div class="lvl-v">${{fmtPrice(s.entry_price)}}</div>
              </div>
              <div>
                <div class="lvl-k">Stop Loss (-${{sim.slDistPct.toFixed(1)}}%)</div>
                <div class="lvl-v neg">${{fmtPrice(s.stop_loss)}}</div>
              </div>
              <div>
                <div class="lvl-k">Take Profit (+${{sim.tpDistPct.toFixed(1)}}%)</div>
                <div class="lvl-v pos">${{fmtPrice(s.take_profit)}}</div>
              </div>
            </div>

            <div class="payoff-row">
              <div class="payoff-box gain">
                <span class="payoff-k">Net TP on $${{state.simMargin}} margin</span>
                <span class="payoff-v pos">${{sim.netTpUsd >= 0 ? "+" : ""}}$${{sim.netTpUsd.toFixed(2)}}</span>
                <span class="payoff-sub">+${{sim.tpRoiPct.toFixed(0)}}% ROI &middot; $${{sim.notional.toFixed(0)}} size</span>
              </div>
              <div class="payoff-box risk">
                <span class="payoff-k">Net SL (incl. fee)</span>
                <span class="payoff-v neg">-$${{Math.abs(sim.netSlUsd).toFixed(2)}}</span>
                <span class="payoff-sub">${{Math.min(100, sim.slRiskPct).toFixed(0)}}% of margin &middot; Liq ${{fmtPrice(sim.liqPrice)}}</span>
              </div>
            </div>

            <div class="card-foot">
              <div class="card-foot-left">
                ${{taBadge}}
                <span>Conf <strong class="mono">${{Math.round(Number(s.confidence || 0) * 100)}}%</strong></span>
                <span>${{btNote}}</span>
              </div>
              <span class="inspect-cta">Inspect blueprint &rarr;</span>
            </div>
          </article>
        `;
      }}).join("");

      if (state.openKey) renderDrawerContent();
    }}

    function renderLadderHtml(s, sim) {{
      const entry = Number(s.entry_price || 0);
      const sl = Number(s.stop_loss || 0);
      const tp = Number(s.take_profit || 0);
      const liq = Number(sim.liqPrice || 0);
      const be = s.direction === "long" ? entry + Math.abs(entry - sl) * 0.9 : entry - Math.abs(entry - sl) * 0.9;

      const pts = [entry, sl, tp, liq].filter(x => x > 0);
      const minP = Math.min(...pts);
      const maxP = Math.max(...pts);
      const span = Math.max(maxP - minP, entry * 0.005);
      const padMin = minP - span * 0.08;
      const padSpan = span * 1.16;
      const pos = p => Math.max(5, Math.min(95, ((p - padMin) / padSpan) * 100));

      const pE = pos(entry), pS = pos(sl), pT = pos(tp), pL = pos(liq);
      return `
        <div class="ladder">
          <div style="display:flex;justify-content:space-between;font-size:.76rem;color:var(--ink-2)">
            <span>Visual Price Map</span>
            <span class="mono">R:R ${{Number(s.risk_reward || 0).toFixed(1)}}:1</span>
          </div>
          <div class="ladder-bar-wrap">
            <div class="ladder-rail"></div>
            <div class="ladder-risk" style="left:${{Math.min(pE, pS)}}%;width:${{Math.abs(pE - pS)}}%"></div>
            <div class="ladder-reward" style="left:${{Math.min(pE, pT)}}%;width:${{Math.abs(pE - pT)}}%"></div>

            <div class="ladder-pin" style="left:${{pL}}%">
              <div class="ladder-lbl above" style="color:${{sim.slBeforeLiq ? "var(--warn)" : "var(--short)"}}">Liq</div>
              <div class="ladder-dot" style="background:${{sim.slBeforeLiq ? "var(--warn)" : "var(--short)"}}"></div>
            </div>
            <div class="ladder-pin" style="left:${{pS}}%">
              <div class="ladder-dot" style="background:var(--short)"></div>
              <div class="ladder-lbl below neg">SL</div>
            </div>
            <div class="ladder-pin" style="left:${{pE}}%">
              <div class="ladder-lbl above">Entry</div>
              <div class="ladder-dot" style="background:var(--ink)"></div>
            </div>
            <div class="ladder-pin" style="left:${{pT}}%">
              <div class="ladder-dot" style="background:var(--long)"></div>
              <div class="ladder-lbl below pos">TP2</div>
            </div>
          </div>

          <div class="price-2x2">
            <div class="p-tile"><div class="p-tile-k">Entry</div><div class="p-tile-v">${{fmtPrice(entry)}}</div></div>
            <div class="p-tile"><div class="p-tile-k">Stop Loss (-${{sim.slDistPct.toFixed(2)}}%)</div><div class="p-tile-v neg">${{fmtPrice(sl)}}</div></div>
            <div class="p-tile"><div class="p-tile-k">TP1 · Move SL to BE (0.9R)</div><div class="p-tile-v warn">${{fmtPrice(be)}}</div></div>
            <div class="p-tile"><div class="p-tile-k">TP2 · Final Target (+${{sim.tpDistPct.toFixed(2)}}%)</div><div class="p-tile-v pos">${{fmtPrice(tp)}}</div></div>
          </div>
        </div>
      `;
    }}

    function renderDrawerContent() {{
      const s = visibleSignals.find(r => sigKey(r) === state.openKey) || cryptoSignals.find(r => sigKey(r) === state.openKey);
      if (!s) return;
      const meta = s.metadata || {{}};
      const fut = meta.futures || {{}};
      const bt = meta.backtest || {{}};
      const mtf = meta.mtf || {{}};
      const fta = meta.full_ta || null;
      const mp = fut.micro_plan || null;
      const tf = meta.timeframe || "1h";
      const sim = computeSim(s, state.simLev, state.simMargin);
      const isLong = s.direction === "long";

      document.getElementById("drawerTitle").innerHTML =
        `<span>${{esc(s.symbol)}}</span> <span class="badge ${{isLong ? "b-long" : "b-short"}}">${{isLong ? "Long" : "Short"}}</span>`;
      document.getElementById("drawerSub").innerHTML =
        `<span>${{esc(fmtStrat(s.strategy))}}</span> &middot; <span class="mono">${{esc(tf)}}</span> &middot; <span>Confidence <strong class="mono">${{Math.round(Number(s.confidence || 0) * 100)}}%</strong></span>`;
      document.getElementById("drawerTvLink").href =
        `https://www.tradingview.com/chart/?symbol=BINANCE:${{encodeURIComponent(s.symbol)}}&interval=${{tf === "15m" ? "15" : "60"}}`;

      const isLimit = (meta.entry_type || fut.entry_type) === "limit";
      const nowP = Number(meta.current_market_price || 0);
      const limitDist = Number(meta.limit_distance_pct || 0);
      const targetTab = sim.lev >= 75 ? "ultra_100x" : sim.lev >= 40 ? "scalp_50x" : "sniper_20x_35x";
      const targetTabLabel = targetTab === "ultra_100x" ? "100x Limit Zone" : targetTab === "scalp_50x" ? "50x Scalp (5m)" : "20x–35x Sniper (15m)";

      const mismatchHtml = sim.isMismatch
        ? `<div class="callout rekt"><span><strong>Leverage Mismatch:</strong> Analisa ini dibuat untuk <strong>${{esc(sim.clsLabel)}}</strong> (SL ${{sim.slDistPct.toFixed(2)}}%). Jangan pakai ${{sim.lev}}x di SL ini!</span><button class="apply-pill" type="button" onclick="selectLevClass('${{targetTab}}');closeDrawer()">Buka ${{targetTabLabel}}</button></div>`
        : "";
      const limitBannerHtml = isLimit
        ? `<div class="callout" style="background:var(--brand-soft);border-color:var(--brand-border);color:var(--brand)"><span><strong>LIMIT ORDER ZONE:</strong> Pasang Limit ${{isLong ? "Buy" : "Sell"}} di <strong>${{fmtPrice(s.entry_price)}}</strong>${{nowP ? ` (Now ${{fmtPrice(nowP)}}, ${{limitDist.toFixed(2)}}% away)` : ""}} · Maker fee ${{sim.feeRtPct.toFixed(2)}}%</span></div>`
        : "";

      const safetyCopy = sim.status === "safe"
        ? `Safe: SL triggers before liquidation (+${{sim.bufPct.toFixed(1)}}% buffer)`
        : sim.status === "tight"
        ? `Tight: liquidation is +${{sim.bufPct.toFixed(1)}}% past stop loss`
        : `Danger: liquidated at ${{fmtPrice(sim.liqPrice)}} before SL!`;

      const minOrderHtml = !sim.meetsMinOrder
        ? `<div class="callout tight"><span>Order size <strong>$${{sim.notional.toFixed(1)}}</strong> &lt; exchange min <strong>$${{sim.minNotional}}</strong></span>${{mp ? `<button class="apply-pill" type="button" onclick="applyMicroPlan()">Use $${{mp.recommended_margin_usd}} @ ${{mp.recommended_leverage}}x</button>` : ""}}</div>`
        : `<div class="callout"><span>Passes min order ($${{sim.minNotional}}) &middot; Est. fee <strong class="mono">$${{sim.feeUsd.toFixed(3)}}</strong> (${{sim.feeRtPct.toFixed(2)}}%)</span>${{mp && mp.eligible_under_10 ? `<button class="apply-pill" type="button" onclick="applyMicroPlan()">Micro $${{mp.recommended_margin_usd}} @ ${{mp.recommended_leverage}}x</button>` : ""}}</div>`;

      const tierRows = [5, 10, 20, 50, 100].map(lv => {{
        const ts = computeSim(s, lv, state.simMargin);
        const st = !ts.meetsMinOrder
          ? `<span class="warn">&lt;$${{ts.minNotional}}</span>`
          : ts.status === "safe" ? `<span class="pos">Safe</span>`
          : ts.status === "tight" ? `<span class="warn">Tight</span>`
          : `<span class="neg">Liq&lt;SL</span>`;
        return `
          <tr onclick="setBudgetAndLev(state.simMargin, ${{lv}})" title="Apply ${{lv}}x">
            <td><strong>${{lv}}x</strong></td>
            <td>${{fmtPrice(ts.liqPrice)}}</td>
            <td class="pos">+$${{ts.netTpUsd.toFixed(2)}}</td>
            <td class="neg">-$${{Math.abs(ts.netSlUsd).toFixed(2)}} (${{Math.min(100, ts.slRiskPct).toFixed(0)}}%)</td>
            <td>${{st}}</td>
          </tr>
        `;
      }}).join("");

      let taBlock = "";
      if (fta && fta.indicators) {{
        const cats = fta.category_scores || {{}};
        const ind = fta.indicators || {{}};
        const vp = fta.volume_profile || {{}};
        const fib = fta.fibonacci || {{}};
        const st = fta.structure || {{}};
        const sc = Number(fta.score || 50);
        const scCls = v => v >= 58 ? "pos" : v <= 42 ? "neg" : "";

        const flags = [];
        if (st.bos && st.bos !== "none") flags.push(`<span class="badge ${{st.bos.includes("bull") ? "b-long" : "b-short"}}">${{esc(st.bos.replace(/_/g, " "))}}</span>`);
        if (st.wyckoff && st.wyckoff !== "none") flags.push(`<span class="badge ${{st.wyckoff.includes("bull") ? "b-long" : "b-short"}}">Wyckoff ${{esc(st.wyckoff.replace(/_/g, " "))}}</span>`);
        if (st.divergence && st.divergence !== "none") flags.push(`<span class="badge ${{st.divergence.includes("bull") ? "b-long" : "b-short"}}">${{esc(st.divergence.replace(/_/g, " "))}}</span>`);
        if (st.candle_pattern && st.candle_pattern !== "none") flags.push(`<span class="badge b-brand">${{esc(st.candle_pattern.replace(/_/g, " "))}}</span>`);
        if (fib.in_golden_pocket) flags.push(`<span class="badge b-brand">Fib Golden Pocket</span>`);

        taBlock = `
          <div class="block">
            <div class="block-title">
              <span>Full Technical &amp; Structure Analysis</span>
              <span class="badge ${{sc >= 58 ? "b-long" : sc <= 42 ? "b-short" : "b-neutral"}} mono">${{esc(fta.rating)}} · ${{sc}}/100</span>
            </div>
            <div class="ta-bars">
              <div class="ta-bar-card"><div class="ta-bar-k">Trend</div><div class="ta-bar-v ${{scCls(cats.trend)}}">${{cats.trend ?? "—"}}</div></div>
              <div class="ta-bar-card"><div class="ta-bar-k">Structure</div><div class="ta-bar-v ${{scCls(cats.structure)}}">${{cats.structure ?? "—"}}</div></div>
              <div class="ta-bar-card"><div class="ta-bar-k">Momentum</div><div class="ta-bar-v ${{scCls(cats.momentum)}}">${{cats.momentum ?? "—"}}</div></div>
              <div class="ta-bar-card"><div class="ta-bar-k">Volume</div><div class="ta-bar-v ${{scCls(cats.volume)}}">${{cats.volume ?? "—"}}</div></div>
            </div>
            <div class="ta-cells mono">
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
            <div class="kv-2col">
              <div class="kv-row"><span>Vol Profile POC</span><span class="mono">${{fmtPrice(vp.poc)}}</span></div>
              <div class="kv-row"><span>VAH / VAL</span><span class="mono">${{fmtPrice(vp.vah)}} / ${{fmtPrice(vp.val)}}</span></div>
              <div class="kv-row"><span>Fib 0.618</span><span class="mono">${{fmtPrice(fib.fib_618)}} (${{esc(fib.zone || "mid")}})</span></div>
              <div class="kv-row"><span>Structure</span><span class="mono">${{esc(st.structure || "—")}}</span></div>
              <div class="kv-row"><span>Support / Res</span><span class="mono">${{fmtPrice(st.nearest_support)}} / ${{fmtPrice(st.nearest_resistance)}}</span></div>
              <div class="kv-row"><span>Aroon Up/Dn</span><span class="mono">${{esc(ind.aroon || "—")}}</span></div>
            </div>
            ${{flags.length ? `<div class="tags-wrap">${{flags.join("")}}</div>` : ""}}
          </div>
        `;
      }}

      const fundRate = Number(fut.funding?.rate_8h_pct || 0);
      const fundLive = String(fut.funding?.source || "").startsWith("live:");
      const reasons = (meta.reasons || []).map(r => `<span class="badge b-neutral">${{esc(r)}}</span>`).join("");

      document.getElementById("drawerBody").innerHTML = `
        ${{mismatchHtml}}
        ${{limitBannerHtml}}
        ${{renderLadderHtml(s, sim)}}

        <div class="block">
          <div class="block-title">
            <span>Position Risk &amp; Payoff · ${{esc(sim.clsLabel)}}</span>
            <span class="mono">$${{state.simMargin}} @ ${{sim.lev}}x (Max safe ${{sim.maxSafe}}x)</span>
          </div>
          ${{minOrderHtml}}
          <div class="callout ${{sim.status}}">
            <span>${{safetyCopy}}</span>
            <strong class="mono">${{fmtPrice(sim.liqPrice)}}</strong>
          </div>
          <div class="payoff-row">
            <div class="payoff-box gain">
              <span class="payoff-k">Net profit at TP2</span>
              <span class="payoff-v pos">${{sim.netTpUsd >= 0 ? "+" : ""}}$${{sim.netTpUsd.toFixed(2)}}</span>
              <span class="payoff-sub">+${{sim.tpRoiPct.toFixed(1)}}% ROI &middot; $${{sim.notional.toFixed(1)}} size</span>
            </div>
            <div class="payoff-box risk">
              <span class="payoff-k">Net loss at SL</span>
              <span class="payoff-v neg">-$${{Math.abs(sim.netSlUsd).toFixed(2)}}</span>
              <span class="payoff-sub">${{Math.min(100, sim.slRiskPct).toFixed(0)}}% of margin &middot; isolated</span>
            </div>
          </div>
        </div>

        <div class="block">
          <div class="block-title"><span>Leverage Tiers (click row to apply)</span><span class="mono">$${{state.simMargin}} margin</span></div>
          <div style="border:1px solid var(--border);border-radius:10px;overflow:hidden">
            <table class="tier-table">
              <thead><tr><th>Lev</th><th>Liq</th><th>Net TP</th><th>Net SL (%M)</th><th>Check</th></tr></thead>
              <tbody>${{tierRows}}</tbody>
            </table>
          </div>
        </div>

        ${{taBlock}}

        <div class="block">
          <div class="block-title"><span>Perpetuals &amp; Backtest Context</span></div>
          <div class="kv-2col">
            <div class="kv-row"><span>Funding (8h)</span><span class="mono">${{fundRate >= 0 ? "+" : ""}}${{fundRate.toFixed(4)}}% ${{fundLive ? "(Live)" : ""}}</span></div>
            <div class="kv-row"><span>Open interest</span><span class="mono">${{fmtUsd(fut.open_interest_usd)}}</span></div>
            <div class="kv-row"><span>4h / 1d MTF</span><span class="mono">${{esc(mtf.tf_4h || "—")}} / ${{esc(mtf.tf_1d || "—")}}</span></div>
            <div class="kv-row"><span>Backtest</span><span class="mono">${{bt.total_trades ? (Number(bt.win_rate || 0) * 100).toFixed(1) + "% WR (" + bt.total_trades + "t)" : "No history"}}</span></div>
          </div>
          ${{reasons ? `<div class="tags-wrap" style="margin-top:4px">${{reasons}}</div>` : ""}}
        </div>
      `;
    }}

    window.openBlueprint = function(idx) {{
      const s = visibleSignals[idx];
      if (!s) return;
      state.openKey = sigKey(s);
      renderDrawerContent();
      document.getElementById("drawerBackdrop").classList.add("open");
      document.getElementById("blueprintDrawer").classList.add("open");
      document.querySelectorAll(".opp-card").forEach((c, i) => c.classList.toggle("selected", i === idx));
    }};

    function closeDrawer() {{
      state.openKey = null;
      document.getElementById("drawerBackdrop").classList.remove("open");
      document.getElementById("blueprintDrawer").classList.remove("open");
      document.querySelectorAll(".opp-card.selected").forEach(c => c.classList.remove("selected"));
    }}

    window.setBudgetAndLev = function(margin, lev) {{
      state.simMargin = Math.max(1, Math.min(1000000, Number(margin) || 5));
      state.simLev = Math.max(0, Math.min(100, Number(lev) || 0));
      syncBudgetRail();
      renderCards();
    }};

    window.applyMicroPlan = function() {{
      const s = visibleSignals.find(r => sigKey(r) === state.openKey) || cryptoSignals.find(r => sigKey(r) === state.openKey);
      const mp = s?.metadata?.futures?.micro_plan;
      if (!mp) return;
      setBudgetAndLev(mp.recommended_margin_usd, mp.recommended_leverage);
      toast(`Applied $${{mp.recommended_margin_usd}} @ ${{mp.recommended_leverage}}x`);
    }};

    window.selectLevClass = function(cls) {{
      state.levClass = cls;
      document.querySelectorAll("#levClassStrip .lev-tab").forEach(t => {{
        t.classList.toggle("active", t.dataset.cls === cls);
      }});
      if (cls === "ultra_100x") state.simLev = 100;
      else if (cls === "scalp_50x") state.simLev = 50;
      else if (cls === "sniper_20x_35x") state.simLev = 25;
      else state.simLev = 0;
      syncBudgetRail();
      renderCards();
    }};

    window.resetFilters = function() {{
      state.levClass = "all";
      state.simLev = 0;
      state.search = "";
      state.direction = "all";
      state.strategy = "all";
      state.microOnly = false;
      state.sniperOnly = false;
      state.safeOnly = false;
      state.posBtOnly = false;
      state.confOnly = false;
      state.mtfOnly = false;
      document.querySelectorAll("#levClassStrip .lev-tab").forEach(t => t.classList.toggle("active", t.dataset.cls === "all"));
      document.getElementById("searchInput").value = "";
      document.getElementById("strategyFilter").value = "all";
      document.querySelectorAll(".seg button").forEach(b => b.classList.toggle("active", b.dataset.dir === "all"));
      ["microChip", "sniperChip", "safeChip", "posBtChip", "confChip", "mtfChip"].forEach(id => document.getElementById(id).classList.remove("active"));
      syncBudgetRail();
      renderCards();
    }};

    function renderBacktestLab() {{
      const entries = Object.entries(DATA.strategy_summary || {{}})
        .sort((a, b) => (b[1].avg_pf || 0) - (a[1].avg_pf || 0));

      document.getElementById("btTbody").innerHTML = entries.length
        ? entries.map(([name, st]) => `
            <tr>
              <td><strong>${{esc(fmtStrat(name))}}</strong></td>
              <td class="mono muted">${{esc(st.timeframe || "1h")}}</td>
              <td class="num mono">${{st.count}}</td>
              <td class="num mono">${{st.total_trades || 0}}</td>
              <td class="num mono">${{(Number(st.avg_wr || 0) * 100).toFixed(1)}}%</td>
              <td class="num mono ${{Number(st.avg_exp || 0) >= 0 ? "pos" : "neg"}}">${{Number(st.avg_exp || 0) >= 0 ? "+" : ""}}${{(Number(st.avg_exp || 0) * 100).toFixed(2)}}%</td>
              <td class="num mono"><strong>${{Number(st.avg_pf || 0).toFixed(2)}}</strong></td>
              <td class="num mono neg">${{(Number(st.avg_dd || 0) * 100).toFixed(1)}}%</td>
            </tr>
          `).join("")
        : `<tr><td colspan="8" style="text-align:center;padding:32px;color:var(--ink-3)">No backtest results yet.</td></tr>`;

      function cellLev(obj) {{
        if (!obj) return `<span class="muted">—</span>`;
        const ret = Number(obj.avg_ret_pct || 0);
        const liqs = Number(obj.total_liqs || 0);
        const pct = (Number(obj.liq_rate || 0) * 100).toFixed(1);
        return `<div class="mono ${{ret >= 0 ? "pos" : "neg"}}">${{ret >= 0 ? "+" : ""}}${{ret.toFixed(1)}}%</div><div class="mono" style="font-size:.72rem;color:${{liqs > 0 ? "var(--short)" : "var(--long)"}}">${{liqs}} liq (${{pct}}%)</div>`;
      }}

      document.getElementById("levBtTbody").innerHTML = entries.length
        ? entries.map(([name, st]) => {{
            const ls = st.leverage_sim || {{}};
            const surv50 = ls["50x"] ? Math.round(Number(ls["50x"].survival_rate || 0) * 100) : null;
            const surv100 = ls["100x"] ? Math.round(Number(ls["100x"].survival_rate || 0) * 100) : null;
            const refSurv = name === "ultra_100x" ? surv100 : surv50;
            const cls = refSurv === null ? "b-neutral" : refSurv >= 70 ? "b-long" : refSurv >= 40 ? "b-warn" : "b-short";
            return `
              <tr>
                <td><strong>${{esc(fmtStrat(name))}}</strong></td>
                <td class="mono muted">${{esc(st.timeframe || "1h")}}</td>
                <td class="num">${{cellLev(ls["5x"])}}</td>
                <td class="num">${{cellLev(ls["10x"])}}</td>
                <td class="num">${{cellLev(ls["20x"])}}</td>
                <td class="num">${{cellLev(ls["50x"])}}</td>
                <td class="num">${{cellLev(ls["100x"])}}</td>
                <td class="num"><span class="badge ${{cls}} mono">${{surv50 !== null ? surv50 + "%" : "—"}} / ${{surv100 !== null ? surv100 + "%" : "—"}}</span></td>
              </tr>
            `;
          }}).join("")
        : `<tr><td colspan="8" style="text-align:center;padding:32px;color:var(--ink-3)">No leveraged data yet.</td></tr>`;
    }}

    function renderPolymarket() {{
      const tbody = document.getElementById("pmTbody");
      if (!pmSignals.length) {{
        tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;padding:42px;color:var(--ink-2)">No binary mispricings (&ge; 1.5% edge) detected in this scan. Checked automatically every {update_min} minutes.</td></tr>`;
        return;
      }}
      tbody.innerHTML = pmSignals.map(s => {{
        const m = s.metadata || {{}};
        const url = m.slug ? `https://polymarket.com/event/${{encodeURIComponent(m.slug)}}` : "https://polymarket.com";
        const prices = Object.entries(m.prices || {{}}).map(([k, v]) => `${{k}} ${{Number(v).toFixed(3)}}`).join(" / ");
        return `
          <tr>
            <td style="white-space:normal;max-width:340px"><a href="${{url}}" target="_blank" rel="noopener" style="font-weight:600;color:var(--brand)">${{esc(m.market_question || s.symbol)}} ↗</a></td>
            <td class="mono">${{esc(prices)}}</td>
            <td class="num mono">${{Number(m.prob_sum || 0).toFixed(4)}}</td>
            <td class="num mono pos"><strong>+${{Number(m.edge_pct || 0).toFixed(2)}}%</strong></td>
            <td><span class="badge b-long">${{esc(String(s.direction || "").replace(/_/g, " "))}}</span></td>
            <td class="num mono">${{fmtUsd(m.volume_24h)}}</td>
            <td class="num mono">${{fmtUsd(m.liquidity)}}</td>
          </tr>
        `;
      }}).join("");
    }}

    function initCharts(force) {{
      if ((chartInstances.length && !force) || typeof Chart === "undefined") return;
      chartInstances.forEach(c => c.destroy());
      chartInstances = [];
      const cs = getComputedStyle(document.documentElement);
      const tickColor = cs.getPropertyValue("--ink-2").trim() || "#475569";
      const gridColor = cs.getPropertyValue("--border").trim() || "#e3e8f0";
      Chart.defaults.color = tickColor;
      Chart.defaults.borderColor = gridColor;

      const entries = Object.entries(DATA.strategy_summary || {{}});
      if (entries.length) {{
        chartInstances.push(new Chart(document.getElementById("perfChart"), {{
          type: "bar",
          data: {{
            labels: entries.map(([k]) => fmtStrat(k)),
            datasets: [
              {{ label: "Win Rate (%)", data: entries.map(([, v]) => Number((v.avg_wr * 100).toFixed(1))), backgroundColor: "#2563eb", borderRadius: 5 }},
              {{ label: "Profit Factor (×20)", data: entries.map(([, v]) => Number(Math.min(100, v.avg_pf * 20).toFixed(1))), backgroundColor: "#059669", borderRadius: 5 }}
            ]
          }},
          options: {{ responsive: true, maintainAspectRatio: false, scales: {{ y: {{ beginAtZero: true, max: 100, grid: {{ color: gridColor }} }}, x: {{ grid: {{ color: gridColor }} }} }} }}
        }}));
      }}

      const strats = [...new Set(cryptoSignals.map(s => s.strategy))];
      if (strats.length) {{
        chartInstances.push(new Chart(document.getElementById("signalsChart"), {{
          type: "bar",
          data: {{
            labels: strats.map(fmtStrat),
            datasets: [
              {{ label: "Long", data: strats.map(st => cryptoSignals.filter(s => s.strategy === st && s.direction === "long").length), backgroundColor: "#059669", borderRadius: 5 }},
              {{ label: "Short", data: strats.map(st => cryptoSignals.filter(s => s.strategy === st && s.direction === "short").length), backgroundColor: "#e11d48", borderRadius: 5 }}
            ]
          }},
          options: {{ responsive: true, maintainAspectRatio: false, scales: {{ x: {{ stacked: true, grid: {{ color: gridColor }} }}, y: {{ stacked: true, beginAtZero: true, ticks: {{ precision: 0 }}, grid: {{ color: gridColor }} }} }} }}
        }}));
      }}
    }}

    function syncThemeIcon(theme) {{
      const btn = document.getElementById("themeToggle");
      btn.innerHTML = theme === "dark"
        ? '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>'
        : '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
    }}

    // Navigation & Theme
    document.querySelectorAll(".nav-item").forEach(btn => {{
      btn.addEventListener("click", () => {{
        const target = btn.dataset.view;
        state.view = target;
        document.querySelectorAll(".nav-item").forEach(b => {{
          const active = b.dataset.view === target;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        }});
        document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + target));
        if (target === "backtest") initCharts(false);
      }});
    }});

    const savedTheme = localStorage.getItem("signal-studio-theme");
    if (savedTheme === "light" || savedTheme === "dark") {{
      document.documentElement.setAttribute("data-theme", savedTheme);
    }}
    syncThemeIcon(document.documentElement.getAttribute("data-theme") || "light");
    document.getElementById("themeToggle").addEventListener("click", () => {{
      const cur = document.documentElement.getAttribute("data-theme") || "light";
      const next = cur === "light" ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("signal-studio-theme", next);
      syncThemeIcon(next);
      if (chartInstances.length) initCharts(true);
    }});

    // Sidebar Budget & Leverage Listeners
    document.querySelectorAll("#railMarginPresets .mini-btn").forEach(b => {{
      b.addEventListener("click", () => setBudgetAndLev(Number(b.dataset.m), state.simLev));
    }});
    document.getElementById("railMarginInput").addEventListener("input", e => {{
      const val = Number(e.target.value);
      if (Number.isFinite(val) && val >= 0.5) {{
        state.simMargin = Math.max(1, Math.min(1000000, val));
        syncBudgetRail();
        renderCards();
      }}
    }});
    // Leverage-Class Tabs & Sidebar Presets (auto-sync so 50x/100x ALWAYS opens native tight-SL setups!)
    document.querySelectorAll("#levClassStrip .lev-tab").forEach(tab => {{
      tab.addEventListener("click", () => selectLevClass(tab.dataset.cls));
    }});
    document.querySelectorAll("#railLevPresets .mini-btn").forEach(b => {{
      b.addEventListener("click", () => {{
        const lv = Number(b.dataset.l);
        if (lv === 100) {{
          selectLevClass("ultra_100x");
          toast("Switched to 100x Limit Precision (5m · SL 0.25–0.38%)");
        }} else if (lv === 50) {{
          selectLevClass("scalp_50x");
          toast("Switched to 50x Micro-Scalp (5m · SL 0.50–0.95%)");
        }} else if (lv === 20) {{
          state.levClass = "sniper_20x_35x";
          document.querySelectorAll("#levClassStrip .lev-tab").forEach(t => t.classList.toggle("active", t.dataset.cls === "sniper_20x_35x"));
          setBudgetAndLev(state.simMargin, 20);
          toast("Switched to 20x–35x Sniper (15m · SL 0.7–1.8%)");
        }} else if (lv === 5 || lv === 10) {{
          state.levClass = "swing_5x_15x";
          document.querySelectorAll("#levClassStrip .lev-tab").forEach(t => t.classList.toggle("active", t.dataset.cls === "swing_5x_15x"));
          setBudgetAndLev(state.simMargin, lv);
        }} else {{
          selectLevClass("all");
        }}
      }});
    }});
    document.getElementById("railLevSlider").addEventListener("input", e => {{
      setBudgetAndLev(state.simMargin, Number(e.target.value));
    }});

    // Filters
    document.getElementById("searchInput").addEventListener("input", e => {{ state.search = e.target.value; renderCards(); }});
    document.getElementById("strategyFilter").addEventListener("change", e => {{ state.strategy = e.target.value; renderCards(); }});
    document.getElementById("sortSelect").addEventListener("change", e => {{ state.sortBy = e.target.value; renderCards(); }});
    document.querySelectorAll(".seg button").forEach(b => {{
      b.addEventListener("click", () => {{
        state.direction = b.dataset.dir;
        document.querySelectorAll(".seg button").forEach(x => x.classList.toggle("active", x === b));
        renderCards();
      }});
    }});
    function wireChip(id, prop, extra) {{
      document.getElementById(id).addEventListener("click", e => {{
        state[prop] = !state[prop];
        e.currentTarget.classList.toggle("active", state[prop]);
        if (extra) extra();
        renderCards();
      }});
    }}
    wireChip("microChip", "microOnly", () => {{ if (state.microOnly && state.simMargin >= 10) setBudgetAndLev(5, state.simLev); }});
    wireChip("sniperChip", "sniperOnly");
    wireChip("safeChip", "safeOnly");
    wireChip("posBtChip", "posBtOnly");
    wireChip("confChip", "confOnly");
    wireChip("mtfChip", "mtfOnly");
    document.getElementById("clearFiltersBtn").addEventListener("click", window.resetFilters);

    // Drawer Controls
    document.getElementById("closeDrawerBtn").addEventListener("click", closeDrawer);
    document.getElementById("drawerBackdrop").addEventListener("click", closeDrawer);
    document.getElementById("drawerCopyBtn").addEventListener("click", () => {{
      const s = visibleSignals.find(r => sigKey(r) === state.openKey) || cryptoSignals.find(r => sigKey(r) === state.openKey);
      if (!s) return;
      const sim = computeSim(s, state.simLev, state.simMargin);
      const text = `${{s.direction.toUpperCase()}} ${{s.symbol}} (${{s.strategy}}) | Entry ${{fmtPrice(s.entry_price)}} | SL ${{fmtPrice(s.stop_loss)}} | TP ${{fmtPrice(s.take_profit)}} | $${{state.simMargin}} @ ${{sim.lev}}x (Liq ${{fmtPrice(sim.liqPrice)}}, SL ${{Math.min(100, sim.slRiskPct).toFixed(0)}}% margin)`;
      navigator.clipboard?.writeText(text).then(() => toast("Trade plan copied"));
    }});

    document.addEventListener("keydown", e => {{
      const tag = (e.target && e.target.tagName) || "";
      if (e.key === "Escape") closeDrawer();
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.key === "/") {{
        e.preventDefault();
        document.getElementById("searchInput").focus();
      }}
    }});

    renderChrome();
    syncBudgetRail();
    populateStrategySelect();
    renderCards();
    renderBacktestLab();
    renderPolymarket();

    setTimeout(() => location.reload(), {update_min} * 60 * 1000);
  </script>
</body>
</html>
"""
