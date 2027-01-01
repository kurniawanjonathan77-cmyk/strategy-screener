"""Dashboard Generator - Interactive Trading Terminal + Live 1x-100x Leverage Simulator"""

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

    # Aggregate strategy summary + high-leverage survival simulation per strategy
    strategy_summary: Dict[str, Dict] = {}
    lev_accum = defaultdict(lambda: defaultdict(lambda: {
        "count": 0, "trades": 0, "liqs": 0, "ret": 0.0, "dd": 0.0, "wr": 0.0, "survived": 0
    }))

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
    """Build a self-contained interactive dark trading dashboard with live 1x-100x simulator."""
    title = html_lib.escape(str(payload.get("title", "Strategy Screener")))
    repo_url = html_lib.escape(str(payload.get("repo_url", "https://github.com")))
    update_min = int(payload.get("update_interval_min", 30))
    embedded_json = safe_json_dumps(payload, indent=None).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #090d16;
      --surface: #111827;
      --surface-2: #161f31;
      --border: #243047;
      --text: #e6edf7;
      --muted: #8b9bb4;
      --accent: #38bdf8;
      --green: #22c55e;
      --green-bg: rgba(34, 197, 94, 0.14);
      --red: #ef4444;
      --red-bg: rgba(239, 68, 68, 0.14);
      --amber: #f59e0b;
      --amber-bg: rgba(245, 158, 11, 0.15);
      --purple: #a78bfa;
      --purple-bg: rgba(167, 139, 250, 0.16);
      --pink: #f472b6;
      --pink-bg: rgba(244, 114, 182, 0.16);
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top right, #111c33 0%, var(--bg) 45%);
      color: var(--text);
      line-height: 1.5;
      min-height: 100vh;
    }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .container {{ max-width: 1540px; margin: 0 auto; padding: 20px 24px 48px; }}

    .topbar {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 16px; padding-bottom: 18px; margin-bottom: 22px;
      border-bottom: 1px solid var(--border);
    }}
    .brand h1 {{ font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }}
    .brand .subtitle {{ color: var(--muted); font-size: 0.85rem; margin-top: 2px; }}
    .topbar-right {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }}
    .regime-pill {{
      display: inline-flex; align-items: center; gap: 8px;
      padding: 7px 14px; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
      border: 1px solid var(--border); background: var(--surface);
    }}
    .regime-pill.bull {{ border-color: rgba(34,197,94,0.45); background: var(--green-bg); color: #86efac; }}
    .regime-pill.bear {{ border-color: rgba(239,68,68,0.45); background: var(--red-bg); color: #fca5a5; }}
    .regime-pill.neutral {{ border-color: rgba(245,158,11,0.45); background: var(--amber-bg); color: #fcd34d; }}
    .updated-chip {{ color: var(--muted); font-size: 0.8rem; background: var(--surface); padding: 7px 12px; border-radius: 8px; border: 1px solid var(--border); }}

    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 14px; margin-bottom: 22px;
    }}
    .kpi-card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 15px 17px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 1.5rem; font-weight: 700; margin-top: 4px; }}
    .kpi-sub {{ color: var(--muted); font-size: 0.77rem; margin-top: 3px; }}
    .pos {{ color: var(--green); }}
    .neg {{ color: var(--red); }}
    .warn {{ color: var(--amber); }}

    /* Live Leverage Simulator Bar */
    .sim-bar {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 14px;
      padding: 14px 18px; margin-bottom: 20px; border-radius: 12px;
      background: linear-gradient(135deg, rgba(56,189,248,0.10), rgba(167,139,250,0.08));
      border: 1px solid rgba(56,189,248,0.35);
    }}
    .sim-title {{ font-weight: 700; font-size: 0.92rem; color: #7dd3fc; display: flex; align-items: center; gap: 8px; }}
    .sim-presets {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .preset-btn {{
      background: var(--bg); color: var(--muted); border: 1px solid var(--border);
      border-radius: 7px; padding: 5px 10px; font-size: 0.78rem; font-weight: 700; cursor: pointer;
    }}
    .preset-btn.active {{ background: var(--accent); color: #04111d; border-color: var(--accent); }}
    .preset-btn.degen.active {{ background: var(--red); color: white; border-color: var(--red); }}
    .sim-control {{ display: inline-flex; align-items: center; gap: 8px; font-size: 0.82rem; color: var(--text); }}
    .sim-control input[type="number"] {{
      width: 92px; background: var(--bg); color: var(--text); border: 1px solid var(--border);
      border-radius: 7px; padding: 5px 8px; font-size: 0.84rem; font-family: ui-monospace, monospace;
    }}
    .sim-control input[type="range"] {{ width: 130px; accent-color: var(--accent); }}
    .sim-note {{ font-size: 0.76rem; color: var(--muted); margin-left: auto; }}

    .charts-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 16px; margin-bottom: 24px;
    }}
    .panel {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 18px 20px; margin-bottom: 24px;
    }}
    .panel-header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 14px;
    }}
    .panel-title {{ font-size: 1.06rem; font-weight: 600; }}
    .chart-box {{ position: relative; height: 240px; width: 100%; }}

    .toolbar {{
      display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
      margin-bottom: 14px; padding: 12px; border-radius: 10px;
      background: var(--surface-2); border: 1px solid var(--border);
    }}
    .toolbar input[type="text"], .toolbar select {{
      background: var(--bg); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 7px 10px; font-size: 0.83rem; outline: none;
    }}
    .toolbar input[type="text"] {{ min-width: 190px; flex: 1; }}
    .toolbar input[type="text"]:focus, .toolbar select:focus {{ border-color: var(--accent); }}
    .toggle-btn {{
      background: var(--bg); color: var(--muted); border: 1px solid var(--border);
      border-radius: 8px; padding: 7px 10px; font-size: 0.8rem; font-weight: 600;
      cursor: pointer; transition: 0.15s;
    }}
    .toggle-btn.active {{ background: rgba(56,189,248,0.16); color: var(--accent); border-color: var(--accent); }}
    .toggle-btn.sniper.active {{ background: var(--pink-bg); color: var(--pink); border-color: var(--pink); }}
    .toggle-btn.safe.active {{ background: var(--green-bg); color: var(--green); border-color: var(--green); }}
    .slider-wrap {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.8rem; color: var(--muted); }}
    .slider-wrap input {{ accent-color: var(--accent); width: 90px; }}
    .count-badge {{ font-size: 0.8rem; color: var(--muted); margin-left: auto; }}

    .table-wrap {{ width: 100%; overflow-x: auto; border-radius: 10px; border: 1px solid var(--border); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
    th, td {{ padding: 10px 11px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th {{
      background: var(--surface-2); color: var(--muted); font-size: 0.72rem;
      text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; user-select: none;
    }}
    th.sortable {{ cursor: pointer; }}
    th.sortable:hover {{ color: var(--text); }}
    tr:last-child td {{ border-bottom: none; }}
    tbody tr:hover {{ background: rgba(56, 189, 248, 0.05); }}
    tr.rekt-row {{ background: rgba(239, 68, 68, 0.06); }}
    td.wrap {{ white-space: normal; min-width: 175px; max-width: 260px; color: var(--muted); font-size: 0.77rem; }}

    .badge {{
      display: inline-flex; align-items: center; gap: 4px;
      padding: 2px 7px; border-radius: 6px; font-size: 0.7rem; font-weight: 700;
      letter-spacing: 0.02em; text-transform: uppercase;
    }}
    .b-long {{ background: var(--green-bg); color: var(--green); border: 1px solid rgba(34,197,94,0.35); }}
    .b-short {{ background: var(--red-bg); color: var(--red); border: 1px solid rgba(239,68,68,0.35); }}
    .b-strat {{ background: rgba(56,189,248,0.14); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.3); }}
    .b-sniper {{ background: var(--pink-bg); color: var(--pink); border: 1px solid rgba(244,114,182,0.4); }}
    .b-conf {{ background: var(--purple-bg); color: var(--purple); border: 1px solid rgba(167,139,250,0.4); }}
    .b-mtf-ok {{ background: var(--green-bg); color: #86efac; }}
    .b-mtf-warn {{ background: var(--amber-bg); color: #fcd34d; }}
    .b-mtf-bad {{ background: var(--red-bg); color: #fca5a5; }}
    .b-safe {{ background: var(--green-bg); color: var(--green); border: 1px solid rgba(34,197,94,0.35); }}
    .b-tight {{ background: var(--amber-bg); color: var(--amber); border: 1px solid rgba(245,158,11,0.4); }}
    .b-rekt {{ background: var(--red-bg); color: #fca5a5; border: 1px solid rgba(239,68,68,0.5); }}

    .sym-cell {{ display: flex; flex-direction: column; gap: 2px; }}
    .sym-top {{ display: flex; align-items: center; gap: 6px; font-weight: 700; }}
    .sym-actions {{ display: flex; align-items: center; gap: 5px; font-size: 0.72rem; color: var(--muted); }}
    .icon-btn {{
      background: transparent; border: 1px solid var(--border); color: var(--muted);
      border-radius: 5px; padding: 1px 6px; font-size: 0.69rem; cursor: pointer;
    }}
    .icon-btn:hover {{ color: var(--text); border-color: var(--accent); }}
    .icon-btn.matrix {{ color: #7dd3fc; border-color: rgba(56,189,248,0.4); }}

    .conf-wrap {{ display: flex; align-items: center; gap: 7px; }}
    .conf-bar {{ width: 58px; height: 6px; background: var(--border); border-radius: 4px; overflow: hidden; }}
    .conf-fill {{ height: 100%; border-radius: 4px; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem; }}
    .empty {{ text-align: center; padding: 34px 16px; color: var(--muted); }}

    /* Modal */
    .modal-backdrop {{
      position: fixed; inset: 0; background: rgba(4, 8, 16, 0.78);
      display: none; align-items: center; justify-content: center; padding: 16px; z-index: 1000;
    }}
    .modal-backdrop.open {{ display: flex; }}
    .modal-card {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      max-width: 860px; width: 100%; padding: 20px 22px; max-height: 90vh; overflow-y: auto;
    }}
    .modal-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }}
    .modal-close {{
      background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 5px 11px; cursor: pointer; font-weight: 600;
    }}

    footer {{
      margin-top: 32px; padding-top: 18px; border-top: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 10px; color: var(--muted); font-size: 0.8rem;
    }}
    .api-links {{ display: flex; gap: 12px; flex-wrap: wrap; }}

    @media (max-width: 768px) {{
      .container {{ padding: 12px; }}
      .charts-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="topbar">
      <div class="brand">
        <h1>Strategy Screener <span class="badge b-sniper">HIGH-LEV PRO</span></h1>
        <div class="subtitle">Multi-Timeframe (15m Sniper + 1h Swing) • Live 1x–100x Liquidation Simulator • Walk-Forward Backtested</div>
      </div>
      <div class="topbar-right">
        <div id="regime-pill" class="regime-pill">Loading regime...</div>
        <div id="updated-chip" class="updated-chip">Updated: —</div>
      </div>
    </header>

    <section class="kpi-grid" id="kpi-grid"></section>

    <!-- Live Interactive Leverage & Capital Simulator -->
    <section class="sim-bar">
      <div class="sim-title">Live Leverage Simulator</div>
      <div class="sim-presets" id="levPresets">
        <button class="preset-btn active" data-lev="0" type="button">Auto Safe</button>
        <button class="preset-btn" data-lev="5" type="button">5x Safe</button>
        <button class="preset-btn" data-lev="10" type="button">10x Mod</button>
        <button class="preset-btn" data-lev="20" type="button">20x High</button>
        <button class="preset-btn" data-lev="50" type="button">50x Scalp</button>
        <button class="preset-btn degen" data-lev="100" type="button">100x Degen</button>
      </div>
      <label class="sim-control">
        Slider: <strong id="simLevLabel">Auto</strong>
        <input type="range" id="simLevSlider" min="0" max="100" step="1" value="0" />
      </label>
      <label class="sim-control">
        Margin / Trade ($):
        <input type="number" id="simMarginInput" min="5" max="1000000" step="10" value="100" />
      </label>
      <div class="sim-note">Isolated margin • Otomatis cek <strong>SL vs Harga Likuidasi</strong> secara real-time</div>
    </section>

    <section class="charts-grid">
      <div class="panel" style="margin-bottom:0">
        <div class="panel-header"><h2 class="panel-title">Strategy Performance (Win Rate &amp; Profit Factor)</h2></div>
        <div class="chart-box"><canvas id="perfChart"></canvas></div>
      </div>
      <div class="panel" style="margin-bottom:0">
        <div class="panel-header"><h2 class="panel-title">Active Signals Breakdown (Long vs Short)</h2></div>
        <div class="chart-box"><canvas id="signalsChart"></canvas></div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Current Crypto Signals (15m High-Lev Sniper + 1h Strategies)</h2>
        <span class="count-badge" id="signals-count">0 signals</span>
      </div>

      <div class="toolbar">
        <input type="text" id="searchInput" placeholder="Search symbol, strategy, or reason (e.g. BTC, sniper, squeeze)..." />
        <select id="strategyFilter"><option value="all">All Strategies</option></select>
        <select id="directionFilter">
          <option value="all">All Sides</option>
          <option value="long">Long Only</option>
          <option value="short">Short Only</option>
        </select>
        <button class="toggle-btn sniper" id="sniperToggle" type="button">15m Sniper Only</button>
        <button class="toggle-btn safe" id="safeLevToggle" type="button">Safe at Selected Lev</button>
        <button class="toggle-btn" id="posBtToggle" type="button">Positive Backtest</button>
        <button class="toggle-btn" id="confluenceToggle" type="button">Confluence 2x+</button>
        <button class="toggle-btn" id="mtfToggle" type="button">MTF Aligned</button>
        <label class="slider-wrap">
          Min Conf: <strong id="minConfVal">50%</strong>
          <input type="range" id="minConfSlider" min="40" max="90" step="5" value="50" />
        </label>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="sortable" data-sort="symbol">Symbol</th>
              <th class="sortable" data-sort="strategy">Strategy / TF</th>
              <th class="sortable" data-sort="direction">Side</th>
              <th>MTF (4h/1d)</th>
              <th>Entry / SL / TP</th>
              <th class="sortable" data-sort="risk_reward">R:R</th>
              <th class="sortable" data-sort="confidence">Conf</th>
              <th class="sortable" data-sort="bt_wr">BT WR / Exp</th>
              <th class="sortable" data-sort="max_safe_lev">Sim Lev &amp; Liq Safety</th>
              <th class="sortable" data-sort="sim_tp_usd">Sim PnL ($) &amp; ROE</th>
              <th class="sortable" data-sort="funding">Funding (8h) &amp; OI</th>
              <th>Details</th>
            </tr>
          </thead>
          <tbody id="signals-tbody"></tbody>
        </table>
      </div>
    </section>

    <section class="panel" id="polymarket-section" style="display:none">
      <div class="panel-header">
        <h2 class="panel-title">Polymarket Mispricing Opportunities</h2>
        <span class="count-badge" id="pm-count">0 markets</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Market Question</th>
              <th>Outcomes &amp; Prices</th>
              <th>Prob Sum</th>
              <th>Edge</th>
              <th>Action</th>
              <th>24h Volume</th>
              <th>Liquidity</th>
            </tr>
          </thead>
          <tbody id="pm-tbody"></tbody>
        </table>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Walk-Forward Backtest Summary (1x Spot Baseline)</h2>
        <span class="count-badge" id="bt-count">0 strategies</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Strategy</th>
              <th>TF</th>
              <th>Symbols</th>
              <th>Total Trades</th>
              <th>Avg Win Rate</th>
              <th>Avg Expectancy / Trade</th>
              <th>Avg Sharpe</th>
              <th>Avg Max DD</th>
              <th>Avg Profit Factor</th>
            </tr>
          </thead>
          <tbody id="bt-tbody"></tbody>
        </table>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <h2 class="panel-title">High-Leverage Backtest Survival Simulation (5x / 10x / 20x / 50x Isolated)</h2>
        <span class="count-badge">Intra-candle MAE liquidation check • 5% equity margin/trade</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Strategy</th>
              <th>TF</th>
              <th>5x Ret / Liqs</th>
              <th>10x Ret / Liqs</th>
              <th>20x Ret / Liqs</th>
              <th>50x Ret / Liqs</th>
              <th>50x Survival</th>
            </tr>
          </thead>
          <tbody id="lev-bt-tbody"></tbody>
        </table>
      </div>
    </section>

    <footer>
      <div>
        Strategy Screener • Data: Binance Market Data (1h + 15m) + Hyperliquid/OKX Live Perps + Polymarket • Auto-updates every {update_min}m
      </div>
      <div class="api-links">
        <a href="signals.json" target="_blank">signals.json</a>
        <a href="performance.json" target="_blank">performance.json</a>
        <a href="summary.json" target="_blank">summary.json</a>
        <a href="{repo_url}" target="_blank">GitHub Repo</a>
      </div>
    </footer>
  </div>

  <!-- Multi-Tier Leverage Matrix Modal -->
  <div class="modal-backdrop" id="matrixModal">
    <div class="modal-card">
      <div class="modal-head">
        <h3 id="matrixTitle">Multi-Tier Leverage Matrix</h3>
        <button class="modal-close" type="button" id="closeMatrixBtn">Close ✕</button>
      </div>
      <div id="matrixSub" style="color:var(--muted);font-size:.82rem;margin-bottom:14px"></div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Tier</th>
              <th>Notional</th>
              <th>Liq Price</th>
              <th>Liq Dist</th>
              <th>SL Buffer</th>
              <th>TP Profit ($ / ROE)</th>
              <th>SL Loss ($ / ROE)</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody id="matrixTbody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script id="dashboard-data" type="application/json">{embedded_json}</script>
  <script>
    const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);
    const cryptoSignals = (DATA.signals || []).filter(s => s.strategy !== "polymarket_arb");
    const pmSignals = (DATA.signals || []).filter(s => s.strategy === "polymarket_arb");

    const state = {{
      search: "",
      strategy: "all",
      direction: "all",
      sniperOnly: false,
      safeLevOnly: false,
      positiveBtOnly: false,
      confluenceOnly: false,
      mtfOnly: false,
      minConf: 0.50,
      simLev: 0,        // 0 = Auto Safe per signal; 1..100 = manual override
      simMargin: 100,   // USD isolated margin per trade
      sortBy: "confidence",
      sortDir: "desc"
    }};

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

    function esc(str) {{
      return String(str ?? "").replace(/[&<>"']/g, m => ({{
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }}[m]));
    }}

    function computeLiveSim(s, overrideLev, marginUsd) {{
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
      const status = !slBeforeLiq ? "REKT_BEFORE_SL" : bufPct < 1.0 ? "TIGHT" : "SAFE";
      const roeTpPct = tpDist * lev * 100;
      const roeSlPct = slBeforeLiq ? Math.max(-100, -slDist * lev * 100) : -100;
      const tpUsd = marginUsd * (roeTpPct / 100);
      const slUsd = marginUsd * (roeSlPct / 100);
      const notional = marginUsd * lev;

      return {{
        lev, maxSafe, liqPrice, liqDistPct, bufPct, slBeforeLiq, status,
        roeTpPct, roeSlPct, tpUsd, slUsd, notional, slDistPct: slDist * 100
      }};
    }}

    function openMatrixModal(idx) {{
      const s = window.__renderedSignals[idx];
      if (!s) return;
      const tiers = [3, 5, 10, 20, 25, 50, 75, 100];
      const labels = {{ 3: "LOW", 5: "SAFE", 10: "MOD", 20: "HIGH", 25: "HIGH+", 50: "SCALP", 75: "DEGEN", 100: "DEGEN" }};
      const maxSafe = s.metadata?.futures?.leverage?.max_safe || 1;
      document.getElementById("matrixTitle").textContent = `${{s.symbol}} (${{s.direction.toUpperCase()}}) — Multi-Tier Leverage Matrix`;
      document.getElementById("matrixSub").innerHTML =
        `Entry <strong>${{fmtPrice(s.entry_price)}}</strong> • SL <span class="neg">${{fmtPrice(s.stop_loss)}}</span> • TP <span class="pos">${{fmtPrice(s.take_profit)}}</span> • Margin/Trade: <strong>$${{state.simMargin}}</strong> • Max Safe Lev (SL before Liq): <strong class="pos">${{maxSafe}}x</strong>`;

      document.getElementById("matrixTbody").innerHTML = tiers.map(t => {{
        const sim = computeLiveSim(s, t, state.simMargin);
        const stBadge = sim.status === "SAFE"
          ? `<span class="badge b-safe">SAFE</span>`
          : sim.status === "TIGHT"
          ? `<span class="badge b-tight">TIGHT</span>`
          : `<span class="badge b-rekt">LIQ &lt; SL ⚠</span>`;
        return `
          <tr class="${{sim.status === "REKT_BEFORE_SL" ? "rekt-row" : ""}}">
            <td><strong>${{t}}x</strong> <span style="color:var(--muted);font-size:.72rem">${{labels[t]}}</span></td>
            <td class="mono">$${{sim.notional.toLocaleString("en-US", {{ maximumFractionDigits: 0 }})}}</td>
            <td class="mono">${{fmtPrice(sim.liqPrice)}}</td>
            <td class="mono">${{sim.liqDistPct.toFixed(2)}}%</td>
            <td class="mono ${{sim.bufPct > 1 ? "pos" : sim.bufPct > 0 ? "warn" : "neg"}}">${{sim.bufPct >= 0 ? "+" : ""}}${{sim.bufPct.toFixed(2)}}%</td>
            <td class="mono pos">+$${{sim.tpUsd.toFixed(1)}} (+${{sim.roeTpPct.toFixed(0)}}%)</td>
            <td class="mono neg">-$${{Math.abs(sim.slUsd).toFixed(1)}} (${{sim.roeSlPct.toFixed(0)}}%)</td>
            <td>${{stBadge}}</td>
          </tr>
        `;
      }}).join("");

      document.getElementById("matrixModal").classList.add("open");
    }}

    function copySetup(idx) {{
      const s = window.__renderedSignals[idx];
      if (!s) return;
      const sim = computeLiveSim(s, state.simLev, state.simMargin);
      const text = `${{s.direction.toUpperCase()}} ${{s.symbol}} (${{s.strategy}} ${{s.metadata?.timeframe || "1h"}}) | Entry: ${{fmtPrice(s.entry_price)}} | SL: ${{fmtPrice(s.stop_loss)}} | TP: ${{fmtPrice(s.take_profit)}} | Lev: ${{sim.lev}}x (Liq: ${{fmtPrice(sim.liqPrice)}}, ${{sim.status}}) | R:R ${{s.risk_reward}}:1`;
      navigator.clipboard?.writeText(text);
    }}

    function renderHeader() {{
      const reg = DATA.market_regime || {{}};
      const pill = document.getElementById("regime-pill");
      const label = reg.regime || "UNKNOWN";
      pill.className = "regime-pill " + (label.includes("BULL") ? "bull" : label.includes("BEAR") ? "bear" : "neutral");
      const btcChg = Number(reg.btc_24h_pct || 0);
      const btcText = reg.btc_price ? `BTC $${{Number(reg.btc_price).toLocaleString("en-US")}} (${{btcChg >= 0 ? "+" : ""}}${{btcChg.toFixed(2)}}%)` : "";
      pill.innerHTML = `<span>Regime: ${{esc(label)}}</span>${{btcText ? `<span style="opacity:.85">• ${{btcText}}</span>` : ""}}`;

      const ts = DATA.timestamp ? new Date(DATA.timestamp) : new Date();
      document.getElementById("updated-chip").textContent = "Updated: " + ts.toISOString().replace("T", " ").slice(0, 16) + " UTC";
    }}

    function renderKPIs() {{
      const longs = cryptoSignals.filter(s => s.direction === "long").length;
      const shorts = cryptoSignals.filter(s => s.direction === "short").length;
      const snipers = cryptoSignals.filter(s => s.strategy === "high_lev_sniper").length;
      const highLevSafe = cryptoSignals.filter(s => (s.metadata?.futures?.leverage?.max_safe || 0) >= 20).length;
      const posBt = cryptoSignals.filter(s => s.metadata?.positive_backtest).length;

      const summaryVals = Object.values(DATA.strategy_summary || {{}});
      const avgWr = summaryVals.length ? summaryVals.reduce((a, b) => a + (b.avg_wr || 0), 0) / summaryVals.length : 0;
      const bestExp = summaryVals.length ? Math.max(...summaryVals.map(s => s.avg_exp || 0)) : 0;

      const cards = [
        {{ label: "Active Crypto Signals", val: cryptoSignals.length, sub: `${{longs}} Long • ${{shorts}} Short`, cls: "" }},
        {{ label: "15m High-Lev Snipers", val: snipers, sub: `${{highLevSafe}} signals safe ≥ 20x`, cls: highLevSafe > 0 ? "pos" : "" }},
        {{ label: "Positive Backtest Signals", val: posBt, sub: `Historical expectancy > 0%`, cls: posBt > 0 ? "pos" : "warn" }},
        {{ label: "Symbols & Live Perps", val: DATA.discovered_count || 0, sub: `${{DATA.live_futures_count || 0}} live funding/OI feeds`, cls: "" }},
        {{ label: "Avg Backtest Win Rate", val: (avgWr * 100).toFixed(1) + "%", sub: `${{(DATA.backtests || []).length}} walk-forward runs`, cls: avgWr >= 0.42 ? "pos" : "warn" }},
        {{ label: "Best Strategy Expectancy", val: (bestExp * 100).toFixed(2) + "%", sub: "Net return / trade (1x)", cls: bestExp > 0 ? "pos" : "neg" }}
      ];

      document.getElementById("kpi-grid").innerHTML = cards.map(c => `
        <div class="kpi-card">
          <div class="kpi-label">${{c.label}}</div>
          <div class="kpi-value ${{c.cls}}">${{c.val}}</div>
          <div class="kpi-sub">${{c.sub}}</div>
        </div>
      `).join("");
    }}

    function populateStrategyFilter() {{
      const sel = document.getElementById("strategyFilter");
      const strats = [...new Set(cryptoSignals.map(s => s.strategy))].sort();
      strats.forEach(st => {{
        const opt = document.createElement("option");
        opt.value = st;
        opt.textContent = st.replace(/_/g, " ").replace(/\\b\\w/g, c => c.toUpperCase());
        sel.appendChild(opt);
      }});
    }}

    function getSortValue(s, key) {{
      const bt = s.metadata?.backtest || {{}};
      const fut = s.metadata?.futures || {{}};
      switch (key) {{
        case "symbol": return s.symbol;
        case "strategy": return s.strategy;
        case "direction": return s.direction;
        case "risk_reward": return Number(s.risk_reward || 0);
        case "confidence": return Number(s.confidence || 0);
        case "bt_wr": return Number(bt.win_rate || 0);
        case "max_safe_lev": return Number(fut.leverage?.max_safe || 1);
        case "sim_tp_usd": return computeLiveSim(s, state.simLev, state.simMargin).tpUsd;
        case "funding": return Number(fut.funding?.rate_8h_pct || 0);
        default: return Number(s.confidence || 0);
      }}
    }}

    function renderSignalsTable() {{
      const q = state.search.trim().toLowerCase();
      let rows = cryptoSignals.filter(s => {{
        if (state.strategy !== "all" && s.strategy !== state.strategy) return false;
        if (state.direction !== "all" && s.direction !== state.direction) return false;
        if (state.sniperOnly && s.strategy !== "high_lev_sniper") return false;
        if (state.positiveBtOnly && !s.metadata?.positive_backtest) return false;
        if (state.confluenceOnly && ((s.metadata?.confluence?.count) || 1) < 2) return false;
        if (state.mtfOnly && !String(s.metadata?.mtf?.alignment || "").startsWith("aligned")) return false;
        if (Number(s.confidence || 0) < state.minConf) return false;
        if (state.safeLevOnly) {{
          const sim = computeLiveSim(s, state.simLev, state.simMargin);
          if (!sim.slBeforeLiq) return false;
        }}
        if (q) {{
          const hay = (s.symbol + " " + s.strategy + " " + (s.metadata?.timeframe || "") + " " + (s.metadata?.reasons || []).join(" ")).toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      rows.sort((a, b) => {{
        const va = getSortValue(a, state.sortBy);
        const vb = getSortValue(b, state.sortBy);
        if (typeof va === "string") return state.sortDir === "asc" ? va.localeCompare(vb) : vb.localeCompare(va);
        return state.sortDir === "asc" ? va - vb : vb - va;
      }});

      window.__renderedSignals = rows;
      document.getElementById("signals-count").textContent = `${{rows.length}} of ${{cryptoSignals.length}} signals`;
      const tbody = document.getElementById("signals-tbody");

      if (!rows.length) {{
        tbody.innerHTML = `<tr><td colspan="12" class="empty">No signals match the current filters. Try lowering leverage/Min Confidence or turning off strict filters.</td></tr>`;
        return;
      }}

      tbody.innerHTML = rows.map((s, idx) => {{
        const meta = s.metadata || {{}};
        const bt = meta.backtest || {{}};
        const fut = meta.futures || {{}};
        const mtf = meta.mtf || {{}};
        const conf = meta.confluence || {{ count: 1, strategies: [] }};
        const tf = meta.timeframe || "1h";
        const isSniper = s.strategy === "high_lev_sniper";

        const sim = computeLiveSim(s, state.simLev, state.simMargin);

        const chg24 = Number(meta.change_24h_pct || 0);
        const chgCls = chg24 >= 0 ? "pos" : "neg";
        const dirCls = s.direction === "long" ? "b-long" : "b-short";
        const confPct = Math.round(Number(s.confidence || 0) * 100);
        const confColor = confPct >= 75 ? "#22c55e" : confPct >= 60 ? "#f59e0b" : "#ef4444";

        const align = mtf.alignment || "neutral";
        const mtfCls = align.startsWith("aligned") ? "b-mtf-ok" : align.startsWith("counter") ? "b-mtf-bad" : "b-mtf-warn";
        const tfArrow = t => t === "bullish" ? "▲" : t === "bearish" ? "▼" : "•";
        const mtfBadge = mtf.tf_4h
          ? `<span class="badge ${{mtfCls}}" title="4h RSI: ${{mtf.rsi_4h ?? "-"}}">4h ${{tfArrow(mtf.tf_4h)}} / 1d ${{tfArrow(mtf.tf_1d)}}</span>`
          : `<span style="color:var(--muted)">—</span>`;

        const confBadge = conf.count >= 2
          ? `<div style="margin-top:4px"><span class="badge b-conf" title="Agreeing: ${{esc((conf.strategies || []).join(", "))}}">${{conf.count}}x Conf</span></div>`
          : "";

        const levBadge = sim.status === "SAFE"
          ? `<span class="badge b-safe">SAFE</span>`
          : sim.status === "TIGHT"
          ? `<span class="badge b-tight">TIGHT</span>`
          : `<span class="badge b-rekt">LIQ &lt; SL ⚠</span>`;

        const fundRate = Number(fut.funding?.rate_8h_pct || 0);
        const fundSrc = String(fut.funding?.source || "est").startsWith("live:") ? "LIVE" : "EST";
        const oiUsd = Number(fut.open_interest_usd || 0);

        const tvUrl = `https://www.tradingview.com/chart/?symbol=BINANCE:${{encodeURIComponent(s.symbol)}}&interval=${{tf === "15m" ? "15" : "60"}}`;
        const reasons = (meta.reasons || []).slice(0, 3).join("; ") || "—";

        return `
          <tr class="${{sim.status === "REKT_BEFORE_SL" ? "rekt-row" : ""}}">
            <td>
              <div class="sym-cell">
                <div class="sym-top">
                  <span>${{esc(s.symbol)}}</span>
                  <span class="${{chgCls}}" style="font-size:.73rem">${{chg24 >= 0 ? "+" : ""}}${{chg24.toFixed(1)}}%</span>
                </div>
                <div class="sym-actions">
                  <a href="${{tvUrl}}" target="_blank" rel="noopener">TV ↗</a>
                  <button class="icon-btn matrix" type="button" onclick="openMatrixModal(${{idx}})">Lev Matrix</button>
                  <button class="icon-btn" type="button" onclick="copySetup(${{idx}})">Copy</button>
                </div>
              </div>
            </td>
            <td>
              <span class="badge ${{isSniper ? "b-sniper" : "b-strat"}}">${{esc(s.strategy.replace(/_/g, " "))}}</span>
              <span style="font-size:.7rem;color:var(--muted);margin-left:3px">${{esc(tf)}}</span>
              ${{confBadge}}
            </td>
            <td><span class="badge ${{dirCls}}">${{esc(s.direction)}}</span></td>
            <td>${{mtfBadge}}</td>
            <td class="mono">
              <div>E: <strong>${{fmtPrice(s.entry_price)}}</strong> <span style="color:var(--muted);font-size:.71rem">(SL ${{sim.slDistPct.toFixed(1)}}%)</span></div>
              <div style="font-size:.73rem"><span class="neg">SL: ${{fmtPrice(s.stop_loss)}}</span> • <span class="pos">TP: ${{fmtPrice(s.take_profit)}}</span></div>
            </td>
            <td class="mono ${{s.risk_reward >= 2 ? "pos" : "warn"}}"><strong>${{Number(s.risk_reward || 0).toFixed(1)}}:1</strong></td>
            <td>
              <div class="conf-wrap">
                <div class="conf-bar"><div class="conf-fill" style="width:${{confPct}}%;background:${{confColor}}"></div></div>
                <span class="mono">${{confPct}}%</span>
              </div>
            </td>
            <td class="mono">
              <div>${{bt.total_trades ? (Number(bt.win_rate || 0) * 100).toFixed(1) + "%" : "—"}}</div>
              <div style="font-size:.73rem" class="${{(bt.expectancy || 0) > 0 ? "pos" : "neg"}}">${{bt.total_trades ? ((Number(bt.expectancy || 0) * 100).toFixed(2) + "% / " + bt.total_trades + "t") : "No BT"}}</div>
            </td>
            <td class="mono">
              <div><strong>${{sim.lev}}x</strong> ${{levBadge}}</div>
              <div style="font-size:.72rem;color:var(--muted)">Liq: ${{fmtPrice(sim.liqPrice)}} • MaxSafe <strong>${{sim.maxSafe}}x</strong></div>
            </td>
            <td class="mono">
              <div class="pos">+$${{sim.tpUsd.toFixed(1)}} (+${{sim.roeTpPct.toFixed(0)}}%)</div>
              <div class="neg" style="font-size:.73rem">-$${{Math.abs(sim.slUsd).toFixed(1)}} (${{sim.roeSlPct.toFixed(0)}}%)</div>
            </td>
            <td class="mono">
              <div>${{fundRate >= 0 ? "+" : ""}}${{fundRate.toFixed(4)}}% <span style="font-size:.65rem;color:${{fundSrc === "LIVE" ? "#22c55e" : "#8b9bb4"}}">${{fundSrc}}</span></div>
              <div style="font-size:.73rem;color:var(--muted)">OI: ${{fmtUsd(oiUsd)}}</div>
            </td>
            <td class="wrap">${{esc(reasons)}}</td>
          </tr>
        `;
      }}).join("");
    }}

    function renderPolymarket() {{
      if (!pmSignals.length) return;
      document.getElementById("polymarket-section").style.display = "block";
      document.getElementById("pm-count").textContent = `${{pmSignals.length}} opportunities`;
      document.getElementById("pm-tbody").innerHTML = pmSignals.map(s => {{
        const m = s.metadata || {{}};
        const link = m.slug ? `https://polymarket.com/event/${{encodeURIComponent(m.slug)}}` : "https://polymarket.com";
        const priceStr = Object.entries(m.prices || {{}}).map(([k, v]) => `${{k}}: ${{Number(v).toFixed(3)}}`).join(" | ");
        return `
          <tr>
            <td class="wrap"><a href="${{link}}" target="_blank" rel="noopener">${{esc(m.market_question || s.symbol)}} ↗</a></td>
            <td class="mono">${{esc(priceStr)}}</td>
            <td class="mono">${{Number(m.prob_sum || 0).toFixed(4)}}</td>
            <td class="mono pos"><strong>+${{Number(m.edge_pct || 0).toFixed(2)}}%</strong></td>
            <td><span class="badge b-long">${{esc(String(s.direction || "").replace(/_/g, " "))}}</span></td>
            <td class="mono">${{fmtUsd(m.volume_24h)}}</td>
            <td class="mono">${{fmtUsd(m.liquidity)}}</td>
          </tr>
        `;
      }}).join("");
    }}

    function renderBacktestSummary() {{
      const entries = Object.entries(DATA.strategy_summary || {{}})
        .sort((a, b) => (b[1].avg_exp || 0) - (a[1].avg_exp || 0));
      document.getElementById("bt-count").textContent = `${{entries.length}} strategies`;

      const tbody = document.getElementById("bt-tbody");
      const levTbody = document.getElementById("lev-bt-tbody");
      if (!entries.length) {{
        tbody.innerHTML = `<tr><td colspan="9" class="empty">No walk-forward backtests available yet.</td></tr>`;
        levTbody.innerHTML = `<tr><td colspan="7" class="empty">No leveraged backtest simulations available yet.</td></tr>`;
        return;
      }}

      tbody.innerHTML = entries.map(([name, st]) => `
        <tr>
          <td><span class="badge ${{name === "high_lev_sniper" ? "b-sniper" : "b-strat"}}">${{esc(name.replace(/_/g, " "))}}</span></td>
          <td class="mono">${{esc(st.timeframe || "1h")}}</td>
          <td class="mono">${{st.count}}</td>
          <td class="mono">${{st.total_trades || 0}}</td>
          <td class="mono">${{(Number(st.avg_wr || 0) * 100).toFixed(1)}}%</td>
          <td class="mono ${{Number(st.avg_exp || 0) >= 0 ? "pos" : "neg"}}">${{(Number(st.avg_exp || 0) * 100).toFixed(2)}}%</td>
          <td class="mono">${{Number(st.avg_sharpe || 0).toFixed(2)}}</td>
          <td class="mono neg">${{(Number(st.avg_dd || 0) * 100).toFixed(1)}}%</td>
          <td class="mono">${{Number(st.avg_pf || 0).toFixed(2)}}</td>
        </tr>
      `).join("");

      function fmtLevCell(simObj) {{
        if (!simObj) return `<span style="color:var(--muted)">—</span>`;
        const ret = Number(simObj.avg_ret_pct || 0);
        const liqs = Number(simObj.total_liqs || 0);
        const liqPct = (Number(simObj.liq_rate || 0) * 100).toFixed(1);
        return `
          <div class="${{ret >= 0 ? "pos" : "neg"}}">${{ret >= 0 ? "+" : ""}}${{ret.toFixed(1)}}%</div>
          <div style="font-size:.71rem;color:${{liqs > 0 ? "#fca5a5" : "#86efac"}}">${{liqs}} liqs (${{liqPct}}%)</div>
        `;
      }}

      levTbody.innerHTML = entries.map(([name, st]) => {{
        const ls = st.leverage_sim || {{}};
        const surv50 = ls["50x"] ? (Number(ls["50x"].survival_rate || 0) * 100).toFixed(0) + "%" : "—";
        const survCls = ls["50x"] && ls["50x"].survival_rate >= 0.7 ? "b-safe" : ls["50x"] && ls["50x"].survival_rate >= 0.4 ? "b-tight" : "b-rekt";
        return `
          <tr>
            <td><span class="badge ${{name === "high_lev_sniper" ? "b-sniper" : "b-strat"}}">${{esc(name.replace(/_/g, " "))}}</span></td>
            <td class="mono">${{esc(st.timeframe || "1h")}}</td>
            <td class="mono">${{fmtLevCell(ls["5x"])}}</td>
            <td class="mono">${{fmtLevCell(ls["10x"])}}</td>
            <td class="mono">${{fmtLevCell(ls["20x"])}}</td>
            <td class="mono">${{fmtLevCell(ls["50x"])}}</td>
            <td><span class="badge ${{survCls}}">${{surv50}}</span></td>
          </tr>
        `;
      }}).join("");
    }}

    function renderCharts() {{
      if (typeof Chart === "undefined") return;
      Chart.defaults.color = "#8b9bb4";
      Chart.defaults.borderColor = "rgba(36, 48, 71, 0.7)";

      const summaryEntries = Object.entries(DATA.strategy_summary || {{}});
      if (summaryEntries.length) {{
        new Chart(document.getElementById("perfChart"), {{
          type: "bar",
          data: {{
            labels: summaryEntries.map(([k]) => k.replace(/_/g, " ")),
            datasets: [
              {{
                label: "Avg Win Rate (%)",
                data: summaryEntries.map(([, v]) => Number((v.avg_wr * 100).toFixed(1))),
                backgroundColor: "rgba(56, 189, 248, 0.75)",
                borderRadius: 6
              }},
              {{
                label: "Profit Factor (×20)",
                data: summaryEntries.map(([, v]) => Number(Math.min(100, v.avg_pf * 20).toFixed(1))),
                backgroundColor: "rgba(34, 197, 94, 0.7)",
                borderRadius: 6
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
            labels: strats.map(s => s.replace(/_/g, " ")),
            datasets: [
              {{
                label: "Long",
                data: strats.map(st => cryptoSignals.filter(s => s.strategy === st && s.direction === "long").length),
                backgroundColor: "rgba(34, 197, 94, 0.8)",
                borderRadius: 6
              }},
              {{
                label: "Short",
                data: strats.map(st => cryptoSignals.filter(s => s.strategy === st && s.direction === "short").length),
                backgroundColor: "rgba(239, 68, 68, 0.8)",
                borderRadius: 6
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

    function setSimLeverage(lev) {{
      state.simLev = Number(lev);
      document.getElementById("simLevSlider").value = state.simLev;
      document.getElementById("simLevLabel").textContent = state.simLev === 0 ? "Auto" : state.simLev + "x";
      document.querySelectorAll("#levPresets .preset-btn").forEach(btn => {{
        btn.classList.toggle("active", Number(btn.dataset.lev) === state.simLev);
      }});
      renderSignalsTable();
    }}

    document.querySelectorAll("#levPresets .preset-btn").forEach(btn => {{
      btn.addEventListener("click", () => setSimLeverage(Number(btn.dataset.lev)));
    }});
    document.getElementById("simLevSlider").addEventListener("input", e => setSimLeverage(Number(e.target.value)));
    document.getElementById("simMarginInput").addEventListener("input", e => {{
      const v = Math.max(1, Number(e.target.value) || 100);
      state.simMargin = v;
      renderSignalsTable();
    }});

    document.getElementById("searchInput").addEventListener("input", e => {{ state.search = e.target.value; renderSignalsTable(); }});
    document.getElementById("strategyFilter").addEventListener("change", e => {{ state.strategy = e.target.value; renderSignalsTable(); }});
    document.getElementById("directionFilter").addEventListener("change", e => {{ state.direction = e.target.value; renderSignalsTable(); }});
    document.getElementById("sniperToggle").addEventListener("click", e => {{
      state.sniperOnly = !state.sniperOnly;
      e.currentTarget.classList.toggle("active", state.sniperOnly);
      renderSignalsTable();
    }});
    document.getElementById("safeLevToggle").addEventListener("click", e => {{
      state.safeLevOnly = !state.safeLevOnly;
      e.currentTarget.classList.toggle("active", state.safeLevOnly);
      renderSignalsTable();
    }});
    document.getElementById("posBtToggle").addEventListener("click", e => {{
      state.positiveBtOnly = !state.positiveBtOnly;
      e.currentTarget.classList.toggle("active", state.positiveBtOnly);
      renderSignalsTable();
    }});
    document.getElementById("confluenceToggle").addEventListener("click", e => {{
      state.confluenceOnly = !state.confluenceOnly;
      e.currentTarget.classList.toggle("active", state.confluenceOnly);
      renderSignalsTable();
    }});
    document.getElementById("mtfToggle").addEventListener("click", e => {{
      state.mtfOnly = !state.mtfOnly;
      e.currentTarget.classList.toggle("active", state.mtfOnly);
      renderSignalsTable();
    }});
    document.getElementById("minConfSlider").addEventListener("input", e => {{
      const pct = Number(e.target.value);
      document.getElementById("minConfVal").textContent = pct + "%";
      state.minConf = pct / 100;
      renderSignalsTable();
    }});
    document.querySelectorAll("th.sortable").forEach(th => {{
      th.addEventListener("click", () => {{
        const key = th.dataset.sort;
        if (state.sortBy === key) state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        else {{ state.sortBy = key; state.sortDir = "desc"; }}
        renderSignalsTable();
      }});
    }});

    document.getElementById("closeMatrixBtn").addEventListener("click", () => {{
      document.getElementById("matrixModal").classList.remove("open");
    }});
    document.getElementById("matrixModal").addEventListener("click", e => {{
      if (e.target.id === "matrixModal") e.currentTarget.classList.remove("open");
    }});

    renderHeader();
    renderKPIs();
    populateStrategyFilter();
    renderSignalsTable();
    renderPolymarket();
    renderBacktestSummary();
    renderCharts();

    setTimeout(() => location.reload(), {update_min} * 60 * 1000);
  </script>
</body>
</html>
"""
