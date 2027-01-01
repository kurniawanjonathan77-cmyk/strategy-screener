"""Dashboard Generator - Interactive Trading Terminal HTML + Safe JSON API for GitHub Pages"""

import html as html_lib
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
                    "trades": overall.get("total_trades", 0),
                    "win_rate": overall.get("win_rate", 0.0),
                    "expectancy": overall.get("expectancy", 0.0),
                    "sharpe": overall.get("sharpe_ratio", 0.0),
                    "max_dd": overall.get("max_drawdown", 0.0),
                    "profit_factor": overall.get("profit_factor", 0.0),
                    "total_return": overall.get("total_return", 0.0),
                    "passes_filters": bt.get("passes_filters", False),
                }
            )
        )

    # Aggregate strategy summary properly (fixes Avg Profit Factor bug)
    strategy_summary: Dict[str, Dict] = {}
    for bt in backtests:
        key = bt["strategy"]
        overall = bt.get("overall", {})
        if key not in strategy_summary:
            strategy_summary[key] = {
                "count": 0,
                "total_trades": 0,
                "avg_wr": 0.0,
                "avg_exp": 0.0,
                "avg_sharpe": 0.0,
                "avg_dd": 0.0,
                "avg_pf": 0.0,
                "passed": 0,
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

    for s in strategy_summary.values():
        if s["count"] > 0:
            s["avg_wr"] = round(s["avg_wr"] / s["count"], 4)
            s["avg_exp"] = round(s["avg_exp"] / s["count"], 4)
            s["avg_sharpe"] = round(s["avg_sharpe"] / s["count"], 2)
            s["avg_dd"] = round(s["avg_dd"] / s["count"], 4)
            s["avg_pf"] = round(s["avg_pf"] / s["count"], 2)

    regime = sanitize_for_json(market_regime or {})

    # Write JSON APIs (strictly JSON-safe, handles numpy.bool_, NaN, Timestamp, etc.)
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
    """Build a self-contained interactive dark trading dashboard."""
    title = html_lib.escape(str(payload.get("title", "Strategy Screener")))
    repo_url = html_lib.escape(str(payload.get("repo_url", "https://github.com")))
    update_min = int(payload.get("update_interval_min", 30))
    # Prevent </script> injection inside embedded JSON payload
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
    .container {{ max-width: 1480px; margin: 0 auto; padding: 20px 24px 48px; }}

    /* Header */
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

    /* KPI Grid */
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 14px; margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 16px 18px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; }}
    .kpi-sub {{ color: var(--muted); font-size: 0.78rem; margin-top: 3px; }}
    .pos {{ color: var(--green); }}
    .neg {{ color: var(--red); }}
    .warn {{ color: var(--amber); }}

    /* Panels & Charts */
    .charts-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 16px; margin-bottom: 26px;
    }}
    .panel {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 18px 20px; margin-bottom: 24px;
    }}
    .panel-header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 16px;
    }}
    .panel-title {{ font-size: 1.08rem; font-weight: 600; }}
    .chart-box {{ position: relative; height: 240px; width: 100%; }}

    /* Filters Toolbar */
    .toolbar {{
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      margin-bottom: 14px; padding: 12px; border-radius: 10px;
      background: var(--surface-2); border: 1px solid var(--border);
    }}
    .toolbar input[type="text"], .toolbar select {{
      background: var(--bg); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 7px 11px; font-size: 0.85rem; outline: none;
    }}
    .toolbar input[type="text"] {{ min-width: 210px; flex: 1; }}
    .toolbar input[type="text"]:focus, .toolbar select:focus {{ border-color: var(--accent); }}
    .toggle-btn {{
      background: var(--bg); color: var(--muted); border: 1px solid var(--border);
      border-radius: 8px; padding: 7px 11px; font-size: 0.82rem; font-weight: 600;
      cursor: pointer; transition: 0.15s;
    }}
    .toggle-btn.active {{ background: rgba(56,189,248,0.16); color: var(--accent); border-color: var(--accent); }}
    .slider-wrap {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.82rem; color: var(--muted); }}
    .slider-wrap input {{ accent-color: var(--accent); }}
    .count-badge {{ font-size: 0.8rem; color: var(--muted); margin-left: auto; }}

    /* Table */
    .table-wrap {{ width: 100%; overflow-x: auto; border-radius: 10px; border: 1px solid var(--border); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    th, td {{ padding: 11px 12px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th {{
      background: var(--surface-2); color: var(--muted); font-size: 0.74rem;
      text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600;
      user-select: none;
    }}
    th.sortable {{ cursor: pointer; }}
    th.sortable:hover {{ color: var(--text); }}
    tr:last-child td {{ border-bottom: none; }}
    tbody tr:hover {{ background: rgba(56, 189, 248, 0.05); }}
    td.wrap {{ white-space: normal; min-width: 190px; max-width: 280px; color: var(--muted); font-size: 0.78rem; }}

    /* Badges */
    .badge {{
      display: inline-flex; align-items: center; gap: 4px;
      padding: 2px 8px; border-radius: 6px; font-size: 0.72rem; font-weight: 700;
      letter-spacing: 0.02em; text-transform: uppercase;
    }}
    .b-long {{ background: var(--green-bg); color: var(--green); border: 1px solid rgba(34,197,94,0.35); }}
    .b-short {{ background: var(--red-bg); color: var(--red); border: 1px solid rgba(239,68,68,0.35); }}
    .b-strat {{ background: rgba(56,189,248,0.14); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.3); }}
    .b-conf {{ background: var(--purple-bg); color: var(--purple); border: 1px solid rgba(167,139,250,0.4); }}
    .b-mtf-ok {{ background: var(--green-bg); color: #86efac; }}
    .b-mtf-warn {{ background: var(--amber-bg); color: #fcd34d; }}
    .b-mtf-bad {{ background: var(--red-bg); color: #fca5a5; }}
    .b-risk-low {{ background: var(--green-bg); color: var(--green); }}
    .b-risk-med {{ background: var(--amber-bg); color: var(--amber); }}
    .b-risk-high {{ background: var(--red-bg); color: var(--red); }}

    .sym-cell {{ display: flex; flex-direction: column; gap: 2px; }}
    .sym-top {{ display: flex; align-items: center; gap: 6px; font-weight: 700; }}
    .sym-actions {{ display: flex; align-items: center; gap: 6px; font-size: 0.74rem; color: var(--muted); }}
    .icon-btn {{
      background: transparent; border: 1px solid var(--border); color: var(--muted);
      border-radius: 5px; padding: 1px 6px; font-size: 0.7rem; cursor: pointer;
    }}
    .icon-btn:hover {{ color: var(--text); border-color: var(--accent); }}

    .conf-wrap {{ display: flex; align-items: center; gap: 8px; }}
    .conf-bar {{ width: 64px; height: 6px; background: var(--border); border-radius: 4px; overflow: hidden; }}
    .conf-fill {{ height: 100%; border-radius: 4px; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.81rem; }}
    .empty {{ text-align: center; padding: 36px 16px; color: var(--muted); }}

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
        <h1>Strategy Screener <span class="badge b-strat">PRO</span></h1>
        <div class="subtitle">Multi-Timeframe Crypto &amp; Prediction Market Screener • Walk-Forward Backtested</div>
      </div>
      <div class="topbar-right">
        <div id="regime-pill" class="regime-pill">Loading regime...</div>
        <div id="updated-chip" class="updated-chip">Updated: —</div>
      </div>
    </header>

    <section class="kpi-grid" id="kpi-grid"></section>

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
        <h2 class="panel-title">Current Crypto Signals</h2>
        <span class="count-badge" id="signals-count">0 signals</span>
      </div>

      <div class="toolbar">
        <input type="text" id="searchInput" placeholder="Search symbol, strategy, or reason (e.g. BTC, squeeze)..." />
        <select id="strategyFilter"><option value="all">All Strategies</option></select>
        <select id="directionFilter">
          <option value="all">All Directions</option>
          <option value="long">Long Only</option>
          <option value="short">Short Only</option>
        </select>
        <select id="riskFilter">
          <option value="all">All Risk Levels</option>
          <option value="LOW">Low Risk</option>
          <option value="MEDIUM">Medium Risk</option>
          <option value="HIGH">High Risk</option>
        </select>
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
              <th class="sortable" data-sort="strategy">Strategy</th>
              <th class="sortable" data-sort="direction">Side</th>
              <th>MTF (4h / 1d)</th>
              <th>Entry / SL / TP</th>
              <th class="sortable" data-sort="risk_reward">R:R</th>
              <th class="sortable" data-sort="confidence">Conf</th>
              <th class="sortable" data-sort="bt_wr">BT WR / Exp</th>
              <th class="sortable" data-sort="leverage">Futures (Lev / Liq / ROE)</th>
              <th class="sortable" data-sort="funding">Funding (8h) &amp; OI</th>
              <th class="sortable" data-sort="risk">Risk</th>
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
        <h2 class="panel-title">Walk-Forward Backtest Summary</h2>
        <span class="count-badge" id="bt-count">0 strategies</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Symbols Tested</th>
              <th>Total Trades</th>
              <th>Avg Win Rate</th>
              <th>Avg Expectancy / Trade</th>
              <th>Avg Sharpe</th>
              <th>Avg Max DD</th>
              <th>Avg Profit Factor</th>
              <th>Passed Filter</th>
            </tr>
          </thead>
          <tbody id="bt-tbody"></tbody>
        </table>
      </div>
    </section>

    <footer>
      <div>
        Strategy Screener • Data: Binance Market Data + Hyperliquid/OKX Live Perps + Polymarket • Auto-updates every {update_min}m via GitHub Actions
      </div>
      <div class="api-links">
        <a href="signals.json" target="_blank">signals.json</a>
        <a href="performance.json" target="_blank">performance.json</a>
        <a href="summary.json" target="_blank">summary.json</a>
        <a href="{repo_url}" target="_blank">GitHub Repo</a>
      </div>
    </footer>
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
      risk: "all",
      confluenceOnly: false,
      mtfOnly: false,
      minConf: 0.50,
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

    function copySetup(idx) {{
      const s = window.__renderedSignals[idx];
      if (!s) return;
      const fut = (s.metadata && s.metadata.futures) || {{}};
      const lev = (fut.leverage && fut.leverage.suggested) || 1;
      const text = `${{s.direction.toUpperCase()}} ${{s.symbol}} (${{s.strategy}}) | Entry: ${{fmtPrice(s.entry_price)}} | SL: ${{fmtPrice(s.stop_loss)}} | TP: ${{fmtPrice(s.take_profit)}} | R:R ${{s.risk_reward}}:1 | Lev: ${{lev}}x`;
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
      const confluent = cryptoSignals.filter(s => ((s.metadata?.confluence?.count) || 1) >= 2).length;
      const mtfAligned = cryptoSignals.filter(s => String(s.metadata?.mtf?.alignment || "").startsWith("aligned")).length;

      const summaryVals = Object.values(DATA.strategy_summary || {{}});
      const avgWr = summaryVals.length ? summaryVals.reduce((a, b) => a + (b.avg_wr || 0), 0) / summaryVals.length : 0;
      const bestExp = summaryVals.length ? Math.max(...summaryVals.map(s => s.avg_exp || 0)) : 0;

      const cards = [
        {{ label: "Active Crypto Signals", val: cryptoSignals.length, sub: `${{longs}} Long • ${{shorts}} Short`, cls: "" }},
        {{ label: "High Confluence (2x+)", val: confluent, sub: `${{mtfAligned}} MTF aligned`, cls: confluent > 0 ? "pos" : "" }},
        {{ label: "Symbols Scanned", val: DATA.discovered_count || 0, sub: `${{DATA.live_futures_count || 0}} live perp feeds`, cls: "" }},
        {{ label: "Avg Backtest Win Rate", val: (avgWr * 100).toFixed(1) + "%", sub: `${{(DATA.backtests || []).length}} walk-forward runs`, cls: avgWr >= 0.45 ? "pos" : "warn" }},
        {{ label: "Best Strategy Expectancy", val: (bestExp * 100).toFixed(2) + "%", sub: "Net return / trade", cls: bestExp > 0 ? "pos" : "neg" }},
        {{ label: "Polymarket Arb", val: pmSignals.length, sub: "Binary mispricing alerts", cls: pmSignals.length > 0 ? "pos" : "" }}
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
        case "leverage": return Number(fut.leverage?.suggested || 1);
        case "funding": return Number(fut.funding?.rate_8h_pct || 0);
        case "risk": {{
          const r = fut.risk?.risk_level || "LOW";
          return r === "HIGH" ? 3 : r === "MEDIUM" ? 2 : 1;
        }}
        default: return Number(s.confidence || 0);
      }}
    }}

    function renderSignalsTable() {{
      const q = state.search.trim().toLowerCase();
      let rows = cryptoSignals.filter(s => {{
        if (state.strategy !== "all" && s.strategy !== state.strategy) return false;
        if (state.direction !== "all" && s.direction !== state.direction) return false;
        const riskLevel = s.metadata?.futures?.risk?.risk_level || "LOW";
        if (state.risk !== "all" && riskLevel !== state.risk) return false;
        if (state.confluenceOnly && ((s.metadata?.confluence?.count) || 1) < 2) return false;
        if (state.mtfOnly && !String(s.metadata?.mtf?.alignment || "").startsWith("aligned")) return false;
        if (Number(s.confidence || 0) < state.minConf) return false;
        if (q) {{
          const hay = (s.symbol + " " + s.strategy + " " + (s.metadata?.reasons || []).join(" ")).toLowerCase();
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
        tbody.innerHTML = `<tr><td colspan="12" class="empty">No signals match the current filters. Try lowering Min Confidence or resetting filters.</td></tr>`;
        return;
      }}

      tbody.innerHTML = rows.map((s, idx) => {{
        const meta = s.metadata || {{}};
        const bt = meta.backtest || {{}};
        const fut = meta.futures || {{}};
        const mtf = meta.mtf || {{}};
        const conf = meta.confluence || {{ count: 1, strategies: [] }};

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
          ? `<div style="margin-top:4px"><span class="badge b-conf" title="Agreeing: ${{esc((conf.strategies || []).join(", "))}}">${{conf.count}}x Confluence</span></div>`
          : "";

        const lev = fut.leverage?.suggested || 1;
        const liqBuf = Number(fut.liquidation?.buffer_from_sl_pct || 0);
        const roeTp = Number(fut.returns?.roe_tp_pct || 0);
        const roeSl = Number(fut.returns?.roe_sl_pct || 0);
        const fundRate = Number(fut.funding?.rate_8h_pct || 0);
        const fundSrc = String(fut.funding?.source || "est").startsWith("live:") ? "LIVE" : "EST";
        const oiUsd = Number(fut.open_interest_usd || 0);
        const riskLevel = fut.risk?.risk_level || "LOW";
        const riskCls = riskLevel === "HIGH" ? "b-risk-high" : riskLevel === "MEDIUM" ? "b-risk-med" : "b-risk-low";

        const tvUrl = `https://www.tradingview.com/chart/?symbol=BINANCE:${{encodeURIComponent(s.symbol)}}`;
        const reasons = (meta.reasons || []).slice(0, 3).join("; ") || "—";

        return `
          <tr>
            <td>
              <div class="sym-cell">
                <div class="sym-top">
                  <span>${{esc(s.symbol)}}</span>
                  <span class="${{chgCls}}" style="font-size:.74rem">${{chg24 >= 0 ? "+" : ""}}${{chg24.toFixed(1)}}%</span>
                </div>
                <div class="sym-actions">
                  <a href="${{tvUrl}}" target="_blank" rel="noopener">TV Chart ↗</a>
                  <button class="icon-btn" type="button" onclick="copySetup(${{idx}})">Copy</button>
                </div>
              </div>
            </td>
            <td>
              <span class="badge b-strat">${{esc(s.strategy.replace(/_/g, " "))}}</span>
              ${{confBadge}}
            </td>
            <td><span class="badge ${{dirCls}}">${{esc(s.direction)}}</span></td>
            <td>${{mtfBadge}}</td>
            <td class="mono">
              <div>E: <strong>${{fmtPrice(s.entry_price)}}</strong></div>
              <div style="font-size:.74rem"><span class="neg">SL: ${{fmtPrice(s.stop_loss)}}</span> • <span class="pos">TP: ${{fmtPrice(s.take_profit)}}</span></div>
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
              <div style="font-size:.74rem" class="${{(bt.expectancy || 0) >= 0 ? "pos" : "neg"}}">${{bt.total_trades ? ((Number(bt.expectancy || 0) * 100).toFixed(2) + "% / " + bt.total_trades + "t") : "No BT"}}</div>
            </td>
            <td class="mono">
              <div><strong>${{lev}}x</strong> <span style="color:var(--muted);font-size:.74rem">Buf ${{liqBuf.toFixed(1)}}%</span></div>
              <div style="font-size:.74rem"><span class="pos">+${{roeTp.toFixed(0)}}%</span> / <span class="neg">${{roeSl.toFixed(0)}}%</span></div>
            </td>
            <td class="mono">
              <div>${{fundRate >= 0 ? "+" : ""}}${{fundRate.toFixed(4)}}% <span style="font-size:.66rem;color:${{fundSrc === "LIVE" ? "#22c55e" : "#8b9bb4"}}">${{fundSrc}}</span></div>
              <div style="font-size:.74rem;color:var(--muted)">OI: ${{fmtUsd(oiUsd)}}</div>
            </td>
            <td><span class="badge ${{riskCls}}">${{esc(riskLevel)}}</span></td>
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
      if (!entries.length) {{
        tbody.innerHTML = `<tr><td colspan="9" class="empty">No walk-forward backtests available yet.</td></tr>`;
        return;
      }}
      tbody.innerHTML = entries.map(([name, st]) => `
        <tr>
          <td><span class="badge b-strat">${{esc(name.replace(/_/g, " "))}}</span></td>
          <td class="mono">${{st.count}}</td>
          <td class="mono">${{st.total_trades || 0}}</td>
          <td class="mono">${{(Number(st.avg_wr || 0) * 100).toFixed(1)}}%</td>
          <td class="mono ${{Number(st.avg_exp || 0) >= 0 ? "pos" : "neg"}}">${{(Number(st.avg_exp || 0) * 100).toFixed(2)}}%</td>
          <td class="mono">${{Number(st.avg_sharpe || 0).toFixed(2)}}</td>
          <td class="mono neg">${{(Number(st.avg_dd || 0) * 100).toFixed(1)}}%</td>
          <td class="mono">${{Number(st.avg_pf || 0).toFixed(2)}}</td>
          <td class="mono">${{st.passed || 0}} / ${{st.count}}</td>
        </tr>
      `).join("");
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

    // Wire events
    document.getElementById("searchInput").addEventListener("input", e => {{ state.search = e.target.value; renderSignalsTable(); }});
    document.getElementById("strategyFilter").addEventListener("change", e => {{ state.strategy = e.target.value; renderSignalsTable(); }});
    document.getElementById("directionFilter").addEventListener("change", e => {{ state.direction = e.target.value; renderSignalsTable(); }});
    document.getElementById("riskFilter").addEventListener("change", e => {{ state.risk = e.target.value; renderSignalsTable(); }});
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
