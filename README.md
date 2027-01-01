# Strategy Screener

**Free, automated multi-market crypto & prediction-market strategy screener with walk-forward backtesting, multi-timeframe confirmation, live perpetual funding/OI, and interactive GitHub Pages dashboard.**

Live Dashboard: **https://kurniawanjonathan77-cmyk.github.io/strategy-screener/**

## Key Features

- **8 Built-in Crypto Strategies (1h Swing + 15m High-Leverage Sniper)**:
  - `high_lev_sniper` (**15m** — EMA 9/21/50 + RSI-7 + VWAP + tight ATR SL `0.4%–1.5%` engineered for 10x–50x+ isolated futures)
  - `mean_reversion` (RSI + Bollinger Bands + Z-Score)
  - `momentum` (MACD + EMA Crossover + ROC)
  - `breakout` (Donchian Channels + Volume Surge + ATR Stop)
  - `volatility` (Keltner/Bollinger Squeeze + Volatility Rank)
  - `trend_following` (EMA 200/50/20 + ADX + Pullback Entry)
  - `volume_breakout` (Volume Spike + Candle Expansion + VWAP)
  - `mean_reversion_scalp` (Fast RSI-7 + Wide BB-2.5σ + Squeeze Filter)
- **Live 1x–100x Leverage Simulator & Multi-Tier Matrix**: Interactive slider (`Auto Safe`, `5x`, `10x`, `20x`, `50x`, `100x`) + editable margin input on the dashboard with real-time Liquidation Price, `SAFE` / `TIGHT` / `LIQ < SL` safety checks, and High-Leverage Backtest Survival Simulation (intra-candle MAE liquidation check across `5x / 10x / 20x / 50x`).
- **Geo-Block Resilient Market Data**: Uses Binance's unrestricted `data-api.binance.vision` mirror with concurrent async batching and CoinGecko fallback (works reliably on GitHub Actions US runners without HTTP 451).
- **Live Perpetual Futures Metrics**: Pulls real-time Funding Rates (8h normalized) and Open Interest (USD) from Hyperliquid & OKX public APIs — zero API keys required.
- **Multi-Timeframe (MTF) Confirmation**: Derives `4h` and `1d` trend bias from `1h` candles and adjusts signal confidence for trend-aligned vs counter-trend setups.
- **Cross-Strategy Confluence Scoring**: Highlights pairs where 2+ independent strategies agree on the same direction (`2x+ Confluence`).
- **Market Regime Classifier**: Tracks BTC `4h`/`1d` trend & 24h/7d momentum (`RISK-ON`, `BULLISH`, `SIDEWAYS`, `BEARISH`, `RISK-OFF`).
- **Walk-Forward Backtest Engine**: Normalized percentage-return PnL (with round-trip fee modeling) so high-priced (`BTC`) and low-priced (`BONK`) coins are evaluated fairly.
- **Polymarket Mispricing Scanner**: Scans active binary markets via Polymarket Gamma API for `YES + NO ≠ 1.0` arbitrage edges.
- **Interactive Dashboard**: Search, filter (Strategy, Long/Short, Risk Level, Confluence 2x+, MTF Aligned, Min Confidence), sortable columns, Chart.js performance visuals, direct TradingView links, and one-click trade setup copy.
- **Optional Telegram & Discord Alerts**: Automatically dispatches high-conviction signals when configured via GitHub Repository Secrets.

## Optional: Enable Telegram / Discord Alerts

Go to your repo **Settings → Secrets and variables → Actions → New repository secret** and add any of:

| Secret | Description |
|--------|-------------|
| `TELEGRAM_BOT_TOKEN` | Bot token from `@BotFather` |
| `TELEGRAM_CHAT_ID` | Target user, group, or channel chat ID |
| `DISCORD_WEBHOOK_URL` | Discord channel webhook URL |

If none are set, alerts are skipped silently without affecting the workflow.

## Output APIs (GitHub Pages)

| Endpoint | Description |
|----------|-------------|
| `/` (`index.html`) | Interactive trading terminal dashboard |
| `/signals.json` | Active crypto + Polymarket signals with MTF, Confluence & Futures metadata |
| `/performance.json` | Walk-forward backtest results and per-strategy aggregates |
| `/summary.json` | Market regime, scan counts, and summary stats |

## Local Development

```bash
pip install -r requirements.txt
pytest -q
python run.py
```

## Disclaimer

Educational and research tool only. Not financial advice. Always manage risk independently.
