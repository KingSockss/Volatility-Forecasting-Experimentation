# Plotly Visual Dashboards

This folder contains scripts and generated HTML dashboards for inspecting the
processed BTCUSDT futures volatility dataset.

## Regenerate

From the project root:

```bash
Venv/bin/python Visuals/build_plotly_visuals.py
```

Optional custom dataset path:

```bash
Venv/bin/python Visuals/build_plotly_visuals.py \
  --dataset data/processed/btcusdt_futures_vol_jump_dataset.parquet \
  --output-dir Visuals
```

Optional timeframe filters accept offset-aware timestamps:

```bash
Venv/bin/python Visuals/build_plotly_visuals.py \
  --start 2026-03-01T00:00:00-05:00 \
  --end 2026-05-03T16:00:00-04:00
```

## Outputs

- `btc_trade_flow_dashboard.html`: stacked dark-mode plots for BTC futures
  close, log returns, quote volume, trade count, total quantity, buy quantity,
  sell quantity, signed quantity, trade imbalance, and max trade size.
- `btc_book_depth_dashboard.html`: stacked dark-mode plots for BTC futures
  close, log returns, bid depth, ask depth, bid notional, ask notional, depth
  imbalance, and notional imbalance.

All plots are sorted by UTC `minute` and use shared x-axes so panels stay
chronologically aligned.

The dataset currently contains USD-M futures data, so the price panel uses
`futures_close` as the BTC price series rather than a separate spot-market
close.
