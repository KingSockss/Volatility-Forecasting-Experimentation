# Particular Plotly Visuals

This folder builds one focused dark-mode Plotly dashboard from the processed
BTCUSDT minute-level futures dataset.

## Regenerate

From the project root:

```bash
Venv/bin/python Particular_Visuals/build_particular_visuals.py
```

The HTML is written to:

```text
Particular_Visuals/output/btc_particular_visuals.html
```

Optional date filters accept offset-aware timestamps. Timestamp end values
include that exact minute:

```bash
Venv/bin/python Particular_Visuals/build_particular_visuals.py \
  --start "2026-03-01T00:00:00-05:00" \
  --end "2026-05-03T16:00:00-04:00"
```

## Panels

1. BTC futures close price.
2. BTC 1-minute log returns.
3. Signed trade imbalance and 1% bid-ask depth imbalance, with trade count as
   bottom-style bars on a secondary y-axis.
4. Bid depth 1%, ask depth 1%, BTC quantity volume bars, and max trade size
   bars on a secondary y-axis.
5. Spread quantity, calculated as `ask_depth_pct_1 - bid_depth_pct_1`.
