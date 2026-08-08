# Binance USD-M Futures Volatility Dataset

`build_dataset.py` downloads public Binance BTCUSDT USD-M futures archives and
builds a UTC minute-level dataset for forecasting future volatility jumps.

The historical `bookDepth` archive is percentage-bucketed depth data. It is not
a full L2 order-book event stream and cannot reconstruct every individual price
level or queue update.

## Installation

From the project root, with the virtual environment active:

```bash
python -m pip install -r Data_Sourcing/requirements.txt
```

`pyarrow` is required to write Parquet files.

## Usage

`--start` and `--end` accept either `YYYY-MM-DD` dates or ISO timestamps.
Date-only values include the full date. Timestamp values include that exact
minute. Offset-aware timestamps are converted to UTC; naive timestamps use
`--timezone`, which defaults to `UTC`.

```bash
python Data_Sourcing/build_dataset.py \
  --start 2026-03-01T00:00:00-05:00 \
  --end 2026-05-03T16:00:00-04:00 \
  --symbol BTCUSDT
```

That New York window is stored as UTC minutes from
`2026-03-01T05:00:00Z` through `2026-05-03T20:00:00Z`, with an internal
exclusive end bound of `2026-05-03T20:01:00Z`.

Check the planned archive downloads without touching the network:

```bash
python Data_Sourcing/build_dataset.py \
  --start 2026-03-01T00:00:00-05:00 \
  --end 2026-05-03T16:00:00-04:00 \
  --symbol BTCUSDT \
  --dry-run
```

The script downloads complete monthly archives intersecting the requested
range. It also downloads kline history before `--start` for the 30-day label
threshold and up to five minutes after `--end` when the monthly archive exists.
BTCUSDT monthly aggTrade archives can be large, so allow substantial disk space
and runtime for multi-month builds.

Useful options:

```text
--data-dir PATH                    Data root; defaults to PROJECT_ROOT/data
--chunk-size N                    CSV rows processed per chunk; default 1,000,000
--book-depth-max-age-minutes N    Maximum age for carried-forward depth; default 10
--ca-bundle PATH                  Custom trusted HTTPS CA bundle
--overwrite                       Redownload and re-extract existing files
--timezone NAME                   Timezone for naive start/end values; default UTC
--dry-run                         Print UTC bounds and archive plan only
--log-level DEBUG|INFO|WARNING
```

## Directory Layout

```text
data/
  raw/
    archives/<dataset>/*.zip
    archives/<dataset>/*.zip.CHECKSUM
    csv/<dataset>/*.csv
  processed/
    intermediate/*.parquet
    btcusdt_futures_vol_jump_dataset.parquet
    btcusdt_futures_vol_jump_dataset.metadata.json
```

Existing archives and extracted CSVs are reused unless `--overwrite` is set.
Missing archives return a warning and are skipped. When a `.CHECKSUM` file is
available, the ZIP's SHA-256 hash must match before extraction.

## Output Columns

### Keys and Futures Klines

- `symbol`: Futures symbol, normally `BTCUSDT`.
- `minute`: UTC minute timestamp.
- `futures_open`, `futures_high`, `futures_low`, `futures_close`: Contract OHLC.
- `futures_volume`: Base-asset volume.
- `futures_quote_volume`: Quote-asset volume.
- `futures_trade_count`: Number of trades reported in the kline.
- `futures_taker_buy_base_volume`, `futures_taker_buy_quote_volume`: Taker-buy volume.

### AggTrade Features

Each Binance aggregate trade record counts once in `trade_count`.
`isBuyerMaker=True` is treated as sell-initiated; `False` is buy-initiated.

- `trade_count`: Number of aggregate trade records in the minute.
- `total_qty`: Total base quantity.
- `quote_volume`: Sum of `price * quantity`.
- `buy_qty`, `sell_qty`: Buy- and sell-initiated base quantity.
- `signed_qty`: `buy_qty - sell_qty`.
- `trade_imbalance`: `signed_qty / total_qty`.
- `max_trade_size`: Largest aggregate-trade quantity.

### Book-Depth Features

The script assumes negative percentage buckets are bids and positive buckets
are asks. For each `N` from 1 through 5:

- `bid_depth_pct_N`, `ask_depth_pct_N`
- `bid_notional_pct_N`, `ask_notional_pct_N`
- `depth_imbalance_pct_N`: `(bid_depth - ask_depth) / (bid_depth + ask_depth)`.
- `notional_imbalance_pct_N`: Equivalent calculation using notional.

The last snapshot within each source minute is retained. It is backward-filled
only up to `--book-depth-max-age-minutes`, preventing future snapshots from being
used. Features for minute `t` are assumed available at that minute's close, and
the label starts at `t+1`. `book_depth_snapshot_time` and
`book_depth_age_seconds` expose freshness relative to the minute close.

### Reference-Price Klines

The following prefixes contain OHLC, volume, trade-count, and taker-volume
fields when Binance supplies them:

- `mark_*`: Mark-price klines.
- `index_*`: Index-price klines.
- `premium_*`: Premium-index klines.

### Funding

- `funding_time`: Most recent funding observation at or before the minute.
- `funding_rate`: Most recently known funding rate.
- `funding_interval_hours`: Funding interval when present in the archive.
- `funding_age_hours`: Time since the funding observation.

### Returns and Labels

- `log_return_1m`: `log(close_t / close_(t-1))`.
- `future_rv_5m`: Square root of the sum of squared returns for minutes `t+1`
  through `t+5`.
- `volatility_threshold_30d_99`: Rolling 99th percentile of trailing five-minute
  realized volatility over the prior 30 days. The threshold is shifted by one
  minute, so the current minute is excluded.
- `jump_label`: True when `future_rv_5m` exceeds the threshold.

The final five rows can have null labels if the next archive is unavailable.
A null threshold or label indicates insufficient continuous warmup history.

## Timestamp Handling

Numeric timestamps are detected per value as seconds, milliseconds,
microseconds, or nanoseconds and converted to timezone-aware UTC timestamps.
This supports Binance's microsecond spot-data change while preserving the
millisecond futures archives.
