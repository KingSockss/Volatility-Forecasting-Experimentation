#!/usr/bin/env python3
"""
Download Binance 1-minute OHLCV data and save it as a volatility-ready CSV.

Defaults are intentionally conservative for experimentation:
    - symbol: BTCUSDT
    - interval: 1m
    - lookback: 100 days

The output CSV is written to the same directory as this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import ssl
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_INTERVAL = "1m"
DEFAULT_DAYS = 100
MAX_KLINES_PER_REQUEST = 1000
REQUEST_SLEEP_SECONDS = 0.2


CSV_COLUMNS = [
    "symbol",
    "interval",
    "open_time_utc",
    "close_time_utc",
    "open_time_ms",
    "close_time_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "simple_return",
    "log_return",
    "squared_log_return",
    "high_low_range",
    "close_to_close_abs_log_return",
]


def utc_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def ms_to_utc_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def request_klines(
    symbol: str,
    interval: str,
    start_time_ms: int,
    end_time_ms: int,
    ssl_context: ssl.SSLContext,
) -> list[list[Any]]:
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_time_ms,
        "endTime": end_time_ms,
        "limit": MAX_KLINES_PER_REQUEST,
    }
    url = f"{BINANCE_KLINES_URL}?{urlencode(params)}"

    try:
        with urlopen(url, timeout=30, context=ssl_context) as response:
            payload = response.read().decode("utf-8")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Binance API returned HTTP {exc.code}: {body}") from exc
    except URLError as exc:
        if isinstance(exc.reason, ssl.SSLCertVerificationError):
            raise RuntimeError(
                "SSL certificate verification failed while connecting to Binance. "
                "This usually means your Python CA certificates are missing/stale, "
                "or your network is intercepting HTTPS with a private CA. Fix this "
                "by running Python's macOS Install Certificates.command, installing "
                "certifi in your venv, or passing --ca-bundle /path/to/ca.pem. "
                "The script will not disable certificate verification."
            ) from exc
        raise RuntimeError(f"Unable to reach Binance API: {exc.reason}") from exc

    data = json.loads(payload)
    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected Binance API response: {data}")

    return data


def fetch_minutely_klines(
    symbol: str,
    days: int,
    interval: str,
    ssl_context: ssl.SSLContext,
) -> list[list[Any]]:
    if interval != "1m":
        raise ValueError("This script is intended for minutely data; use --interval 1m.")

    current_minute_dt = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start_dt = current_minute_dt - timedelta(days=days)

    end_time_ms = utc_ms(current_minute_dt) - 1
    next_start_ms = utc_ms(start_dt)
    klines: list[list[Any]] = []

    while next_start_ms < end_time_ms:
        batch = request_klines(
            symbol=symbol,
            interval=interval,
            start_time_ms=next_start_ms,
            end_time_ms=end_time_ms,
            ssl_context=ssl_context,
        )

        if not batch:
            break

        klines.extend(batch)

        last_open_time_ms = int(batch[-1][0])
        next_start_ms = last_open_time_ms + 60_000

        if len(batch) < MAX_KLINES_PER_REQUEST:
            break

        time.sleep(REQUEST_SLEEP_SECONDS)

    return klines


def parse_timestamp(value: str, default_timezone: ZoneInfo) -> tuple[datetime, bool]:
    text = value.strip()
    is_date_only = len(text) == 10 and text[4] == "-" and text[7] == "-"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=default_timezone)
    return parsed.astimezone(timezone.utc), is_date_only


def load_timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise argparse.ArgumentTypeError(f"Unknown timezone: {name}") from exc


def utc_range_from_args(start: str, end: str, timezone_name: str) -> tuple[datetime, datetime]:
    default_timezone = load_timezone(timezone_name)
    start_dt, _ = parse_timestamp(start, default_timezone)
    end_dt, end_is_date_only = parse_timestamp(end, default_timezone)
    start_dt = start_dt.replace(second=0, microsecond=0)
    if end_is_date_only:
        end_exclusive = end_dt + timedelta(days=1)
    else:
        end_exclusive = end_dt.replace(second=0, microsecond=0) + timedelta(minutes=1)
    if start_dt >= end_exclusive:
        raise ValueError("--start must be before --end after timezone conversion")
    return start_dt, end_exclusive


def fetch_minutely_klines_for_range(
    symbol: str,
    interval: str,
    start_dt: datetime,
    end_exclusive_dt: datetime,
    ssl_context: ssl.SSLContext,
) -> list[list[Any]]:
    if interval != "1m":
        raise ValueError("This script is intended for minutely data; use --interval 1m.")

    end_time_ms = utc_ms(end_exclusive_dt) - 1
    next_start_ms = utc_ms(start_dt)
    klines: list[list[Any]] = []

    while next_start_ms < end_time_ms:
        batch = request_klines(
            symbol=symbol,
            interval=interval,
            start_time_ms=next_start_ms,
            end_time_ms=end_time_ms,
            ssl_context=ssl_context,
        )

        if not batch:
            break

        klines.extend(batch)

        last_open_time_ms = int(batch[-1][0])
        next_start_ms = last_open_time_ms + 60_000

        if len(batch) < MAX_KLINES_PER_REQUEST:
            break

        time.sleep(REQUEST_SLEEP_SECONDS)

    return klines


def format_for_volatility_forecasting(
    klines: list[list[Any]],
    symbol: str,
    interval: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    previous_close: float | None = None
    seen_open_times: set[int] = set()

    for kline in sorted(klines, key=lambda row: int(row[0])):
        open_time_ms = int(kline[0])
        if open_time_ms in seen_open_times:
            continue

        seen_open_times.add(open_time_ms)

        open_price = float(kline[1])
        high_price = float(kline[2])
        low_price = float(kline[3])
        close_price = float(kline[4])
        volume = float(kline[5])
        close_time_ms = int(kline[6])
        quote_asset_volume = float(kline[7])
        number_of_trades = int(kline[8])
        taker_buy_base_volume = float(kline[9])
        taker_buy_quote_volume = float(kline[10])

        if previous_close and previous_close > 0 and close_price > 0:
            simple_return = (close_price / previous_close) - 1
            log_return = math.log(close_price / previous_close)
            abs_log_return = abs(log_return)
            squared_log_return = log_return * log_return
        else:
            simple_return = ""
            log_return = ""
            abs_log_return = ""
            squared_log_return = ""

        rows.append(
            {
                "symbol": symbol,
                "interval": interval,
                "open_time_utc": ms_to_utc_iso(open_time_ms),
                "close_time_utc": ms_to_utc_iso(close_time_ms),
                "open_time_ms": open_time_ms,
                "close_time_ms": close_time_ms,
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "close": close_price,
                "volume": volume,
                "quote_asset_volume": quote_asset_volume,
                "number_of_trades": number_of_trades,
                "taker_buy_base_volume": taker_buy_base_volume,
                "taker_buy_quote_volume": taker_buy_quote_volume,
                "simple_return": simple_return,
                "log_return": log_return,
                "squared_log_return": squared_log_return,
                "high_low_range": high_price - low_price,
                "close_to_close_abs_log_return": abs_log_return,
            }
        )

        previous_close = close_price

    return rows


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def build_ssl_context(ca_bundle: str | None) -> ssl.SSLContext:
    if ca_bundle:
        ca_bundle_path = Path(ca_bundle).expanduser()
        if not ca_bundle_path.exists():
            raise FileNotFoundError(f"CA bundle not found: {ca_bundle_path}")
        return ssl.create_default_context(cafile=str(ca_bundle_path))

    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()

    return ssl.create_default_context(cafile=certifi.where())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Binance minutely OHLCV data for volatility forecasting."
    )
    parser.add_argument(
        "--symbol",
        default=DEFAULT_SYMBOL,
        help=f"Binance trading pair to download. Default: {DEFAULT_SYMBOL}",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help=f"Number of trailing UTC days to download when --start/--end are not supplied. Default: {DEFAULT_DAYS}",
    )
    parser.add_argument(
        "--start",
        help="Inclusive start date/timestamp. Accepts offsets, e.g. 2026-03-01T00:00:00-05:00.",
    )
    parser.add_argument(
        "--end",
        help="Inclusive end date/timestamp. Timestamp values include that minute.",
    )
    parser.add_argument(
        "--timezone",
        default="UTC",
        help="Timezone for naive --start/--end values; offset-aware values override it.",
    )
    parser.add_argument(
        "--interval",
        default=DEFAULT_INTERVAL,
        help=f"Binance kline interval. Default: {DEFAULT_INTERVAL}",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output CSV filename. Defaults to <symbol>_<interval>_<days>d_binance.csv.",
    )
    parser.add_argument(
        "--ca-bundle",
        default=None,
        help="Optional path to a trusted CA bundle PEM file for HTTPS verification.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    symbol = args.symbol.upper()

    if args.days <= 0:
        raise ValueError("--days must be a positive integer")
    if bool(args.start) != bool(args.end):
        raise ValueError("--start and --end must be supplied together")

    script_dir = Path(__file__).resolve().parent
    if args.output:
        output_name = Path(args.output).name
    elif args.start and args.end:
        output_name = f"{symbol}_{args.interval}_{args.start[:10]}_to_{args.end[:10]}_binance.csv"
    else:
        output_name = f"{symbol}_{args.interval}_{args.days}d_binance.csv"
    output_path = script_dir / output_name
    ssl_context = build_ssl_context(args.ca_bundle)

    if args.start and args.end:
        start_dt, end_exclusive_dt = utc_range_from_args(args.start, args.end, args.timezone)
        print(
            f"Downloading {symbol} {args.interval} data from "
            f"{start_dt.isoformat()} through "
            f"{(end_exclusive_dt - timedelta(minutes=1)).isoformat()} UTC..."
        )
        klines = fetch_minutely_klines_for_range(
            symbol=symbol,
            interval=args.interval,
            start_dt=start_dt,
            end_exclusive_dt=end_exclusive_dt,
            ssl_context=ssl_context,
        )
    else:
        print(f"Downloading {args.days} days of {symbol} {args.interval} data from Binance...")
        klines = fetch_minutely_klines(
            symbol=symbol,
            days=args.days,
            interval=args.interval,
            ssl_context=ssl_context,
        )
    rows = format_for_volatility_forecasting(
        klines=klines,
        symbol=symbol,
        interval=args.interval,
    )
    write_csv(rows, output_path)

    print(f"Saved {len(rows):,} rows to {output_path}")


if __name__ == "__main__":
    main()
