#!/usr/bin/env python3
"""Build a minute-level BTCUSDT USD-M futures volatility-jump dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable, Iterator, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://data.binance.vision/data"
DEFAULT_SYMBOL = "BTCUSDT"
MINUTES_PER_30_DAYS = 30 * 24 * 60
LABEL_WARMUP_DAYS = 31
BOOK_PERCENTAGES = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)


KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]

AGG_TRADE_COLUMNS = [
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "timestamp",
    "is_buyer_maker",
]

BOOK_DEPTH_COLUMNS = ["timestamp", "percentage", "depth", "notional"]
FUNDING_COLUMNS = ["timestamp", "funding_interval_hours", "funding_rate"]


HEADER_ALIASES = {
    "aggtradeid": "agg_trade_id",
    "aggregate_trade_id": "agg_trade_id",
    "id": "agg_trade_id",
    "qty": "quantity",
    "transact_time": "timestamp",
    "time": "timestamp",
    "isbuyermaker": "is_buyer_maker",
    "buyer_maker": "is_buyer_maker",
    "open_time": "open_time",
    "opentime": "open_time",
    "close_time": "close_time",
    "closetime": "close_time",
    "quote_asset_volume": "quote_volume",
    "quoteassetvolume": "quote_volume",
    "number_of_trades": "trade_count",
    "numberoftrades": "trade_count",
    "count": "trade_count",
    "taker_buy_base_asset_volume": "taker_buy_base_volume",
    "takerbuybaseassetvolume": "taker_buy_base_volume",
    "taker_buy_volume": "taker_buy_base_volume",
    "taker_buy_quote_asset_volume": "taker_buy_quote_volume",
    "takerbuyquoteassetvolume": "taker_buy_quote_volume",
    "calc_time": "timestamp",
    "funding_time": "timestamp",
    "fundingtime": "timestamp",
    "last_funding_rate": "funding_rate",
    "fundingrate": "funding_rate",
}


@dataclass(frozen=True)
class ArchiveJob:
    dataset: str
    filename: str
    relative_path: str

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.relative_path}"


def month_starts(start: date, end: date) -> Iterator[date]:
    current = start.replace(day=1)
    final = end.replace(day=1)
    while current <= final:
        yield current
        current = (current.replace(day=28) + timedelta(days=4)).replace(day=1)


def dates_inclusive(start: date, end: date) -> Iterator[date]:
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def monthly_job(dataset: str, symbol: str, month: date) -> ArchiveJob:
    month_text = month.strftime("%Y-%m")
    if dataset in {"klines", "markPriceKlines", "indexPriceKlines", "premiumIndexKlines"}:
        filename = f"{symbol}-1m-{month_text}.zip"
        relative = f"futures/um/monthly/{dataset}/{symbol}/1m/{filename}"
    else:
        filename = f"{symbol}-{dataset}-{month_text}.zip"
        relative = f"futures/um/monthly/{dataset}/{symbol}/{filename}"
    return ArchiveJob(dataset, filename, relative)


def daily_book_depth_job(symbol: str, day: date) -> ArchiveJob:
    day_text = day.isoformat()
    filename = f"{symbol}-bookDepth-{day_text}.zip"
    relative = f"futures/um/daily/bookDepth/{symbol}/{filename}"
    return ArchiveJob("bookDepth", filename, relative)


def build_archive_jobs(start: date, end: date, symbol: str) -> list[ArchiveJob]:
    jobs = [daily_book_depth_job(symbol, day) for day in dates_inclusive(start, end)]

    regular_monthly = (
        "aggTrades",
        "markPriceKlines",
        "indexPriceKlines",
        "premiumIndexKlines",
    )
    for month in month_starts(start, end):
        jobs.extend(monthly_job(dataset, symbol, month) for dataset in regular_monthly)

    # Include the prior month when necessary so the first row can carry the last
    # funding rate known at that time.
    for month in month_starts(start - timedelta(days=1), end):
        jobs.append(monthly_job("fundingRate", symbol, month))

    # Klines need history for the rolling threshold and five future returns for labels.
    kline_start = start - timedelta(days=LABEL_WARMUP_DAYS)
    kline_end = end + timedelta(days=1)
    for month in month_starts(kline_start, kline_end):
        jobs.append(monthly_job("klines", symbol, month))

    return jobs


def load_timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise argparse.ArgumentTypeError(f"Unknown timezone: {name}") from exc


def parse_timestamp(value: str, default_timezone: ZoneInfo) -> tuple[pd.Timestamp, bool]:
    text = value.strip()
    is_date_only = len(text) == 10 and text[4] == "-" and text[7] == "-"
    try:
        timestamp = pd.Timestamp(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "timestamps must be YYYY-MM-DD or an ISO timestamp, optionally with a UTC offset"
        ) from exc

    if timestamp.tz is None:
        timestamp = timestamp.tz_localize(default_timezone)
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.tz_convert("UTC"), is_date_only


def utc_bounds(
    start: str,
    end: str,
    default_timezone: ZoneInfo,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return inclusive-start/exclusive-end UTC minute bounds.

    Date-only ends preserve the historical CLI behavior by including the whole
    local date. Timestamp ends include the named end minute.
    """
    start_ts, _ = parse_timestamp(start, default_timezone)
    end_ts, end_is_date_only = parse_timestamp(end, default_timezone)
    start_bound = start_ts.floor("min")
    if end_is_date_only:
        end_bound = end_ts + pd.Timedelta(days=1)
    else:
        end_bound = end_ts.floor("min") + pd.Timedelta(minutes=1)
    return start_bound, end_bound


def archive_dates_for_bounds(
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> tuple[date, date]:
    if start_ts >= end_ts:
        raise ValueError("--start must be before --end after timezone conversion")
    return start_ts.date(), (end_ts - pd.Timedelta(nanoseconds=1)).date()


def create_session(ca_bundle: Path | None) -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = "volatility-forecasting-research/1.0"
    retries = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    if ca_bundle is not None:
        if not ca_bundle.exists():
            raise FileNotFoundError(f"CA bundle not found: {ca_bundle}")
        session.verify = str(ca_bundle)
    return session


def download_file(
    session: requests.Session,
    url: str,
    destination: Path,
    *,
    optional: bool,
    overwrite: bool,
) -> bool:
    if destination.exists() and destination.stat().st_size > 0 and not overwrite:
        logging.info("Using existing %s", destination)
        return True

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    logging.info("Downloading %s", url)

    try:
        with session.get(url, stream=True, timeout=(20, 180)) as response:
            if response.status_code == 404 and optional:
                logging.warning("Archive not available (404): %s", url)
                return False
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    return True


def parse_checksum(checksum_path: Path) -> str:
    content = checksum_path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Empty checksum file: {checksum_path}")
    digest = content.split()[0].lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"Invalid SHA-256 checksum in {checksum_path}")
    return digest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(archive_path: Path, checksum_path: Path) -> None:
    expected = parse_checksum(checksum_path)
    actual = sha256_file(archive_path)
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {archive_path}: expected {expected}, got {actual}"
        )
    logging.info("Verified SHA-256 for %s", archive_path.name)


def extract_csvs(archive_path: Path, destination_dir: Path, overwrite: bool) -> list[Path]:
    destination_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(archive_path) as archive:
        members = [member for member in archive.infolist() if member.filename.lower().endswith(".csv")]
        if not members:
            raise ValueError(f"No CSV files found in {archive_path}")

        for member in members:
            destination = destination_dir / Path(member.filename).name
            extracted.append(destination)
            if destination.exists() and not overwrite:
                continue
            temporary = destination.with_suffix(destination.suffix + ".part")
            with archive.open(member) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            temporary.replace(destination)
            logging.info("Extracted %s", destination)
    return extracted


def acquire_archives(
    jobs: Sequence[ArchiveJob],
    data_dir: Path,
    session: requests.Session,
    overwrite: bool,
) -> dict[str, list[Path]]:
    archive_root = data_dir / "raw" / "archives"
    csv_root = data_dir / "raw" / "csv"
    csvs_by_dataset: dict[str, list[Path]] = {}

    for position, job in enumerate(jobs, start=1):
        logging.info("Archive %d/%d: %s", position, len(jobs), job.filename)
        archive_path = archive_root / job.dataset / job.filename
        checksum_path = archive_path.with_suffix(archive_path.suffix + ".CHECKSUM")

        available = download_file(
            session,
            job.url,
            archive_path,
            optional=True,
            overwrite=overwrite,
        )
        if not available:
            continue

        checksum_available = download_file(
            session,
            job.url + ".CHECKSUM",
            checksum_path,
            optional=True,
            overwrite=overwrite,
        )
        if checksum_available:
            verify_checksum(archive_path, checksum_path)
        else:
            logging.warning("No checksum available for %s", job.filename)

        extracted = extract_csvs(
            archive_path,
            csv_root / job.dataset,
            overwrite=overwrite,
        )
        csvs_by_dataset.setdefault(job.dataset, []).extend(extracted)

    return csvs_by_dataset


def normalized_header(value: object) -> str:
    text = str(value).strip().lstrip("\ufeff").lower().replace(" ", "_").replace("-", "_")
    return HEADER_ALIASES.get(text, text)


def csv_read_options(path: Path, expected_columns: Sequence[str]) -> dict[str, object]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        first_row = next(csv.reader(source), [])
    normalized = [normalized_header(value) for value in first_row]
    known = set(expected_columns) | set(HEADER_ALIASES.values())
    has_header = bool(normalized) and sum(value in known for value in normalized) >= 2

    if has_header:
        return {"header": 0}

    names = list(expected_columns)
    if len(first_row) > len(names):
        names.extend(f"extra_{index}" for index in range(len(first_row) - len(names)))
    return {"header": None, "names": names[: len(first_row)]}


def read_csv_chunks(
    path: Path,
    expected_columns: Sequence[str],
    chunk_size: int,
) -> Iterator[pd.DataFrame]:
    options = csv_read_options(path, expected_columns)
    reader = pd.read_csv(path, chunksize=chunk_size, low_memory=False, **options)
    for chunk in reader:
        chunk.columns = [normalized_header(column) for column in chunk.columns]
        yield chunk


def normalize_timestamp(values: pd.Series) -> pd.Series:
    """Normalize mixed second/millisecond/microsecond/nanosecond timestamps to UTC."""
    numeric = pd.to_numeric(values, errors="coerce")
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")

    masks_and_units = (
        (numeric.abs() >= 1e17, "ns"),
        ((numeric.abs() >= 1e14) & (numeric.abs() < 1e17), "us"),
        ((numeric.abs() >= 1e11) & (numeric.abs() < 1e14), "ms"),
        ((numeric.notna()) & (numeric.abs() < 1e11), "s"),
    )
    for mask, unit in masks_and_units:
        if mask.any():
            result.loc[mask] = pd.to_datetime(numeric.loc[mask], unit=unit, utc=True, errors="coerce")

    non_numeric = numeric.isna() & values.notna()
    if non_numeric.any():
        result.loc[non_numeric] = pd.to_datetime(values.loc[non_numeric], utc=True, errors="coerce")
    return result


def numeric_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")


def combine_minute_aggregates(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    sum_columns = [
        "trade_count",
        "total_qty",
        "quote_volume",
        "buy_qty",
        "sell_qty",
        "signed_qty",
    ]
    grouped = combined.groupby("minute", as_index=False).agg(
        **{column: (column, "sum") for column in sum_columns},
        max_trade_size=("max_trade_size", "max"),
    )
    denominator = grouped["total_qty"].replace(0, np.nan)
    grouped["trade_imbalance"] = grouped["signed_qty"] / denominator
    return grouped.sort_values("minute").reset_index(drop=True)


def process_agg_trades(
    paths: Sequence[Path],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    chunk_size: int,
) -> pd.DataFrame:
    aggregates: list[pd.DataFrame] = []
    for path in paths:
        logging.info("Processing aggTrades: %s", path.name)
        for chunk in read_csv_chunks(path, AGG_TRADE_COLUMNS, chunk_size):
            required = {"price", "quantity", "timestamp", "is_buyer_maker"}
            if not required.issubset(chunk.columns):
                raise ValueError(f"Missing aggTrades columns in {path}: {required - set(chunk.columns)}")
            chunk["timestamp"] = normalize_timestamp(chunk["timestamp"])
            chunk = chunk.loc[(chunk["timestamp"] >= start_ts) & (chunk["timestamp"] < end_ts)].copy()
            if chunk.empty:
                continue
            numeric_columns(chunk, ("price", "quantity"))
            chunk = chunk.dropna(subset=["timestamp", "price", "quantity"])
            maker = chunk["is_buyer_maker"].astype(str).str.strip().str.lower()
            sell_initiated = maker.isin({"true", "1", "t", "yes"})
            chunk["minute"] = chunk["timestamp"].dt.floor("min")
            chunk["quote_volume"] = chunk["price"] * chunk["quantity"]
            chunk["buy_qty"] = chunk["quantity"].where(~sell_initiated, 0.0)
            chunk["sell_qty"] = chunk["quantity"].where(sell_initiated, 0.0)
            chunk["signed_qty"] = chunk["buy_qty"] - chunk["sell_qty"]
            aggregate = chunk.groupby("minute", as_index=False).agg(
                trade_count=("quantity", "size"),
                total_qty=("quantity", "sum"),
                quote_volume=("quote_volume", "sum"),
                buy_qty=("buy_qty", "sum"),
                sell_qty=("sell_qty", "sum"),
                signed_qty=("signed_qty", "sum"),
                max_trade_size=("quantity", "max"),
            )
            aggregate["trade_imbalance"] = aggregate["signed_qty"] / aggregate[
                "total_qty"
            ].replace(0, np.nan)
            aggregates.append(aggregate)
    return combine_minute_aggregates(aggregates)


def process_book_depth(
    paths: Sequence[Path],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    chunk_size: int,
) -> pd.DataFrame:
    snapshots: list[pd.DataFrame] = []
    for path in paths:
        logging.info("Processing bookDepth: %s", path.name)
        for chunk in read_csv_chunks(path, BOOK_DEPTH_COLUMNS, chunk_size):
            required = set(BOOK_DEPTH_COLUMNS)
            if not required.issubset(chunk.columns):
                raise ValueError(f"Missing bookDepth columns in {path}: {required - set(chunk.columns)}")
            chunk["timestamp"] = normalize_timestamp(chunk["timestamp"])
            numeric_columns(chunk, ("percentage", "depth", "notional"))
            chunk = chunk.loc[
                (chunk["timestamp"] >= start_ts)
                & (chunk["timestamp"] < end_ts)
                & chunk["percentage"].isin(BOOK_PERCENTAGES)
            ].dropna(subset=BOOK_DEPTH_COLUMNS)
            if chunk.empty:
                continue
            chunk["minute"] = chunk["timestamp"].dt.floor("min")
            latest = (
                chunk.sort_values("timestamp")
                .groupby(["minute", "percentage"], as_index=False)
                .tail(1)
            )
            snapshots.append(latest)

    if not snapshots:
        return pd.DataFrame()

    combined = pd.concat(snapshots, ignore_index=True)
    combined = (
        combined.sort_values("timestamp")
        .groupby(["minute", "percentage"], as_index=False)
        .tail(1)
    )
    snapshot_times = combined.groupby("minute", as_index=False)["timestamp"].max()
    snapshot_times = snapshot_times.rename(columns={"timestamp": "book_depth_snapshot_time"})
    pivoted = combined.pivot(index="minute", columns="percentage", values=["depth", "notional"])

    renamed: dict[tuple[str, float], str] = {}
    for metric, percentage in pivoted.columns:
        side = "bid" if percentage < 0 else "ask"
        renamed[(metric, percentage)] = f"{side}_{metric}_pct_{abs(int(percentage))}"
    pivoted.columns = [renamed[column] for column in pivoted.columns]
    pivoted = pivoted.reset_index().merge(snapshot_times, on="minute", how="left")

    for percentage in range(1, 6):
        for metric in ("depth", "notional"):
            bid = f"bid_{metric}_pct_{percentage}"
            ask = f"ask_{metric}_pct_{percentage}"
            if bid not in pivoted:
                pivoted[bid] = np.nan
            if ask not in pivoted:
                pivoted[ask] = np.nan
            denominator = (pivoted[bid] + pivoted[ask]).replace(0, np.nan)
            pivoted[f"{metric}_imbalance_pct_{percentage}"] = (
                pivoted[bid] - pivoted[ask]
            ) / denominator

    return pivoted.sort_values("minute").reset_index(drop=True)


def process_klines(
    paths: Sequence[Path],
    prefix: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    chunk_size: int,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    value_columns = KLINE_COLUMNS[1:6] + KLINE_COLUMNS[7:12]
    for path in paths:
        logging.info("Processing %s: %s", prefix, path.name)
        for chunk in read_csv_chunks(path, KLINE_COLUMNS, chunk_size):
            if "open_time" not in chunk.columns:
                raise ValueError(f"Missing open_time in {path}")
            chunk["minute"] = normalize_timestamp(chunk["open_time"]).dt.floor("min")
            chunk = chunk.loc[(chunk["minute"] >= start_ts) & (chunk["minute"] < end_ts)].copy()
            if chunk.empty:
                continue
            numeric_columns(chunk, value_columns)
            selected = ["minute"] + [column for column in value_columns if column != "ignore"]
            chunk = chunk[selected]
            chunk = chunk.rename(
                columns={column: f"{prefix}_{column}" for column in selected if column != "minute"}
            )
            frames.append(chunk)

    if not frames:
        return pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values("minute")
        .drop_duplicates("minute", keep="last")
        .reset_index(drop=True)
    )


def process_funding_rates(
    paths: Sequence[Path],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    chunk_size: int,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        logging.info("Processing fundingRate: %s", path.name)
        for chunk in read_csv_chunks(path, FUNDING_COLUMNS, chunk_size):
            if "timestamp" not in chunk.columns:
                logging.warning("Skipping funding file with unknown schema: %s", path)
                continue
            chunk["funding_time"] = normalize_timestamp(chunk["timestamp"])
            numeric_columns(chunk, ("funding_rate", "funding_interval_hours"))
            chunk = chunk.loc[
                (chunk["funding_time"] >= start_ts) & (chunk["funding_time"] < end_ts)
            ]
            selected = [
                column
                for column in ("funding_time", "funding_rate", "funding_interval_hours")
                if column in chunk.columns
            ]
            frames.append(chunk[selected])
    if not frames:
        return pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["funding_time"])
        .sort_values("funding_time")
        .drop_duplicates("funding_time", keep="last")
        .reset_index(drop=True)
    )


def add_labels(klines: pd.DataFrame) -> pd.DataFrame:
    if klines.empty or "futures_close" not in klines:
        raise ValueError("Futures close prices are required to construct labels")
    frame = klines.sort_values("minute").copy()
    frame["log_return_1m"] = np.log(frame["futures_close"] / frame["futures_close"].shift(1))
    squared_returns = frame["log_return_1m"].pow(2)
    next_returns = pd.concat(
        [squared_returns.shift(-offset) for offset in range(1, 6)], axis=1
    )
    frame["future_rv_5m"] = np.sqrt(next_returns.sum(axis=1, min_count=5))

    trailing_rv = np.sqrt(squared_returns.rolling(window=5, min_periods=5).sum())
    trailing_history = pd.Series(
        trailing_rv.to_numpy(), index=pd.DatetimeIndex(frame["minute"])
    )
    threshold = (
        trailing_history.shift(1)
        .rolling("30D", min_periods=MINUTES_PER_30_DAYS)
        .quantile(0.99)
    )
    frame["volatility_threshold_30d_99"] = threshold.to_numpy()
    valid = frame["future_rv_5m"].notna() & frame["volatility_threshold_30d_99"].notna()
    labels = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    labels.loc[valid] = (
        frame.loc[valid, "future_rv_5m"]
        > frame.loc[valid, "volatility_threshold_30d_99"]
    )
    frame["jump_label"] = labels
    return frame


def merge_features(
    labeled_klines: pd.DataFrame,
    agg_trades: pd.DataFrame,
    book_depth: pd.DataFrame,
    mark_klines: pd.DataFrame,
    index_klines: pd.DataFrame,
    premium_klines: pd.DataFrame,
    funding: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    book_depth_max_age_minutes: int,
) -> pd.DataFrame:
    dataset = labeled_klines.loc[
        (labeled_klines["minute"] >= start_ts) & (labeled_klines["minute"] < end_ts)
    ].copy()
    dataset["_decision_time"] = dataset["minute"] + pd.Timedelta(minutes=1)

    for feature_frame in (agg_trades, mark_klines, index_klines, premium_klines):
        if not feature_frame.empty:
            dataset = dataset.merge(feature_frame, on="minute", how="left", validate="one_to_one")

    if not agg_trades.empty:
        trade_columns = [
            "trade_count",
            "total_qty",
            "quote_volume",
            "buy_qty",
            "sell_qty",
            "signed_qty",
            "trade_imbalance",
            "max_trade_size",
        ]
        dataset[trade_columns] = dataset[trade_columns].fillna(0)

    if not book_depth.empty:
        depth_for_merge = book_depth.rename(columns={"minute": "book_depth_minute"})
        dataset = pd.merge_asof(
            dataset.sort_values("_decision_time"),
            depth_for_merge.sort_values("book_depth_snapshot_time"),
            left_on="_decision_time",
            right_on="book_depth_snapshot_time",
            direction="backward",
            tolerance=pd.Timedelta(minutes=book_depth_max_age_minutes),
        )
        dataset["book_depth_age_seconds"] = (
            dataset["_decision_time"] - dataset["book_depth_snapshot_time"]
        ).dt.total_seconds()

    if not funding.empty:
        dataset = pd.merge_asof(
            dataset.sort_values("_decision_time"),
            funding.sort_values("funding_time"),
            left_on="_decision_time",
            right_on="funding_time",
            direction="backward",
        )
        dataset["funding_age_hours"] = (
            dataset["_decision_time"] - dataset["funding_time"]
        ).dt.total_seconds() / 3600.0

    return dataset.drop(columns="_decision_time").sort_values("minute").reset_index(drop=True)


def save_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(path, index=False, engine="pyarrow", compression="zstd")
    except ImportError as exc:
        raise RuntimeError(
            "Writing Parquet requires pyarrow. Install dependencies with "
            "Venv/bin/pip install -r Data_Sourcing/requirements.txt"
        ) from exc
    logging.info("Saved %s rows to %s", f"{len(frame):,}", path)


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build a Binance USD-M futures minute-level volatility-jump dataset."
    )
    parser.add_argument(
        "--start",
        required=True,
        help=(
            "Inclusive start date/timestamp. Accepts YYYY-MM-DD or ISO timestamps "
            "with offsets, e.g. 2026-03-01T00:00:00-05:00."
        ),
    )
    parser.add_argument(
        "--end",
        required=True,
        help=(
            "Inclusive end date/timestamp. Date-only values include the full date; "
            "timestamp values include that minute."
        ),
    )
    parser.add_argument(
        "--timezone",
        default="UTC",
        help="Timezone for naive --start/--end values; offset-aware values override it.",
    )
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL, help="USD-M futures symbol")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data",
        help="Raw and processed data root (default: PROJECT_ROOT/data)",
    )
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--book-depth-max-age-minutes", type=int, default=10)
    parser.add_argument("--ca-bundle", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Redownload and re-extract files")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print converted UTC bounds and planned archive jobs without downloading.",
    )
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    symbol = args.symbol.upper()
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    if args.book_depth_max_age_minutes <= 0:
        raise ValueError("--book-depth-max-age-minutes must be positive")

    default_timezone = load_timezone(args.timezone)
    start_ts, end_ts = utc_bounds(args.start, args.end, default_timezone)
    archive_start, archive_end = archive_dates_for_bounds(start_ts, end_ts)
    processing_start = start_ts - pd.Timedelta(days=LABEL_WARMUP_DAYS)
    kline_processing_end = end_ts + pd.Timedelta(minutes=5)
    jobs = build_archive_jobs(archive_start, archive_end, symbol)
    logging.info(
        "Building %s dataset for %s through %s (%d archives planned)",
        symbol,
        start_ts.isoformat(),
        (end_ts - pd.Timedelta(minutes=1)).isoformat(),
        len(jobs),
    )
    logging.info(
        "Requested range: %s through %s (timezone for naive inputs: %s)",
        args.start,
        args.end,
        args.timezone,
    )
    logging.info("Internal UTC filter: [%s, %s)", start_ts.isoformat(), end_ts.isoformat())
    logging.info("Archive date coverage: %s through %s", archive_start, archive_end)

    if args.dry_run:
        for job in jobs:
            logging.info("Planned archive: %s", job.url)
        return 0

    session = create_session(args.ca_bundle)
    csvs = acquire_archives(jobs, args.data_dir, session, args.overwrite)
    if not csvs.get("klines"):
        raise RuntimeError("No futures kline archives were available; labels cannot be built")

    intermediate = args.data_dir / "processed" / "intermediate"
    futures_klines = process_klines(
        csvs.get("klines", []),
        "futures",
        processing_start,
        kline_processing_end,
        args.chunk_size,
    )
    labeled_klines = add_labels(futures_klines)

    agg_trades = process_agg_trades(
        csvs.get("aggTrades", []), start_ts, end_ts, args.chunk_size
    )
    book_depth = process_book_depth(
        csvs.get("bookDepth", []), start_ts, end_ts, args.chunk_size
    )
    mark_klines = process_klines(
        csvs.get("markPriceKlines", []), "mark", start_ts, end_ts, args.chunk_size
    )
    index_klines = process_klines(
        csvs.get("indexPriceKlines", []), "index", start_ts, end_ts, args.chunk_size
    )
    premium_klines = process_klines(
        csvs.get("premiumIndexKlines", []), "premium", start_ts, end_ts, args.chunk_size
    )
    funding = process_funding_rates(
        csvs.get("fundingRate", []), processing_start, end_ts, args.chunk_size
    )

    processed_frames = {
        "futures_klines": labeled_klines,
        "agg_trades_1m": agg_trades,
        "book_depth_1m": book_depth,
        "mark_price_klines_1m": mark_klines,
        "index_price_klines_1m": index_klines,
        "premium_index_klines_1m": premium_klines,
        "funding_rates": funding,
    }
    for name, frame in processed_frames.items():
        if not frame.empty:
            save_parquet(frame, intermediate / f"{name}.parquet")
        else:
            logging.warning("No rows available for %s", name)

    final = merge_features(
        labeled_klines,
        agg_trades,
        book_depth,
        mark_klines,
        index_klines,
        premium_klines,
        funding,
        start_ts,
        end_ts,
        args.book_depth_max_age_minutes,
    )
    final.insert(0, "symbol", symbol)
    final_path = (
        args.data_dir
        / "processed"
        / f"{symbol.lower()}_futures_vol_jump_dataset.parquet"
    )
    save_parquet(final, final_path)
    metadata_path = final_path.with_suffix(".metadata.json")
    metadata = {
        "symbol": symbol,
        "requested_start": args.start,
        "requested_end": args.end,
        "timezone_for_naive_inputs": args.timezone,
        "utc_start_inclusive": start_ts.isoformat(),
        "utc_end_exclusive": end_ts.isoformat(),
        "utc_last_included_minute": (end_ts - pd.Timedelta(minutes=1)).isoformat(),
        "archive_start_date": archive_start.isoformat(),
        "archive_end_date": archive_end.isoformat(),
        "rows": int(len(final)),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    logging.info("Saved metadata to %s", metadata_path)
    logging.info("Dataset complete: %s", final_path)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        logging.error("Interrupted")
        sys.exit(130)
    except Exception as error:
        logging.exception("Dataset build failed: %s", error)
        sys.exit(1)
