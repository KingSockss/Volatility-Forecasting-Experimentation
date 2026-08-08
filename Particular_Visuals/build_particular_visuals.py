#!/usr/bin/env python3
"""Build a focused five-panel Plotly dashboard for BTCUSDT minute data."""

from __future__ import annotations

import argparse
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "processed" / "btcusdt_futures_vol_jump_dataset.parquet"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output"
DEFAULT_OUTPUT_NAME = "btc_particular_visuals.html"

REQUIRED_COLUMNS = [
    "minute",
    "futures_close",
    "log_return_1m",
    "trade_imbalance",
    "depth_imbalance_pct_1",
    "trade_count",
    "bid_depth_pct_1",
    "ask_depth_pct_1",
    "total_qty",
    "max_trade_size",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate one dark-mode Plotly HTML dashboard with BTC price, "
            "log returns, trade/depth imbalance, 1% depth/volume, and spread panels."
        )
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Processed Parquet dataset path.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for HTML output.")
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME, help="Output HTML filename.")
    parser.add_argument("--start", help="Optional inclusive start date/timestamp for filtering.")
    parser.add_argument("--end", help="Optional inclusive end date/timestamp for filtering.")
    parser.add_argument(
        "--timezone",
        default="UTC",
        help="Timezone for naive --start/--end values; offset-aware values override it.",
    )
    return parser.parse_args()


def parse_timestamp(value: str, timezone_name: str, *, is_end: bool = False) -> pd.Timestamp:
    try:
        default_timezone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {timezone_name}") from exc
    timestamp = pd.Timestamp(value)
    date_only = len(value.strip()) == 10 and value.strip()[4] == "-" and value.strip()[7] == "-"
    if timestamp.tz is None:
        timestamp = timestamp.tz_localize(default_timezone)
    else:
        timestamp = timestamp.tz_convert("UTC")
    timestamp = timestamp.tz_convert("UTC")
    if is_end:
        if date_only:
            return timestamp + pd.Timedelta(days=1)
        return timestamp.floor("min") + pd.Timedelta(minutes=1)
    return timestamp.floor("min")


def load_dataset(path: Path, start: str | None, end: str | None, timezone_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_parquet(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    frame = frame[REQUIRED_COLUMNS].copy()
    frame["minute"] = pd.to_datetime(frame["minute"], utc=True)
    frame["spread_qty_1pct"] = frame["ask_depth_pct_1"] - frame["bid_depth_pct_1"]
    frame = frame.sort_values("minute").drop_duplicates("minute", keep="last")

    if start:
        frame = frame.loc[frame["minute"] >= parse_timestamp(start, timezone_name)]
    if end:
        frame = frame.loc[frame["minute"] < parse_timestamp(end, timezone_name, is_end=True)]

    if frame.empty:
        raise ValueError("No rows remain after applying the requested date filters.")
    return frame


def add_zero_line(fig: go.Figure, row: int) -> None:
    fig.add_hline(y=0, row=row, col=1, line_width=1, line_dash="dot", line_color="#7a8495")


def add_line(
    fig: go.Figure,
    frame: pd.DataFrame,
    column: str,
    name: str,
    row: int,
    color: str,
    *,
    width: float = 1.25,
    secondary_y: bool = False,
) -> None:
    fig.add_trace(
        go.Scattergl(
            x=frame["minute"],
            y=frame[column],
            mode="lines",
            name=name,
            line={"color": color, "width": width},
            hovertemplate="%{x|%Y-%m-%d %H:%M UTC}<br>%{y:.8g}<extra>" + name + "</extra>",
        ),
        row=row,
        col=1,
        secondary_y=secondary_y,
    )


def add_bar(
    fig: go.Figure,
    frame: pd.DataFrame,
    column: str,
    name: str,
    row: int,
    color: str,
    *,
    opacity: float,
    secondary_y: bool = True,
) -> None:
    fig.add_trace(
        go.Bar(
            x=frame["minute"],
            y=frame[column],
            name=name,
            marker={"color": color},
            opacity=opacity,
            hovertemplate="%{x|%Y-%m-%d %H:%M UTC}<br>%{y:.8g}<extra>" + name + "</extra>",
        ),
        row=row,
        col=1,
        secondary_y=secondary_y,
    )


def build_dashboard(frame: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.028,
        row_heights=[1.15, 0.95, 1.2, 1.25, 0.9],
        specs=[
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": True}],
            [{"secondary_y": True}],
            [{"secondary_y": False}],
        ],
        subplot_titles=[
            "BTC Price Level",
            "BTC 1-Minute Log Returns",
            "Signed Trade Imbalance, 1% Bid-Ask Depth Imbalance, Trade Count",
            "1% Bid/Ask Depth, BTC Volume, Max Trade Size",
            "1% Spread Quantity",
        ],
    )

    add_line(fig, frame, "futures_close", "BTC futures close", 1, "#f59e0b", width=1.4)
    add_line(fig, frame, "log_return_1m", "1m log return", 2, "#38bdf8", width=1.0)
    add_zero_line(fig, 2)

    add_bar(fig, frame, "trade_count", "Trade count", 3, "#64748b", opacity=0.34)
    add_line(fig, frame, "trade_imbalance", "Signed trade imbalance", 3, "#22c55e", width=1.15)
    add_line(fig, frame, "depth_imbalance_pct_1", "Bid-ask depth imbalance 1%", 3, "#e879f9", width=1.15)
    add_zero_line(fig, 3)

    add_bar(fig, frame, "total_qty", "Volume (BTC qty)", 4, "#475569", opacity=0.42)
    add_bar(fig, frame, "max_trade_size", "Max trade size", 4, "#fb7185", opacity=0.72)
    add_line(fig, frame, "bid_depth_pct_1", "Bid depth 1%", 4, "#2dd4bf", width=1.15)
    add_line(fig, frame, "ask_depth_pct_1", "Ask depth 1%", 4, "#f97316", width=1.15)

    add_line(fig, frame, "spread_qty_1pct", "Spread quantity 1% (ask - bid)", 5, "#a78bfa", width=1.1)
    add_zero_line(fig, 5)

    fig.update_layout(
        template="plotly_dark",
        title={
            "text": "BTCUSDT Minute Particular Visuals",
            "x": 0.01,
            "xanchor": "left",
        },
        height=1420,
        barmode="overlay",
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        margin={"l": 78, "r": 72, "t": 115, "b": 54},
        bargap=0,
    )

    fig.update_xaxes(
        title_text="UTC minute",
        row=5,
        col=1,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor="#94a3b8",
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Log return", row=2, col=1)
    fig.update_yaxes(title_text="Imbalance", range=[-1.05, 1.05], row=3, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Trade count", row=3, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="Depth", row=4, col=1, secondary_y=False)
    fig.update_yaxes(title_text="BTC qty", row=4, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="Ask - bid qty", row=5, col=1)
    fig.update_yaxes(automargin=True)
    return fig


def write_dashboard(fig: go.Figure, output_path: Path) -> None:
    fig.write_html(
        output_path,
        include_plotlyjs="cdn",
        full_html=True,
        config={
            "displaylogo": False,
            "responsive": True,
            "scrollZoom": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )


def main() -> None:
    args = parse_args()
    dataset_path = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    output_path = output_dir / args.output_name

    output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_dataset(dataset_path, args.start, args.end, args.timezone)
    fig = build_dashboard(frame)
    write_dashboard(fig, output_path)

    print(f"Wrote {output_path}")
    print(f"Rows plotted: {len(frame):,}")
    print(f"UTC range: {frame['minute'].min()} to {frame['minute'].max()}")


if __name__ == "__main__":
    main()
