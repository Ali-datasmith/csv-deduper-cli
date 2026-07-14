#!/usr/bin/env python3
"""
dedupe_csv.py — Deduplicate rows in a CSV file using Polars.

Designed to scale to multi-gigabyte files by relying on Polars' lazy
API and streaming query engine, so the full dataset is never required
to fit in memory at once.

Usage:
    python dedupe_csv.py input.csv output.csv
    python dedupe_csv.py input.csv output.csv --subset id,email --keep last
    python dedupe_csv.py input.csv output.csv --no-streaming
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import polars as pl

logger = logging.getLogger("dedupe_csv")

VALID_KEEP_STRATEGIES: tuple[str, ...] = ("first", "last", "none", "any")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Deduplicate rows in a CSV file using Polars.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to the source CSV file.",
    )
    parser.add_argument(
        "output_path",
        type=Path,
        help="Path to write the deduplicated CSV file.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help=(
            "Comma-separated list of column names to consider when "
            "identifying duplicates. Defaults to all columns."
        ),
    )
    parser.add_argument(
        "--keep",
        type=str,
        choices=VALID_KEEP_STRATEGIES,
        default="first",
        help="Which duplicate row to retain.",
    )
    parser.add_argument(
        "--separator",
        type=str,
        default=",",
        help="Field separator used in the input/output CSV.",
    )
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="Disable Polars' streaming engine (loads the full file into memory).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )
    return parser.parse_args(argv)


def build_dedupe_query(
    input_path: Path,
    subset: list[str] | None,
    keep: str,
    separator: str,
) -> pl.LazyFrame:
    """Construct a lazy query that scans and deduplicates the CSV."""
    lazy_frame: pl.LazyFrame = pl.scan_csv(input_path, separator=separator)

    if subset is not None:
        schema_columns = set(lazy_frame.collect_schema().names())
        missing = [col for col in subset if col not in schema_columns]
        if missing:
            raise ValueError(
                f"Subset column(s) not found in CSV header: {', '.join(missing)}"
            )

    return lazy_frame.unique(subset=subset, keep=keep, maintain_order=(keep != "any"))


def run_dedupe(
    input_path: Path,
    output_path: Path,
    subset: list[str] | None = None,
    keep: str = "first",
    separator: str = ",",
    streaming: bool = True,
) -> tuple[int, int]:
    """
    Deduplicate `input_path` and write the result to `output_path`.

    Returns a (rows_before, rows_after) tuple. Row counts are computed
    via a second lazy pass so the primary dedupe query can be sinked
    straight to disk without materializing intermediate results.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    query = build_dedupe_query(input_path, subset, keep, separator)

    rows_before = pl.scan_csv(input_path, separator=separator).select(pl.len()).collect(
        engine="streaming" if streaming else "in-memory"
    ).item()

    logger.info("Scanning %s and writing deduplicated rows to %s", input_path, output_path)
    query.sink_csv(output_path, separator=separator)

    rows_after = pl.scan_csv(output_path, separator=separator).select(pl.len()).collect(
        engine="streaming" if streaming else "in-memory"
    ).item()

    return rows_before, rows_after


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    subset: list[str] | None = (
        [col.strip() for col in args.subset.split(",")] if args.subset else None
    )

    try:
        rows_before, rows_after = run_dedupe(
            input_path=args.input_path,
            output_path=args.output_path,
            subset=subset,
            keep=args.keep,
            separator=args.separator,
            streaming=not args.no_streaming,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error(str(exc))
        return 1
    except pl.exceptions.PolarsError as exc:
        logger.error("Polars error while processing CSV: %s", exc)
        return 1

    removed = rows_before - rows_after
    logger.info(
        "Done. %s rows in -> %s rows out (%s duplicate row%s removed).",
        rows_before,
        rows_after,
        removed,
        "" if removed == 1 else "s",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
