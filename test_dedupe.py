"""
test_dedupe_csv.py — pytest suite for dedupe_csv.py

Assumes this file lives in the same directory as dedupe_csv.py.
Run with:
    pytest test_dedupe_csv.py -v
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dedupe_csv  # noqa: E402


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture
def csv_writer(tmp_path: Path) -> Callable[[str, str], Path]:
    """Factory fixture: write raw CSV text to a uniquely named file in tmp_path."""

    def _write(filename: str, content: str) -> Path:
        path = tmp_path / filename
        path.write_text(content)
        return path

    return _write


@pytest.fixture
def output_path(tmp_path: Path) -> Path:
    """A not-yet-existing path for dedupe output."""
    return tmp_path / "output.csv"


@pytest.fixture
def duplicates_csv(csv_writer: Callable[[str, str], Path]) -> Path:
    """A CSV with clear, ordered duplicates on the `id` column."""
    content = "id,name\n1,alice\n1,alice_dup\n2,bob\n3,carol\n3,carol_dup\n"
    return csv_writer("duplicates.csv", content)


@pytest.fixture
def no_duplicates_csv(csv_writer: Callable[[str, str], Path]) -> Path:
    """A CSV where every row is already unique."""
    content = "id,name\n1,alice\n2,bob\n3,carol\n"
    return csv_writer("no_duplicates.csv", content)


@pytest.fixture
def empty_csv(csv_writer: Callable[[str, str], Path]) -> Path:
    """A CSV with only a header row and zero data rows."""
    return csv_writer("empty.csv", "id,name\n")


@pytest.fixture
def single_row_csv(csv_writer: Callable[[str, str], Path]) -> Path:
    """A CSV with exactly one data row."""
    return csv_writer("single.csv", "id,name\n1,alice\n")


@pytest.fixture
def semicolon_csv(csv_writer: Callable[[str, str], Path]) -> Path:
    """A CSV delimited by semicolons instead of commas, with duplicates."""
    content = "id;name\n1;alice\n1;alice_dup\n2;bob\n"
    return csv_writer("semicolon.csv", content)


# --------------------------------------------------------------------------
# parse_args
# --------------------------------------------------------------------------


class TestParseArgs:
    def test_defaults(self) -> None:
        args = dedupe_csv.parse_args(["in.csv", "out.csv"])
        assert args.input_path == Path("in.csv")
        assert args.output_path == Path("out.csv")
        assert args.subset is None
        assert args.keep == "first"
        assert args.separator == ","
        assert args.no_streaming is False

    def test_subset_and_keep_are_parsed(self) -> None:
        args = dedupe_csv.parse_args(
            ["in.csv", "out.csv", "--subset", "id,email", "--keep", "last"]
        )
        assert args.subset == "id,email"
        assert args.keep == "last"

    def test_invalid_keep_choice_raises_system_exit(self) -> None:
        with pytest.raises(SystemExit):
            dedupe_csv.parse_args(["in.csv", "out.csv", "--keep", "bogus"])

    def test_no_streaming_flag(self) -> None:
        args = dedupe_csv.parse_args(["in.csv", "out.csv", "--no-streaming"])
        assert args.no_streaming is True


# --------------------------------------------------------------------------
# build_dedupe_query
# --------------------------------------------------------------------------


class TestBuildDedupeQuery:
    def test_missing_subset_column_raises_value_error(self, duplicates_csv: Path) -> None:
        with pytest.raises(ValueError, match="nonexistent"):
            dedupe_csv.build_dedupe_query(
                duplicates_csv, subset=["nonexistent"], keep="first", separator=","
            )

    def test_missing_subset_column_lists_all_missing_names(self, duplicates_csv: Path) -> None:
        with pytest.raises(ValueError, match="foo, bar"):
            dedupe_csv.build_dedupe_query(
                duplicates_csv, subset=["foo", "bar"], keep="first", separator=","
            )

    def test_valid_subset_does_not_raise(self, duplicates_csv: Path) -> None:
        query = dedupe_csv.build_dedupe_query(
            duplicates_csv, subset=["id"], keep="first", separator=","
        )
        assert isinstance(query, pl.LazyFrame)


# --------------------------------------------------------------------------
# run_dedupe — keep strategies
# --------------------------------------------------------------------------


class TestKeepStrategies:
    def test_keep_first_retains_first_occurrence(
        self, duplicates_csv: Path, output_path: Path
    ) -> None:
        rows_before, rows_after = dedupe_csv.run_dedupe(
            duplicates_csv, output_path, subset=["id"], keep="first"
        )
        assert rows_before == 5
        assert rows_after == 3

        result = pl.read_csv(output_path).sort("id")
        assert result["name"].to_list() == ["alice", "bob", "carol"]

    def test_keep_last_retains_last_occurrence(
        self, duplicates_csv: Path, output_path: Path
    ) -> None:
        rows_before, rows_after = dedupe_csv.run_dedupe(
            duplicates_csv, output_path, subset=["id"], keep="last"
        )
        assert rows_before == 5
        assert rows_after == 3

        result = pl.read_csv(output_path).sort("id")
        assert result["name"].to_list() == ["alice_dup", "bob", "carol_dup"]

    def test_keep_none_drops_all_rows_with_any_duplicate(
        self, duplicates_csv: Path, output_path: Path
    ) -> None:
        rows_before, rows_after = dedupe_csv.run_dedupe(
            duplicates_csv, output_path, subset=["id"], keep="none"
        )
        assert rows_before == 5
        # ids 1 and 3 each had two occurrences and are dropped entirely;
        # only id 2 ("bob") had a single occurrence and survives.
        assert rows_after == 1

        result = pl.read_csv(output_path)
        assert result["name"].to_list() == ["bob"]

    def test_keep_any_produces_no_duplicate_ids(
        self, duplicates_csv: Path, output_path: Path
    ) -> None:
        rows_before, rows_after = dedupe_csv.run_dedupe(
            duplicates_csv, output_path, subset=["id"], keep="any"
        )
        assert rows_before == 5
        assert rows_after == 3

        result = pl.read_csv(output_path)
        assert result["id"].n_unique() == 3
        assert result["id"].len() == 3

    def test_default_subset_dedupes_on_full_row(
        self, csv_writer: Callable[[str, str], Path], output_path: Path
    ) -> None:
        # Only rows that are identical across *every* column count as duplicates.
        path = csv_writer(
            "full_row.csv", "id,name\n1,alice\n1,alice\n1,alice_variant\n2,bob\n"
        )
        rows_before, rows_after = dedupe_csv.run_dedupe(path, output_path, subset=None)
        assert rows_before == 4
        assert rows_after == 3  # exact duplicate row collapses; near-duplicate stays

    def test_no_duplicates_leaves_row_count_unchanged(
        self, no_duplicates_csv: Path, output_path: Path
    ) -> None:
        rows_before, rows_after = dedupe_csv.run_dedupe(
            no_duplicates_csv, output_path, subset=["id"], keep="first"
        )
        assert rows_before == rows_after == 3


# --------------------------------------------------------------------------
# run_dedupe — edge cases
# --------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_csv_produces_empty_output(
        self, empty_csv: Path, output_path: Path
    ) -> None:
        rows_before, rows_after = dedupe_csv.run_dedupe(empty_csv, output_path)
        assert rows_before == 0
        assert rows_after == 0
        assert output_path.exists()
        # Header should still be written even with zero data rows.
        assert output_path.read_text().strip() == "id,name"

    def test_single_row_csv_is_unchanged(
        self, single_row_csv: Path, output_path: Path
    ) -> None:
        rows_before, rows_after = dedupe_csv.run_dedupe(single_row_csv, output_path)
        assert rows_before == 1
        assert rows_after == 1
        result = pl.read_csv(output_path)
        assert result["name"].to_list() == ["alice"]

    def test_single_row_csv_with_keep_none(
        self, single_row_csv: Path, output_path: Path
    ) -> None:
        # A lone row has no duplicates, so keep="none" should still retain it.
        rows_before, rows_after = dedupe_csv.run_dedupe(
            single_row_csv, output_path, subset=["id"], keep="none"
        )
        assert rows_before == 1
        assert rows_after == 1

    def test_missing_input_file_raises(self, tmp_path: Path, output_path: Path) -> None:
        missing = tmp_path / "does_not_exist.csv"
        with pytest.raises(FileNotFoundError):
            dedupe_csv.run_dedupe(missing, output_path)

    def test_custom_separator_round_trips(
        self, semicolon_csv: Path, output_path: Path
    ) -> None:
        rows_before, rows_after = dedupe_csv.run_dedupe(
            semicolon_csv, output_path, subset=["id"], keep="first", separator=";"
        )
        assert rows_before == 3
        assert rows_after == 2
        result = pl.read_csv(output_path, separator=";")
        assert result["id"].to_list() == [1, 2]

    def test_streaming_and_non_streaming_agree(
        self, duplicates_csv: Path, tmp_path: Path
    ) -> None:
        streaming_out = tmp_path / "streaming.csv"
        non_streaming_out = tmp_path / "non_streaming.csv"

        dedupe_csv.run_dedupe(
            duplicates_csv, streaming_out, subset=["id"], keep="first", streaming=True
        )
        dedupe_csv.run_dedupe(
            duplicates_csv,
            non_streaming_out,
            subset=["id"],
            keep="first",
            streaming=False,
        )

        left = pl.read_csv(streaming_out).sort("id")
        right = pl.read_csv(non_streaming_out).sort("id")
        assert left.equals(right)


# --------------------------------------------------------------------------
# main — end-to-end CLI behavior
# --------------------------------------------------------------------------


class TestMain:
    def test_successful_run_returns_zero(
        self, duplicates_csv: Path, output_path: Path
    ) -> None:
        exit_code = dedupe_csv.main(
            [str(duplicates_csv), str(output_path), "--subset", "id", "--keep", "first"]
        )
        assert exit_code == 0
        assert output_path.exists()
        result = pl.read_csv(output_path)
        assert result["id"].n_unique() == result.height == 3

    def test_missing_input_file_returns_one(
        self, tmp_path: Path, output_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        missing = tmp_path / "ghost.csv"
        with caplog.at_level(logging.ERROR):
            exit_code = dedupe_csv.main([str(missing), str(output_path)])
        assert exit_code == 1
        assert not output_path.exists()
        assert "not found" in caplog.text.lower()

    def test_bad_subset_column_returns_one(
        self, duplicates_csv: Path, output_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.ERROR):
            exit_code = dedupe_csv.main(
                [str(duplicates_csv), str(output_path), "--subset", "not_a_column"]
            )
        assert exit_code == 1
        assert "not_a_column" in caplog.text

    def test_invalid_keep_choice_exits_via_argparse(
        self, duplicates_csv: Path, output_path: Path
    ) -> None:
        with pytest.raises(SystemExit):
            dedupe_csv.main([str(duplicates_csv), str(output_path), "--keep", "bogus"])

    def test_empty_csv_end_to_end(self, empty_csv: Path, output_path: Path) -> None:
        exit_code = dedupe_csv.main([str(empty_csv), str(output_path)])
        assert exit_code == 0
        assert output_path.read_text().strip() == "id,name"

    def test_verbose_flag_enables_debug_logging(
        self, duplicates_csv: Path, output_path: Path
    ) -> None:
        # Should not raise, and should still succeed with extra logging enabled.
        exit_code = dedupe_csv.main(
            [str(duplicates_csv), str(output_path), "--verbose"]
        )
        assert exit_code == 0
