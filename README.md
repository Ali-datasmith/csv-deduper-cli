<img width="1024" height="434" alt="image" src="https://github.com/user-attachments/assets/578844ec-11de-428d-80e9-968a3a0e3644" />


# csv-deduper-cli

`csv-deduper-cli` is a command-line utility for removing duplicate rows from CSV files using Python 3.12 and Polars. It uses Polars' Lazy API with streaming execution to process CSV files larger than available memory by reading from and writing directly to disk.

## Overview

The tool performs CSV deduplication without loading the entire dataset into memory. It uses `scan_csv()` for lazy input and `sink_csv()` for streamed output, enabling out-of-core processing for datasets larger than 1 GB.

### Features

- Built with Python 3.12
- Uses Polars' Lazy API and streaming engine
- Supports out-of-core processing for large CSV files
- Deduplicate using all columns or a selected subset
- Supports configurable duplicate retention strategies
- Supports custom CSV delimiters
- Optional non-streaming execution mode

## Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/your-username/csv-deduper-cli.git
cd csv-deduper-cli
pip install -r requirements.txt
```

For development:

```bash
pip install -e .
```

## Quick Start

Remove duplicates using all columns:

```bash
python dedupe_csv.py input.csv output.csv
```

Remove duplicates based on selected columns:

```bash
python dedupe_csv.py input.csv output.csv --subset id,email
```

Keep the last occurrence of duplicates:

```bash
python dedupe_csv.py input.csv output.csv --keep last
```

Use a semicolon-delimited CSV:

```bash
python dedupe_csv.py input.csv output.csv --separator ";"
```

Disable streaming execution:

```bash
python dedupe_csv.py input.csv output.csv --no-streaming
```

## CLI Usage

### Available Options

| Flag | Description |
|------|-------------|
| `--subset` | Comma-separated list of columns used to identify duplicates. |
| `--keep` | Duplicate handling strategy: `first`, `last`, `none`, or `any`. |
| `--separator` | Custom CSV delimiter (for example `;` or `\t`). |
| `--no-streaming` | Disable Polars streaming execution and use standard lazy execution. |

## Testing

The project includes a pytest test suite with 25 unit tests and 100% test coverage.

The tests verify:

- Empty CSV files
- Single-row input
- Missing column handling
- Duplicate retention strategies
- Custom delimiters
- Streaming and non-streaming execution paths

Run the test suite:

```bash
pytest
```

Generate a coverage report:

```bash
pytest --cov=csv_deduper --cov-report=term-missing
```
