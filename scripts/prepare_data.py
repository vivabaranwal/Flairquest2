"""Convert the Global Health Statistics CSV into the parquet the app reads.

Usage:
    python scripts/prepare_data.py                       # data/Global_Health_Statistics.csv -> data/global_health.parquet
    python scripts/prepare_data.py --csv path/to.csv --out path/to.parquet

It checks the columns (and maps small spelling differences), drops rows with
missing values as the notebook does, sets compact dtypes, writes a
zstd-compressed parquet and prints a size report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from healthqa.data import (  # noqa: E402
    COLUMNS,
    DEFAULT_CSV,
    DEFAULT_PARQUET,
    NUMERIC_COLUMNS,
    DatasetInvalid,
    clean,
    missing_columns,
    normalise_columns,
)

GITHUB_FILE_LIMIT_MB = 100
SOFT_LIMIT_MB = 5


def mb(n_bytes: int) -> float:
    return n_bytes / (1024 * 1024)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """One row per country, year and region (the mean of its records).
    Only for a dataset too big to commit; the app then sees 1 record each."""
    out = df.groupby(["Country", "Year", "Region"], observed=True)[NUMERIC_COLUMNS].mean().reset_index()
    return clean(out)


def prepare(csv_path: Path, out_path: Path, aggregate_rows: bool = False) -> dict:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    raw = pd.read_csv(csv_path)
    normalised = normalise_columns(raw)
    missing = missing_columns(normalised)
    if missing:
        raise DatasetInvalid(
            "Missing columns: " + ", ".join(missing)
            + "\nColumns in the CSV: " + ", ".join(map(str, raw.columns))
        )
    extra = [c for c in normalised.columns if c not in COLUMNS]
    df = clean(normalised)
    kept = len(df)
    if aggregate_rows:
        df = aggregate(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, compression="zstd")
    return {
        "csv_rows": len(raw),
        "rows": len(df),
        "dropped": len(raw) - kept,
        "aggregated": aggregate_rows,
        "extra_columns": extra,
        "csv_mb": mb(csv_path.stat().st_size),
        "parquet_mb": mb(out_path.stat().st_size),
        "memory_mb": mb(int(df.memory_usage(deep=True).sum())),
        "countries": int(df["Country"].nunique()),
        "years": (int(df["Year"].min()), int(df["Year"].max())) if len(df) else None,
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=DEFAULT_PARQUET)
    ap.add_argument("--aggregate", action="store_true",
                    help="keep one averaged row per country, year and region (for a very large CSV)")
    args = ap.parse_args(argv)
    try:
        report = prepare(args.csv, args.out, args.aggregate)
    except (FileNotFoundError, DatasetInvalid) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {args.out}")
    print(f"Rows: {report['csv_rows'] - report['dropped']:,} kept of {report['csv_rows']:,} "
          f"({report['dropped']:,} dropped with missing values)")
    if report["aggregated"]:
        print(f"Aggregated to {report['rows']:,} rows (one per country, year and region)")
    print(f"Countries: {report['countries']}, years: {report['years']}")
    if report["extra_columns"]:
        print("Columns not used by the app (left out): " + ", ".join(map(str, report["extra_columns"])))
    print("Dtypes: " + ", ".join(f"{c}={t}" for c, t in report["dtypes"].items()))
    print(f"Size: CSV {report['csv_mb']:.2f} MB -> parquet {report['parquet_mb']:.2f} MB "
          f"(about {report['memory_mb']:.1f} MB in memory)")
    if report["parquet_mb"] > GITHUB_FILE_LIMIT_MB:
        print(f"Warning: the parquet is over {GITHUB_FILE_LIMIT_MB} MB, GitHub's file limit. "
              "Run again with --aggregate, or use Git LFS; see DEPLOY.md.")
    elif report["parquet_mb"] > SOFT_LIMIT_MB:
        print(f"Note: the parquet is over {SOFT_LIMIT_MB} MB; see DEPLOY.md (Git LFS) before committing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
