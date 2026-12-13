"""Prepare the independent development split without modifying test data."""
import sys
from pathlib import Path

import pyarrow.parquet as pq

if __name__ == "__main__":
    rows = pq.read_table(sys.argv[1], columns=["text"])["text"].to_pylist()
    if len(rows) != 3760:
        raise ValueError(f"expected 3760 validation rows, got {len(rows)}")
    Path("output").mkdir(exist_ok=True)
    Path("output/validation.txt").write_bytes("\n\n".join(rows).encode())
