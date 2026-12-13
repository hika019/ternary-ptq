"""Join the raw test rows without discarding blanks or stripping whitespace."""
import sys
from pathlib import Path

import pyarrow.parquet as pq

if __name__ == "__main__":
    rows = pq.read_table(sys.argv[1], columns=["text"])["text"].to_pylist()
    if len(rows) != 4358:
        raise ValueError(f"expected 4358 test rows, got {len(rows)}")
    Path("output").mkdir(exist_ok=True)
    Path("output/wikitext.txt").write_bytes("\n\n".join(rows).encode())
