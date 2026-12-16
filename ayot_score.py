"""Export only the development unit tests. No model code is executed here."""
import json
from pathlib import Path

import pyarrow.parquet as pq


def main():
    root = Path("output/ayot")
    ids = json.loads((root / "protocol.json").read_text())["dev"]["humaneval"]
    rows = pq.read_table(root / "raw/humaneval-test.parquet").to_pylist()
    tests = {r["task_id"]: r["test"] + "\ncheck(" + r["entry_point"] + ")\n"
             for r in rows if r["task_id"] in ids}
    if set(tests) != set(ids):
        raise ValueError("missing tests")
    (root / "tests.json").write_text(json.dumps(tests))


if __name__ == "__main__":
    main()
