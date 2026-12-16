"""Download immutable benchmark snapshots. No remote dataset code."""
import subprocess
from pathlib import Path

RAW = Path("output/ayot/raw")
SOURCES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main", ["test", "train"]),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all", ["dev", "test", "validation"]),
    "humaneval": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
                  "openai_humaneval", ["test"]),
}


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for task, (repo, revision, folder, splits) in SOURCES.items():
        for split in splits:
            path = RAW / f"{task}-{split}.parquet"
            if path.exists():
                continue
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{folder}/{split}-00000-of-00001.parquet"
            tmp = path.with_suffix(".part")
            subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", tmp], check=True)
            tmp.replace(path)


if __name__ == "__main__":
    fetch()
