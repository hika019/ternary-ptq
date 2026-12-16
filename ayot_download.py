"""Fetch calibration data outside the frozen benchmark directory."""
import subprocess
from pathlib import Path

ROOT = Path("output/ayot/train")


def download(url, path):
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(tmp)], check=True)
        tmp.replace(path)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for key, (repo, revision, file) in SOURCES.items():
        download(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}", ROOT / key)


SOURCES = {
    "ja.jsonl": ("kunishou/databricks-dolly-15k-ja", "6391034b0126850543299cda071dc6281c31a6fb", "databricks-dolly-15k-ja.json"),
    "en.jsonl": ("databricks/databricks-dolly-15k", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a", "databricks-dolly-15k.jsonl"),
    "code.parquet": ("nvidia/OpenCodeInstruct", "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d", "data/train-00000-of-00050.parquet"),
}


if __name__ == "__main__":
    main()
