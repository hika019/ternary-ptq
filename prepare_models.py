"""Build missing GPTQ checkpoints for the requested Qwen3 sizes."""
import argparse

from evaluate import ROOT
from layer_analysis import source_for
from quantize import convert


def folder(size):
    return ROOT if size == "0.6B" else ROOT / size


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="+", choices=["0.6B", "1.7B", "4B"])
    parser.add_argument("--methods", nargs="+", default=["int4", "absmean", "exact", "exact_rms"])
    args = parser.parse_args()
    for size in args.sizes:
        for method in args.methods:
            target = folder(size) / method
            if not target.exists():
                convert(source_for(size), target, method)
