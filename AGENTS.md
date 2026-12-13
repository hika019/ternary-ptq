# Repository Guidelines

## Project Structure

Python scripts and tests live at the repository root. `quantize.py` converts Qwen3 weights and verifies GPTQ v1 packing. `smoke.py` checks vLLM generation. `evaluate.py` computes WikiText-2 metrics. For layer experiments, start with `layer_analysis.py` and `select_ternary.py`. Use `final_eval.py` for 0.6B–4B and `large_eval.py` for 8B and 14B.

`README.md` documents model revisions and NVIDIA container commands. The `ternary_*.md` files describe experiment designs. `REPORT.md` and `LAYER_REPORT.md` summarize findings. Keep compact measurement records in `results/ternary_layers/`. Leave checkpoints, downloaded assets, and execution logs in the ignored paths `output/`, `.hf-cache/`, and `validation*.log`.

## Development Commands

Run commands from the repository root. No build step is required. CPU conversion and tests need PyTorch and safetensors.

- `python3 -m unittest -v` discovers and runs the CPU tests.
- `python3 quantize.py exact output/trial --source /path/to/Qwen3-0.6B` converts a local checkpoint. Choose a new output directory for each run.
- `python3 smoke.py output/trial` checks generation on one GPU with vLLM.
- `OUTPUT_DIR=output/trial_pair bash run.sh` converts and checks both AbsMean and Exact. Set `PYTHON` and `VLLM_PYTHON` when conversion and inference use separate environments.

## Coding Style

Use four spaces for Python indentation, `snake_case` for modules and functions, and `UPPER_CASE` for constants. Use `pathlib.Path` for filesystem operations. Keep command-line execution behind a main guard. No formatter or linter is configured.

## Testing and Evaluation

Name tests `test_*.py` and methods `test_*` in `unittest.TestCase` subclasses. Add synthetic cases for changed behavior, especially zero groups, FP16 scale validity, packing order, and overlapping window boundaries. There is no minimum coverage threshold.

Select quantization recipes on validation data. Freeze the choice before scoring the full test split. Report generation checks separately from prediction quality.

## Commits and Pull Requests

Follow the history’s imperative English subjects, such as “Compare INT4 and ternary Qwen3 PTQ on WikiText-2.” In pull requests, explain the change, link relevant issues, and list tests run. For numerical changes, include model size, dataset split, baseline, and measured differences.
