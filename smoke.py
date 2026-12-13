"""Run in a separate vLLM process on one GPU."""
import json
import shlex
import sys
from pathlib import Path

import vllm


def main():
    model = Path(sys.argv[1]).resolve()
    record = dict(command=shlex.join([sys.executable, *sys.argv]),
                  vllm=vllm.__version__, model=str(model), prompt="The capital of Japan is")
    print(json.dumps(record), flush=True)
    engine = vllm.LLM(model=str(model), dtype="float16", tensor_parallel_size=1,
                      max_model_len=512, gpu_memory_utilization=0.2, enforce_eager=True)
    params = vllm.SamplingParams(temperature=0, max_tokens=8, min_tokens=1)
    result = engine.generate([record["prompt"]], params)[0].outputs[0]
    if not result.token_ids:
        raise RuntimeError("no tokens generated")
    record.update(token_ids=list(result.token_ids), text=result.text)
    (model / "smoke.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
