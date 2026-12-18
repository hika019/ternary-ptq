"""Export and check existing KD1 models."""
import sys
from pathlib import Path

from ternary_inference import export, read


def paths(size):
    from g4_multi import inspect, ROOT
    from ayot_convert import checksum
    src, geo, info = inspect(size)
    root = (Path("output/g4_kd_low_lr") if size == "8B" else ROOT/size)/"KD1"
    path = root/"D/rotated.safetensors"
    if checksum(path) != read(root/"model.json")["sha256"]:
        raise ValueError("KD1 checksum")
    return src, geo, info, path


def main(action, size, folder):
    if action == "bench":
        benchmark(size, Path(folder))
        return
    if action == "load":
        from ternary_inference import load
        print(load(folder, "cuda", "cuda").device)
        return
    src, geo, info, path = paths(size)
    if action == "export":
        aliases = {}
        if read(src/"config.json")["tie_word_embeddings"]:
            aliases["lm_head.weight"] = "model.embed_tokens.weight"
        export(src, path, dict(**info, group=geo.group, width="token", aliases=aliases),
               folder, "cuda")
        print("verified", folder, len(info["shapes"]))
    elif action == "check":
        compare(src, geo, info, path, Path(folder))
    else:
        raise ValueError(action)


def compare(src, geo, info, path, folder):
    import torch
    from transformers import AutoTokenizer
    from activation import inputs, basis, transform
    from calibration_eval import load_gptq
    from layer_analysis import original
    from ternary_inference import load, evaluate

    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    text = Path("output/validation.txt").read_text()[:8000]
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[:, :128].cuda()
    names = info["shapes"]
    with torch.no_grad():
        old = original(src)
        load_gptq(old, "D", root=path.parent.parent, input_rotation=True,
                  geometry=geo, names=names, checkpoint=src)
        reference = load(folder, "reference", "cuda")
        print("loaded", folder)
        for p in names:
            if not torch.equal(old.get_submodule(p).weight, reference.get_submodule(p).weight):
                raise ValueError(p)
        rotation = basis("cuda", torch.float16, geo)
        seen = set()
        raw = {}

        def before(module, args):
            raw[module] = args[0]

        def audit(name):
            def hook(module, args, output):
                layer = reference.get_submodule(name)
                x = raw.pop(module)
                rotated = transform(x, "fp16", rotation).flatten(0, 1).float()
                peak = rotated.abs().amax(-1, keepdim=True)
                scales = torch.where(peak == 0, 1., peak/127)
                expected = (rotated/scales).round().clamp(-127,127).char()
                codes, actual = layer.encode(x)
                if not torch.equal(codes, expected) or not torch.equal(scales, actual):
                    raise ValueError(f"A8 mismatch in {name}")
                if not torch.equal(layer(x), output):
                    raise ValueError(f"output mismatch in {name}")
                seen.add(name)
            return hook

        handles = [old.get_submodule(p).register_forward_hook(audit(p)) for p in names]
        handles.extend(old.get_submodule(p).register_forward_pre_hook(before) for p in names)
        with inputs(old, "token", rotation, names):
            old(ids[:, :16], use_cache=False)
            for handle in handles:
                handle.remove()
            if seen != set(names):
                raise ValueError("incomplete layer audit")
            print("verified layer outputs and A8", len(seen))
            logits = old(ids, use_cache=False).logits
        del old
        metrics = evaluate(logits, reference, ids)
        print("reference", metrics)
        if metrics["max_abs"]:
            raise ValueError("reference logits")
        torch.save((ids.cpu(), logits.cpu()), folder.with_suffix(".pt"))


def benchmark(size, folder):
    import gc
    import json
    import statistics
    import time
    import torch
    from ternary_inference import load, evaluate, TernaryLinear

    ids, baseline = torch.load(folder.with_suffix(".pt"), weights_only=True)
    ids = ids.cuda()
    from quantize import source_tensors

    with source_tensors(folder) as files:
        stored = sum(shard.get_tensor(key).nbytes for key, shard in files.items()
                     if key.endswith((".codes", ".scales")))
    report = dict(model=size, split="WikiText-2 validation prefix", batch=1,
                  matrix_file_bytes=stored, gpu=torch.cuda.get_device_name(), tokens=ids.numel(),
                  file_bytes=sum(p.stat().st_size for p in folder.iterdir()))
    with torch.inference_mode():
        for backend in ("reference", "ordered", "cuda"):
            gc.collect()
            torch.cuda.reset_peak_memory_stats()
            start = torch.cuda.memory_allocated()
            model = load(folder, backend, "cuda")
            record = dict(load_peak=torch.cuda.max_memory_allocated()-start,
                          resident=torch.cuda.memory_allocated()-start)
            layers = [m for m in model.modules() if isinstance(m,TernaryLinear)]
            record["matrix_bytes"] = sum(m.weight.nbytes if backend == "reference"
                                         else m.codes.nbytes + m.scales.nbytes for m in layers)
            del layers
            record.update(evaluate(baseline.cuda(), model, ids))
            if backend == "reference" and record["max_abs"]:
                raise ValueError("saved baseline mismatch")
            if backend != "ordered":
                torch.cuda.reset_peak_memory_stats()
                prefill, decode = [], []
                for i in range(7):
                    torch.cuda.synchronize()
                    before = time.perf_counter()
                    result = model(ids, use_cache=True, logits_to_keep=1)
                    torch.cuda.synchronize()
                    middle = time.perf_counter()
                    token = result.logits[:, -1].argmax(-1, keepdim=True)
                    step = model(token, past_key_values=result.past_key_values, use_cache=True)
                    torch.cuda.synchronize()
                    after = time.perf_counter()
                    if i >= 2:
                        prefill.append((middle-before)*1000)
                        decode.append((after-middle)*1000)
                    del result, token, step
                for phase, times in (("prefill",prefill), ("decode",decode)):
                    record[phase+"_ms"] = [min(times), statistics.median(times), max(times)]
                record["inference_peak"] = torch.cuda.max_memory_allocated()-start
                record["greedy"] = model.generate(ids, do_sample=False, max_new_tokens=8)[0,ids.size(1):].tolist()
            del model
            report[backend] = record
            print(backend, record)
            folder.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
