"""Pinned Qwen3 step 04 conversion and KD1."""
import math
import sys
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file

from ayot_convert import checksum
from ayot_summary import read
from calibration_data import digest, source
from g4_kd import BASE
from layer_analysis import save
from quantize import PROJECTIONS, source_tensors
from ternary_geometry import BLOCKS, Geometry
from training_free import convert_candidate

ROOT = Path("output/g4_multi")
SPECS = {
    "Llama": ("0e9e39f249a16976918f6564b8830bc894c89659", 224, 2048),
    "14B": ("40c069824f4251a91eefaf281ebe4c544efd3e18", 280, 1024),
    "4B": ("1cfa9a7208912126459214e8b04321603b3df60c", 252, 512),
    "8B": ("b968826d9c46dd6066d109eabc6255188de91218", 252, 4096),
}


def inspect(size):
    revision, count, block = SPECS[size]
    src = Path(f".hf-cache/hub/models--Qwen--Qwen3-{size}/snapshots") / revision
    if size == "Llama":
        src = Path(".hf-cache/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots") / revision
    for name in () if size == "Llama" else ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
        if checksum(src/name) != checksum(source()/name):
            raise ValueError(name)
    layers = read(src/"config.json")["num_hidden_layers"]
    names = sorted(f"model.layers.{i}.{p}" for i in range(layers) for p in PROJECTIONS)
    with source_tensors(src) as files:
        shapes = {k: f.get_slice(k).get_shape() for k, f in files.items()}
    targets = {n: shapes[n+".weight"] for n in names}
    widths = tuple(sorted({w for _, w in targets.values()}))
    if len(names) != count or max(b for b in BLOCKS if all(w%b == 0 for w in widths)) != block:
        raise ValueError(size)
    weights = sum(map(math.prod, targets.values()))
    total = sum(map(math.prod, shapes.values()))
    info = dict(revision=revision, matrices=count, widths=widths, block=block,
                scales=weights//4, parameters=total, shapes=targets,
                eos=read(src/"generation_config.json")["eos_token_id"])
    return src, Geometry(block, 4, widths), info


def sample(size):
    if size == "Llama":
        base = ROOT/size/"B"
        ids = load_file(base/"calibration.safetensors")["ids"]
        if ids.shape != (128, 2048) or digest(ids) != read(base/"calibration.json")["sample"]:
            raise ValueError("Llama B windows")
        return ids
    ids = load_file(BASE/"calibration.safetensors")["ids"]
    expected = read(Path("output/g4_kd_low_lr/inputs.json"))["B"]["sample"]
    if ids.shape != (128, 2048) or ids.dtype != torch.long or digest(ids) != expected:
        raise ValueError("B windows")
    return ids


def convert(size):
    src, geo, info = inspect(size)
    folder = ROOT/size/"B"
    folder.mkdir(parents=True, exist_ok=True)
    ids = sample(size)
    print(size, geo, info["scales"], info["parameters"], info["eos"])
    save(folder/"source.json", info)
    start = monotonic()
    diagnostics = {}
    torch.cuda.reset_peak_memory_stats()
    convert_candidate(folder/"D", ids, True, "joint", local=True, geometry=geo,
                      diagnostics=diagnostics, src=src)
    save(folder/"conversion.json", dict(seconds=monotonic()-start, diagnostics=diagnostics,
         peak_bytes=torch.cuda.max_memory_allocated(), sample=digest(ids),
         sha256=checksum(folder/"D/rotated.safetensors")))


@torch.no_grad()
def cache_teacher(src, data, root):
    from safetensors.torch import save_file
    from layer_analysis import original

    teacher = original(src).requires_grad_(False)
    folder = root/"teacher"
    folder.mkdir(exist_ok=True)
    for i, ids in enumerate(data):
        hidden = teacher.model(ids[None], use_cache=False).last_hidden_state
        path = folder/f"{i}.safetensors"
        save_file({"hidden": hidden.cpu().contiguous()}, path)
        if i == 0:
            actual = teacher.lm_head(load_file(path)["hidden"].cuda())
            expected = teacher(ids[None], use_cache=False).logits
            if not torch.equal(actual, expected):
                raise ValueError("teacher logits mismatch")
            print("teacher logits identical")
            del actual, expected
    return folder


def distill(size):
    from safetensors import safe_open
    from torch.utils.checkpoint import checkpoint
    from activation import basis, inputs
    from calibration_eval import load_gptq
    from g4_kd import ORDER, ScaleLinear, export, outputs
    from layer_analysis import original

    src, geo, info = inspect(size)
    root = ROOT/size
    folder = root/"KD1"
    weights = root/"B/D/rotated.safetensors"
    ref = read(root/"B/conversion.json")
    ids = sample(size)
    if digest(ids) != ref["sample"] or checksum(weights) != ref["sha256"]:
        raise ValueError("B mismatch")
    folder.mkdir()
    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    data = ids.cuda()
    cache = cache_teacher(src, data, root)
    torch.cuda.empty_cache()
    student = original(src).requires_grad_(False)
    names = info["shapes"]
    rotation = basis("cuda", torch.float16, geo)
    modules = {}
    with torch.no_grad():
        audit = load_gptq(student, "D", root=root/"B", input_rotation=True,
                          geometry=geo, names=names, checkpoint=src)
        with inputs(student, "token", rotation, names):
            expected = outputs(student, data[:1], False)[0]
        with safe_open(weights, framework="pt") as f:
            for name in names:
                module = ScaleLinear(student.get_submodule(name).weight,
                                     f.get_tensor(name+".scales").cuda(), rotation)
                student.set_submodule(name, module)
                modules[name] = module
        if not torch.equal(expected, outputs(student, data[:1], False)[0]):
            raise ValueError("student parity")
        del expected
    if size == "14B":
        # Recompute intermediate activations on backward, keeping eval mode.
        from functools import partial
        for layer in student.model.layers:
            layer.forward = partial(checkpoint, layer.forward, use_reentrant=False)
    params = [m.u for m in modules.values()]
    if sum(p.numel() for p in params) != info["scales"]:
        raise ValueError("scale count")
    opt = torch.optim.AdamW(params, lr=.0001, weight_decay=0, fused=True)

    def kl(i):
        hidden = load_file(cache/f"{i}.safetensors")["hidden"].cuda()
        target = student.lm_head(hidden)[:, :-1]
        logits = outputs(student, data[i:i+1], False)[0]
        return torch.nn.functional.kl_div(
            logits.float().log_softmax(-1), target.float().log_softmax(-1),
            reduction="sum", log_target=True) / logits.size(1)

    with torch.no_grad():
        values = [kl(i).item() for i in ORDER[:4]]
    normalizer = sum(values)/4
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("invalid KL")
    save(folder/"inputs.json", dict(order=ORDER, values=values, normalizer=normalizer,
         B=ref["sha256"], sample=ref["sample"], teacher_parity=True, audit=audit))
    records = []
    torch.cuda.empty_cache()
    for step, index in enumerate(ORDER, 1):
        opt.zero_grad(set_to_none=True)
        loss = kl(index)/normalizer
        if not torch.isfinite(loss):
            raise ValueError("nonfinite KL")
        loss.backward()
        if any(p.grad is None for p in params):
            raise ValueError("missing gradient")
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        records.append(dict(step=step, index=index, loss=loss.item(), norm=norm.item(),
                            elapsed=monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated()))
        save(folder/"steps.json", records)
        print(records[-1])
    del opt
    student.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    with torch.no_grad():
        sha = export(folder, modules, weights)
    save(folder/"model.json", dict(sha256=sha, seconds=monotonic()-start,
         peak_bytes=torch.cuda.max_memory_allocated(), readback=True, scales=info["scales"]))


@torch.inference_mode()
def quick(size, stage="quick"):
    from contextlib import nullcontext, ExitStack
    from transformers import AutoTokenizer
    from activation import basis, inputs, transform
    from g4_multi_eval import batches, tasks_for
    from calibration_eval import load_gptq
    from g4_multi_report import LOW
    from layer_analysis import original

    src, geo, info = inspect(size)
    llama = size == "Llama"
    if info["eos"] != ([128001, 128008, 128009] if llama else [151645, 151643]):
        raise ValueError("stop tokens")
    root = ROOT/size
    overlay = LOW if size == "8B" else root
    if stage == "final":
        from g4_multi_pipeline import freeze
        freeze(verify=True)
    (root/stage).mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True, padding_side="left")
    if llama:
        tok.pad_token_id = 128004
    tasks = tasks_for(stage, root/stage)
    for method in ("FP16", "KD1"):
        folder = root/stage/method
        folder.mkdir(parents=True, exist_ok=True)
        if (folder/f"{stage}.json").exists():
            continue
        start = monotonic()
        torch.cuda.reset_peak_memory_stats()
        model = original(src)
        audit = {}
        ctx = nullcontext()
        if method == "KD1":
            if checksum(overlay/"KD1/D/rotated.safetensors") != read(overlay/"KD1/model.json")["sha256"]:
                raise ValueError("KD1 checksum")
            names = info["shapes"]
            audit = load_gptq(model, "D", root=overlay/method, input_rotation=True,
                              geometry=geo, names=names, checkpoint=src)
            rotation = basis("cuda", torch.float16, geo)
            expected = {}
            seen = set()

            def before(mod, args):
                expected[mod] = transform(args[0], "token", rotation)

            def after(mod, args):
                if not torch.equal(expected.pop(mod), args[0]):
                    raise ValueError("A8 mismatch")
                seen.add(mod)

            with ExitStack() as stack:
                for name in names:
                    stack.enter_context(model.get_submodule(name).register_forward_pre_hook(before))
                stack.enter_context(inputs(model, "token", rotation, names))
                for name in names:
                    stack.enter_context(model.get_submodule(name).register_forward_pre_hook(after))
                model(sample(size)[:1, :16].cuda(), use_cache=False)
            if len(seen) != len(names):
                raise ValueError("missing A8 hooks")
            audit["verified_token_int8"] = len(seen)
            ctx = inputs(model, "token", rotation, names)
        with ctx:
            batches(model, tok, tasks, folder, info["eos"], llama_generate)
        save(folder/f"{stage}.json", dict(seconds=monotonic()-start, audit=audit,
                                       peak_bytes=torch.cuda.max_memory_allocated()))
        del model, ctx
        torch.cuda.empty_cache()


def llama_generate(model, **batch):
    return model.generate(**batch, do_sample=False, num_beams=1, use_cache=True,
                          temperature=None, top_p=None, top_k=None,
                          eos_token_id=[128001, 128008, 128009], pad_token_id=128004)


@torch.inference_mode()
def prepare_llama(size):
    from transformers import AutoTokenizer
    from safetensors.torch import save_file
    from ayot_prepare import benchmark, paired, shared, Overlap, BUDGET
    from layer_analysis import original

    if size != "Llama":
        raise ValueError(size)
    src, _, info = inspect(size)
    root = ROOT/size
    base = root/"B"
    teacher = root/"pair_teacher"
    base.mkdir(parents=True, exist_ok=True)
    teacher.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True, padding_side="left")
    tok.pad_token_id = 128004
    if tok.encode("<|eot_id|>", add_special_tokens=False) != [128009]:
        raise ValueError("EOT")
    overlap = Overlap(benchmark())
    end = "<|eot_id|>"
    shared(tok, overlap, root=root, names=("B",), end_token=end)
    model = original(src)
    for domain in ("math", "code"):
        selected, _ = paired(domain, tok, model, overlap, teacher=teacher,
                             generate_fn=llama_generate, eos=info["eos"], end_token=end)
        save(base/(domain+".json"), dict(ids=[t for p in selected for t in p["B"]],
             manifest=[dict(id=p["id"], length=len(p["B"]), prefix=p["prefix"]) for p in selected]))
    ids, hashes = [], {}
    for domain in ("general", "dialogue", "math", "code"):
        path = base/(domain+".json")
        values = read(path)["ids"]
        if len(values) != BUDGET:
            raise ValueError(domain)
        ids.extend(values)
        hashes[domain] = checksum(path)
    x = torch.tensor(ids, dtype=torch.long).view(128, 2048)
    save_file({"ids": x}, base/"calibration.safetensors")
    save(base/"calibration.json", dict(sample=digest(x), model=src.name, hashes=hashes))


if __name__ == "__main__":
    action, size = sys.argv[1:]
    if size not in SPECS or (size == "8B" and action != "final"):
        raise ValueError(size)
    {"final": lambda name: quick(name, "final"), "prepare": prepare_llama, "convert": convert, "distill": distill, "quick": quick}[action](size)
