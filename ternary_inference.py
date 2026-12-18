"""Portable ternary checkpoint and W1.58A8 inference."""
import json
import math
import shutil
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file

from quantize import FILES, source_tensors

DTYPES = {k: getattr(torch, k) for k in ("float16", "bfloat16", "float32")}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def pack(q, runtime=False):
    check(q.ndim == 2 and ((q >= -1) & (q <= 1) & (q == q.round())).all(), "invalid trit")
    n, base = (4, 4) if runtime else (5, 3)
    d = nn.functional.pad((q + 1).byte(), (0, -q.size(1) % n), value=int(runtime))
    return sum(d[:, i::n] * base**i for i in range(n))


def unpack(codes, width, runtime=False):
    n, base = (4, 4) if runtime else (5, 3)
    check(codes.dtype == torch.uint8 and codes.ndim == 2 and
          codes.size(1) == (width+n-1)//n, "invalid packed shape")
    if not runtime:
        check((codes < 243).all(), "invalid byte")
    d = torch.stack([(codes // base**i) % base for i in range(n)], -1).flatten(1)
    check((d[:, width:] == int(runtime)).all(), "invalid padding")
    if runtime:
        check((d < 3).all(), "invalid runtime code")
    return d[:, :width].to(torch.int8) - 1


def read(path):
    def unique(items):
        result = dict(items)
        check(len(result) == len(items), "duplicate key")
        return result
    return json.loads(path.read_text(), object_pairs_hook=unique)


def export(base, converted, recipe, out, device="cpu"):
    """Migrate a D overlay or an unrotated GPTQ checkpoint without fitting weights."""
    base, converted, out = map(Path, (base, converted, out))
    group, block = recipe["group"], recipe["block"]
    shapes = recipe["shapes"]
    check(base.name == recipe["revision"] and positive(group) and shapes
          and (recipe["width"] == "token" or positive(recipe["width"])), "recipe")
    config = read(base/"config.json")
    config.pop("quantization_config", None)
    aliases = recipe["aliases"]
    check(not set(aliases).intersection(aliases.values()), "recursive aliases")
    out.mkdir(parents=True)
    (out/"config.json").write_text(json.dumps(config, indent=2))
    for name in (*FILES, "special_tokens_map.json", "tokenizer.model", "chat_template.jinja",
                 "added_tokens.json"):
        if (base/name).exists():
            shutil.copyfile(base/name, out/name)
    mapping, linears = {}, {}

    def write(tensors):
        filename = f"part-{len(mapping):05}.safetensors"
        save_file(tensors, out/filename)
        with safe_open(out/filename, framework="pt") as saved:
            for key, value in tensors.items():
                actual = saved.get_tensor(key)
                check(key not in mapping and actual.dtype == value.dtype and
                      torch.equal(actual.view(torch.uint8), value.view(torch.uint8)), key)
                mapping[key] = filename

    with source_tensors(base) as src, safe_open(converted, framework="pt") as f:
        targets = {p+".weight" for p in shapes}
        check(targets <= src.keys() and not targets.intersection(set(aliases) | set(aliases.values())),
              "missing or tied target")
        kept = src.keys() - targets
        check(set(aliases.values()) <= kept, "missing alias source")
        expected = {p+"."+k for p in shapes for k in ("qweight", "qzeros", "g_idx", "scales")}
        signs = {}
        if block:
            check(f.metadata() == dict(revision=base.name, group=str(group), block=str(block)),
                  "rotation metadata")
            for width in {s[1] for s in shapes.values()}:
                key = f"signs.{width}"
                expected.add(key)
                sign = f.get_tensor(key)
                check(sign.shape == (width,) and sign.dtype == torch.int8 and
                      (sign.abs() == 1).all() and block > 0 and not block & (block-1)
                      and width % block == 0, key)
                signs["transform."+key] = sign
        else:
            expected.update(kept)
        check(expected == set(f.keys()), "overlay keys")
        for key in sorted(kept):
            value = src[key].get_tensor(key)
            if not block:
                other = f.get_tensor(key)
                check(value.dtype == other.dtype and torch.equal(value, other), key)
            if key in aliases:
                check(torch.equal(value, src[aliases[key]].get_tensor(aliases[key])), key)
            else:
                write({key: value})
        if signs:
            write(signs)
        shifts = torch.arange(8, device=device)*4
        for p, (o, k) in shapes.items():
            check(src[p+".weight"].get_slice(p+".weight").get_shape() == [o, k]
                  and k % group == k % 8 == o % 8 == 0, p)
            qw, qz, idx, scales = [f.get_tensor(p+"."+key) for key in
                                   ("qweight", "qzeros", "g_idx", "scales")]
            check(all(t.dtype == torch.int32 for t in (qw, qz, idx))
                  and qw.shape == (k//8, o) and qz.shape == (k//group, o//8)
                  and (qz == 0x77777777).all() and torch.equal(idx, torch.arange(k)//group)
                  and scales.shape == (k//group, o) and scales.dtype == torch.float16
                  and (torch.isfinite(scales) & (scales > 0)).all(), p)
            q = (((qw.to(device).T.unsqueeze(-1) >> shifts.int()) & 15)-8).reshape(o,k).char()
            codes = pack(q)
            check(torch.equal(q, unpack(codes, k)), p)
            write({p+".codes": codes.cpu(), p+".scales": scales.T.contiguous()})
            transform = dict(kind="identity")
            if block:
                transform = dict(kind="signed_hadamard_v1", block=block,
                                 signs_key=f"transform.signs.{k}")
            linears[p] = dict(shape=[o,k], scale_tile=[1,group], transform=transform,
                              activation=dict(kind="absmax_s8_v1", width=recipe["width"]))
    (out/"model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    manifest = dict(version=1, reference_dtype="float16", aliases=aliases, linears=linears)
    (out/"ternary.json").write_text(json.dumps(manifest, indent=2))


def a8(x, width):
    k = x.size(-1)
    y = x.float()
    if k % width:
        y = nn.functional.pad(y, (0, -k % width))
    y = y.reshape(x.size(0), (k+width-1)//width, width)
    peak = y.abs().amax(-1, keepdim=True)
    scale = torch.where(peak == 0, 1., peak / 127)
    codes = (y / scale).round_().clamp_(-127, 127).char()
    return codes.flatten(1)[:, :k].contiguous(), scale.squeeze(-1)


def integer_linear(x, q, sa, sw, r, c, a, bias=None):
    """Ordered oracle, including partial tiles and independent scale boundaries."""
    o, k = q.shape
    acc = torch.zeros((len(x), o), device=x.device, dtype=torch.float32)
    rows = torch.arange(o, device=x.device) // r
    start = 0
    while start < k:
        end = min(k, (start//c+1)*c, (start//a+1)*a)
        products = x[:, None, start:end].int() * q[:, start:end]
        dot = products.sum(-1, dtype=torch.int64 if (end-start)*127 > 2**31-1 else torch.int32)
        acc += dot.float() * sw[rows, start//c].float() * sa[:, start//a, None]
        start = end
    return acc if bias is None else acc + bias.float()


def hadamard(block, device, dtype):
    h = torch.ones(1, 1, device=device, dtype=torch.float32)
    while h.size(0) < block:
        h = torch.cat((torch.cat((h,h), 1), torch.cat((h,-h), 1)))
    return (h / math.sqrt(block)).to(dtype)


def positive(n):
    return type(n) is int and n > 0


class TernaryLinear(nn.Module):
    def __init__(self, spec, codes, scales, bias, signs, matrices, dtype, backend):
        super().__init__()
        check(backend in ("reference", "integer", "cuda", "ordered"), "backend")
        check(set(spec) == {"shape","scale_tile","activation","transform"}, "linear fields")
        o, k = spec["shape"]
        r, c = spec["scale_tile"]
        act, transform = spec["activation"], spec["transform"]
        a = k if act["width"] == "token" else act["width"]
        check(all(map(positive, (o,k,r,c,a))) and act == dict(kind="absmax_s8_v1", width=act["width"]),
              "activation or dimensions")
        check(scales.shape == ((o+r-1)//r, (k+c-1)//c) and scales.dtype in DTYPES.values()
              and (torch.isfinite(scales) & (scales > 0)).all(), "scales")
        check(codes.shape[0] == o and (bias is None or bias.shape == (o,)), "shape")
        sign = h = None
        if transform != {"kind":"identity"}:
            b, key = transform["block"], transform["signs_key"]
            check(transform == dict(kind="signed_hadamard_v1", block=b, signs_key=key)
                  and positive(b) and not b & (b-1) and k % b == 0, "transform")
            sign = signs[key]
            check(sign.shape == (k,) and sign.dtype == torch.int8 and (sign.abs() == 1).all(), key)
            if b not in matrices:
                matrices[b] = hadamard(b, codes.device, dtype)
            h = matrices[b]
        self.in_features, self.out_features = k, o
        self.r, self.c, self.a, self.backend = min(r,o), min(c,k), min(a,k), backend
        self.register_buffer("sign", sign)
        self.register_buffer("h", h)
        self.register_buffer("bias", None if bias is None else bias.to(dtype))
        q = unpack(codes, k)
        if backend == "reference":
            rows = torch.arange(o, device=q.device)//r
            cols = torch.arange(k, device=q.device)//c
            self.register_buffer("weight", (q * scales[rows[:,None], cols]).to(dtype))
        else:
            self.register_buffer("codes", pack(q, True))
            self.register_buffer("scales", scales)

    def encode(self, x):
        x = x.reshape(-1, self.in_features)
        if self.h is not None:
            x = ((x*self.sign).reshape(-1, len(self.h)) @ self.h).reshape_as(x)
        return a8(x, self.a)

    def forward(self, x):
        k = self.in_features
        check(x.size(-1) == k, "input width")
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], self.out_features))
        codes, sa = self.encode(x)
        if self.backend == "reference":
            y = (codes.reshape(len(codes), -1, self.a).float() * sa.unsqueeze(-1)).flatten(1) \
                if k % self.a == 0 else codes.float() * sa.repeat_interleave(self.a, 1)[:, :k]
            out = nn.functional.linear(y.to(x.dtype), self.weight, self.bias)
        elif self.backend == "integer":
            out = integer_linear(codes, unpack(self.codes, k, True), sa, self.scales,
                                 self.r, self.c, self.a, self.bias)
        else:
            from ternary_cuda import linear
            out = linear(codes, self.codes, sa, self.scales, self.r, self.c, self.a,
                         self.bias, x.dtype, self.backend == "ordered")
        return out.to(x.dtype).reshape(*x.shape[:-1], self.out_features)


def load(out, backend="reference", device="cpu"):
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    out = Path(out)
    meta = read(out/"ternary.json")
    check(set(meta) == {"version","aliases","linears","reference_dtype"}
          and meta["version"] == 1 and meta["linears"], "manifest")
    dtype = DTYPES[meta["reference_dtype"]]
    config = AutoConfig.from_pretrained(out, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, attn_implementation="sdpa")
    model.tie_weights()
    # Nonpersistent RoPE buffers are computed from config, absent from the checkpoint.
    for name, module in list(model.named_modules()):
        if any(buf.is_meta for buf in module.buffers(recurse=False)):
            check(name.endswith("rotary_emb"), f"unsupported computed buffer: {name}")
            model.set_submodule(name, type(module)(config))
    params = dict(model.named_parameters(remove_duplicate=False))
    aliases = meta["aliases"]
    targets = {p+".weight" for p in meta["linears"]}
    check(not targets.intersection(set(aliases) | set(aliases.values())), "tied target")
    for key, source in aliases.items():
        check(source not in aliases and params[key] is params[source], "alias mismatch")
    canonical = [id(v) for k,v in params.items() if k not in aliases]
    check(len(set(canonical)) == len(canonical), "missing alias")
    with source_tensors(out) as files:
        used, matrices, signs = set(), {}, {}

        def get(key):
            used.add(key)
            return files[key].get_tensor(key).to(device)

        for p, spec in meta["linears"].items():
            old = model.get_submodule(p)
            check(isinstance(old, nn.Linear) and list(old.weight.shape) == spec["shape"], p)
            tr = spec["transform"]
            if "signs_key" in tr and tr["signs_key"] not in signs:
                key = tr["signs_key"]
                check(key.startswith("transform.signs."), key)
                signs[key] = get(key)
            bias = None if old.bias is None else get(p+".bias")
            layer = TernaryLinear(spec, get(p+".codes"), get(p+".scales"), bias,
                                  signs, matrices, dtype, backend)
            model.set_submodule(p, layer)
        for key, param in params.items():
            if key in targets or key in aliases or key in used:
                continue
            value = get(key)
            check(param.shape == value.shape, key)
            parent, name = key.rsplit(".", 1)
            setattr(model.get_submodule(parent), name, nn.Parameter(value.to(dtype), False))
        check(used == files.keys(), "unexpected tensors")
    model.tie_weights()
    for key, source in aliases.items():
        check(model.get_parameter(key) is model.get_parameter(source), key)
    if (out/"generation_config.json").exists():
        model.generation_config = GenerationConfig.from_pretrained(out, local_files_only=True)
    return model.to(device).eval()


@torch.inference_mode()
def evaluate(baseline, candidate, inputs):
    def logits(model):
        return model(inputs, use_cache=False).logits.float() if callable(model) else model.float()

    left, right = logits(baseline), logits(candidate)

    def ppl(scores):
        return nn.functional.cross_entropy(scores[:, :-1].flatten(0,1), inputs[:,1:].flatten()).exp().item()

    expected = inputs[:, 1:]
    old = left[:, :-1].argmax(-1) == expected
    new = right[:, :-1].argmax(-1) == expected
    return dict(lost=(old & ~new).sum().item(), gained=(new & ~old).sum().item(),
                max_abs=(left-right).abs().max().item(),
                kl=nn.functional.kl_div(right.log_softmax(-1), left.log_softmax(-1),
                                       log_target=True, reduction="sum").item()/inputs.numel(),
                agreement=(left.argmax(-1) == right.argmax(-1)).float().mean().item(),
                baseline_ppl=ppl(left), candidate_ppl=ppl(right))
