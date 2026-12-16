"""Check cached Qwen3 generation against the WikiText evaluation path."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoTokenizer

import activation
from activation_eval import unchanged
from calibration_data import source
from calibration_eval import NAMES, load_gptq
from layer_analysis import original, save
from ternary_geometry import Geometry

ROOT = Path("output/ayot")
A = Path("output/step_2_6/p1_local_g4_b4096")
G4 = Geometry(group=4)


def load(model, root):
    audit = load_gptq(model, "D", root=root, input_rotation=True, geometry=G4)
    audit["unchanged"] = unchanged(model)
    if (audit["matrices"], audit["unchanged"]) != (252, 147):
        raise ValueError("incomplete audit")
    return audit


def prompt(tok, question):
    return tok.apply_chat_template([dict(role="user", content=question)],
                                   add_generation_prompt=True, enable_thinking=False,
                                   tokenize=False)


def generate(model, **batch):
    return model.generate(**batch, do_sample=False, num_beams=1, use_cache=True,
                          temperature=None, top_p=None, top_k=None,
                          eos_token_id=[151645, 151643], pad_token_id=151643)


@contextmanager
def trace(model, rotation):
    # Observe both sides of the production hook, including cached decoding.
    calls = {name: [] for name in NAMES}
    raw = {}

    def before(name, args):
        raw[name] = args[0].clone()

    def after(name, args):
        x = raw.pop(name)
        signs, h = rotation
        rotated = ((x * signs[x.size(-1)]).reshape(-1, 4096) @ h).reshape_as(x)
        if not torch.equal(activation.absmax(rotated, "token"), args[0]):
            raise ValueError(f"rotation/A8 mismatch at {name}")
        calls[name].append(x.size(-2))

    with ExitStack() as stack:
        for name in NAMES:
            mod = model.get_submodule(name)
            if mod._forward_pre_hooks:
                raise ValueError(name)
            stack.enter_context(mod.register_forward_pre_hook(
                lambda m, args, n=name: before(n, args)))
        stack.enter_context(activation.inputs(model, "token", rotation))
        for name in NAMES:
            mod = model.get_submodule(name)
            if len(mod._forward_pre_hooks) != 2:
                raise ValueError(name)
            stack.enter_context(mod.register_forward_pre_hook(
                lambda m, args, n=name: after(n, args)))
        yield calls


@torch.inference_mode()
def main():
    start = monotonic()
    tok = AutoTokenizer.from_pretrained(source(), local_files_only=True)
    model = original(source())
    audit = load(model, A)
    rotation = activation.basis("cuda", torch.float16, G4)
    batch = tok(prompt(tok, "What is 7 + 5?"), return_tensors="pt").to("cuda")
    ids = batch.input_ids
    with activation.inputs(model, "token", rotation):
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        ref = model.lm_head(h)[-1].argmax().item()
    with trace(model, rotation) as calls:
        tokens = generate(model, **batch, max_new_tokens=3)[0, ids.size(1):].tolist()
    lengths = [ids.size(1), 1, 1]
    if tokens[0] != ref or any(v != lengths for v in calls.values()):
        raise ValueError((ref, tokens, calls))
    result = dict(audit=audit, ids=ids.tolist(), reference=ref, generated=tokens,
                  verified_lengths=lengths, projections=len(calls), seconds=monotonic()-start)
    ROOT.mkdir(parents=True, exist_ok=True)
    save(ROOT / "check.json", result)
    print(result)


if __name__ == "__main__":
    main()
