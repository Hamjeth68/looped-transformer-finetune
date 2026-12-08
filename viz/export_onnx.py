"""Export a layer-plan variant of SmolLM2-135M to ONNX so it can be opened in Netron.

Run from the repo root with the project venv:

    uv pip install --python .venv/bin/python onnx onnxscript   # once (the venv has no pip)
    .venv/bin/python viz/export_onnx.py --tiny           # fast structure-only preview
    .venv/bin/python viz/export_onnx.py                  # real SmolLM2-135M weights (~540 MB)

Then open viz/<name>.onnx at https://netron.app (drag and drop) or with `pip install netron; netron viz/<name>.onnx`.

The graph is traced, so a looped block appears unrolled: the repeated layers are separate
nodes, and should reuse the same initializers, which is how weight tying shows up (unverified).
Not yet confirmed to complete end to end; the legacy exporter fails on aten::diff in this stack.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looped import apply_plan  # noqa: E402

PLANS = {
    "full_ft": "0-29",
    "compress_drop": "0-11, 12-17, 24-29",
    "compress_loop2": "0-11, (12-17)x2, 24-29",
}


class LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids, use_cache=False).logits


def build(args):
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    if args.tiny:
        cfg = LlamaConfig(
            vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=30,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
            tie_word_embeddings=True,
        )
        return LlamaForCausalLM(cfg).eval()
    return AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=list(PLANS), default="compress_loop2")
    p.add_argument("--plan", default=None, help="override the plan string")
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--tiny", action="store_true", help="random 30-layer Llama with tiny widths")
    p.add_argument("--seq", type=int, default=8)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    plan = args.plan or PLANS[args.variant]
    model = build(args)
    apply_plan(model, plan, inject=False)
    wrapper = LogitsOnly(model).eval()

    out = Path(args.out) if args.out else ROOT / "viz" / f"{args.variant}{'_tiny' if args.tiny else ''}.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    vocab = model.config.vocab_size
    ids = torch.randint(0, vocab, (1, args.seq))

    try:  # torch.export-based exporter (default since torch 2.9); needs onnx + onnxscript
        torch.onnx.export(wrapper, (ids,), str(out), input_names=["input_ids"],
                          output_names=["logits"], dynamo=True)
        how = "dynamo exporter"
    except ModuleNotFoundError as e:
        sys.exit(f"missing package ({e.name}). Install with: "
                 "uv pip install --python .venv/bin/python onnx onnxscript")
    except Exception as e:  # noqa: BLE001
        print(f"dynamo exporter failed ({type(e).__name__}: {e}); trying legacy exporter")
        torch.onnx.export(wrapper, (ids,), str(out), input_names=["input_ids"],
                          output_names=["logits"], opset_version=17, dynamo=False)
        how = "legacy exporter"

    print(f"plan: {plan}\nwrote {out} ({out.stat().st_size / 1e6:.1f} MB) via {how}")
    try:
        import onnx

        m = onnx.load(str(out), load_external_data=False)
        print(f"nodes: {len(m.graph.node)}, initializers: {len(m.graph.initializer)}")
    except ImportError:
        print("install `onnx` to print node/initializer counts")


if __name__ == "__main__":
    main()
