"""Export a standalone STAR inference checkpoint for the latest expansion."""
import argparse
import inspect
import torch

KEY = "quantize.embedding.weight"
SIZE = 1024
PREFIXES = ("encoder.", "decoder.", "quant_conv.", "post_quant_conv.", "quantize.")


def read_weights(path):
    opts = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location="cpu", **opts)


def export(state, style, base_size=SIZE):
    weight = state.get(KEY)
    if not style or base_size <= 0 or weight is None or weight.ndim != 2:
        raise ValueError("Expected a style and a complete STAR checkpoint with a 2D codebook")
    extra = len(weight) - base_size
    if extra < SIZE or extra % SIZE:
        raise ValueError("Expected a base codebook plus one or more complete 1024-row expansions")
    result = {k: v for k, v in state.items() if k.startswith(PREFIXES)}
    result[KEY] = weight[-SIZE:].detach().clone()
    return dict(format="star-latest-v1", style=style, start=len(weight)-SIZE, state_dict=result)


def install(model, bundle, style):
    if bundle.get("format") != "star-latest-v1" or bundle.get("style") != style:
        raise ValueError("Use a matching style_export.py output for the requested style")
    state = bundle["state_dict"]
    if state[KEY].shape != (SIZE, model.quantize.embedding.embedding_dim):
        raise ValueError("Unexpected style codebook shape")
    expected = {k for k in model.state_dict() if k.startswith(PREFIXES)}
    if expected != set(state):
        raise ValueError("Incompatible inference weights or LoRA configuration: " +
                         str(sorted(expected.symmetric_difference(state))[:8]))
    model.load_state_dict(state, strict=False)
    print("STAR style", style, "source rows", bundle["start"], "to", bundle["start"]+SIZE-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("style")
    parser.add_argument("output")
    parser.add_argument("--base-size", type=int, default=SIZE)
    args = parser.parse_args()
    obj = read_weights(args.checkpoint)
    bundle = export(obj.get("state_dict", obj), args.style, args.base_size)
    with open(args.output, "xb") as stream:
        torch.save(bundle, stream)
