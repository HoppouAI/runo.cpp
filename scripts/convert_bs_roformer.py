# turns a bs-roformer checkpoint made for msst, with its yaml, into a gguf for /ace/separate
import argparse
from pathlib import Path

import gguf
import numpy as np
import torch
import yaml

yaml.SafeLoader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))

BLOCK = {
    "0.0.norm.gamma": ("attn_norm", False),
    "0.0.to_qkv.weight": ("qkv", True),
    "0.0.to_gates.weight": ("gate", False),
    "0.0.to_gates.bias": ("gate_b", False),
    "0.0.to_out.0.weight": ("out", True),
    "0.1.net.0.gamma": ("ff_norm", False),
    "0.1.net.1.weight": ("ff_up", True),
    "0.1.net.1.bias": ("ff_up_b", False),
    "0.1.net.4.weight": ("ff_down", True),
    "0.1.net.4.bias": ("ff_down_b", False),
}


def main():
    p = argparse.ArgumentParser(description="msst bs-roformer to gguf")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--stems", nargs="+", required=True, help="what the model makes")
    p.add_argument("--rest", default="", help="name of what is left when it makes one stem")
    p.add_argument("--license", default="")
    p.add_argument("--by", default="")
    args = p.parse_args()
    config = yaml.safe_load(args.config.read_text())
    model, audio = config["model"], config["audio"]
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state.get("state", state))
    bands, depth = list(model["freqs_per_bands"]), model["depth"]
    if model["num_stems"] != len(args.stems) or model.get("linear_transformer_depth") or not model["stereo"]:
        p.error("this layout is not supported")

    w = gguf.GGUFWriter(str(args.out), "bs-roformer")
    w.add_name(args.name)
    if args.license:
        w.add_string("general.license", args.license)
    if args.by:
        w.add_string("bsr.attribution", args.by)
    hidden = state["mask_estimators.0.to_freqs.0.0.0.weight"].shape[0]
    hop = model["stft_hop_length"]
    numbers = {
        "dim": model["dim"],
        "depth": depth,
        "heads": model["heads"],
        "dim_head": model["dim_head"],
        "channels": 2,
        "mlp_hidden": hidden,
        "n_fft": model["stft_n_fft"],
        "win": model["stft_win_length"],
        "hop": hop,
        "sample_rate": audio["sample_rate"],
        "chunk_frames": audio["chunk_size"] // hop + 1,
        "num_overlap": config["inference"]["num_overlap"],
        "chunk_size": audio["chunk_size"],
    }
    for key, value in numbers.items():
        w.add_uint32("bsr." + key, value)
    w.add_array("bsr.bands", bands)
    w.add_array("bsr.stems", args.stems)
    if args.rest:
        w.add_string("bsr.secondary", args.rest)
    used = set()

    def get(name):
        used.add(name)
        return state[name].float().numpy()

    def add(name, x, big):
        w.add_tensor(name, np.ascontiguousarray(x).astype(np.float16 if big else np.float32))

    for i in range(depth):
        for j, axis in enumerate("tf"):
            for source, (name, big) in BLOCK.items():
                add(f"blk.{i}.{axis}.{name}", get(f"layers.{i}.{j}.layers.{source}"), big)
    add("final_norm", get("final_norm.gamma"), False)

    # bands of one size sit next to each other and run as one batch
    groups = []
    for i, size in enumerate(bands):
        if groups and bands[groups[-1][0]] == size:
            groups[-1].append(i)
        else:
            groups.append([i])
    w.add_uint32("bsr.n_groups", len(groups))
    for g, members in enumerate(groups):
        stack = lambda pattern: np.stack([get(pattern.format(b)) for b in members])
        add(f"bs.{g}.gamma", stack("band_split.to_features.{}.0.gamma"), False)
        add(f"bs.{g}.w", stack("band_split.to_features.{}.1.weight"), True)
        add(f"bs.{g}.b", stack("band_split.to_features.{}.1.bias"), False)
        for s in range(len(args.stems)):
            at = f"mask_estimators.{s}.to_freqs."
            add(f"me.{s}.{g}.w1", stack(at + "{}.0.0.weight"), True)
            add(f"me.{s}.{g}.b1", stack(at + "{}.0.0.bias"), False)
            add(f"me.{s}.{g}.w2", stack(at + "{}.0.2.weight"), True)
            add(f"me.{s}.{g}.b2", stack(at + "{}.0.2.bias"), False)

    left = [k for k in state if k not in used and not k.endswith("rotary_embed.freqs")]
    if left:
        p.error(f"the checkpoint has parts this engine does not run: {left[:4]}")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{args.out} {args.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
