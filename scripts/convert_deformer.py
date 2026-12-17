# turns a facebook/DeFormer release checkpoint (deformer_s.pt, deformer_m.pt, ...) into a gguf runo-server can load
import argparse
import json
from pathlib import Path

import gguf
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description="deformer to gguf")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--f32", action="store_true", help="keep every tensor f32")
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if int(state.get("format_version", 0)) != 1:
        p.error(f"unknown checkpoint format {state.get('format_version')}")
    cfg = state["config"]
    w = gguf.GGUFWriter(str(args.out), "deformer")
    w.add_string("deformer.config", json.dumps(cfg))
    w.add_array("deformer.sources", list(cfg["sources"]))
    w.add_uint32("deformer.sample_rate", int(cfg["sample_rate"]))
    w.add_uint32("deformer.segment_samples", int(cfg["segment_samples"]))
    w.add_string("deformer.license", "CC-BY-NC-4.0")
    w.add_string("deformer.attribution", "DeFormer by Or Tal and Yossi Adi, Meta (https://huggingface.co/facebook/DeFormer), converted to gguf for runo.cpp")
    count = 0
    for name, t in state["model"].items():
        a = t.float().numpy()
        # norms, biases and the small slot params stay f32, matmul and conv weights go f16
        if not args.f32 and a.ndim >= 2 and a.size >= 4096 and "affine" not in name and "embed" not in name:
            a = a.astype(np.float16)
        w.add_tensor(name, np.ascontiguousarray(a))
        count += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}, {count} tensors")


if __name__ == "__main__":
    main()
