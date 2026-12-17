# turns mcnameface's MS2 latent encoder safetensors into the encoder-ms2.gguf flash loads
import argparse
import json
from pathlib import Path

import gguf
import numpy as np


def open_safetensors(path):
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(length))
    data = np.memmap(path, mode="r", offset=8 + length)

    def get(name):
        info = header[name]
        if info["dtype"] != "F32":
            raise SystemExit(f"{name}: expected F32, got {info['dtype']}")
        start, end = info["data_offsets"]
        return np.frombuffer(data[start:end], np.float32).reshape(info["shape"])

    return get, [n for n in header if n != "__metadata__"]


def main():
    p = argparse.ArgumentParser(description="MS2 latent encoder to gguf")
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    get, names = open_safetensors(args.weights)
    if "bass_patch.0.weight" not in names or "subspace" not in names:
        p.error("not an MS2 latent encoder file")
    seq = 1 + max(int(n.split(".")[1]) for n in names if n.startswith("seq."))

    w = gguf.GGUFWriter(str(args.out), "ms2-latent-encoder")
    w.add_uint32("ms2.latent_dim", int(get("head.1.weight").shape[0]))
    w.add_uint32("ms2.dim", int(get("head.0.weight").shape[0]))
    w.add_uint32("ms2.subspace", int(get("subspace").shape[1]))
    w.add_uint32("ms2.seq_layers", seq)
    w.add_string("ms2.attribution", "ACE Music (https://acemusic.ai), MS2 latent encoder by mcnameface")

    def half(name, v):
        w.add_tensor(name, np.ascontiguousarray(v, np.float16))

    def plain(name, v):
        w.add_tensor(name, np.ascontiguousarray(v, np.float32))

    def affine(src, dst):
        plain(f"{dst}.weight", get(f"{src}.weight"))
        plain(f"{dst}.bias", get(f"{src}.bias"))

    def linear(src, dst):
        half(f"{dst}.weight", get(f"{src}.weight"))
        plain(f"{dst}.bias", get(f"{src}.bias"))

    for stack in ("joint", "fuse"):
        for i in range(2):
            s = f"{stack}.{i}"
            linear(f"{s}.down", f"{s}.down")
            affine(f"{s}.local.0", f"{s}.norm1")
            linear(f"{s}.local.2", f"{s}.conv1")
            affine(f"{s}.local.3", f"{s}.norm2")
            linear(f"{s}.local.5", f"{s}.conv2")
    affine("proj.0", "proj.norm")
    linear("proj.1", "proj.linear")
    linear("low", "low")
    affine("wide.0", "wide.norm")
    linear("wide.1", "wide.linear")
    for stack in ("seq", "seq2"):
        for i in range(seq):
            s = f"{stack}.{i}"
            affine(f"{s}.pre", f"{s}.pre")
            linear(f"{s}.expand", f"{s}.expand")
            # depthwise taps as rows so each tap is one contiguous view
            plain(f"{s}.conv.weight", get(f"{s}.conv.weight")[:, 0, :].T)
            plain(f"{s}.conv.bias", get(f"{s}.conv.bias"))
            linear(f"{s}.out", f"{s}.out")
    affine("head.0", "head.norm")
    linear("head.1", "head.linear")
    plain("mean", get("mean"))
    plain("std", get("std"))
    plain("subspace", get("subspace"))
    for i, src in enumerate(("bass_patch.0", "bass_patch.2", "bass_patch.4")):
        k = get(f"{src}.weight")
        # tap major so the conv is one matmul over the shifted inputs stacked tap by tap
        half(f"patch.{i}.weight", k.transpose(0, 2, 1).reshape(k.shape[0], -1))
        plain(f"patch.{i}.bias", get(f"{src}.bias"))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
