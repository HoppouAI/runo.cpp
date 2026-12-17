# turns mcnameface's hissyfilter safetensors (the ChanNorm release) into the hissyfilter.gguf flash loads
import argparse
import json
from pathlib import Path

import gguf
import numpy as np


def main():
    p = argparse.ArgumentParser(description="hissyfilter to gguf")
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with open(args.weights, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(length))
    data = np.memmap(args.weights, mode="r", offset=8 + length)

    def get(name):
        info = header[name]
        start, end = info["data_offsets"]
        return np.frombuffer(data[start:end], np.float32).reshape(info["shape"])

    if "blocks.0.norm.norm.weight" not in header:
        p.error("only the ChanNorm hissyfilter release is supported")
    blocks = 1 + max(int(n.split(".")[1]) for n in header if n.startswith("blocks."))
    w = gguf.GGUFWriter(str(args.out), "hissyfilter")
    w.add_uint32("hissy.channels", int(get("inp.weight").shape[0]))
    w.add_uint32("hissy.blocks", blocks)
    w.add_string("hissy.attribution", "ACE Music (https://acemusic.ai), Hissyfilter by mcnameface")
    # tiny model, all f32 so it matches the reference closely
    for name in ("inp", "out"):
        w.add_tensor(f"{name}.weight", np.ascontiguousarray(get(f"{name}.weight")))
        w.add_tensor(f"{name}.bias", np.ascontiguousarray(get(f"{name}.bias")))
    for i in range(blocks):
        for src, dst in ((f"blocks.{i}.norm.norm", f"block.{i}.norm"), (f"blocks.{i}.conv", f"block.{i}.conv"), (f"blocks.{i}.mix", f"block.{i}.mix")):
            w.add_tensor(f"{dst}.weight", np.ascontiguousarray(get(f"{src}.weight")))
            w.add_tensor(f"{dst}.bias", np.ascontiguousarray(get(f"{src}.bias")))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
