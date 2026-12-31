# turns uvr's 4 band vr 5.1 checkpoints (UVR-De-Echo-Normal.pth and friends) into a gguf for /ace/separate
import argparse
from pathlib import Path

import gguf
import numpy as np
import torch
from scipy.signal import firwin

BINS = 672
PRE_FILTER = (668, 672)
# rate, hop, fft, crop start and stop, highpass start and stop, lowpass start and stop, from uvr's 4band_v3.json
BANDS = [
    (7350, 80, 640, 0, 85, -1, -1, 25, 53),
    (7350, 80, 320, 4, 87, 25, 12, 31, 62),
    (14700, 160, 512, 17, 216, 48, 24, 139, 210),
    (44100, 480, 960, 78, 383, 130, 86, -1, -1),
]
KEYS = ("sr", "hl", "n_fft", "crop_start", "crop_stop", "hpf_start", "hpf_stop", "lpf_start", "lpf_stop")


def taps(source, target):
    # the filter scipy's resample_poly makes
    step = max(source, target) // min(source, target)
    h = firwin(20 * step + 1, 1.0 / step, window=("kaiser", 5.0))
    return (h * max(1, target // source)).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description="uvr vr network to gguf")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--stems", nargs=2, default=["no_echo", "echo"], help="what it keeps and what it takes off")
    p.add_argument("--by", default="FoxJoy, from Ultimate Vocal Remover")
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

    w = gguf.GGUFWriter(str(args.out), "vr_cascaded")
    w.add_name(args.name)
    w.add_string("vr.attribution", args.by)
    w.add_array("stems.sources", args.stems)
    w.add_int32("vr.bins", BINS)
    w.add_int32("vr.pre_filter_start", PRE_FILTER[0])
    w.add_int32("vr.pre_filter_stop", PRE_FILTER[1])
    w.add_int32("vr.band_count", len(BANDS))
    for i, band in enumerate(BANDS):
        for key, value in zip(KEYS, band):
            w.add_int32(f"vr.band.{i}.{key}", value)

    def add(name, x, kind=np.float32):
        w.add_tensor(name, np.ascontiguousarray(x.numpy() if torch.is_tensor(x) else x).astype(kind))

    # every batch norm is folded into the layer in front of it
    def fold(name, weight, norm, bias=None):
        mean, var = state[norm + ".running_mean"].double(), state[norm + ".running_var"].double()
        scale = state[norm + ".weight"].double() / torch.sqrt(var + 1e-5)
        full = weight.double() * scale.view(-1, *[1] * (weight.dim() - 1))
        shift = state[norm + ".bias"].double() + scale * ((bias.double() if bias is not None else 0) - mean)
        conv = weight.dim() == 4
        add(name + ".weight", full.float(), np.float16 if conv else np.float32)
        add(name + ".bias", shift.float().view(-1, 1, 1) if conv else shift.float())

    for key, x in state.items():
        if key.endswith(".conv.0.weight"):
            base = key.removesuffix(".0.weight")
            fold(base, x, base + ".1")
        elif key.endswith(".dense.0.weight"):
            base = key.removesuffix(".0.weight")
            fold(base, x, base + ".1", state[base + ".0.bias"])
        elif ".lstm." in key:
            add(key, x)
    add("out.weight", state["out.weight"], np.float16)
    for source, target in ((44100, 14700), (14700, 7350), (7350, 14700), (14700, 44100)):
        add(f"resample.{source}.{target}", taps(source, target))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{args.out} {args.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
