# turns meta's stem fission checkpoints (facebook/stem-fission) into one gguf per model for /ace/separate
import argparse
import math
from pathlib import Path

import gguf
import numpy as np
import torch

MODELS = {
    "small": {
        "name": "Stem Fission v1 Small",
        "encoder": "stem-fission-v1-Small-encoder-da2aaa09.pt",
        "separators": [("stem-fission-v1-Small-separator-967e9642.pt", ["drums", "bass", "other", "vocals"])],
        "residual": "",
        "strides": [1, 2, 4, 8, 8, 4, 2, 1],
        "loudest": False,
        "extend": True,
        "overlap": 2,
    },
    "large": {
        "name": "Stem Fission v1 Large",
        "encoder": "stem-fission-v1-Large-encoder-8045edcd.pt",
        "separators": [
            ("stem-fission-v1-Large-vocals-9b7b98a7.pt", ["vocals"]),
            ("stem-fission-v1-Large-drums-d6cba0a7.pt", ["drums"]),
            ("stem-fission-v1-Large-bass-ebeedc44.pt", ["bass"]),
        ],
        "residual": "other",
        "strides": [1] * 8,
        "loudest": False,
        "extend": True,
        "overlap": 2,
    },
    "dereverb": {
        "name": "Stem Fission v1 Dereverb",
        "encoder": "stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
        "separators": [("stem-fission-dereverb-v1-Large-separator-c089cc9b.pt", ["noreverb"])],
        "residual": "reverb",
        "strides": [1] * 8,
        "loudest": True,
        "extend": False,
        "overlap": 2,
    },
}
ENCODER_HEADS = 16
QUANT = {"F16": None, "Q8_0": gguf.GGMLQuantizationType.Q8_0, "Q4_0": gguf.GGMLQuantizationType.Q4_0}


def mel_filters(bins=513, mels=128, rate=24000):
    from torchaudio.functional import melscale_fbanks

    return melscale_fbanks(bins, 0.0, rate / 2, mels, rate, "slaney", "slaney").T.contiguous().numpy()


def window(bias, floor=60.0):
    # each query only hears a small range of keys, the rest is pushed so far down that -inf is the same and can be skipped
    keep = bias.float() > bias.float().amax(-1, keepdim=True) - floor
    after, before = keep.int().cummax(-1).values, keep.flip(-1).int().cummax(-1).values.flip(-1)
    return bias.float().masked_fill((after * before) == 0, -math.inf)


def main():
    p = argparse.ArgumentParser(description="stem fission to gguf")
    p.add_argument("model", choices=MODELS)
    p.add_argument("weights", type=Path, help="folder with the .pt files")
    p.add_argument("out", type=Path)
    p.add_argument("--type", choices=QUANT, default="F16", help="precision of the encoder, the separators stay f16")
    args = p.parse_args()
    spec = MODELS[args.model]
    load = lambda f: torch.load(args.weights / f, map_location="cpu", weights_only=True, mmap=True)
    enc = load(spec["encoder"])
    seps = [(load(f), stems) for f, stems in spec["separators"]]

    w = gguf.GGUFWriter(str(args.out), "stem-fission")
    w.add_name(spec["name"])
    w.add_string("general.license", "mit")
    w.add_string("sf.attribution", "Meta (https://github.com/facebookresearch/stem-fission), encoder derived from PupuM2D")

    def f32(name, x):
        w.add_tensor(name, np.ascontiguousarray(x.float().numpy()))

    def f16(name, x):
        w.add_tensor(name, np.ascontiguousarray(x.float().numpy().astype(np.float16)))

    def big(name, x):
        kind = QUANT[args.type]
        if kind is None:
            return f16(name, x)
        w.add_tensor(name, gguf.quants.quantize(np.ascontiguousarray(x.float().numpy()), kind), raw_dtype=kind)

    dim = enc["patch_norm.weight"].shape[0]
    depth = 1 + max(int(k.split(".")[1]) for k in enc if k.startswith("blocks."))
    w.add_uint32("sf.enc.dim", dim)
    w.add_uint32("sf.enc.depth", depth)
    w.add_uint32("sf.enc.heads", ENCODER_HEADS)
    w.add_bool("sf.enc.loudest", spec["loudest"])
    w.add_tensor("enc.mel", np.ascontiguousarray(mel_filters().astype(np.float32)))
    f16("enc.patch", enc["patch_embedding.weight"].reshape(dim, -1))
    f32("enc.patch_b", enc["patch_embedding.bias"])
    for src, dst in (("patch_norm", "enc.patch_norm"), ("norm", "enc.norm")):
        f32(dst, enc[f"{src}.weight"])
        f32(f"{dst}_b", enc[f"{src}.bias"])
    parts = (("attention_norm", "an", f32), ("qkv", "qkv", big), ("attention_out", "out", big), ("feed_forward_norm", "fn", f32), ("feed_forward_in", "up", big), ("feed_forward_out", "down", big))
    for i in range(depth):
        for src, dst, put in parts:
            put(f"enc.{i}.{dst}", enc[f"blocks.{i}.{src}.weight"])
            f32(f"enc.{i}.{dst}_b", enc[f"blocks.{i}.{src}.bias"])

    first = seps[0][0]
    heads = first["layers.0.time.attention.gate.weight"].shape[0]
    q = first["encoder.attention.queries"].shape
    layers = len(spec["strides"])
    passes = first["pass_embedding"].shape[0] if "pass_embedding" in first else 0
    conv = first.get("layers.0.time.conv.conv.weight")
    w.add_array("sf.stems", [s for _, stems in seps for s in stems])
    w.add_string("sf.residual", spec["residual"])
    w.add_uint32("sf.separators", len(seps))
    w.add_uint32("sf.dim", first["layers.0.time.norm.weight"].shape[0])
    w.add_uint32("sf.heads", heads)
    w.add_uint32("sf.bands", q[1])
    w.add_uint32("sf.spectral_dim", q[0] * q[2])
    w.add_uint32("sf.spectral_heads", q[0])
    w.add_uint32("sf.passes", passes)
    w.add_uint32("sf.conv_kernel", 0 if conv is None else conv.shape[-1])
    w.add_array("sf.strides", spec["strides"])
    w.add_bool("sf.extend_edges", spec["extend"])
    w.add_uint32("sf.num_overlap", spec["overlap"])

    for n, (s, _) in enumerate(seps):
        used = set()

        def take(name):
            used.add(name)
            return s[name]

        def linear(src, dst, bias=True):
            f16(dst, take(f"{src}.weight"))
            if bias:
                f32(f"{dst}_b", take(f"{src}.bias"))

        def depthwise(src, dst):
            f16(dst, take(f"{src}.weight").squeeze(1).T)
            f32(f"{dst}_b", take(f"{src}.bias"))

        pre = f"sep.{n}."
        if passes:
            f32(pre + "pass", take("pass_embedding"))
        for side in ("encoder", "decoder"):
            d = pre + side[:3] + "."
            linear(f"{side}.conv_in", d + "in")
            linear(f"{side}.conv_out", d + "out")
            if side == "encoder":
                f32(d + "in_norm", take("encoder.norm_in.weight"))
                f32(d + "out_norm", take("encoder.norm_out.weight"))
            a = f"{side}.attention."
            f32(d + "query", take(a + "queries"))
            f16(d + "bias", window(take(a + "bias")))
            f32(d + "norm", take(a + "norm.weight"))
            linear(a + "key_value", d + "kv", bias=False)
            linear(a + "out", d + "proj", bias=False)
            f32(d + "ff_norm", take(a + "feed_forward_norm.weight"))
            linear(a + "feed_forward_in", d + "up")
            linear(a + "feed_forward_out", d + "down")
        for i in range(layers):
            for axis in ("time", "band"):
                b, d = f"layers.{i}.{axis}.", f"{pre}{i}.{axis[0]}."
                f32(d + "an", take(b + "attention.norm.weight"))
                linear(b + "attention.qkv", d + "qkv", bias=False)
                linear(b + "attention.gate", d + "gate")
                linear(b + "attention.out", d + "out", bias=False)
                if b + "attention.value_gain" in s:
                    f32(d + "gain", take(b + "attention.value_gain").flatten())
                if b + "attention.bias" in s:
                    f16(d + "bias", take(b + "attention.bias"))
                if b + "conv.conv.weight" in s:
                    f32(d + "cn1", take(b + "conv.norm_in.weight"))
                    linear(b + "conv.proj_in", d + "cp1")
                    depthwise(b + "conv.conv", d + "dw")
                    f32(d + "cn2", take(b + "conv.norm_out.weight"))
                    linear(b + "conv.proj_out", d + "cp2")
                f32(d + "fn", take(b + "feed_forward.0.weight"))
                linear(b + "feed_forward.1", d + "up")
                linear(b + "feed_forward.3", d + "down")
                f32(d + "norm", take(b + "norm.weight"))
        # ne is layers, adapters, channels so one batched mul_mat mixes the encoder layers for every adapter
        f32(pre + "mix", torch.stack([take(f"adapters.{i}.layer_weight") for i in range(layers + 1)], 0).permute(2, 0, 1))
        for i in range(layers + 1):
            a, d = f"adapters.{i}.", f"{pre}ad.{i}."
            f32(d + "mix_b", take(a + "layer_bias"))
            linear(a + "proj_in", d + "in")
            linear(a + "proj_out", d + "out")
            depthwise(a + "conv", d + "dw")
        for i in range(int(math.log2(max(spec["strides"])))):
            depthwise(f"downsample.{i}.conv", f"{pre}down.{i}.dw")
            linear(f"downsample.{i}.proj", f"{pre}down.{i}.proj")
            f32(f"{pre}down.{i}.norm", take(f"downsample.{i}.norm.weight"))
            linear(f"upsample.{i}.proj", f"{pre}up.{i}.proj")
        if left := set(s) - used:
            p.error(f"tensors left over: {sorted(left)[:5]}")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}, {args.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
