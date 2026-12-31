# turns the effect encoders (AFx-Rep, Fx-Encoder++) into the ggufs the studio engine loads
import argparse
from pathlib import Path

import gguf
import numpy as np
import torch

KINDS = {
    "afx-rep": {
        "prefix": "encoder.",
        "rate": 48000,
        "hop": 1024,
        "sides": 1,
        "by": "AFx-Rep by Christian Steinmetz and others (ST-ITO), Apache-2.0",
    },
    "fx-encoder-pp": {
        "prefix": "fx_encoder.",
        "rate": 44100,
        "hop": 512,
        "sides": 0,
        "by": "Fx-Encoder++ by Sony, CC BY-NC 4.0, non commercial",
    },
}


def main():
    p = argparse.ArgumentParser(description="effect encoder checkpoint to gguf")
    p.add_argument("kind", choices=KINDS)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    kind = KINDS[args.kind]
    file = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = {k.removeprefix("module."): v for k, v in file.get("state_dict", file).items()}

    def get(name):
        full = kind["prefix"] + name
        if full not in state:
            p.error(f"{args.checkpoint} has no {full}, is it really {args.kind}?")
        return state[full].float().numpy()

    mel = get("logmel_extractor.melW")
    w = gguf.GGUFWriter(str(args.out), "runo-fx-encoder")
    w.add_string("fx.name", args.kind)
    w.add_string("fx.attribution", kind["by"])
    w.add_uint32("fx.rate", kind["rate"])
    w.add_uint32("fx.fft", 2 * (mel.shape[0] - 1))
    w.add_uint32("fx.hop", kind["hop"])
    w.add_uint32("fx.mels", mel.shape[1])
    w.add_uint32("fx.mid_side", kind["sides"])

    def plain(name, v):
        w.add_tensor(name, np.ascontiguousarray(v, np.float32))

    # the first row of the stft kernel is the bare window, its cosine is 1
    plain("window", get("spectrogram_extractor.stft.conv_real.weight")[0, 0])
    plain("mel", mel.T)
    for b in range(1, 7):
        for c in (1, 2):
            at = f"conv_block{b}"
            gain = get(f"{at}.bn{c}.weight") / np.sqrt(get(f"{at}.bn{c}.running_var") + 1e-5)
            kernel = get(f"{at}.conv{c}.weight") * gain[:, None, None, None]
            w.add_tensor(f"block.{b - 1}.{c - 1}.weight", np.ascontiguousarray(kernel, np.float16))
            plain(f"block.{b - 1}.{c - 1}.bias", get(f"{at}.bn{c}.bias") - get(f"{at}.bn{c}.running_mean") * gain)

    def linear(name, weight, bias):
        plain(f"{name}.weight", weight)
        plain(f"{name}.bias", bias)

    if kind["sides"]:
        linear("mid", get("fc_mid.weight"), get("fc_mid.bias"))
        linear("side", get("fc_side.weight"), get("fc_side.bias"))
    else:
        linear("pool", get("fc_1.weight"), get("fc_1.bias"))
        head = [state[k].float().numpy() for k in ("fx_encoder_projection.0.weight", "fx_encoder_projection.0.bias", "fx_encoder_projection.2.weight", "fx_encoder_projection.2.bias")]
        linear("head.0", head[0], head[1])
        linear("head.1", head[2], head[3])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}, {args.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
