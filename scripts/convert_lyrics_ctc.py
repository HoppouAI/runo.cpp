# turns mrfakename/w2v-bert-2.0-music-lyrics-ctc (safetensors + vocab.json) into the lyrics aligner gguf runo-server loads
import argparse
import json
from pathlib import Path

import gguf
import numpy as np


def safetensors(path):
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(length))
    data = np.memmap(path, mode="r", offset=8 + length)
    kinds = {"F32": np.float32, "F16": np.float16}

    def get(name):
        info = header[name]
        start, end = info["data_offsets"]
        return np.frombuffer(data[start:end], kinds[info["dtype"]]).reshape(info["shape"]).astype(np.float32)

    return header, get


def mel_bank(bins=257, mels=80, low=20.0, high=8000.0, rate=16000):
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    points = np.linspace(mel(low), mel(high), mels + 2)
    fft = mel(rate / ((bins - 1) * 2) * np.arange(bins))
    diff = np.diff(points)
    slopes = points[None, :] - fft[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    return np.maximum(0.0, np.minimum(down, up)).T.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description="w2v-bert lyrics ctc to gguf")
    p.add_argument("model_dir", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cfg = json.loads((args.model_dir / "config.json").read_text())
    header, get = safetensors(args.model_dir / "model.safetensors")
    _, aux = safetensors(args.model_dir / "aux_heads.safetensors")
    vocab = json.loads((args.model_dir / "vocab.json").read_text(encoding="utf8"))
    tokens = [""] * len(vocab)
    for text, idx in vocab.items():
        tokens[idx] = text

    w = gguf.GGUFWriter(str(args.out), "w2v-bert-ctc")
    w.add_uint32("lyrics.layers", cfg["num_hidden_layers"])
    w.add_uint32("lyrics.hidden", cfg["hidden_size"])
    w.add_uint32("lyrics.heads", cfg["num_attention_heads"])
    w.add_uint32("lyrics.kernel", cfg["conv_depthwise_kernel_size"])
    w.add_uint32("lyrics.left_positions", cfg["left_max_position_embeddings"])
    w.add_uint32("lyrics.right_positions", cfg["right_max_position_embeddings"])
    w.add_float32("lyrics.eps", cfg["layer_norm_eps"])
    w.add_uint32("lyrics.blank", 0)
    w.add_uint32("lyrics.separator", vocab["|"])
    w.add_array("lyrics.vocab", tokens)
    w.add_string("lyrics.attribution", "w2v-bert-2.0-music-lyrics-ctc by mrfakename (MIT), from facebook/w2v-bert-2.0")

    def half(name, value):
        w.add_tensor(name, np.ascontiguousarray(value.astype(np.float16)))

    def full(name, value):
        w.add_tensor(name, np.ascontiguousarray(value.astype(np.float32)))

    full("fbank.mel", mel_bank())
    full("fbank.window", np.power(np.hanning(400), 0.85))
    pre = "wav2vec2_bert."
    full("proj.norm.weight", get(pre + "feature_projection.layer_norm.weight"))
    full("proj.norm.bias", get(pre + "feature_projection.layer_norm.bias"))
    half("proj.weight", get(pre + "feature_projection.projection.weight"))
    full("proj.bias", get(pre + "feature_projection.projection.bias"))
    for i in range(cfg["num_hidden_layers"]):
        s = f"{pre}encoder.layers.{i}."
        d = f"layer.{i}."
        for norm in ("ffn1_layer_norm", "self_attn_layer_norm", "ffn2_layer_norm", "final_layer_norm"):
            short = norm.replace("_layer_norm", "").replace("self_attn", "attn")
            full(d + short + ".norm.weight", get(s + norm + ".weight"))
            full(d + short + ".norm.bias", get(s + norm + ".bias"))
        for ffn in ("ffn1", "ffn2"):
            half(d + ffn + ".up.weight", get(s + ffn + ".intermediate_dense.weight"))
            full(d + ffn + ".up.bias", get(s + ffn + ".intermediate_dense.bias"))
            half(d + ffn + ".down.weight", get(s + ffn + ".output_dense.weight"))
            full(d + ffn + ".down.bias", get(s + ffn + ".output_dense.bias"))
        for x in ("q", "k", "v", "out"):
            half(d + f"attn.{x}.weight", get(s + f"self_attn.linear_{x}.weight"))
            full(d + f"attn.{x}.bias", get(s + f"self_attn.linear_{x}.bias"))
        full(d + "attn.distance", get(s + "self_attn.distance_embedding.weight"))
        full(d + "conv.norm.weight", get(s + "conv_module.layer_norm.weight"))
        full(d + "conv.norm.bias", get(s + "conv_module.layer_norm.bias"))
        pw1 = get(s + "conv_module.pointwise_conv1.weight")[:, :, 0]
        half_n = pw1.shape[0] // 2
        half(d + "conv.value.weight", pw1[:half_n])
        half(d + "conv.gate.weight", pw1[half_n:])
        full(d + "conv.depthwise", get(s + "conv_module.depthwise_conv.weight")[:, 0, :])
        full(d + "conv.dw_norm.weight", get(s + "conv_module.depthwise_layer_norm.weight"))
        full(d + "conv.dw_norm.bias", get(s + "conv_module.depthwise_layer_norm.bias"))
        half(d + "conv.out.weight", get(s + "conv_module.pointwise_conv2.weight")[:, :, 0])
    half("head.weight", get("lm_head.weight"))
    full("head.bias", get("lm_head.bias"))
    for name in ("vad", "f0"):
        full(f"aux.{name}.weight", aux(f"{name}.weight"))
        full(f"aux.{name}.bias", aux(f"{name}.bias"))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
