# turns hsvc voices (.pth) and the models every voice shares (spin v2, hspe and rmvpe) into the ggufs runo-server loads
import argparse
import json
from pathlib import Path

import gguf
import numpy as np
import torch


def writer(path, arch):
    w = gguf.GGUFWriter(str(path), arch)

    def half(name, value):
        w.add_tensor(name, np.ascontiguousarray(np.asarray(value).astype(np.float16)))

    def full(name, value):
        w.add_tensor(name, np.ascontiguousarray(np.asarray(value).astype(np.float32)))

    return w, half, full


def close(w, path):
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {path} ({Path(path).stat().st_size / 1048576:.1f} MB)")


def mel_frequencies(count, top):
    step, knee, log_step = 200.0 / 3, 1000.0, np.log(6.4) / 27.0
    hz_mel = lambda f: f / step if f < knee else knee / step + np.log(f / knee) / log_step
    mels = np.linspace(0.0, hz_mel(top), count)
    return np.where(mels >= knee / step, knee * np.exp(log_step * (mels - knee / step)), mels * step)


def erb_basis(bands, n_fft, win, rate):
    bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, rate / 2, bins)
    centers = mel_frequencies(bands, rate / 2)
    centers[0], centers[-1] = 0.0, rate / 2
    basis = np.stack([np.interp(freqs, centers, np.eye(bands)[b]) for b in range(bands)])
    basis /= np.maximum(basis.sum(0, keepdims=True), 1e-8)
    cep = np.fft.irfft(basis, n=n_fft, axis=-1)
    fold = np.zeros(n_fft)
    fold[0] = fold[n_fft // 2] = 1.0
    fold[1 : n_fft // 2] = 2.0
    quef = np.arange(n_fft)
    lifter = np.where(quef < win // 2, 0.5 * (1.0 + np.cos(np.pi * quef / (win // 2))), 0.0)
    return basis, np.fft.rfft(cep * fold * lifter, axis=-1).imag


def convert_voice(src, dst, name):
    pkg = torch.load(src, map_location="cpu", weights_only=True)
    if pkg.get("architecture") != "hsvc":
        raise SystemExit(f"{src} is not an hsvc voice")
    cfg = pkg["config"]
    if cfg["sample_rate"] != 48000 or not cfg.get("spec_2d_causal_norm") or cfg.get("use_spec_res"):
        raise SystemExit("only the 48 kHz v5 layout is supported")
    sd = {k: v.float().numpy() for k, v in pkg["weight"].items()}
    speakers = sorted((pkg.get("speaker_map") or {}).items(), key=lambda kv: kv[1]) or [("voice", 0)]
    w, half, full = writer(dst, "hsvc-voice")
    w.add_string("hsvc.name", name or pkg.get("model_name") or Path(src).stem)
    w.add_array("hsvc.speakers", [str(s) for s, _ in speakers])
    w.add_uint32("hsvc.hidden", cfg["hidden_dim"])
    w.add_uint32("hsvc.enc_layers", cfg["n_enc_layers"])
    w.add_uint32("hsvc.dec_layers", cfg["n_dec_1d_layers"])
    w.add_uint32("hsvc.spec_layers", cfg["n_spec_2d_layers"])
    w.add_float32("hsvc.silence_thresh", cfg["silence_thresh_db"])
    w.add_float32("hsvc.silence_slope", cfg["silence_slope_db"])
    w.add_float32("hsvc.top_hz", cfg["nyquist_ratio"] * 24000.0)
    w.add_uint32("hsvc.epoch", int(pkg.get("epoch") or 0))
    w.add_uint32("hsvc.step", int(pkg.get("step") or 0))
    ids = [i for _, i in speakers]
    full("timbre_bank.global_emb", sd.pop("timbre_bank.global_emb.weight")[ids])
    full("timbre_bank.proto_values", sd.pop("timbre_bank.proto_values.weight")[ids])
    full("timbre_bank.proto_keys", sd.pop("timbre_bank.proto_keys"))
    for key, value in sd.items():
        if key.endswith(".gamma"):
            full(key, value.reshape(-1))
        elif key.endswith(".dw.weight") or key == "src_to_2d.weight":
            # the c++ side keeps frequency on the first axis
            full(key, value.transpose(0, 1, 3, 2))
        elif key.endswith(".dwconv.weight"):
            full(key, value[:, :, None, :])
        elif key.endswith(".bias") or value.ndim == 1:
            full(key, value)
        else:
            half(key, value.reshape(value.shape[0], -1))
    basis, phase = erb_basis(cfg["n_erb_bands"], cfg["n_fft_dec"], cfg["win_dec"], 48000)
    full("w_erb", basis.T)
    full("w_minphase", phase.T)
    hz = mel_frequencies(cfg["erb_2d_bins"], 24000.0)
    full("freq_coords", np.stack([hz / 24000.0 * 2 - 1, np.log1p(hz / 200.0) / np.log1p(120.0) * 2 - 1]))
    index = pkg.get("feature_index")
    if index:
        bank = index["vectors_int8"].float() * index["scales"].float() if "vectors_int8" in index else index["vectors_fp16"].float()
        half("index.bank", bank.numpy())
        half("index.unit", torch.nn.functional.normalize(bank, dim=-1).numpy())
    close(w, dst)


def convert_shared(spin, hspe, dst):
    import onnx
    from onnx import numpy_helper

    cfg = json.loads((spin / "config.json").read_text())
    if cfg["do_stable_layer_norm"] or cfg["feat_extract_norm"] != "group":
        raise SystemExit("only the base hubert layout is supported")
    sd = {k: v.float().numpy() for k, v in torch.load(spin / "pytorch_model.bin", map_location="cpu", weights_only=True).items()}
    w, half, full = writer(dst, "hsvc-shared")
    w.add_uint32("content.layers", cfg["num_hidden_layers"])
    w.add_uint32("content.hidden", cfg["hidden_size"])
    w.add_uint32("content.heads", cfg["num_attention_heads"])
    w.add_uint32("content.pos_groups", cfg["num_conv_pos_embedding_groups"])
    w.add_array("content.kernels", [int(x) for x in cfg["conv_kernel"]])
    w.add_array("content.strides", [int(x) for x in cfg["conv_stride"]])
    w.add_string("hsvc.attribution", "SpIn v2 content encoder and HSPE v1.1 pitch model, converted from the HSVC release")
    for i in range(len(cfg["conv_kernel"])):
        full(f"content.conv.{i}.weight", sd[f"feature_extractor.conv_layers.{i}.conv.weight"])
    full("content.conv_norm.weight", sd["feature_extractor.conv_layers.0.layer_norm.weight"])
    full("content.conv_norm.bias", sd["feature_extractor.conv_layers.0.layer_norm.bias"])
    pos = "encoder.pos_conv_embed.conv."
    g = sd.get(pos + "weight_g", sd.get(pos + "parametrizations.weight.original0"))
    v = sd.get(pos + "weight_v", sd.get(pos + "parametrizations.weight.original1"))
    full("content.pos.weight", g * v / np.sqrt((v**2).sum((0, 1), keepdims=True)))
    full("content.pos.bias", sd[pos + "bias"])
    pairs = [("feature_projection.layer_norm", "content.feat_norm"), ("feature_projection.projection", "content.proj"), ("encoder.layer_norm", "content.norm")]
    names = [("attention.q_proj", "q"), ("attention.k_proj", "k"), ("attention.v_proj", "v"), ("attention.out_proj", "o"), ("layer_norm", "attn_norm"),
             ("feed_forward.intermediate_dense", "up"), ("feed_forward.output_dense", "down"), ("final_layer_norm", "ffn_norm")]
    for i in range(cfg["num_hidden_layers"]):
        pairs += [(f"encoder.layers.{i}.{a}", f"content.layer.{i}.{b}") for a, b in names]
    for a, b in pairs:
        weight = sd[a + ".weight"]
        (half if weight.ndim == 2 else full)(b + ".weight", weight)
        full(b + ".bias", sd[a + ".bias"])

    model = onnx.load(str(hspe))
    init = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    skip = ("stfts.", "onnx::", "bigru.bn.")
    for key, value in init.items():
        if not key.startswith(skip):
            full("pitch." + key, value)
    # these lost their names in the export, the node that reads each one says what it is
    users = {name: node for node in model.graph.node for name in node.input}
    find = lambda op, scope: [n for n in model.graph.node if n.op_type == op and scope in n.name]
    for i in range(3):
        first = [n for n in find("Mul", f"/stfts.{i}/") if n.input[1] in init and "Reshape" in n.input[0]]
        full(f"pitch.window.{i}", init[first[0].input[1]].reshape(-1))
    gru = find("GRU", "bigru")[0]
    for name, key in zip(gru.input[1:4], ("w", "r", "b")):
        for d, side in enumerate(("fwd", "bwd")):
            full(f"pitch.gru.{side}.{key}", init[name][d])
    proj = next(n for n in find("MatMul", "/bigru/proj") if n.input[1] in init)
    full("pitch.bigru.proj.weight", init[proj.input[1]].T)
    norm = [init[f"bigru.bn.{k}"] for k in ("weight", "bias", "running_mean", "running_var")]
    scale = norm[0] / np.sqrt(norm[3] + 1e-5)
    full("pitch.bigru.bn.scale", scale)
    full("pitch.bigru.bn.shift", norm[1] - norm[2] * scale)
    turn = sorted((n for n in init if n.startswith("onnx::Mul") and init[n].shape == (1, init["lin2log_0"].shape[0], 1)), key=lambda n: int(n.split("_")[-1]))
    if len(turn) != 2 or not all(n in users for n in turn):
        raise SystemExit("this hspe export looks different, its phase tables were not found")
    full("pitch.turn_cos", init[turn[0]].reshape(-1))
    full("pitch.turn_sin", init[turn[1]].reshape(-1))
    close(w, dst)


def htk_basis(mels, n_fft, rate, low, high):
    bins = np.linspace(0.0, rate / 2, n_fft // 2 + 1)
    edges = 700.0 * (10.0 ** (np.linspace(2595.0 * np.log10(1 + low / 700.0), 2595.0 * np.log10(1 + high / 700.0), mels + 2) / 2595.0) - 1.0)
    up = (bins - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - bins) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0.0, np.minimum(up, down)) * (2.0 / (edges[2:] - edges[:-2]))[:, None]


def convert_rmvpe(src, dst):
    sd = {k: v.float().numpy() for k, v in torch.load(src, map_location="cpu", weights_only=True).items()}
    w, half, full = writer(dst, "hsvc-rmvpe")
    w.add_string("general.license", "mit")
    w.add_string("hsvc.attribution", "RMVPE pitch model, github.com/Dream-High/RMVPE, weights from lj1995/VoiceConversionWebUI")
    full("mel", htk_basis(128, 1024, 16000, 30.0, 8000.0))
    for d, side in (("", "fwd"), ("_reverse", "bwd")):
        gru = lambda k: sd.pop(f"fc.0.gru.{k}_l0{d}")
        ih, hh = gru("bias_ih"), gru("bias_hh")
        n = len(ih) // 3
        half(f"gru.{side}.w", gru("weight_ih"))
        full(f"gru.{side}.r", gru("weight_hh"))
        full(f"gru.{side}.b", np.concatenate([ih[: 2 * n] + hh[: 2 * n], ih[2 * n :], hh[2 * n :]]))
    half("out.weight", sd.pop("fc.1.weight"))
    full("out.bias", sd.pop("fc.1.bias"))
    for key in [k for k in sd if k.endswith(".running_var")]:
        p = key[: -len(".running_var")]
        scale = sd.pop(p + ".weight") / np.sqrt(sd.pop(key) + 1e-5)
        full(p + ".scale", scale)
        full(p + ".shift", sd.pop(p + ".bias") - sd.pop(p + ".running_mean") * scale)
        sd.pop(p + ".num_batches_tracked", None)
    for key, value in sd.items():
        (half if value.ndim == 4 else full)(key, value)
    close(w, dst)


def main():
    p = argparse.ArgumentParser(description="hsvc voices and their shared models to gguf")
    sub = p.add_subparsers(dest="kind", required=True)
    v = sub.add_parser("voice")
    v.add_argument("src", type=Path)
    v.add_argument("dst", type=Path)
    v.add_argument("--name")
    s = sub.add_parser("shared")
    s.add_argument("spin", type=Path)
    s.add_argument("hspe", type=Path)
    s.add_argument("dst", type=Path)
    r = sub.add_parser("rmvpe")
    r.add_argument("src", type=Path)
    r.add_argument("dst", type=Path)
    a = p.parse_args()
    if a.kind == "voice":
        convert_voice(a.src, a.dst, a.name)
    elif a.kind == "rmvpe":
        convert_rmvpe(a.src, a.dst)
    else:
        convert_shared(a.spin, a.hspe, a.dst)


if __name__ == "__main__":
    main()
