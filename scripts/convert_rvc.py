"""makes rvc-contentvec.gguf, the content encoder most rvc voices were trained with"""
import argparse
import json
from pathlib import Path

import gguf
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("folder", type=Path, help="the contentvec folder with config.json and pytorch_model.bin")
ap.add_argument("out", type=Path)
args = ap.parse_args()

cfg = json.loads((args.folder / "config.json").read_text())
if cfg.get("do_stable_layer_norm") or cfg["feat_extract_norm"] != "group":
    raise SystemExit("only the base hubert layout is supported")
sd = {k: v.float().numpy() for k, v in torch.load(args.folder / "pytorch_model.bin", map_location="cpu", weights_only=True).items()}
w = gguf.GGUFWriter(str(args.out), "rvc-content")
w.add_uint32("content.layers", cfg["num_hidden_layers"])
w.add_uint32("content.hidden", cfg["hidden_size"])
w.add_uint32("content.heads", cfg["num_attention_heads"])
w.add_uint32("content.pos_groups", cfg["num_conv_pos_embedding_groups"])
w.add_array("content.kernels", [int(x) for x in cfg["conv_kernel"]])
w.add_array("content.strides", [int(x) for x in cfg["conv_stride"]])
w.add_string("rvc.attribution", "ContentVec by Kaizhi Qian and others (MIT)")


def add(name, x, half=False):
    w.add_tensor(name, np.ascontiguousarray(x, np.float16 if half else np.float32))


for i in range(len(cfg["conv_kernel"])):
    add(f"content.conv.{i}.weight", sd[f"feature_extractor.conv_layers.{i}.conv.weight"])
add("content.conv_norm.weight", sd["feature_extractor.conv_layers.0.layer_norm.weight"])
add("content.conv_norm.bias", sd["feature_extractor.conv_layers.0.layer_norm.bias"])
pos = "encoder.pos_conv_embed.conv."
g = sd.get(pos + "weight_g", sd.get(pos + "parametrizations.weight.original0"))
v = sd.get(pos + "weight_v", sd.get(pos + "parametrizations.weight.original1"))
add("content.pos.weight", g * v / np.sqrt((v**2).sum((0, 1), keepdims=True)))
add("content.pos.bias", sd[pos + "bias"])
pairs = [("feature_projection.layer_norm", "feat_norm"), ("feature_projection.projection", "proj"), ("encoder.layer_norm", "norm"), ("final_proj", "final")]
names = [("attention.q_proj", "q"), ("attention.k_proj", "k"), ("attention.v_proj", "v"), ("attention.out_proj", "o"), ("layer_norm", "attn_norm"),
         ("feed_forward.intermediate_dense", "up"), ("feed_forward.output_dense", "down"), ("final_layer_norm", "ffn_norm")]
for i in range(cfg["num_hidden_layers"]):
    pairs += [(f"encoder.layers.{i}.{a}", f"layer.{i}.{b}") for a, b in names]
for a, b in pairs:
    add(f"content.{b}.weight", sd[a + ".weight"], sd[a + ".weight"].ndim == 2)
    add(f"content.{b}.bias", sd[a + ".bias"])
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(args.out, f"{args.out.stat().st_size / 1e6:.0f} MB")
