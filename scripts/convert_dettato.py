# packs the four dettato models (notes, note repair, instruments, drums) into the one gguf the studio engine loads
import argparse
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import load_file

FOLDERS = {"t": "dettato", "e": "dettato-evidence", "g": "dettato-grouper", "d": "dettato-drums"}


class Model:
    def __init__(self, folder):
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.state = {k: v for k, v in load_file(folder / "model.safetensors").items()}
        self.used = set()

    def get(self, name):
        self.used.add(name)
        return self.state[name].astype(np.float32)

    def has(self, name):
        return name in self.state

    def left(self):
        return [k for k in self.state if k not in self.used and not k.endswith(("num_batches_tracked", ".idx"))]


# a name from the right family is half right
FAMILIES = {
    "keys": "piano electric_piano harpsichord clavinet harp celesta",
    "mallets": "celesta glockenspiel music_box vibraphone marimba xylophone tubular_bells dulcimer kalimba tinkle_bell steel_drums",
    "plucked": "harp dulcimer acoustic_guitar electric_guitar sitar banjo shamisen koto",
    "organ": "organ church_organ reed_organ accordion harmonica",
    "reeds": "harmonica soprano_sax alto_sax tenor_sax baritone_sax oboe english_horn bassoon clarinet bagpipe shanai",
    "bass": "double_bass electric_bass synth_bass",
    "strings": "double_bass violin viola cello string_ensemble synth_strings",
    "synth": "synth_bass synth_strings synth_voice synth_brass orchestra_hit synth_lead synth_pad synth_fx synth_drum",
    "voice": "voice synth_voice",
    "brass": "trumpet trombone tuba french_horn brass_section synth_brass",
    "flutes": "piccolo flute recorder pan_flute blown_bottle shakuhachi whistle ocarina",
    "percussion": "timpani agogo woodblock taiko melodic_tom synth_drum reverse_cymbal",
    "sfx": "sound_effect",
}


# triangles on a log frequency axis that each add up to 1, 3 to a semitone
def log_bank(count, n_fft, first):
    freqs = np.linspace(0, 8000, n_fft // 2 + 1)
    out = np.zeros((count, len(freqs)), np.float32)
    for i, mid in enumerate(first * 2.0 ** (np.arange(count) / 36.0)):
        width = max(mid * 2 ** (1 / 36) - mid * 2 ** (-1 / 36), 2.0 * 16000 / n_fft)
        lo, hi = mid - width / 2, mid + width / 2
        v = np.maximum(0.0, np.minimum((freqs - lo) / max(mid - lo, 1e-9), (hi - freqs) / max(hi - mid, 1e-9)))
        if v.sum() > 0:
            out[i] = v / v.sum()
    return out


# the narrow bands of the drum model, below two fft bins a band reads between the two next to it
def fine_bank(count=120, n_fft=6144, first=36.708):
    freqs = np.arange(n_fft // 2 + 1) * 16000 / n_fft
    mids = first * 2.0 ** (np.arange(-1, count + 1) / 24)
    out = np.zeros((count, len(freqs)), np.float32)
    for k in range(count):
        lo, mid, hi = mids[k : k + 3]
        v = np.maximum(0.0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
        if v.sum() < 1.0:
            at = mid * n_fft / 16000
            v = np.zeros_like(v)
            v[int(at)], v[int(at) + 1] = 1 - (at - int(at)), at - int(at)
        out[k] = v / v.sum()
    return out


def mel_bank(rate, n_fft, count, lowest, highest):
    mel = np.linspace(*(2595.0 * np.log10(1.0 + np.array([lowest, highest]) / 700.0)), count + 2)
    at = 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    freqs = np.linspace(0, rate / 2, n_fft // 2 + 1)
    out = np.zeros((count, len(freqs)), np.float32)
    for i in range(count):
        out[i] = np.maximum(0.0, np.minimum((freqs - at[i]) / max(at[i + 1] - at[i], 1e-9), (at[i + 2] - freqs) / max(at[i + 2] - at[i + 1], 1e-9)))
    return out * (2.0 / (at[2:] - at[:-2]))[:, None].astype(np.float32)


def norm(m, name):
    gain = m.get(f"{name}.weight") / np.sqrt(m.get(f"{name}.running_var") + 1e-5)
    return gain, m.get(f"{name}.bias") - m.get(f"{name}.running_mean") * gain


def main():
    p = argparse.ArgumentParser(description="dettato safetensors to gguf")
    p.add_argument("models", type=Path, help="folder with dettato, dettato-evidence, dettato-grouper and dettato-drums in it")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    t, e, g, d = (Model(args.models / f) for f in FOLDERS.values())
    w = gguf.GGUFWriter(str(args.out), "runo-dettato")
    w.add_string("general.name", "Dettato")
    w.add_string("dt.attribution", "Dettato by KobiMusic, Apache-2.0")

    def plain(name, v):
        w.add_tensor(name, np.ascontiguousarray(v, np.float32))

    def half(name, v):
        w.add_tensor(name, np.ascontiguousarray(v, np.float16))

    def linear(m, src, dst, gain=None, bias=True):
        gain = np.ones(1, np.float32) if gain is None else gain
        half(f"{dst}.w", m.get(f"{src}.weight").reshape(m.state[f"{src}.weight"].shape[:2]) * gain[:, None])
        if bias:
            plain(f"{dst}.b", m.get(f"{src}.bias") * gain)

    def layer_norm(m, src, dst):
        plain(f"{dst}.w", m.get(f"{src}.weight"))
        plain(f"{dst}.b", m.get(f"{src}.bias"))

    # a conv with the batch norm that follows it, or none
    def conv(m, src, dst, after=None, depthwise=False, turn=False):
        k, b = m.get(f"{src}.weight"), m.get(f"{src}.bias")
        k = k.swapaxes(2, 3) if turn else k
        if after:
            gain, shift = norm(m, after)
            k, b = k * gain.reshape(-1, *[1] * (k.ndim - 1)), b * gain + shift
        (plain if depthwise else half)(f"{dst}.w", k)
        plain(f"{dst}.b", b)

    # gates are ordered reset, update, new, and the reset gate also scales the recurrent bias of the last one
    def gru(m, src, dst, layer=0):
        ways = ["", "_reverse"]
        size = m.state[f"{src}.weight_hh_l{layer}"].shape[1]
        b = [m.get(f"{src}.bias_ih_l{layer}{r}") for r in ways]
        h = [m.get(f"{src}.bias_hh_l{layer}{r}") for r in ways]
        for i in range(2):
            b[i][: 2 * size] += h[i][: 2 * size]
        half(f"{dst}.w", np.concatenate([m.get(f"{src}.weight_ih_l{layer}{r}") for r in ways]))
        plain(f"{dst}.b", np.concatenate(b))
        half(f"{dst}.r", np.stack([m.get(f"{src}.weight_hh_l{layer}{r}") for r in ways]))
        plain(f"{dst}.rb", np.stack([v[2 * size :] for v in h]))

    # the lane blocks of the transcriber have batch norms, the ones of the grouper layer norms
    def lane_block(m, src, dst, mix, batch):
        conv(m, f"{src}.dw_t", f"{dst}.dw", depthwise=True)
        plain(f"{dst}.taps", m.get(f"{src}.{mix}.taps"))
        k, b = m.get(f"{src}.pw1.weight")[:, :, 0, 0], m.get(f"{src}.pw1.bias")
        if batch:
            gain, shift = norm(m, f"{src}.norm")
            k, b = k * gain[None], b + k @ shift
        else:
            plain(f"{dst}.ln.w", m.get(f"{src}.norm.w"))
            plain(f"{dst}.ln.b", m.get(f"{src}.norm.b"))
        half(f"{dst}.up.w", k)
        plain(f"{dst}.up.b", b)
        linear(m, f"{src}.pw2", f"{dst}.out", m.get(f"{src}.gamma"))

    # transcriber
    c = t.config["model"]
    gain, shift = norm(t, "stem.inorm")
    plain("t.in.scale", gain[:, None, None])
    plain("t.in.shift", shift[:, None, None])
    conv(t, "stem.c1", "t.stem.0", "stem.n1", turn=True)
    conv(t, "stem.c2", "t.stem.1", "stem.n2", turn=True)
    conv(t, "stem.down", "t.stem.2", "stem.n3", turn=True)
    shifts = [round(36 * float(np.log2(h))) for h in c["harmonics"]]
    plain("bank.long", log_bank(288 + max(shifts) - min(shifts), c["n_fft"], 27.5 * 2 ** (min(shifts) / 36)))
    plain("bank.short", log_bank(288, c["extra_nffts"][0], 27.5))
    w.add_array("dt.shifts", [s - min(shifts) for s in shifts])
    w.add_uint32("dt.below", -min(shifts))
    conv(t, "down", "t.down", depthwise=True)
    kinds, at = [], 0
    for i in range(1, c["depth"] + 1):
        lane_block(t, f"layers.{at}", f"t.{at}", "pmix", True)
        w.add_uint32(f"dt.t.{at}.dilation", c["dilations"][(i - 1) % len(c["dilations"])])
        kinds.append("lane")
        at += 1
        if i in c["attn_at"]:
            for axis in c["attn_axes"]:
                layer_norm(t, f"layers.{at}.ln", f"t.{at}.ln")
                linear(t, f"layers.{at}.qkv", f"t.{at}.qkv")
                linear(t, f"layers.{at}.out", f"t.{at}.out", t.get(f"layers.{at}.gamma"))
                if axis == "pitch":
                    plain(f"t.{at}.rel", t.get(f"layers.{at}.rel_bias"))
                kinds.append(axis)
                at += 1
        if i in c["gru_at"]:
            layer_norm(t, f"layers.{at}.ln", f"t.{at}.ln")
            gru(t, f"layers.{at}.gru", f"t.{at}.gru")
            linear(t, f"layers.{at}.out", f"t.{at}.out")
            kinds.append("gru")
            at += 1
    w.add_array("dt.t.layers", kinds)
    gain, shift = norm(t, "up_norm")
    plain("t.up.scale", gain)
    plain("t.up.shift", shift)
    for i in range(c.get("refine", 2)):
        lane_block(t, f"refine.{i}", f"t.refine.{i}", "pmix", True)
    linear(t, "head", "t.head")
    w.add_uint32("dt.t.heads", c["attn_heads"])
    w.add_array("dt.offsets", c["pmix"])
    for k, v in t.config["thresholds"].items():
        w.add_float32(f"dt.t.{k}", float(v))

    # note repair
    for name in ("inst", "pitch", "vel"):
        plain(f"e.{name}", e.get(f"emb.{name}.weight"))
    for src, dst in (("emb.cont.0", "e.near.0"), ("emb.cont.2", "e.near.1"), ("emb.evm.0", "e.heard.0"), ("emb.evm.2", "e.heard.1"), ("keep", "e.keep"), ("don", "e.onset"), ("dur", "e.length")):
        linear(e, src, dst)
    linear(e, "ins.0", "e.new.0")
    linear(e, "ins.1", "e.new.1")
    plain("e.norm_in", e.get("emb.norm.w"))
    plain("e.norm_out", e.get("bb.norm.w"))
    for i in range(e.config["model"]["layers"]):
        plain(f"e.{i}.n1", e.get(f"bb.blocks.{i}.n1.w"))
        plain(f"e.{i}.n2", e.get(f"bb.blocks.{i}.n2.w"))
        for src, dst in (("att.o", "out"), ("ff.w1", "up"), ("ff.w2", "down")):
            linear(e, f"bb.blocks.{i}.{src}", f"e.{i}.{dst}", bias=False)
        # the angles turn neighbours, sorted into halves both note models can share one way of turning
        size, heads = e.config["model"]["d"], e.config["model"]["heads"]
        head = size // heads
        order = [*range(0, 28, 2), *range(1, 28, 2), *range(28, head)]
        order = np.array([h * head + k for h in range(heads) for k in order])
        half(f"e.{i}.q.w", e.get(f"bb.blocks.{i}.att.q.weight")[order])
        half(f"e.{i}.kv.w", e.get(f"bb.blocks.{i}.att.kv.weight")[np.concatenate([order, np.arange(size, 2 * size)])])
    w.add_uint32("dt.e.layers", e.config["model"]["layers"])
    w.add_uint32("dt.e.heads", e.config["model"]["heads"])
    w.add_float32("dt.e.keep", e.config["keep_th"])
    w.add_float32("dt.e.insert", e.config["insert_th"])

    # instruments
    c = g.config["model"]
    plain("g.comb", np.log1p(np.exp(g.get("hd.prior"))))
    for src, dst in (("hd.enc.0", "g.comb.0"), ("hd.enc.2", "g.comb.1"), ("prof.net.0", "g.prof.0"), ("prof.net.2", "g.prof.1"), ("lanes.read", "g.read"), ("s15_net.0", "g.inner.0"), ("s15_net.2", "g.inner.1"),
                     ("feat.0", "g.note.0"), ("feat.2", "g.note.1"), ("heads.inst", "g.inst"), ("heads.emb", "g.emb"), ("lanes.occ", "g.occ")):
        linear(g, src, dst)
    g.get("heads.keep.weight"), g.get("heads.keep.bias")
    conv(g, "lanes.stem", "g.stem")
    plain("g.pitch", g.get("pitch_emb.weight"))
    for src, dst in (("s15_ln", "g.inner.ln"), ("ln_in", "g.ln_in"), ("ln_out", "g.ln_out")):
        layer_norm(g, src, dst)
    for i in range(c["lane_depth"]):
        lane_block(g, f"lanes.blocks.{i}", f"g.lane.{i}", "pm", False)
        w.add_uint32(f"dt.g.lane.{i}.dilation", (1, 2, 4, 8)[i % 4])
        if g.has(f"lanes.attn.{i}.ln.weight"):
            layer_norm(g, f"lanes.attn.{i}.ln", f"g.lane.{i}.attn.ln")
            linear(g, f"lanes.attn.{i}.qkv", f"g.lane.{i}.attn.qkv")
            linear(g, f"lanes.attn.{i}.out", f"g.lane.{i}.attn.out", g.get(f"lanes.attn.{i}.gamma"))
            plain(f"g.lane.{i}.attn.rel", g.get(f"lanes.attn.{i}.rel_bias"))
    for i in range(c["depth"]):
        layer_norm(g, f"blocks.{i}.ln1", f"g.{i}.ln1")
        layer_norm(g, f"blocks.{i}.ln2", f"g.{i}.ln2")
        for src, dst in (("qkv", "qkv"), ("o", "out"), ("ff.0", "up"), ("ff.2", "down")):
            linear(g, f"blocks.{i}.{src}", f"g.{i}.{dst}")
    for i in range(3):
        plain(f"g.track.{i}.w", g.get(f"heads.th.{2 * i}.weight"))
        plain(f"g.track.{i}.b", g.get(f"heads.th.{2 * i}.bias"))
    for k, v in {"layers": c["depth"], "heads": c["heads"], "lanes": c["n_lanes"], "lane_layers": c["lane_depth"], "lane_heads": 4, "step": c["lane_ts"]}.items():
        w.add_uint32(f"dt.g.{k}", v)
    w.add_array("dt.instruments", g.config["instruments"])
    w.add_array("dt.programs", g.config["programs"])
    w.add_array("dt.families", [" ".join(f for f, names in FAMILIES.items() if name in names.split()) for name in g.config["instruments"]])
    w.add_uint32("dt.g.max_notes", g.config["max_notes"])
    for k in ("tau", "tau2", "lam", "min_notes", "refine", "alpha", "absorb", "absorb_frac"):
        w.add_float32(f"dt.g.{k}", float(g.config["decode"][k]))

    # drums
    def drum_net(src, dst):
        at, n = 0, 0
        for tok in d.config["drum_kit"]["stem"].split(","):
            if tok[0] == "c":
                conv(d, f"{src}.stem.net.{at}", f"{dst}.stem.{n}", f"{src}.stem.net.{at + 1}")
                at += 3
            elif tok[0] == "r":
                conv(d, f"{src}.stem.net.{at}.dw", f"{dst}.stem.{n}.dw", f"{src}.stem.net.{at}.bn1", depthwise=True)
                conv(d, f"{src}.stem.net.{at}.pw1", f"{dst}.stem.{n}.pw", f"{src}.stem.net.{at}.bn2")
                at += 1
            else:
                at += 1
            n += 1
        gru(d, f"{src}.collapse.rnn", f"{dst}.bands")
        linear(d, f"{src}.collapse.proj", f"{dst}.bands.out")
        k, b = d.get(f"{src}.temporal.0.dw.weight"), d.get(f"{src}.temporal.0.dw.bias")
        gain, shift = norm(d, f"{src}.temporal.0.bn")
        plain(f"{dst}.time.dw.w", (k * gain[:, None, None])[:, :, :, None])
        plain(f"{dst}.time.dw.b", b * gain + shift)
        linear(d, f"{src}.temporal.0.pw", f"{dst}.time.pw")
        layer_norm(d, f"{src}.temporal.1.norm", f"{dst}.gru.ln")
        gru(d, f"{src}.temporal.1.rnn", f"{dst}.gru")
        linear(d, f"{src}.temporal.1.out", f"{dst}.gru.out")
        layer_norm(d, f"{src}.temporal.2.n", f"{dst}.attn.ln")
        linear(d, f"{src}.temporal.2.qkv", f"{dst}.attn.qkv")
        linear(d, f"{src}.temporal.2.o", f"{dst}.attn.out")
        linear(d, f"{src}.on.rest", f"{dst}.rest")
        for i in range(len(d.config["drum_kit"]["towers"])):
            gru(d, f"{src}.on.towers.{i}", f"{dst}.tower.{i}")
            linear(d, f"{src}.on.heads.{i}", f"{dst}.tower.{i}.out")
        a, b = (d.get(f"{src}.vel.{i}.weight") for i in (0, 1))
        half(f"{dst}.vel.w", b @ a)
        plain(f"{dst}.vel.b", b @ d.get(f"{src}.vel.0.bias") + d.get(f"{src}.vel.1.bias"))

    plain("bank.drums.low", mel_bank(16000, 512, 128, 20.0, 7800.0))
    plain("bank.drums.high", mel_bank(44100, 1411, 32, 7800.0, 20000.0))
    plain("bank.drums.fine", fine_bank())
    drum_net("drum_kit", "d.kit")
    for i in range(d.config["orchestral"]["n_models"]):
        src, dst = f"orchestral.{i}", f"d.orch.{i}"
        drum_net(f"{src}.base", f"{dst}.base")
        for k in (1, 2, 3):
            conv(d, f"{src}.cq.c{k}", f"{dst}.cq.{k - 1}")
            layer_norm(d, f"{src}.cq.n{k}", f"{dst}.cq.{k - 1}.norm")
        for a, b in (("cq.proj", "cq.out"), ("inp", "in"), ("qkv", "qkv"), ("ao", "attn"), ("delta", "delta"), ("timp", "timpani"), ("gate.0", "gate.0"), ("gate.2", "gate.1")):
            linear(d, f"{src}.{a}", f"{dst}.{b}")
        for k in range(d.config["orchestral"]["adapter"]["layers"]):
            gru(d, f"{src}.rnn", f"{dst}.gru.{k}", k)
        layer_norm(d, f"{src}.ln", f"{dst}.ln")
    w.add_string("dt.d.stem", d.config["drum_kit"]["stem"])
    w.add_uint32("dt.d.models", d.config["orchestral"]["n_models"])
    w.add_uint32("dt.d.heads", d.config["orchestral"]["adapter"]["heads"])
    w.add_uint32("dt.d.song_heads", 2)
    first = d.config["keys"][0]
    for i, tower in enumerate(d.config["drum_kit"]["towers"]):
        w.add_array(f"dt.d.tower.{i}", [k - first for k in tower])
    w.add_uint32("dt.d.towers", len(d.config["drum_kit"]["towers"]))
    for k, v in d.config["thresholds"].items():
        w.add_float32(f"dt.d.{k}", float(v))

    for m, name in ((t, "transcriber"), (e, "evidence"), (g, "grouper"), (d, "drums")):
        if m.left():
            p.error(f"the {name} has tensors nobody asked for: {m.left()[:8]}")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}, {args.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
