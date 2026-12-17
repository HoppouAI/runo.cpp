# runo.cpp

Every engine Runo uses, in one C++ server. ACE-Step 1.5, YuE2 with the SheetSage2 transcriber and the audio tokenizers, and ACE Music v1 Flash all load into one process on one port, on one ggml build. No Python at runtime and no stack of separate servers to install.

## What is in here

- `src/engines/ace` is [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp) with our changes: text to music, the composer LM, repaint and covers, the VAE, understand and align, and BS-RoFormer stem separation
- `src/engines/yue2` is [YuE2-3B.cpp](https://github.com/HoppouAI/YuE2-3B.cpp): YuE2 songs, the SheetSage2 and SheetSage2-Refined transcriber, the YuE2 VAE and the audio tokenizers
- `src/engines/flash` is [ACE-Flash.cpp](https://github.com/HoppouAI/ACE-Flash.cpp): the looped Flash LM on llama.cpp, the DiT, the audio decoder, the spec encoder and the Flash audio tokenizer
- `src/server` is the front server that puts them all on one port, plus the lyrics aligner that places each lyric line on a song
- `third_party/llama.cpp` is llama.cpp at ed2153e with the Flash loop patch, our Volta fixes and the reference hide hook already applied, plus the changes from our ggml fork moved on top (the Volta flash attention kernel, the Volta q8 matvec, ssm_conv kernel sizes 7 and 31, tiled conv1d im2col and col2im on CUDA, the fused snake on the CPU)

The engine code is kept as close to the old repos as possible. ACE is built inside `namespace ace` through small wrapper files in `src/engines/ace/wrap`, so its names never meet the Flash copies of the same headers.

## Build

Needs CMake, Ninja and a C++17 compiler. CUDA 12.x if you want Volta cards like the V100, CUDA 13 dropped them. The Vulkan SDK for Vulkan.

```sh
cmake -S . -B build -G Ninja -DGGML_CUDA=ON
cmake --build build --target runo-server
```

`-DGGML_VULKAN=ON` for Vulkan, both can be on at once. On Windows `scripts\build-cuda.cmd` and `scripts\build-vulkan.cmd` set up the compiler first. Pass `70` as the archs for a V100 only build, it saves a lot of compile time.

## Run

```sh
runo-server --port 8085 --backend auto \
  --ace-models models/ace --ace-adapters models/adapters \
  --yue2-models models/yue2 \
  --flash-models models/flash --flash-loras models/flash-loras
```

Any option that starts with an engine name goes to that engine the way its old server took it, so `--yue2-kv-type q8_0` is the old `--kv-type q8_0` and `--flash-loop-depth 3` is the old `--loop-depth 3`. An engine starts when you give it models.

- `--backend auto|cuda|vulkan|metal|cpu` picks the device family for every engine
- `--<engine>-gpu <n>` puts one engine on the n-th card, for example YuE2 on a V100 and ACE on a 3060 in the same box
- `--<engine>-device <name>` names the device outright (CUDA1, Vulkan0, CPU)

## API

The old engine APIs are unchanged under a prefix: `/ace/synth`, `/ace/job`, `/yue2/transcribe`, `/flash/encode` and so on. On top of that:

- `GET /health`
- `GET /engines` lists every engine with its state, device and options, plus the devices and their free memory
- `POST /engines/<name>/start`, `/stop` and `/restart`, with an optional json body `{"args": [...]}` to change the engine's options, so one engine can restart without touching the others
- `GET /logs` streams the log of the whole server, `/<engine>/logs` works too
- `POST /lyrics/align` takes a song as raw f32 mono 16 kHz pcm plus its lyric lines and returns where each line starts and ends. Point it at the model with `--lyrics-model <gguf>` or `POST /lyrics/model`, `scripts/convert_lyrics_ctc.py` makes the gguf

While an engine loads, its routes answer 503 with the state, so a client can poll `/<engine>/health` the way it waited for the old servers to come up.

## Credits

runo.cpp only exists because of these projects:

- [ggml](https://github.com/ggml-org/ggml) and [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and the ggml authors (MIT)
- [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp) by ServeurpersoCom and its contributors (MIT), the base of the ACE engine, the job API every engine here speaks, the mp3 encoder and the fused snake and col2im ops
- [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) by ACE Studio and StepFun, the model the ACE engine runs
- [ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) by TimeDomain (Apache-2.0), the Flash DiT, decoder and LM sampler code and the llama.cpp loop patch
- [YuE2](https://huggingface.co/m-a-p/YuE2-3B) and [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) by the [Multimodal Art Projection](https://huggingface.co/m-a-p) team, and the original [SheetSage](https://github.com/chrisdonahue/sheetsage) by Chris Donahue
- [SheetSage2-Refined](https://huggingface.co/anime-song/SheetSage2-Refined) by anime-song (MIT code)
- [Yue2-WannabeTokenizer](https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer) by ManyOtherFunctions, the audio to YuE2 token head
- [ACE-Music-V1-Flash-utils](https://huggingface.co/romananderson/ACE-Music-V1-Flash-utils) by romananderson (Apache-2.0), the AceSpecEncoderV2 that turns real audio into Flash latents
- [ACE-Music-v1-Flash-MS2-Latent-Encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder) by mcnameface (Apache-2.0 code, weights under the ACE Music v1 Flash Community License), the MS2 encoder Flash prefers over AceSpecEncoderV2
- [ACE-Music-v1-Flash-hissyfilter](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter) by mcnameface (Apache-2.0 code, weights under the ACE Music v1 Flash Community License), the optional hiss filter on finished Flash songs
- [w2v-bert-2.0-music-lyrics-ctc](https://huggingface.co/mrfakename/w2v-bert-2.0-music-lyrics-ctc) by mrfakename (MIT), fine-tuned from [w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0) by Meta, the lyrics aligner
- [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) by Phil Wang and the UVR and MSST communities for the separation checkpoints
- [DeFormer](https://huggingface.co/facebook/DeFormer) by Or Tal and Yossi Adi at Meta (CC BY-NC 4.0), the 12 stem splitter, `scripts/convert_deformer.py` turns its checkpoints into GGUF
- [cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json), [yyjson](https://github.com/ibireme/yyjson), [minimp3](https://github.com/lieff/minimp3) and [dr_libs](https://github.com/mackron/dr_libs)

## License

The code is MIT, except the Flash engine and the parts taken from ACE-Music-V1-Flash, which stay Apache-2.0, see `NOTICE` and `licenses/`. Model weights keep their own licenses. ACE Music v1 Flash is under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved: anything you put in front of other people has to show "ACE Music" linked to https://acemusic.ai, and a hosted service whose main purpose is music generation needs a separate license from them. YuE2, SheetSage2, the YuE2 fine tunes and DeFormer are non commercial (CC BY-NC 4.0 or similar). Read each license before you ship anything.
