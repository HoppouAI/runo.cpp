<div align="center">

# runo.cpp

**Every music model [Runo](https://github.com/HoppouAI/Runo) uses, in one C++ server.**

![License](https://img.shields.io/badge/license-AGPL--3.0-blue) ![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-12%20%7C%2013-76B900?logo=nvidia&logoColor=white) ![Vulkan](https://img.shields.io/badge/Vulkan-AMD%20%7C%20Intel%20%7C%20NVIDIA-AC162C?logo=vulkan&logoColor=white) ![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey) ![Built on ggml](https://img.shields.io/badge/built%20on-ggml%20%2B%20llama.cpp-orange)

</div>

ACE Music v1 Flash, ACE-Step 1.5 and YuE2 all load into one process, on one port, on one ggml build. No Python at runtime, no stack of separate servers to keep alive, and the engines share your graphics card instead of fighting over it.

This is the engine behind [Runo](https://github.com/HoppouAI/Runo), our music app. [Runo's setup](https://github.com/HoppouAI/Runo#run-it) grabs a ready made build from this repo's releases, so you only need the source if you want to build it yourself, run it on a server, or talk to it from your own code.

## The engines

| Engine | What it does | Video memory |
|---|---|---|
| **ACE Music v1 Flash** | Plans the whole song, writes a score, then writes the music tokens and renders them. Covers, remix, extend, describe a song from its audio, LoRAs on the composer and on the DiT that renders the sound (`lora` and `dit_lora` in a request, both can run on the same song), an optional hiss filter. | about 9 GB at 4 bit, 10 GB at 8 bit, 12 GB at 16 bit |
| **ACE-Step 1.5** | Text to music, the composer LM, repaint and covers, understand and align, stem separation and dereverb with BS-RoFormer or Meta's Stem Fission, and echo removal with UVR's De-Echo. | 6 GB and up |
| **YuE2** | Writes a lead sheet and sings it. Comes with the SheetSage2 and SheetSage2-Refined transcribers, the YuE2 VAE and the audio tokenizers. | 8 GB for 3B, 10 GB or more for FTW 4.6B |
| **Lyrics aligner** | Places each lyric line on a finished song, so lyrics can follow along while it plays. | small, fits next to the others |
| **Transcription** | Writes down what is sung or said with Qwen3-ASR, in 30 languages. It cuts a song at quiet spots and writes all the pieces at once. | about 4 GB for 0.6B, 5 GB for 1.7B while it listens |
| **Voice conversion** | Sings a vocal again with a trained voice, HSVC and RVC (v1 and v2) both work. It keeps the melody, timing and words of the take you give it. | about 1.2 GB |
| **Studio** | Hears which effects are on a vocal, so Runo Studio can copy the effects of one vocal onto another. Also turns recordings into MIDI notes with Dettato: one instrument, drums, or a whole mix with a track per instrument. | about 1 GB while it listens, 2 to 5 GB for notes |

An engine only starts when you give it models, so you can run just the one you want.

> [!TIP]
> On a 12 GB card, have Flash render its songs through YuE2 (send `"renderer": "yue2"` to `/flash/synth`). Flash's own renderer does not fit next to its composer there, so songs only play once they are fully written. YuE2's renderer fits and streams while Flash writes.

## What the server adds

- **One port for everything.** Each engine keeps its own API under a prefix, `/flash/...`, `/ace/...`, `/yue2/...`.
- **Shared video memory.** Before an engine loads a model it asks the others to free what they are not using. Idle models unload on their own after a while, and you can preload the ones you use most at startup.
- **Pick a card per engine.** Put YuE2 on one card and ACE on another in the same box.
- **Split an engine over two cards.** The language models stay on the main card while Flash's renderer, decoder and encoders, or YuE2's decoder, SheetSage2 and audio tokenizer, go to a second one, so nothing has to take turns. [Runo](https://github.com/HoppouAI/Runo#two-graphics-cards) has this as the Second card setting.
- **Restart one engine at a time** with new options, the others keep running.
- **Flash songs through YuE2's renderer.** Flash writes the song, YuE2 makes the sound, and it still streams.
- **Live job status** over a websocket for every engine.
- **Older cards work.** Volta (V100) has its own flash attention and q8 kernels, build with CUDA 12.x for those.

## Hardware

| Backend | Cards | Notes |
|---|---|---|
| CUDA 12.x | NVIDIA Volta (V100) and newer | Use this one for Volta, CUDA 13 dropped it |
| CUDA 13 | NVIDIA Turing and newer | |
| Vulkan | AMD, Intel and NVIDIA | Works on most modern cards |
| CPU | anything | Works, but a song takes minutes instead of seconds |

## Download

The [releases](https://github.com/HoppouAI/runo.cpp/releases) have ready made builds, the same ones Runo's setup grabs.

| File | For |
|---|---|
| `runo-server-windows-vulkan.zip` | Windows 10 and 11, x64, any card |
| `runo-server-linux-vulkan.tar.gz` | Linux x64, any card |
| `runo-server-linux-cuda.tar.gz` | Linux x64 with an NVIDIA V100, RTX 20, RTX 30 or RTX 40 card and driver 525 or newer |
| `runo-server-linux-cuda-update-12.9.tar.gz` | The same without the CUDA libraries, a lot smaller. Unpack it over the Linux CUDA one you already have, or use it if you have CUDA 12.9 installed |

All of them need a CPU with AVX2, and the Linux ones need glibc 2.34 or newer (Ubuntu 22.04, Debian 12, Fedora 35 and up). The Vulkan ones need a GPU driver with Vulkan support.

The CUDA build has the CUDA libraries packed in, so there is no toolkit to install, that is also why it is so much bigger. It is compiled for the V100 (sm_70) and the RTX 30 series (sm_86), and those are the cards we run it on. The RTX 20 and 40 series run the same code but we have not tried them. It does not work on the A100, H100 or RTX 50 series, use Vulkan there or build CUDA yourself with the steps below.

## Build

You need CMake, Ninja and a C++17 compiler, plus CUDA or the Vulkan SDK for your backend.

```sh
cmake -S . -B build -G Ninja -DGGML_CUDA=ON
cmake --build build --target runo-server
```

| Option | What it does |
|---|---|
| `-DGGML_CUDA=ON` | NVIDIA build |
| `-DGGML_VULKAN=ON` | Vulkan build, can be on together with CUDA |
| `-DCMAKE_CUDA_ARCHITECTURES=70` | V100 only build, compiles a lot faster |

The server lands in `build/bin/runo-server`. On Windows, `scripts\build-cuda.cmd` and `scripts\build-vulkan.cmd` set up the compiler and build into `build-cuda` or `build-vulkan` in one go, and `scripts\build-cuda.cmd build-cuda 70` makes a V100 only build. On Linux there are `scripts/build-cuda.sh` and `scripts/build-vulkan.sh`, and `scripts/package-cuda.sh` makes the CUDA release archive.

### Nix

The repo is a flake, so on Linux Nix can do the whole build for you.

```sh
nix build .#runo-cpp        # Vulkan and CPU
nix build .#runo-cpp-cuda   # CUDA and Vulkan, x86_64 only
```

The server lands in `result/bin/runo-server`. `nix develop` drops you in a shell with CMake, Ninja and the Vulkan headers if you would rather run the build yourself.

The CUDA package builds for every card generation the toolkit supports, which takes a while. To build for just your card, override `cudaArchitectures` from your own flake:

```nix
runo-cpp.packages.x86_64-linux.runo-cpp-cuda.override { cudaArchitectures = "120a-real"; }
```

| Argument | What it does |
|---|---|
| `cudaSupport` | NVIDIA build, off by default, on in `runo-cpp-cuda` |
| `vulkanSupport` | Vulkan build, on by default |
| `cudaArchitectures` | The `CMAKE_CUDA_ARCHITECTURES` list, unset by default so every generation is built |

## Run

```sh
runo-server --port 8085 --backend auto \
  --flash-models models/flash --flash-loras models/flash-loras \
  --ace-models models/ace --ace-adapters models/adapters \
  --yue2-models models/yue2
```

Options that start with an engine name go to that engine. `--flash-loop-depth 3` reaches Flash as `--loop-depth 3`, `--yue2-kv-type q8_0` reaches YuE2 as `--kv-type q8_0`.

A Flash song can also pick its own loops with `loops` in the request, any number from 1 to 3, no restart needed. Fractions mix the last two passes, so 1.5 sits between 1 and 2 and takes as long as 2. Leave it out and the song uses `--flash-loop-depth`, which is 2.

Composer LoRAs get mixed into the weights when a song asks for one, so songs with a LoRA write as fast as songs without. Changing the LoRA or its strength takes a few seconds. 4 bit still runs them next to the weights, and `--flash-no-lora-blend` turns the mixing off.

| Option | What it does |
|---|---|
| `--host`, `--port` | Where the server listens, default `127.0.0.1:8085` |
| `--backend auto\|cuda\|vulkan\|cpu` | Device family for every engine |
| `--<engine>-models <dir>` | Starts that engine with the models in the folder |
| `--<engine>-gpu <n>` | Puts one engine on the n-th card |
| `--<engine>-device <name>` | Names the device outright, like `CUDA1`, `Vulkan0` or `CPU` |
| `--flash-helper-gpu <n>`, `--yue2-helper-gpu <n>` | Puts that engine's decoders, encoders and transcriber on the n-th card, the language models stay where they are |
| `--flash-helper-device <name>`, `--yue2-helper-device <name>` | Same, by device name |
| `--lyrics-model <gguf>` | Loads the lyrics aligner |
| `--voice-models <dir>` | Folder with `hsvc-shared.gguf`, `hsvc-rmvpe.gguf`, `rvc-contentvec.gguf` and your voices, one gguf each |
| `--voice-gpu <n>` | Puts voice conversion and the studio models on the n-th card |
| `--studio-models <dir>` | Folder with `studio-afx-rep.gguf` and `studio-fx-encoder.gguf`, one of them is enough, and `studio-dettato.gguf` for notes |
| `--flash-memory keep\|fit\|low` | Keep both Flash models in memory, take turns when they do not fit, or keep one at a time |
| `--flash-prewarm`, `--flash-idle-unload <sec>` | Load Flash at startup, unload it after it sits idle |

## API

The server routes:

| Route | What it does |
|---|---|
| `GET /health` | Is the server up |
| `GET /engines` | Every engine with its state, device and options, plus each card and its free memory |
| `POST /engines/<name>/start`, `stop`, `restart` | Control one engine, an optional `{"args": [...]}` body changes its options |
| `POST /memory/free` | Unload everything idle on every engine |
| `GET /logs`, `GET /<engine>/logs` | Stream the log of the whole server or one engine |
| `WS /jobs/ws?engine=flash&id=a,b` | Status of the given jobs about 4 times a second until they end |
| `POST /lyrics/align` | Takes raw f32 mono 16 kHz audio and the lyric lines, returns where each line starts and ends |
| `POST /words/transcribe` | Takes raw f32 mono 16 kHz audio, returns the words that are sung or said in it |
| `GET /words/status` | If a transcription is running and how far it is |
| `POST /voice/convert` | Takes raw f32 audio and a voice, returns the vocal sung by that voice as a 48 kHz wav |
| `GET /voice/status` | Every voice in the folder, and how far the current conversion is |
| `POST /voice/models` | Points it at another folder, `{"path": "..."}` |
| `POST /studio/effects/listen` | Takes equally long vocal clips, returns a vector per model that is close for clips with similar effects |
| `GET /studio/status` | Which effect models are in the folder and if they are loaded |
| `POST /studio/models`, `POST /studio/release` | Points it at another folder, and unloads the models |
| `POST /studio/notes` | Takes raw f32 audio, returns the notes that are played in it |
| `GET /studio/notes/status` | If the note models are there, and how far the current recording is |

Each engine's own routes sit under its prefix:

| Prefix | Routes |
|---|---|
| `/flash` | `synth`, `job`, `describe`, `tokenize`, `encode`, `score`, `dehiss`, `props`, `unload` |
| `/ace` | `synth`, `job`, `lm`, `understand`, `align`, `separate`, `vae`, `props` |
| `/yue2` | `synth`, `job`, `lm`, `transcribe`, `tokenize`, `vae`, `props` |

`/words/transcribe` takes an `audio` part and a `request` part like `{ "file": "qwen3-asr-1.7b-q8_0.gguf", "audio_file": "qwen3-asr-1.7b-audio-q8_0.gguf" }`, with full paths to the two files of one model. The ggufs from [ggml-org](https://huggingface.co/ggml-org) work as they are. `language` is a name like `English` and skips the guessing, `hint` is text about the recording like names it could get wrong, `piece` is how many seconds the pieces are (8 to 40, 30 when you leave it out), `keep` leaves the model loaded. The answer has the whole `text`, the `language` and the `pieces` with their times. When the model gets stuck repeating a word, that piece is cut in half and tried again.

`/yue2/transcribe` takes an `audio` part and a `request` part. When you already know the tempo of the recording, like when it was rendered from midi, add `"grid": { "bpm": 120, "beats": 4, "seconds": 64, "key": "A:minor" }` and the score uses that tempo, bar length and key instead of working them out by listening. The recording has to start on a bar. `seconds` is where the music ends, and you can leave out `seconds` and `key`.

`/voice/convert` takes a multipart body with an `audio` part and a `request` part:

```json
{ "voice": "my-voice", "rate": 48000, "channels": 2, "pitch": 0, "index": 0, "breath": 1, "seed": 0, "format": "wav", "keep": false }
```

`voice` is the file name without `.gguf`. To use a voice from somewhere else, send its full path as `file` and the path of `hsvc-shared.gguf` as `shared` instead. `pitch` is in semitones. `index` goes from 0 to 1 and pulls the pronunciation toward the takes the voice was trained on. `breath` is the level of the noise part. The melody is found with RMVPE when `hsvc-rmvpe.gguf` is next to `hsvc-shared.gguf`, and with the smaller HSPE when it is not. `pitch_model` picks one of them, `rmvpe` or `hspe`. `keep` leaves the models loaded for the next one. Give it a dry vocal on its own, not a full mix.

The voice file itself says if it is HSVC or RVC, the request is the same. RVC voices need `hsvc-rmvpe.gguf` and the content model they were trained with, which is `rvc-contentvec.gguf` for most of them and the SpIn v2 inside `hsvc-shared.gguf` for the rest. They skip `breath` and `pitch_model` and take two more settings: `protect` goes from 0 to 0.5 and keeps the index away from breaths and consonants, lower protects more. `loudness` goes from 0 to 1 and makes the volume follow your take. `index` starts at 0.75 for them. Runo makes the gguf from a `.pth` and its `.index` when you add the voice there.

`/studio/effects/listen` takes an `audio` part with raw f32 stereo audio at 48 kHz, all clips back to back, and a `request` part like `{ "clips": 6, "keep": true }`. Clips can be 1 to 30 seconds long. Every model answers with unit vectors, so the dot product of two of them says how alike the effects are, 1 is the same. Compare vectors of the same model and part only. `models` in the request points it at another folder, `keep` leaves the models loaded for the next call.

`/studio/notes` takes an `audio` part with raw f32 audio and a `request` part like `{ "mode": "mix", "rate": 44100, "channels": 2 }`. `mode` is `notes` for one instrument or voice, `drums` for a drum track, or `mix` for a whole song, which comes back sorted into one track per instrument plus drums. Every track has a `name`, its General MIDI `program`, `drums` and `notes`, and a note is `[start, end, pitch, velocity]` with the times in seconds. `cents` says how far the recording sits from A 440. `file` points it at a gguf somewhere else, `keep` leaves the models loaded. Drums need audio at 40 kHz or more in `mix`, there are no cymbals in anything lower. The velocities are ours, worked out from how loud each note is, since Dettato itself does not predict them for instruments.

Jobs work the same way everywhere: post to `synth`, get an id back, then poll `job?id=` or watch the websocket. While an engine is still loading its routes answer 503 with its state, so you can poll `/<engine>/health` until it is ready.

## Converting models

The `scripts` folder turns the original checkpoints into the gguf files the server loads:

| Script | Makes |
|---|---|
| `convert_lyrics_ctc.py` | The lyrics aligner |
| `convert_ms2_encoder.py` | The MS2 latent encoder Flash uses to hear real songs |
| `convert_hissyfilter.py` | Flash's optional hiss filter |
| `convert_stem_fission.py` | Stem Fission Small, Large and dereverb as F16, Q8 or Q4 |
| `convert_bs_roformer.py` | A BS-RoFormer checkpoint made for MSST, with its yaml, like DeEffect |
| `convert_vr.py` | UVR's 4 band VR 5.1 networks, like De-Echo Normal |
| `convert_rvc.py` | `rvc-contentvec.gguf`, the content model most RVC voices use |
| `convert_hsvc.py` | `voice` turns a trained HSVC voice (`.pth`) into a gguf, `shared` makes the one file every voice needs from SpIn v2 and HSPE, `rmvpe` makes the better pitch model from `rmvpe.pt` |
| `convert_fx_encoder.py` | `studio-afx-rep.gguf` and `studio-fx-encoder.gguf`, the models that hear effects |
| `convert_dettato.py` | `studio-dettato.gguf`, all four Dettato models in one file |

## Credits

runo.cpp only exists because of these projects:

| Project | By | License | Used for |
|---|---|---|---|
| [ggml](https://github.com/ggml-org/ggml), [llama.cpp](https://github.com/ggml-org/llama.cpp) | Georgi Gerganov and the ggml authors | MIT | Everything runs on them |
| [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp) | ServeurpersoCom and contributors | MIT | Base of the ACE engine, the job API every engine speaks, the mp3 encoder, the fused snake and col2im ops |
| [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) | ACE Studio and StepFun | see repo | The model the ACE engine runs |
| [ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) | TimeDomain | Apache-2.0 code | The Flash DiT, decoder and LM sampler code, and the llama.cpp loop patch our Flash engine is ported from |
| [YuE2](https://huggingface.co/m-a-p/YuE2-3B), [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) | [Multimodal Art Projection](https://huggingface.co/m-a-p) | Non commercial | The models our YuE2 engine runs |
| [YuE2-RS-FTW-4.6B](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B) | [Ruach Studio](https://github.com/igrbible/Ruach_Studio) (goldhub) | CC BY-NC-SA 4.0 | The bigger YuE2 fine-tune our YuE2 engine runs |
| [SheetSage](https://github.com/chrisdonahue/sheetsage) | Chris Donahue | see repo | The original transcriber |
| [SheetSage2-Refined](https://huggingface.co/anime-song/SheetSage2-Refined) | anime-song | MIT code | The default transcriber |
| [Yue2-WannabeTokenizer](https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer) | ManyOtherFunctions | see repo | Audio to YuE2 tokens |
| [ACE-Music-V1-Flash-utils](https://huggingface.co/romananderson/ACE-Music-V1-Flash-utils) | romananderson | Apache-2.0 | AceSpecEncoderV2, real audio to Flash latents |
| [MS2 Latent Encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder) | mcnameface | Apache-2.0 code, Flash license weights | The encoder Flash prefers |
| [Hissyfilter](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter) | mcnameface | Apache-2.0 code, Flash license weights | The optional hiss filter |
| [w2v-bert-2.0-music-lyrics-ctc](https://huggingface.co/mrfakename/w2v-bert-2.0-music-lyrics-ctc) | mrfakename, from Meta's [w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0) | MIT | The lyrics aligner |
| [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) | Alibaba's Qwen team | Apache-2.0 | Writes down what is sung |
| [HSVC](https://github.com/IAHispano/HSVC), [HSPE](https://huggingface.co/IAHispano/HSPE) | IAHispano | MIT code, HSPE weights non commercial | The voice conversion our port follows, and its small pitch model |
| [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), [Applio](https://github.com/IAHispano/Applio) | RVC-Project, IAHispano | MIT | What our RVC port follows |
| [ContentVec](https://github.com/auspicious3000/contentvec) | Kaizhi Qian and others | MIT | Hears what is sung for RVC voices |
| [RMVPE](https://github.com/Dream-High/RMVPE) | Haojie Wei and others, weights from [lj1995](https://huggingface.co/lj1995/VoiceConversionWebUI) | Apache-2.0 code, weights shared as MIT | Finds the melody for voice conversion |
| [AFx-Rep](https://huggingface.co/csteinmetz1/afx-rep), from [ST-ITO](https://github.com/csteinmetz1/st-ito) | Christian Steinmetz and others | Apache-2.0 | Hears the effects on a vocal |
| [Fx-Encoder++](https://github.com/SonyResearch/Fx-Encoder_PlusPlus) | Sony Research | CC BY-NC 4.0, non commercial | Hears the effects on a vocal, strongest on reverb |
| [Dettato](https://github.com/kobimusic/dettato), [its models](https://huggingface.co/collections/kobimusic/dettato) | [KobiMusic](https://kobi.music) | Apache-2.0 | Turns recordings into notes, our port follows their code |
| [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) | Phil Wang, the UVR and MSST communities | MIT | Stem separation and its checkpoints |
| [Stem Fission](https://github.com/facebookresearch/stem-fission) | Meta, with an audio encoder from [PupuM2D](https://github.com/sizigi/PupuM2D) | MIT | Stem separation and dereverb |
| [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) | Anjok07, aufr33 and tsurumeso, De-Echo weights by FoxJoy | MIT code, no license stated for the weights | Takes the echo off a vocal |
| [DeEffect](https://huggingface.co/gilliaan/Stem-Separation-Models) | gilliaan | CC BY-NC-SA 4.0, non commercial | Takes every effect off a vocal |
| [cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json), [yyjson](https://github.com/ibireme/yyjson), [minimp3](https://github.com/lieff/minimp3), [dr_libs](https://github.com/mackron/dr_libs) | their authors | MIT and similar | The server, json, mp3 and wav handling |

The Flash and YuE2 engines started out as our own C++ ports and now live here.

## License

runo.cpp is licensed under the [GNU Affero General Public License v3.0](LICENSE). You can use it, change it and share it, but if you run a changed version as a service other people use over a network, you have to give those people the full source of your version under the same license. Code taken from other projects keeps its own license (MIT for acestep.cpp, ggml and llama.cpp, Apache-2.0 for the ACE-Music-V1-Flash parts), see `NOTICE` and the `licenses` folder.

Model weights keep their own licenses, so read them before you ship anything:

| Model | License |
|---|---|
| ACE Music v1 Flash | ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved. Anything you put in front of people has to show "ACE Music" linked to https://acemusic.ai, and a hosted service whose main purpose is music generation needs a separate license from them. |
| YuE2 and SheetSage2 | Non commercial (CC BY-NC 4.0 or similar) |
| YuE2-RS-FTW-4.6B | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Non commercial, and merges or fine-tunes made from it have to keep the same license |
| HSVC voices and the HSPE pitch model | Non commercial. The voices start from a base model trained partly on non commercial recordings |
| Fx-Encoder++ | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non commercial. Leave its file out and the studio part runs on AFx-Rep alone |
| Everything else | See the credits table above |
