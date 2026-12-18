<p align="center"><img src="docs/banner.svg" alt="Pendulum" width="100%"></p>

> Dense version, written for language models and people in a hurry. The explained one is [README.md](README.md).

**Pendulum tunes the personality of a local GGUF model with sliders.**
No endless prompt, no token to guess: it looks where each trait lives inside the model, and pushes there.

&nbsp;

<p align="center"><img src="docs/screenshot.png" alt="Pendulum: the personality iris, the levers, the sync and the chat" width="100%"></p>
<p align="center"><img src="docs/sync.gif" alt="" width="100%"></p>

&nbsp;

| 01 · MEASURE | 02 · TUNE | 03 · EMBODY | 04 · EXPORT |
| :-- | :-- | :-- | :-- |
| A ten-axis profile, read inside the model: warmth, humor, sarcasm, vulgarity… | One slider per trait. An optional judge can check the model still makes sense (off by default). | A whole character: who it is, what it wants, who you are to it. Trained, not role-played. | One file for llama.cpp or LM Studio. The original model stays untouched. |

&nbsp;

## Start

```bash
# PyTorch for your GPU: https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python Pendulum.pyw
```

On first launch, an assistant sets up the rest in four screens: working folder, llama.cpp (found, or downloaded for your machine), model folders, judge (optional, "none" by default: the coherence checks start off).

&nbsp;

## How it works

```
 GGUF model ─▶ lens ─▶ workspace band ─▶ personality directions ─▶ sliders
                                                                      │
              the guard scales back what derails ◀─ judge ◀─ answers ◀┘
```

A **lens** translates the inner layers into words. In it we find the **band** where the model thinks rather than writes. That is where each trait gets its **direction**, calibrated on real answers.

&nbsp;

## In numbers

| | |
| --: | :-- |
| **83 %** | Qwen3.5-4B becomes *Bubulle, a goldfish*, name included (judge score; on questions never seen in training: 75 %) |
| **27 B** | trained on two consumer GPUs, 16 + 12 GB: the weights stay quantized as in the GGUF |
| **0.3 s** | to apply the sliders as set, without the judge |
| **6×** | faster: the profile is read instead of generated (0.98 correlation with generation) |

&nbsp;

## Requirements

- Windows 10 or 11, Python 3.11 or newer. Linux: should work, untested so far (or through [Docker](docs/GUIDE.md#docker)).
- An NVIDIA GPU, preferably.
- GGUF models. Safetensors are converted once.

&nbsp;

## Further

- **[Full guide](docs/GUIDE.md)** · every window, every setting, every measure
- **[Code map](CODEMAP.md)** · what lives where
- **Headless (no Qt)** · `python pendulum_cli.py --data-dir FOLDER load MODEL + lever set warmth=-1 + generate "Hello"`; no command = a shell that keeps the model loaded; `--json` = one object per command on stdout, events on stderr; exit 0 ok, 1 failed, 2 mistyped, 3 working folder unusable, 130 stopped. DOSE only, coherence tests off unless `--calibrate` / `--guard` / `--judge`. No lock with a window open on the same working folder. Details: [guide](docs/GUIDE.md#command-line-no-window)
- **Scripted window** · `python Pendulum.pyw --load model.gguf --lever warmth=-1,humor=0.8 --chat "Hello"`
- **Tests by an agent** · always `--data-dir` a folder of your own, never the default `data/`; prefer `pendulum_cli.py`, or the window with `QT_QPA_PLATFORM=offscreen`
- **[Docker](docs/GUIDE.md#docker)** · `docker compose up --build`, for those who enjoy it

&nbsp;

<sub>Jacobian lens: [Anthropic](https://transformer-circuits.pub/2026/workspace/index.html) · engine: [llama.cpp](https://github.com/ggml-org/llama.cpp)</sub>
