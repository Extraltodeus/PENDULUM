<p align="center"><img src="docs/banner.svg" alt="Pendulum" width="100%"></p>

> **Meatbag?** You are in the right place, keep reading.
> **Clanker?** The dense version written for you is [README_AGENTS.md](README_AGENTS.md).

# Pendulum

Pendulum is a desktop app that changes the personality of an AI model running on your own computer. You move a slider, and the model becomes warmer, funnier, ruder, more dramatic, or whatever you asked for. Then you talk to it and see for yourself.

<p align="center"><img src="docs/screenshot.png" alt="The Pendulum window: the personality iris on the left, the chat on the right, the sliders at the bottom" width="100%"></p>

*A small model with three sliders moved: warmer, more dramatic, more optimistic. Asked for its favorite season, it answers in that mood.*

## What problem does it solve?

The usual way to give a model a personality is to write it a long instruction: *"You are a grumpy pirate, you never apologize…"*. It works, more or less. The model is playing a role it has been told about. It drifts out of it, it overdoes it, and the instruction takes room in every conversation.

Pendulum does something else. While a model writes, numbers flow through its layers, and some patterns in those numbers go with "being warm", others with "being sarcastic", and so on. Pendulum finds these patterns in your model and lets you push on them directly. The model is not told to be warm. It is nudged into the state it is in when it is warm, and it writes from there.

Nothing is written in your model file. The change is a small separate file, applied while the model runs. Remove it and the model is exactly as before.

## What you can do with it

**See the personality of a model.** When a model loads, Pendulum asks it a dozen questions and reads what happens inside while it answers. You get a profile on ten traits: warmth, sarcasm, altruism, emotion, creativity, vulgarity, humor, confidence, optimism, drama. It is drawn as a round figure called the *iris*.

**Change it with sliders.** Each trait has a slider, called a *lever*. In the middle, the model is untouched. To the right it gets more of the trait, to the left more of the opposite (warm on one side, cold on the other). You can move several at once. The chat is right there, so you type a message and read the difference.

**Make your own levers.** Give a name and two opposites, for example *poet* against *accountant*, and Pendulum builds the lever from them. If your model can see pictures, you can also drop two sets of images, and the lever becomes "more like these, less like those".

**Give the model an identity.** In the GOALS window you describe who the model should be: who it is, what it wants, who you are to it, and facts it should know. TRAIN then teaches it, in about ten minutes for a small model. After that, the model answers as this character without any instruction. One of our tests: a small model that says, when asked who it is, that it is Bubulle, a goldfish living in a bowl on the kitchen table.

**Watch the model think.** Several panels show what goes on inside while it writes: for each word it produces, which words each layer was leaning toward before the final choice, where your levers push, and how far the model has moved from its usual self.

<p align="center"><img src="docs/layout_inside.png" alt="The lens grid: one column per word of the answer, one row per layer, each cell is the word that layer was leaning toward" width="100%"></p>

*Each column is a word of the answer, each row a layer of the model. Read a column from top to bottom and you see the word take shape.*

**Take the result with you.** EXPORT writes one small file that llama.cpp and LM Studio can load next to the original model. A ready-made launch script comes with it.

## What you need

- Windows 10 or 11. Linux should work but nobody has tried yet.
- Python 3.11 or newer.
- An NVIDIA graphics card, preferably. It is where the model runs.
- At least one model in GGUF format. That is the usual format of the models you download for llama.cpp or LM Studio. If you have never done that: a model of 4 billion parameters ("4B") is a good start and fits on most recent cards.

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python Pendulum.pyw
```

The first line installs PyTorch for an NVIDIA card. If it does not suit your machine, [pytorch.org](https://pytorch.org/get-started/locally/) gives the right line for it.

The first time you start Pendulum, an assistant asks a few questions: where to keep your work, where llama.cpp is (the program that actually runs the models; Pendulum finds it or downloads it for you), and where your models are. A last screen offers to pick a *judge* model: you can leave it on "none", see below. That is all the setup there is.

While Pendulum starts, a small bar names what it is loading. If you start it a second time by mistake, it tells you and brings the first one back to the front.

## Your first five minutes

1. Click **MODELS** and pick a model. Pendulum loads it, then studies it for a moment: it looks for the layers where the model "thinks" and draws its starting profile. The first time takes a little while. The top of the iris tells you which step it is at and how far along.
2. At the bottom, find the **LEVERS** panel. Drag *Warmth* to the right, to about +1.
3. In **DIALOGUE**, type something and press Enter. Read the answer.
4. Drag the same slider all the way to the left and press **RETRY**. Same question, a different temperament.
5. Happy with a mix? **EXPORT** writes it to a file you can use outside Pendulum.

If the model starts writing nonsense, you pushed too far: bring the sliders back toward the middle. A lever is strong medicine, and the right amount is often smaller than you would think.

## A few words you will meet

- **Lever**: one slider, one trait. Inside, it is a direction in the model's numbers, found by having the model play both opposites and looking at what differs.
- **Dose**: how far you pushed a lever. 0 is the untouched model.
- **Profile**: the ten-trait measure of the model, before and after your changes.
- **Iris**: the round drawing of the profile. Each spoke is a trait, each ring is a layer of the model.
- **Lens**: the tool that translates what a layer contains into words, so that it can be read. Pendulum picks one for your model when it exists and can train one when it does not. Without a lens everything still works, the readings are just less sharp.
- **Workspace**: the middle layers of the model, where it handles ideas rather than spelling out the next word. Levers push there.
- **Goal**: the description of a character, in the GOALS window.
- **Judge**: an optional automatic check, explained just below.

## The automatic checks are off, on purpose

Pendulum can test the model for you after each change: it makes it write a few short answers, scores whether they still make sense, and lowers the levers if they do not. A second small model, the *judge*, can do the scoring.

This is off when you first start the app. When you are at the keyboard, you see at once if the model derails, and the checks only make every change slower. They are useful when nobody is watching, for example to prepare many models in a row. You turn them on in the **JUDGE** panel.

## Without the window

Everything practical also works from a terminal, with no window at all: load a model, set levers, create one, train a goal, get an answer, export. This is handy for scripts, for a machine without a screen, or to let a coding agent test things without windows popping up.

```bash
python pendulum_cli.py models
python pendulum_cli.py load qwen + lever set warmth=-1 humor=0.8 + generate "Hello, who are you?"
```

The first line lists the models Pendulum knows. The second one loads the model whose file name contains "qwen", makes it colder and more playful, and prints its answer. The `+` chains commands so that the model is loaded only once.

Typing `python pendulum_cli.py` alone opens a prompt where the model stays loaded and you enter the same commands one at a time. `help` lists them. The [guide](docs/GUIDE.md#command-line-no-window) describes each one.

Two things to know. The command line only sets levers by amount (the DOSE mode of the window). And do not run it on the same working folder as an open Pendulum window: the two would write over each other's files.

## Arrange the window your way

Every part of the window is a panel that you can move, stack, hide, or put in a window of its own. Drag a panel by its title. The **PANELS** button lists them all, and **LAYOUTS**, in the same menu, saves an arrangement under a name and brings it back in one click.

Extra windows are ordinary windows: they have their own entry in the taskbar and in Alt+Tab, so one screen is enough to use them.

Two arrangements among others, each on a single screen: the model's words as a cloud in space, and the gauges that tell whether what you asked, what was applied and what is measured agree.

<p align="center"><img src="docs/layout_space.png" alt="A layout around the embedding space: a 3D cloud of words with three traits as axes" width="100%"></p>
<p align="center"><img src="docs/layout_sync.png" alt="A layout around the sync panels: ratio, waves and graph" width="100%"></p>

## Going further

- **[The full guide](docs/GUIDE.md)** describes every window and every setting. It is dense: use it to look something up, not to read from start to end.
- **[The code map](CODEMAP.md)** says which file does what, if you want to read or change the code.
- **[Docker](docs/GUIDE.md#docker)**: a container setup exists. It has not been tested.

## Credits

Pendulum reads models with the Jacobian lens published by [Anthropic](https://transformer-circuits.pub/2026/workspace/index.html), and runs them with [llama.cpp](https://github.com/ggml-org/llama.cpp).
