import argparse
import gc
import json
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config

config.setup_env()

import jlens
import jlens.hooks
import torch
import transformers

from engine.deltarule import speed_up
from lens.fit import QUANT

GRAPH = 2**30
STEPS = (32, 24, 16, 12, 8, 6, 4, 3, 2, 1)
SPARE = 1.06


def say(event, **data):
	print(json.dumps({"event": event, **data}), flush=True)


class Progress(logging.Handler):
	def emit(self, record):
		if not record.args:
			return
		if record.msg.startswith("  prompt"):
			say("progress", done=record.args[0], total=record.args[1], seconds=record.args[4])
		elif record.msg.startswith("  resuming"):
			say("resume", done=record.args[0], total=record.args[1])


class GGUFModel(jlens.hf.HFLensModel):
	def __init__(self, model, vocab):
		super().__init__(model, None)
		self.vocab = vocab

	@property
	def input_device(self):
		return next(t for t in (*self._embed_tokens.parameters(), *self._embed_tokens.buffers())).device

	def encode(self, text, *, max_length=512):
		return torch.tensor([self.vocab.text_tokens(text)[:max_length]], device=self.input_device)


def one_pass(lm, batch, seq, first):
	ids = torch.randint(100, 1000, (1, seq), device=lm.input_device).expand(batch, -1)
	with jlens.hooks.ActivationRecorder(lm.layers, at=[first, lm.n_layers - 1], start_graph_at=first) as rec, torch.enable_grad():
		t0 = time.time()
		lm.forward(ids)
		out = rec.activations[lm.n_layers - 1]
		t1 = time.time()
		torch.autograd.grad(out, rec.activations[first], grad_outputs=torch.ones_like(out), retain_graph=True)[0].sum().item()
		return t1 - t0 + (time.time() - t1) * -(-lm.d_model // batch)


def widest(lm, seq, first):
	for batch in STEPS:
		try:
			one_pass(lm, batch, max(2, round(seq * SPARE)), first)
			return batch, one_pass(lm, batch, seq, first)
		except torch.cuda.OutOfMemoryError:
			pass
		finally:
			gc.collect()
			torch.cuda.empty_cache()
	raise RuntimeError("not enough VRAM for even one row at a time: try a lighter precision, both GPUs or the workspace band only")


def load_own(path, device, dtype, llama_dir):
	from engine import torchload
	from engine.runtime import Engine

	gpus = list(range(torch.cuda.device_count())) if device == "auto" else [torch.device(device).index or 0]
	room = {i: torch.cuda.mem_get_info(i)[0] - GRAPH // len(gpus) for i in gpus}
	plan = {"quant": dtype == QUANT, "room": room, "cpu_layers": 0, "first": 0, "checkpointing": False}
	model = torchload.load(path, max_memory=room, llama_dir=llama_dir, device=f"cuda:{gpus[0]}", train=plan)
	if model.cpu_layers:
		raise RuntimeError(f"{model.cpu_layers} layers do not fit on the GPU: try a lighter precision or both GPUs")
	vocab = Engine(llama_dir)
	from engine import shards as SH

	vocab.load_vocab(path, SH.pick(path, config.load_settings().get("shards")))
	return GGUFModel(model, vocab)


def load_hf(a):
	kw = {"dtype": torch.bfloat16, "device_map": "auto" if a.device == "auto" else {"": a.device}}
	if a.dtype == "nf4":
		kw["quantization_config"] = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
	tk = {}
	if a.gguf_file:
		kw["gguf_file"] = tk["gguf_file"] = a.gguf_file
	model = transformers.AutoModelForCausalLM.from_pretrained(a.source, **kw)
	speed_up(model)
	return jlens.from_hf(model, transformers.AutoTokenizer.from_pretrained(a.source, **tk))


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--source", required=True)
	ap.add_argument("--gguf-file", default="")
	ap.add_argument("--own", action="store_true")
	ap.add_argument("--llama-dir", default="")
	ap.add_argument("--device", default="cuda:0")
	ap.add_argument("--dtype", default="bf16")
	ap.add_argument("--prompts", required=True)
	ap.add_argument("--checkpoint", required=True)
	ap.add_argument("--out", required=True)
	ap.add_argument("--dim-batch", type=int, default=4)
	ap.add_argument("--max-seq-len", type=int, default=128)
	ap.add_argument("--source-layers", default="")
	a = ap.parse_args()
	logging.basicConfig(level=logging.INFO, handlers=[Progress()])
	with open(a.prompts, encoding="utf-8") as f:
		prompts = json.load(f)
	say("loading", device=a.device)
	lm = load_own(os.path.join(a.source, a.gguf_file), a.device, a.dtype, a.llama_dir) if a.own else load_hf(a)
	say("ready", n_layers=lm.n_layers, d_model=lm.d_model)
	every = max(1, round((lm.n_layers - 1) * lm.d_model ** 2 * 4 / 150e6))
	sources = [int(x) for x in a.source_layers.split(",") if x.strip()] or None
	batch, prompt_s = widest(lm, a.max_seq_len, min(sources or [0])) if a.own else (a.dim_batch, 0)
	say("batch", size=batch, prompt_s=prompt_s)
	lens = jlens.fit(lm, prompts, source_layers=sources, dim_batch=batch, max_seq_len=a.max_seq_len, checkpoint_path=a.checkpoint, checkpoint_every=every)
	lens.save(a.out)
	say("done", n_prompts=lens.n_prompts, d_model=lens.d_model, n_layers=lm.n_layers)


if __name__ == "__main__":
	main()
