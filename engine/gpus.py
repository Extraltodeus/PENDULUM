import os
import re
import shlex
import subprocess

from engine import shards as SH
from engine.llamadist import exe as exe_name

MIB = 1024 * 1024
BASE_MARGIN_MIB = 640
HEADLESS_MARGIN_MIB = 256
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def display_gpus():
	try:
		import pynvml as nv

		nv.nvmlInit()
	except Exception:
		return None
	try:
		visible = os.environ.get("CUDA_VISIBLE_DEVICES")
		order = [int(x) for x in visible.split(",") if x.strip().isdigit()] if visible else list(range(nv.nvmlDeviceGetCount()))
		out = set()
		for i, dev in enumerate(order):
			h = nv.nvmlDeviceGetHandleByIndex(dev)
			try:
				if nv.nvmlDeviceGetDisplayActive(h) or nv.nvmlDeviceGetDisplayMode(h):
					out.add(i)
			except Exception:
				out.add(i)
		return out
	except Exception:
		return None


def reserve_mibs(n, reserve_mib=BASE_MARGIN_MIB):
	shown = display_gpus()
	return [int(reserve_mib) if shown is None or i in shown else min(HEADLESS_MARGIN_MIB, int(reserve_mib)) for i in range(n)]


LOAD_DEFAULTS = {"split_mode": "layer", "main_gpu": 0, "flash_attn": "auto", "kv_type": "f16", "tensor_split": None, "n_gpu_layers": None}
SPLIT_MODES = ("layer", "row", "none")
FLASH = ("auto", "on", "off")
KV_TYPES = ("f16", "q8_0", "q4_0")


def load_args(options):
	o = {**LOAD_DEFAULTS, **(options or {})}
	args = []
	if o["split_mode"] in SPLIT_MODES and o["split_mode"] != "layer":
		args += ["-sm", o["split_mode"]]
	if int(o["main_gpu"] or 0):
		args += ["-mg", str(int(o["main_gpu"]))]
	if o["flash_attn"] in FLASH and o["flash_attn"] != "auto":
		args += ["-fa", o["flash_attn"]]
	if o["kv_type"] in KV_TYPES and o["kv_type"] != "f16":
		args += ["-ctk", o["kv_type"], "-ctv", o["kv_type"]]
	return args


def _run_fit(llama_dir, path, n_ctx, margins_mib, estimate=False, extra=()):
	exe = os.path.join(llama_dir, exe_name("llama-fit-params"))
	if not os.path.isfile(exe):
		return None
	args = [exe, "-m", path, "-c", str(int(n_ctx)), "-fitt", ",".join(str(int(m)) for m in margins_mib), "-ub", "512", "-b", "512"]
	if estimate:
		args += ["-fitp", "on"]
	args += list(extra)
	try:
		proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, creationflags=CREATE_NO_WINDOW)
	except Exception:
		return None
	lines = [l.strip() for l in (proc.stdout or "").splitlines() if l.strip()]
	return lines


def _parse_args(line):
	out = {"n_ctx": None, "n_gpu_layers": -1, "tensor_split": None, "overrides": []}
	tokens = shlex.split(line, posix=True)
	i = 0
	while i < len(tokens):
		tok = tokens[i]
		val = tokens[i + 1] if i + 1 < len(tokens) else ""
		if tok in ("-c", "--ctx-size"):
			out["n_ctx"] = int(val)
		elif tok in ("-ngl", "--n-gpu-layers", "--gpu-layers"):
			out["n_gpu_layers"] = int(val) if val not in ("all", "auto") else -1
		elif tok in ("-ts", "--tensor-split"):
			out["tensor_split"] = [float(x) for x in re.split(r"[,/]", val) if x]
		elif tok in ("-ot", "--override-tensor"):
			for entry in val.split(","):
				if "=" in entry:
					pattern, dev = entry.rsplit("=", 1)
					out["overrides"].append((pattern, dev))
		else:
			i += 1
			continue
		i += 2
	return out


def _parse_estimate(lines):
	est = {}
	for line in lines or []:
		parts = line.split()
		if len(parts) == 4 and all(p.lstrip("-").isdigit() for p in parts[1:]):
			est[parts[0]] = {"model": int(parts[1]) * MIB, "context": int(parts[2]) * MIB, "compute": int(parts[3]) * MIB}
	return est


def fit(llama_dir, path, n_ctx, margins_mib, n_layer=0, extra=()):
	lines = _run_fit(llama_dir, path, n_ctx, margins_mib, extra=extra)
	if not lines:
		return None
	plan = _parse_args(lines[-1])
	plan["estimate"] = _parse_estimate(_run_fit(llama_dir, path, plan["n_ctx"] or n_ctx, margins_mib, estimate=True, extra=extra))
	plan["cpu_overrides"] = [p for p, d in plan["overrides"] if d.upper() == "CPU"]
	host = plan["estimate"].get("Host", {})
	plan["cpu_bytes"] = host.get("model", 0)
	plan["spill"] = bool(plan["cpu_overrides"]) or plan["n_gpu_layers"] not in (-1, None) and plan["n_gpu_layers"] < n_layer
	return plan


def plan_load(llama_dir, path, gpus, n_ctx, n_layer, lens_bytes=0, base_margin_mib=BASE_MARGIN_MIB, options=None, vision_bytes=0, shards=()):
	o = {**LOAD_DEFAULTS, **(options or {})}
	plan = _plan(llama_dir, path, gpus, n_ctx, n_layer, lens_bytes, base_margin_mib, load_args(options) + SH.args(shards), vision_bytes, spread=not o["tensor_split"] and o["split_mode"] == "layer")
	for k in ("split_mode", "main_gpu", "flash_attn", "kv_type"):
		plan[k] = o[k]
	plan["shards"] = list(shards or [])
	if plan["shards"]:
		plan.setdefault("notes", []).append("extra files loaded with the model: " + SH.text(plan["shards"]))
	if o["tensor_split"]:
		plan["tensor_split"] = [float(x) for x in o["tensor_split"]]
		plan.setdefault("notes", []).append("tensor split set by hand: " + "/".join(f"{x:g}" for x in plan["tensor_split"]))
	if o["n_gpu_layers"] is not None:
		plan["n_gpu_layers"] = int(o["n_gpu_layers"])
	return plan


def overflow(plan, gpus, base):
	est = plan.get("estimate") or {}
	return [i for i in range(len(gpus)) if sum(est.get(f"CUDA{i}", {}).values()) / MIB > gpus[i]["free"] / MIB - base[i]]


def block_bytes(path):
	from engine.ggufio import GGUFFile

	g = GGUFFile(path)
	try:
		sizes = {}
		for name, t in g.tensors.items():
			m = re.match(r"blk\.(\d+)\.", name)
			if m:
				sizes[int(m.group(1))] = sizes.get(int(m.group(1)), 0) + t.nbytes
		return sizes
	finally:
		g.close()


def block_split(path, gpus, base):
	sizes = block_bytes(path)
	if len(sizes) < 2:
		return None, []
	room = [max(0.0, gpus[i]["free"] / MIB - base[i]) for i in range(len(gpus))]
	if sum(room) <= 0:
		return None, []
	total = sum(sizes.values())
	order = sorted(sizes)
	owner, g, done, cut = {}, 0, 0, room[0] / sum(room) * total
	for b in order:
		while g < len(gpus) - 1 and done + sizes[b] / 2 > cut:
			g += 1
			cut += room[g] / sum(room) * total
		owner[b] = g
		done += sizes[b]
	parts = []
	for d in range(1, len(gpus)):
		mine = [b for b in order if owner[b] == d]
		if mine:
			parts.append((d, mine))
	if not parts:
		return None, []
	return ",".join(r"blk\.(" + "|".join(str(b) for b in mine) + rf")\.=CUDA{d}" for d, mine in parts), parts


def _plan(llama_dir, path, gpus, n_ctx, n_layer, lens_bytes, base_margin_mib, extra, vision_bytes=0, spread=True):
	n = len(gpus)
	if not n:
		return {"n_ctx": n_ctx, "n_gpu_layers": 0, "tensor_split": None, "overrides": [], "lens_device": "cpu", "spill": True, "estimate": {}, "notes": ["no GPU found: CPU only"]}
	base = reserve_mibs(n, base_margin_mib)
	vision_note = []
	if vision_bytes:
		v = max(range(n), key=lambda i: gpus[i]["free"])
		base[v] += int(vision_bytes / MIB)
		vision_note = [f"{int(vision_bytes / MIB)} MiB kept free on CUDA{v} for vision (mmproj + image reads)"]
	plain = fit(llama_dir, path, n_ctx, base, n_layer, extra)
	if plain is None:
		return {"n_ctx": n_ctx, "n_gpu_layers": -1, "tensor_split": None, "overrides": [], "lens_device": f"cuda:{max(range(n), key=lambda i: gpus[i]['free'])}", "spill": False, "estimate": {}, "notes": ["llama-fit-params unavailable: default split"]}
	notes = list(vision_note)
	if spread and n > 1 and plain["estimate"] and overflow(plain, gpus, base):
		over = overflow(plain, gpus, base)[0]
		had = sum(plain["estimate"].get(f"CUDA{over}", {}).values()) / 2**30
		try:
			ot, parts = block_split(path, gpus, base)
		except Exception:
			ot, parts = None, []
		alt = fit(llama_dir, path, n_ctx, base, n_layer, tuple(extra) + ("-ot", ot)) if ot else None
		if alt and alt["estimate"] and not overflow(alt, gpus, base) and not alt["spill"]:
			extra = tuple(extra) + ("-ot", ot)
			plain = alt
			moved = ", ".join(f"blocks {mine[0]}–{mine[-1]} on CUDA{d}" for d, mine in parts)
			notes.append(f"llama-fit-params put {had:.1f} GB on CUDA{over}, more than its room: the model's blocks are spread by size instead ({moved})")
	if plain["n_ctx"] and plain["n_ctx"] < n_ctx:
		notes.append(f"context reduced to {plain['n_ctx']} to stay on GPU")
	plain["lens_device"] = "cpu"
	if not lens_bytes:
		plain["lens_device"] = f"cuda:{max(range(n), key=lambda i: gpus[i]['free'])}"
		plain["notes"] = notes
		return plain
	lens_mib = int(lens_bytes / MIB) + 256
	left = {i: gpus[i]["free"] / MIB - sum(plain["estimate"].get(f"CUDA{i}", {}).values()) / MIB - base[i] for i in range(n)}
	roomy = max(range(n), key=lambda i: left[i])
	if plain["estimate"] and not plain["spill"] and left[roomy] >= lens_mib + 768:
		plain["lens_device"] = f"cuda:{roomy}"
		plain["notes"] = notes
		return plain
	order = sorted(range(n), key=lambda i: gpus[i]["free"] - plain["estimate"].get(f"CUDA{i}", {}).get("model", 0), reverse=True)
	for g in order:
		margins = list(base)
		margins[g] += lens_mib
		with_lens = fit(llama_dir, path, plain["n_ctx"] or n_ctx, margins, n_layer, extra)
		if with_lens is None:
			continue
		worse = (with_lens["spill"] and not plain["spill"]) or with_lens["cpu_bytes"] > plain["cpu_bytes"] + 256 * MIB or (with_lens["n_ctx"] or n_ctx) < (plain["n_ctx"] or n_ctx)
		if not worse:
			with_lens["lens_device"] = f"cuda:{g}"
			with_lens["notes"] = notes
			return with_lens
	notes.append("lens kept on CPU: no GPU room without spilling the model")
	plain["notes"] = notes
	return plain
