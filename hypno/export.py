import json
import os
import re
import shutil
from datetime import datetime

import numpy as np

import config
from engine.ggufio import gguf_module
from engine.llamadist import exe, system
from engine.stconvert import size_label
from hypno.layerset import layer_text, with_layers
from persona import layout as LO
from engine.runtime import LORA
from persona import goals as GO


def safe_name(name):
	name = re.sub(r"[^\w.\- ]+", "_", (name or "").strip())[:80].strip(" .")
	return name or datetime.now().strftime("hypno_%Y%m%d_%H%M%S")


def unc(path):
	p = os.path.abspath(path)
	drive, rest = os.path.splitdrive(p)
	if len(drive) == 2 and drive[1] == ":":
		return "\\\\localhost\\" + drive[0].upper() + "$" + rest
	return p


def strength(v):
	s = f"{float(v):g}"
	return s if "." in s or "e" in s else s + ".0"


def lmstudio(out_dir, cvec, adapters, lora, dose):
	over = []
	cvecs = [cvec] if isinstance(cvec, str) else list(cvec or [])
	loras = [lora] if isinstance(lora, dict) else list(lora or [])
	if cvecs:
		over.append({"key": "--control-vector-scaled", "value": ",".join(f"{unc(c)}:{strength(dose)}" for c in cvecs)})
	if adapters:
		over.append({"key": "--lora-scaled", "value": ",".join(f"{unc(os.path.join(out_dir, a['file']))}:{strength(a['scale'] * dose)}" for a in adapters)})
	if loras:
		over.append({"key": "--lora-scaled", "value": ",".join(f"{unc(os.path.join(out_dir, lo['gguf']))}:1.0" for lo in loras)})
	if not over:
		return None
	return {"enabled": True, "disabledParameters": [], "overrideParameters": over, "excludeAllConfig": False}


def write_cvec(path, vectors, arch, llama_dir=""):
	gguf = gguf_module(llama_dir)
	w = gguf.GGUFWriter(path, "controlvector")
	w.add_string("controlvector.model_hint", arch)
	w.add_uint32("controlvector.layer_count", len(vectors))
	for layer in sorted(vectors):
		w.add_tensor(f"direction.{int(layer)}", np.asarray(vectors[layer], dtype=np.float32))
	w.write_header_to_file()
	w.write_kv_data_to_file()
	w.write_tensors_to_file()
	w.close()


def write_lora(path, tensors, arch, alpha, llama_dir="", note=""):
	gguf = gguf_module(llama_dir)
	tmp = path + ".tmp"
	w = gguf.GGUFWriter(tmp, arch)
	w.add_type("adapter")
	w.add_string(gguf.Keys.Adapter.TYPE, "lora")
	w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(alpha))
	if note:
		w.add_string("pendulum.note", note)
	for name, arr in tensors.items():
		w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))
	w.write_header_to_file()
	w.write_kv_data_to_file()
	w.write_tensors_to_file()
	w.close()
	os.replace(tmp, path)
	return path


BIAS_ARCHS = ("llama", "mistral3")


def bakeable(arch):
	return arch in BIAS_ARCHS


def bake(src, dst, vectors, llama_dir="", note="", on_progress=None):
	gguf = gguf_module(llama_dir)
	reader = gguf.GGUFReader(src)
	arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
	if not bakeable(arch):
		raise ValueError(f"'{arch}' models have no FFN output bias in llama.cpp: a control vector cannot be baked exactly into them")
	writer = gguf.GGUFWriter(dst, arch)
	for field in reader.fields.values():
		if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
			continue
		vt = field.types[0]
		writer.add_key_value(field.name, field.contents(), vt, sub_type=field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
	if note:
		writer.add_string("pendulum.baked_levers", note)
	biases = {f"blk.{int(l)}.ffn_down.bias": np.asarray(v, dtype=np.float32) for l, v in vectors.items()}
	data = []
	for t in reader.tensors:
		if t.name in biases:
			arr = biases.pop(t.name) + np.asarray(t.data, dtype=np.float32).reshape(-1)
			writer.add_tensor_info(t.name, arr.shape, arr.dtype, arr.nbytes, gguf.GGMLQuantizationType.F32)
			data.append(arr)
			continue
		writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
		data.append(t.data)
	for name, arr in sorted(biases.items()):
		writer.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes, gguf.GGMLQuantizationType.F32)
		data.append(arr)
	writer.write_header_to_file()
	writer.write_kv_data_to_file()
	writer.write_ti_data_to_file()
	total = max(1, sum(int(d.nbytes) for d in data))
	done = 0
	for d in data:
		writer.write_tensor_data(d, tensor_endianess=reader.endianess)
		done += int(d.nbytes)
		if on_progress:
			on_progress(done / total)
	writer.close()
	return dst


APPROX = "a lever adds a fixed vector to the activations; a LoRA changes weights, so it can only approximate it: rank 1 per layer on the MLP output weight, fitted on sample prompts (closed form), fidelity measured on unseen prompts"


def slug(text):
	return re.sub(r"[^0-9a-z]+", "-", (text or "").lower()).strip("-")[:40] or "lever"


def lever_parts(session):
	parts, taken = [], set()
	for tid, vecs in sorted(session.lever_vectors().items()):
		if not vecs:
			continue
		base = slug((session.trait_by_id(tid) or {}).get("name", tid))
		tag, n = base, 1
		while tag in taken:
			n += 1
			tag = f"{base}-{n}"
		taken.add(tag)
		parts.append({"id": tid, "tag": tag, "vectors": vecs})
	return parts


def export_split(session, out_dir, name, dose, kind, style, prefix, on_progress):
	info = session.engine.info
	parts = lever_parts(session)
	goals = dict((session.active_vectors().get(LORA) or {}))
	cvecs, loras = [], []
	total = max(1, len(parts) + (len(goals) if kind == "lora" else 0))
	for i, p in enumerate(parts):
		step = (lambda v, i=i: on_progress((i + v) / total)) if on_progress else None
		if kind == "lora":
			lo = export_lora(session, out_dir, f"{name}.{p['tag']}", dose, style, prefix, step, only=p["vectors"], levers={p["id"]})
			loras.append(dict(lo, lever=p["id"], tag=p["tag"]))
		else:
			path = os.path.join(out_dir, f"{name}.{p['tag']}.cvec.gguf")
			write_cvec(path, p["vectors"], info["arch"], session.engine.lib.dir)
			cvecs.append({"file": os.path.basename(path), "lever": p["id"], "tag": p["tag"]})
			if step:
				step(1.0)
	if kind == "lora":
		for k, (path, scale) in enumerate(sorted(goals.items())):
			step = (lambda v, k=k: on_progress((len(parts) + k + v) / total)) if on_progress else None
			tag = slug(os.path.splitext(os.path.basename(path))[0].replace(".lora", ""))
			lo = export_lora(session, out_dir, f"{name}.{tag}", dose, style, prefix, step, only={LORA: {path: scale}}, levers=set())
			loras.append(dict(lo, lever=tag, tag=tag))
	return cvecs, loras


def tagged(name, tag):
	name, tag = (name or "").strip(), (tag or "").strip()
	if not tag:
		return name
	low, base = name.lower(), tag.split("-")[0].lower()
	if low == tag.lower() or low.startswith(tag.lower() + "_"):
		return name
	if base != tag.lower() and (low == base or low.startswith(base + "_")):
		name = name[len(base):].lstrip("_")
	return f"{tag}_{name}" if name else tag


MIX_TAGS = {"sum": "sum", "decoupled": "dec", "capped": "cap", "sum_clamped": "sumclamp", "dec_clamped": "decclamp"}


def mix_suffix(mix, mult, single=False):
	tag = "" if single else MIX_TAGS.get(mix, mix or "")
	v = round(float(mult), 2)
	if abs(v - 1.0) < 1e-6:
		return tag
	num = f"{abs(v):g}".replace(".", "")
	return "_".join(s for s in (tag, f"x{'m' if v < 0 else ''}{num}") if s)


def with_mix(name, state, single=False):
	suf = mix_suffix(state["mix"], state["mult"], single)
	name = (name or "").strip()
	if not suf or name.lower().endswith("_" + suf.lower()) or name.lower() == suf.lower():
		return name
	return f"{name}_{suf}" if name else suf


def export(session, name, dose=1.0, kind="cvec", on_progress=None, style="comfyui", prefix=None, split=False, tag=False):
	baked = kind == "baked"
	split = bool(split) and not baked
	if tag and session.settings.get("export_mix_tag"):
		name = with_mix(name, session.mix_state(), len({GO.base_id(t) for t in session.split_levers()[0]}) <= 1)
	if tag:
		name = with_layers(LO.with_layout(name, session.layout), session.layers_off())
	if tag:
		name = tagged(name, model_tag(session.engine.info))
	name = safe_name(name)
	out_dir = os.path.join(config.EXPORTS_DIR, name)
	os.makedirs(out_dir, exist_ok=True)
	info = session.engine.info
	active = session.active_vectors()
	loras = dict(active.get(LORA) or {})
	vectors = {l: v for l, v in active.items() if l != LORA}
	if not vectors and not loras and session.layers_off() and any(session.split_levers()[0].values()):
		raise ValueError(f"nothing to export: every layer the active levers act on is cut in WORKSPACE ({layer_text(session.layers_off())})")
	if not vectors and not loras:
		raise ValueError("no active lever: move at least one slider before exporting")
	dose = float(dose)
	cvec = os.path.join(out_dir, f"{name}.cvec.gguf") if vectors and kind != "lora" and not split else None
	if cvec:
		write_cvec(cvec, vectors, info["arch"], session.engine.lib.dir)
	adapters = []
	for i, (src, scale) in enumerate(sorted(loras.items()) if kind != "lora" else []):
		dst = os.path.join(out_dir, f"{name}.{i + 1}.lora.gguf")
		shutil.copyfile(src, dst)
		adapters.append({"file": os.path.basename(dst), "scale": float(scale)})
	lora = export_lora(session, out_dir, name, dose, style, prefix, on_progress) if kind == "lora" and not split else None
	cvecs, split_loras = export_split(session, out_dir, name, dose, kind, style, prefix, on_progress) if split else ([], [])
	manifest = {
		"name": name,
		"created": datetime.now().isoformat(timespec="seconds"),
		"model": info["path"],
		"shards": list(info.get("shards") or []),
		"model_name": info["name"],
		"arch": info["arch"],
		"lens": session.lens.name if session.lens else None,
		"band": session.band,
		"strengths": {k: v for k, v in session.strengths.items() if v},
		**session.mix_state(),
		"layers_off": session.layers_off(),
		"layout": dict(session.layout),
		"layers_note": f"levers cut on {layer_text(session.layers_off())}: no vector on these layers in this export" + (" (the trained LoRA adapters are copied whole, they cannot be cut per layer)" if loras else "") if session.layers_off() else None,
		"guard_scale": session.guard_scale,
		"blame": dict(getattr(session, "blame", {}) or {}),
		"dose": dose,
		"coherence_kl": session.coherence_kl,
		"control_vector": os.path.basename(cvec) if cvec else None,
		"lora_adapters": adapters,
		"transferred": {k: lv["transferred"] for k, lv in session.levers.items() if lv.get("transferred") and any(v and key in (k, k + ":lora") for key, v in session.strengths.items())} or None,
		"lora": lora,
		"split": {"mix": session.mix_settings()["mode"], "control_vectors": cvecs, "loras": split_loras} if split else None,
		"levers": {tid: {"layers": lv["layers"], "gain": lv["gain"], "kind": lv.get("kind", "persona"), "carrier": lv.get("carrier", "vector"), "reads_as": lv.get("reads_as", []), "weights": {str(l): round(float(w), 4) for l, w in (lv.get("weights") or {}).items()} or None} for tid, lv in session.levers.items() if session.strengths.get(tid)},
		"profile_before": session.profile_values("baseline"),
		"profile_after": session.profile_values("current"),
		"system_prompt": session.system_prompt,
	}
	model = info["path"]
	if baked:
		if not vectors:
			raise ValueError("nothing to bake: the active levers are LoRA adapters only")
		model = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(info['path']))[0]}.{name}.baked.gguf")
		bake(info["path"], model, {l: np.asarray(v, dtype=np.float32) * dose for l, v in vectors.items()}, session.engine.lib.dir, json.dumps(manifest["strengths"]), on_progress)
		manifest["baked_model"] = model
	with open(os.path.join(out_dir, "pendulum.json"), "w", encoding="utf-8") as f:
		json.dump(manifest, f, ensure_ascii=False, indent=1)
	flags = []
	if cvec and not baked:
		flags.append(f'--control-vector-scaled "{os.path.basename(cvec)}:{dose:g}"')
	if adapters:
		flags.append("--lora-scaled " + '"' + ",".join(f"{a['file']}:{a['scale'] * dose:g}" for a in adapters) + '"')
	if lora:
		flags.append(f'--lora-scaled "{lora["gguf"]}:1"')
	if cvecs:
		flags.append('--control-vector-scaled "' + ",".join(f"{c['file']}:{dose:g}" for c in cvecs) + '"')
	if split_loras:
		flags.append('--lora-scaled "' + ",".join(f"{lo['gguf']}:1" for lo in split_loras) + '"')
	notes = ([f"lever layout {LO.text(session.layout)}"] if not LO.is_default(session.layout) else []) + ([f"levers cut on {layer_text(session.layers_off())} (WORKSPACE): nothing written for these layers"] if session.layers_off() else []) + ([f"levers baked into the model (dose {dose:g})"] if baked else []) + ([f"levers converted to a LoRA (dose {dose:g} included, approximation: see pendulum.json)"] if lora or split_loras else []) + (["one file per lever: remove a file from the line below, or change its number, to drop or dose that lever alone"] if split else [])
	launcher(out_dir, session.engine.lib.dir, model, flags, notes + ([f"this model needs its extra files ({', '.join(os.path.basename(p) for p in info['shards'])}): they are given with --shard below; LM Studio wants them renamed next to the model instead"] if info.get("shards") else []), info["n_ctx"], info.get("shards"))
	lm = lmstudio(out_dir, (cvec if not baked else None) or [os.path.join(out_dir, c["file"]) for c in cvecs], adapters, lora or split_loras, dose)
	text = lmstudio_file(out_dir, lm)
	return {"dir": out_dir, "cvec": cvec, "manifest": manifest, "baked": model if baked else None, "adapters": adapters, "lora": lora, "split": manifest["split"], "lmstudio": lm, "lmstudio_text": text}


def launcher(out_dir, llama_dir, model, flags, notes, n_ctx, shards=()):
	server = os.path.join(llama_dir, exe("llama-server")) if llama_dir else exe("llama-server")
	win = system() == "win"
	rem = "rem " if win else "# "
	lines = (["@echo off", 'cd /d "%~dp0"'] if win else ["#!/bin/sh", 'cd "$(dirname "$0")"']) + [rem + n for n in notes]
	if flags:
		lines.append(rem + "after each file, the number past the colon is its strength: edit it to make the levers weaker or stronger")
	lines.append(f'"{server}" -m "{model}" ' + " ".join([f'--shard "{p.replace(os.sep, "/")}"' for p in shards or []] + flags + ["-ngl 999", f"-c {n_ctx}", "--port 8080"]))
	path = os.path.join(out_dir, launcher_name())
	with open(path, "w", encoding="utf-8", newline="\r\n" if win else "\n") as f:
		f.write("\n".join(lines) + "\n")
	if not win:
		os.chmod(path, 0o755)


def model_tag(info):
	arch = (info or {}).get("arch", "") or ""
	label = (info or {}).get("size_label", "") or ""
	if not label and (info or {}).get("n_params"):
		label = size_label(int(info["n_params"]))
	label = re.sub(r"[^0-9A-Za-z.x]+", "", label.split(",")[0])
	return f"{arch}-{label}" if arch and label else arch


def launcher_name():
	return "run_llama_server." + ("bat" if system() == "win" else "sh")


def lmstudio_file(out_dir, lm):
	if not lm:
		return ""
	text = "```json\n" + json.dumps(lm, ensure_ascii=False, indent=2) + "\n```\n"
	with open(os.path.join(out_dir, "lmstudio_override.txt"), "w", encoding="utf-8") as f:
		f.write(text)
	lmstudio_refresher(out_dir, lm)
	return text


REFRESH_SPEC = "lmstudio.json"
REFRESH_BAT = "lmstudio_refresh.bat"
REFRESH_PS = r"""
$dir = Split-Path -Parent $env:PENDULUM_SELF
$spec = Get-Content -LiteralPath (Join-Path $dir 'lmstudio.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$files = @(Get-ChildItem -LiteralPath $dir -Filter *.gguf -File)
$used = @()
$groups = [ordered]@{}
function Unc($p) { if ($p -match '^([A-Za-z]):(.*)$') { '\\localhost\' + $Matches[1].ToUpper() + '$' + $Matches[2] } else { $p } }
foreach ($e in $spec.files) {
	$pool = @($files | Where-Object { $used -notcontains $_.FullName })
	$hit = $pool | Where-Object { $_.Name -eq $e.file } | Select-Object -First 1
	if (-not $hit) { $hit = $pool | Where-Object { $_.Length -eq $e.bytes } | Select-Object -First 1 }
	if (-not $hit) { Write-Host ('not found: ' + $e.file); continue }
	$used += $hit.FullName
	$v = (Unc $hit.FullName) + ':' + $e.strength
	if ($groups.Contains($e.key)) { $groups[$e.key] += ',' + $v } else { $groups[$e.key] = $v }
}
$over = @($groups.GetEnumerator() | ForEach-Object { [ordered]@{ key = $_.Key; value = $_.Value } })
$lm = [ordered]@{ enabled = $true; disabledParameters = @(); overrideParameters = $over; excludeAllConfig = $false }
$text = '```json' + "`n" + ($lm | ConvertTo-Json -Depth 5) + "`n" + '```' + "`n"
[IO.File]::WriteAllText((Join-Path $dir 'lmstudio_override.txt'), $text, (New-Object Text.UTF8Encoding $false))
Write-Host ('lmstudio_override.txt now points to ' + $dir)
"""


def lmstudio_refresher(out_dir, lm):
	if system() != "win":
		return
	files = []
	for o in lm["overrideParameters"]:
		for part in o["value"].split(","):
			path, s = part.rsplit(":", 1)
			name = os.path.basename(path.replace("\\", "/"))
			local = os.path.join(out_dir, name)
			files.append({"key": o["key"], "file": name, "bytes": os.path.getsize(local) if os.path.exists(local) else 0, "strength": s})
	with open(os.path.join(out_dir, REFRESH_SPEC), "w", encoding="utf-8") as f:
		json.dump({"files": files}, f, ensure_ascii=False, indent=1)
	head = ["@echo off", "rem moved or renamed this folder or its files? run this: it rewrites lmstudio_override.txt with the paths as they are now", 'set "PENDULUM_SELF=%~f0"', "powershell -NoProfile -ExecutionPolicy Bypass -Command \"iex (((Get-Content -LiteralPath $env:PENDULUM_SELF -Raw) -split ('#PEN' + 'DULUM#'), 2)[1])\"", "pause", "exit /b", "#PENDULUM#"]
	with open(os.path.join(out_dir, REFRESH_BAT), "w", encoding="utf-8", newline="\r\n") as f:
		f.write("\n".join(head) + REFRESH_PS)


def export_saved_lora(src, name, model="", model_name="", arch="", goal="", scale=1.0, llama_dir="", n_ctx=None):
	name = safe_name(name)
	out_dir = os.path.join(config.EXPORTS_DIR, name)
	os.makedirs(out_dir, exist_ok=True)
	dst = os.path.join(out_dir, f"{name}.lora.gguf")
	shutil.copyfile(src, dst)
	adapters = [{"file": os.path.basename(dst), "scale": float(scale)}]
	manifest = {"name": name, "created": datetime.now().isoformat(timespec="seconds"), "model": model or None, "model_name": model_name or None, "arch": arch or None, "goal": goal or None, "source": src, "lora_adapters": adapters, "note": "LoRA trained in GOALS (TRAIN), copied as it is (exported without loading the model)"}
	with open(os.path.join(out_dir, "pendulum.json"), "w", encoding="utf-8") as f:
		json.dump(manifest, f, ensure_ascii=False, indent=1)
	notes = [f"LoRA of the goal '{goal}' as trained in GOALS (TRAIN)"] + ([] if model else ["its model was not found in your model folders: replace MODEL.gguf with its path"])
	launcher(out_dir, llama_dir, model or "MODEL.gguf", [f'--lora-scaled "{adapters[0]["file"]}:{float(scale):g}"'], notes, n_ctx or config.DEFAULTS["n_ctx"])
	lm = lmstudio(out_dir, None, adapters, None, 1.0)
	return {"dir": out_dir, "manifest": manifest, "adapters": adapters, "lmstudio": lm, "lmstudio_text": lmstudio_file(out_dir, lm)}


def export_lora(session, out_dir, name, dose, style="comfyui", prefix=None, on_progress=None, only=None, levers=None):
	from hypno import lorafit

	info = session.engine.info
	style = style if style in lorafit.STYLES else "comfyui"
	prefix = lorafit.STYLES[style][0] if prefix is None else prefix
	modules, rank, steer, report, held = lorafit.build(session, dose, on_progress, only)
	tensors = {}
	for (l, g), (a, b) in sorted(modules.items()):
		tensors[f"blk.{l}.{g}.weight.lora_a"] = a
		tensors[f"blk.{l}.{g}.weight.lora_b"] = b
	strengths = {k: v for k, v in session.strengths.items() if v and (levers is None or k in levers)}
	gguf_path = os.path.join(out_dir, f"{name}.lora.gguf")
	write_lora(gguf_path, tensors, info["arch"], float(rank), session.engine.lib.dir, note=json.dumps({"levers": strengths, "dose": dose}))
	if held:
		if on_progress:
			on_progress(0.85)
		report["fidelity"] = lorafit.measure(session, gguf_path, steer, held)
	meta = {"model": info["name"], "levers": strengths, "dose": dose, "rank": rank, "fidelity": report.get("fidelity") or {}}
	if style == "peft":
		pdir = os.path.join(out_dir, f"{name}.peft")
		os.makedirs(pdir, exist_ok=True)
		st = lorafit.write_safetensors(os.path.join(pdir, "adapter_model.safetensors"), modules, style, prefix, rank, meta)
		with open(os.path.join(pdir, "adapter_config.json"), "w", encoding="utf-8") as f:
			json.dump(lorafit.peft_config(modules, rank, info["name"]), f, indent=1)
	else:
		st = lorafit.write_safetensors(os.path.join(out_dir, f"{name}.safetensors"), modules, style, prefix, rank, meta)
	if on_progress:
		on_progress(1.0)
	return {"gguf": os.path.basename(gguf_path), "safetensors": os.path.relpath(st, out_dir).replace(os.sep, "/"), "style": style, "prefix": prefix, "example_key": lorafit.example_key(style, prefix), "rank": rank, "layers": sorted({l for l, _g in modules}), "approximation": APPROX, "report": report}
