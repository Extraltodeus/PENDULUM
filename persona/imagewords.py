import json
import os
import re
import shutil

import numpy as np
import torch

import config
from persona import imagepairs as IP
from persona.coherence import check

PROMPT = "Look at this image. What feeling, mood and qualities does it convey?"
WHERE = ("after", "image", "both")
STOP = set(re.findall(r"[a-z]+", PROMPT.lower())) | {"image", "images", "picture", "pictures", "feelings", "emotion", "emotions", "emotional", "evoke", "evokes", "conveys", "conveyed", "describe", "described", "vibe", "vibes", "atmosphere", "based", "overall", "sense", "quality", "assistant", "user", "the", "and", "its", "with", "kind", "closely", "characteristics", "traits", "attributes", "depict", "depicts", "depicting", "depiction", "depicted", "imagery", "visuals", "visual", "conveying", "sensations"}
POLE_WEIGHT = 3.0
SHARE = 0.5
WORD_KEYS = ("seeds_plus", "seeds_minus", "plus", "minus")
EDITS = {"words": ("words", "both"), "images": ("images", "both"), "both": ("both",)}
KIND_NAMES = {"words": "words", "images": "images", "both": "images + words"}
MAX_TOKENS = 1024
CHUNK = 64
POOL = 400
TOP = 16
EPS = 1e-7


def image_dir(tid, pole):
	return os.path.join(config.LEVER_IMAGES_DIR, tid, pole)


def image_paths(trait, pole):
	folder = image_dir(trait["id"], pole)
	return [os.path.join(folder, n) for n in trait.get(f"images_{pole}") or []]


def pole_paths(trait, pole):
	folder = image_dir(trait["id"], pole)
	return [os.path.join(folder, n) for n in trait.get(f"poles_{pole}") or []]


def pair_paths(trait):
	rows = trait.get("image_pairs")
	if not isinstance(rows, list):
		return None
	full = {side: dict(zip(trait.get(f"images_{side}") or [], image_paths(trait, side))) for side in IP.SIDES}
	return [(full["plus"].get(p), full["minus"].get(m)) for p, m in IP.clean_rows(rows, list(full["plus"]), list(full["minus"]))]


def has_images(trait):
	return bool(trait.get("images_plus") or trait.get("images_minus"))


def is_mixed(trait):
	return has_images(trait) and trait.get("image_mix") is not None


def kind_of(trait):
	return "both" if is_mixed(trait) else "images" if has_images(trait) else "words"


def auto_keys(trait):
	return {"words": [], "images": list(WORD_KEYS), "both": list(trait.get("image_auto") or [])}[kind_of(trait)]


def share_of(value):
	return round(max(0.0, min(1.0, float(value))), 2)


def blend(images, words, share):
	dirs, sep, norm = {}, {}, {}
	for l in sorted(set(images["dirs"]) & set(words["dirs"])):
		d = share * images["dirs"][l] + (1 - share) * words["dirs"][l]
		nn = float(np.linalg.norm(d))
		dirs[l] = (d / nn).astype(np.float32) if nn > 1e-8 else np.zeros_like(d, dtype=np.float32)
		sep[l] = share * images["sep"][l] + (1 - share) * words["sep"][l]
		norm[l] = share * images["norm"][l] + (1 - share) * words["norm"][l]
	samples = {p: list(images["samples"].get(p) or []) + list(words["samples"].get(p) or []) for p in ("plus", "minus")}
	return {"dirs": dirs, "sep": sep, "norm": norm, "samples": samples}


def agreement(images, words, band):
	lo, hi = band
	cos = [float(images["dirs"][l] @ words["dirs"][l]) for l in images["dirs"] if l in words["dirs"] and lo <= l <= hi]
	return float(np.mean(cos)) if cos else 0.0


def prompt_of(trait):
	p = (trait or {}).get("image_prompt")
	return PROMPT if p is None else str(p).strip()


def counter(i, n, pole, path):
	return f"image {i}/{n} · {'+' if pole == 'plus' else '−'} side · {os.path.basename(path)}"


def need_side(pole, paths, used):
	if paths and not used:
		raise RuntimeError(f"none of the {len(paths)} image(s) of the {'+' if pole == 'plus' else '−'} side could be read")


def read_tag(prompt, cap):
	return f"{cap}|{prompt}"


def stop_words(prompt):
	return STOP | set(re.findall(r"[a-z]+", (prompt or "").lower()))


def store_images(tid, pole, sources, link=False, known=None):
	folder = image_dir(tid, pole)
	pairs = []
	for src in sources or []:
		src = os.path.abspath(src)
		if not os.path.isfile(src):
			if IP.same_path(src) in (known or {}):
				pairs.append((src, known[IP.same_path(src)]))
			continue
		if os.path.normcase(os.path.dirname(src)) == os.path.normcase(os.path.abspath(folder)):
			pairs.append((src, os.path.basename(src)))
			continue
		if link:
			pairs.append((src, src.replace("\\", "/")))
			continue
		os.makedirs(folder, exist_ok=True)
		base, ext = os.path.splitext(os.path.basename(src))
		name, n = base + ext, 1
		while os.path.exists(os.path.join(folder, name)):
			n += 1
			name = f"{base}_{n}{ext}"
		shutil.copy2(src, os.path.join(folder, name))
		pairs.append((src, name))
	return pairs


def extract_layers(band, n_layer):
	lo, hi = band
	return list(range(max(1, lo - 2), min(n_layer - 1, hi) + 1))


def aggregate(caps, rows, layers, fold=None):
	out = {"sums": {}, "norms": {}, "n": len(rows)}
	for l in layers:
		h = caps[l][[r for r in rows if r < len(caps[l])]].astype(np.float64)
		h = fold(h) if fold else h
		out["sums"][l] = h.sum(0)
		out["norms"][l] = float(np.linalg.norm(h, axis=1).sum())
	return out


def save_reads(path, entries):
	if not entries:
		return
	arrays, meta = {}, []
	for i, e in enumerate(entries):
		layers = sorted(e["agg"]["sums"])
		arrays[f"s{i}"] = np.stack([e["agg"]["sums"][l] for l in layers]).astype(np.float32)
		arrays[f"n{i}"] = np.array([e["agg"]["norms"][l] for l in layers], dtype=np.float64)
		meta.append({"pole": e["pole"], "name": e["name"], "size": e["size"], "mtime": e["mtime"], "rows": e["agg"]["n"], "layers": layers, "tag": e.get("tag", "")})
	arrays["meta"] = np.array(json.dumps(meta))
	with config.writing(path, "wb") as f:
		np.savez_compressed(f, **arrays)


def load_reads(path):
	if not os.path.isfile(path):
		return {}
	out = {}
	try:
		with np.load(path) as z:
			meta = json.loads(str(z["meta"]))
			for i, m in enumerate(meta):
				s, n = z[f"s{i}"], z[f"n{i}"]
				agg = {"sums": {l: s[k].astype(np.float64) for k, l in enumerate(m["layers"])}, "norms": {l: float(n[k]) for k, l in enumerate(m["layers"])}, "n": m["rows"]}
				out[(m["pole"], m["name"])] = dict(m, agg=agg)
	except Exception:
		return {}
	return out


def extract(read, engine, plus, minus, band, stop=None, on_progress=None, weights=None, prompt=PROMPT):
	layers = extract_layers(band, engine.n_layer)
	sums = {p: {l: np.zeros(engine.n_embd, dtype=np.float64) for l in layers} for p in ("plus", "minus")}
	norms = {l: 0.0 for l in layers}
	counts = {"plus": 0, "minus": 0}
	total = len(plus) + len(minus) + 1
	done, span = 0, []
	used = {"plus": [], "minus": []}

	def add(pole, agg, w=1.0):
		w = w / max(1, agg["n"])
		for l in layers:
			sums[pole][l] += w * agg["sums"][l]
			norms[l] += w * agg["norms"][l]
		counts[pole] += w * agg["n"]

	for pole, paths in (("plus", plus), ("minus", minus)):
		for path in paths:
			check(stop)
			agg = read(path)
			if agg is not None:
				span.append(agg["n"])
				add(pole, agg, (weights or {}).get(path, 1.0))
				used[pole].append(path)
			done += 1
			if on_progress:
				on_progress(done / total)
		need_side(pole, paths, used[pole])
	empty = [p for p in ("plus", "minus") if not counts[p]]
	if empty:
		check(stop)
		toks = engine.chat_tokens([{"role": "user", "content": prompt}])
		engine.reset()
		engine.set_capture(layers)
		try:
			engine.decode(toks)
			caps = engine.pop_capture()
		finally:
			engine.set_capture(None)
			engine.reset()
		n = min(len(toks), int(round(sum(span) / max(1, len(span)))) or len(toks))
		add(empty[0], aggregate(caps, list(range(max(0, len(toks) - n), len(toks))), layers, engine.fold))
	if on_progress:
		on_progress(1.0)
	n = max(1, counts["plus"] + counts["minus"])
	dirs, sep, mean_norm = {}, {}, {}
	for l in layers:
		diff = sums["plus"][l] / max(1, counts["plus"]) - sums["minus"][l] / max(1, counts["minus"])
		mean_norm[l] = norms[l] / n
		sep[l] = float(np.linalg.norm(diff) / max(mean_norm[l], 1e-6))
		nn = float(np.linalg.norm(diff))
		dirs[l] = (diff / nn).astype(np.float32) if nn > 1e-8 else np.zeros(engine.n_embd, dtype=np.float32)
	return {"dirs": dirs, "sep": sep, "norm": mean_norm, "samples": {p: [os.path.basename(x) for x in paths] for p, paths in used.items() if paths}}


def extract_pairs(read, pairs, layers, stop=None, on_progress=None, weights=None, on_drop=None):
	units = {l: [] for l in layers}
	diffs, big, norms = ({l: 0.0 for l in layers} for _ in range(3))
	used, ws = [], []
	for k, pair in enumerate(pairs):
		aggs = []
		for path in pair:
			check(stop)
			aggs.append(read(path))
			if aggs[-1] is None or not aggs[-1]["n"]:
				break
		if on_progress:
			on_progress((k + 1) / (len(pairs) + 1))
		bad = next((i for i, agg in enumerate(aggs) if agg is None or not agg["n"]), None)
		if bad is not None:
			if on_drop:
				on_drop(IP.SIDES[1 - bad], pair[1 - bad], f"its pair could not be read: {os.path.basename(pair[bad])}")
			continue
		a, b = aggs
		d = {l: a["sums"][l] / a["n"] - b["sums"][l] / b["n"] for l in layers}
		size = {l: float(np.linalg.norm(d[l])) for l in layers}
		if not all(np.isfinite(v) for v in size.values()) or max(size.values()) < 1e-8:
			if on_drop:
				for side, path in zip(IP.SIDES, pair):
					on_drop(side, path, "nothing differs inside this pair")
			continue
		w = max((weights or {}).get(path, 1.0) for path in pair)
		used.append(pair)
		ws.append(w)
		for l in layers:
			units[l].append((d[l] / max(size[l], 1e-12)).astype(np.float32))
			diffs[l] = diffs[l] + w * d[l]
			big[l] = big[l] + w * size[l] * d[l]
			norms[l] += w * (a["norms"][l] / a["n"] + b["norms"][l] / b["n"])
	if not used:
		raise RuntimeError("none of its pairs of images can be used (the reasons are in TRACE)")
	total = sum(ws)
	dirs, sep, norm, cos = {}, {}, {}, []
	for l in layers:
		u = np.stack(units[l])
		length = float(np.linalg.norm(big[l]))
		dirs[l] = (big[l] / length).astype(np.float32) if length > 0 else np.zeros_like(u[0])
		norm[l] = norms[l] / (2 * total)
		sep[l] = max(0.0, float(diffs[l] @ dirs[l]) / total) / max(norm[l], 1e-6)
		cos.append(u @ dirs[l])
	if on_progress:
		on_progress(1.0)
	against = [pair for pair, c in zip(used, np.mean(cos, axis=0)) if c < 0]
	samples = {side: [os.path.basename(pair[i]) for pair in used] for i, side in enumerate(IP.SIDES)}
	return {"dirs": dirs, "sep": sep, "norm": norm, "samples": samples}, used, against


def rows_of(spans, where):
	first = next((i for i, s in enumerate(spans) if s[0] == "image"), None)
	out = []
	for i, (kind, at, n) in enumerate(spans):
		if where == "all" or (kind == "image" and where in ("image", "both")) or (kind == "text" and first is not None and i > first and where in ("after", "both")):
			out += range(at, at + n)
	return out


@torch.no_grad()
def profile(readout, caps, rows, layers):
	acc = torch.zeros(readout.n_vocab, device=readout.device, dtype=torch.float32)
	count = 0
	for l in layers:
		h = caps.get(l)
		if h is None:
			continue
		sel = [r for r in rows if r < len(h)]
		if not sel:
			continue
		h = h[sel]
		for s in range(0, len(h), CHUNK):
			lp = readout.logprobs(h[s:s + CHUNK], l)
			acc += lp.exp().sum(0)
			count += lp.shape[0]
	return acc / max(count, 1)


def top_tokens(p, strings, mask, k=12):
	idx = p.masked_fill(~mask, 0).topk(k).indices.tolist()
	return [strings[i].strip() for i in idx]


def contrast(p_plus, p_minus, strings, mask, top=TOP, stop=STOP):
	out = {}
	for pole, a, b in (("plus", p_plus, p_minus), ("minus", p_minus, p_plus)):
		cand = a.masked_fill(~mask, 0).topk(POOL).indices
		la, lb = torch.log(a[cand] + EPS), torch.log(b[cand] + EPS)
		score = 2 * la - lb
		keep = (la - lb) > 0
		order = cand[keep][score[keep].argsort(descending=True)].tolist()
		words, seen = [], set()
		for i in order:
			w = strings[i].strip().lower()
			if w in seen or w in stop:
				continue
			seen.add(w)
			words.append(w)
			if len(words) >= top:
				break
		out[pole] = words
	return out
