import hashlib
import json
import os
import re

import config

SAMPLES = 512
BLOCK = 4096
NAME = "model.json"
KNOWN = {}


def read_json(path):
	try:
		with open(path, encoding="utf-8") as f:
			data = json.load(f)
	except (OSError, ValueError):
		return {}
	return data if isinstance(data, dict) else {}


def base_key(path, size=None):
	stem = re.sub(r"[^\w.\-]+", "_", os.path.splitext(os.path.basename(path))[0])[:80]
	return f"{stem}_{os.path.getsize(path) if size is None else size}"


def fingerprint(path):
	st = os.stat(path)
	key = (os.path.normcase(os.path.abspath(path)), st.st_size, st.st_mtime_ns)
	if key not in KNOWN:
		h = hashlib.sha1(str(st.st_size).encode())
		last = max(0, st.st_size - BLOCK)
		with open(path, "rb", buffering=0) as f:
			for i in range(SAMPLES):
				f.seek(last * i // (SAMPLES - 1))
				h.update(f.read(BLOCK))
		KNOWN[key] = h.hexdigest()
	return KNOWN[key]


def owner(folder):
	return read_json(os.path.join(folder, NAME))


def resolve(path):
	base = base_key(path)
	own = owner(os.path.join(config.PROFILES_DIR, base)).get("fingerprint")
	if not own:
		return base
	fp = fingerprint(path)
	return base if own == fp else f"{base}_{fp[:10]}"


def by_key(models):
	out = {}
	for m in models:
		if m.get("path"):
			out.setdefault(base_key(m["path"], m.get("size") or 0), []).append(m)
	return out


def model_of(folder, models, named):
	own = owner(folder)
	same = [m for m in models if m.get("path") and own.get("path") and config.same_dir(m["path"], own["path"])]
	if same:
		return same[0]
	twins = named.get(os.path.basename(folder)) or []
	return twins[0] if len(twins) == 1 and not own else None


def claim(path, family=""):
	folder = os.path.join(config.PROFILES_DIR, resolve(path))
	old = os.path.isfile(os.path.join(folder, "state.json"))
	own = owner(folder)
	data = {"fingerprint": fingerprint(path), "path": os.path.abspath(path).replace("\\", "/"), "family": family or own.get("family", "")}
	if own != data:
		config.write_json(os.path.join(folder, NAME), data, indent=1)
	return folder, old and not own
