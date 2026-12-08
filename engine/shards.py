import os
import re
import struct

NUMBERED = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)
DEPTH = 2
CACHE = {}


def counts(path):
	try:
		with open(path, "rb") as f:
			head = f.read(24)
	except OSError:
		return None
	if len(head) < 24 or head[:4] != b"GGUF":
		return None
	_version, n_tensors, n_kv = struct.unpack_from("<IQQ", head, 4)
	return n_tensors, n_kv


def header(path):
	try:
		st = os.stat(path)
	except OSError:
		return None
	key = (os.path.normcase(os.path.abspath(path)), st.st_size, int(st.st_mtime))
	if key in CACHE:
		return CACHE[key]
	from engine.ggufio import GGUFFile

	CACHE[key] = None
	try:
		g = GGUFFile(path)
	except Exception:
		return None
	try:
		CACHE[key] = {"no": int(g.get("split.no", 0) or 0), "count": int(g.get("split.count", 0) or 0), "total": int(g.get("split.tensors.count", 0) or 0), "tensors": len(g.tensors), "size": st.st_size}
	finally:
		g.close()
	return CACHE[key]


def siblings(path, head):
	m = NUMBERED.match(os.path.basename(path))
	if not m or head["count"] < 2 or int(m.group(2)) != head["no"] + 1 or int(m.group(3)) != head["count"]:
		return {}
	folder = os.path.dirname(os.path.abspath(path))
	return {i: os.path.join(folder, f"{m.group(1)}-{i + 1:05d}-of-{head['count']:05d}.gguf") for i in range(head["count"]) if i != head["no"]}


def missing(path):
	head = header(path) if path else None
	if not head or head["no"]:
		return {}
	return {i: p for i, p in siblings(path, head).items() if not os.path.isfile(p)}


def walk(folder, depth=DEPTH):
	for base, dirs, files in os.walk(folder):
		rel = os.path.relpath(base, folder)
		if rel != "." and rel.count(os.sep) + 1 >= depth:
			dirs[:] = []
		for name in files:
			if name.lower().endswith(".gguf"):
				yield os.path.join(base, name)


def find(path):
	gone = missing(path)
	if not gone:
		return []
	head = header(path)
	room = head["total"] - head["tensors"]
	best = {}
	for cand in walk(os.path.dirname(os.path.abspath(path))):
		c = counts(cand)
		if not c or not 0 < c[0] <= room:
			continue
		h = header(cand)
		if not h or h["no"] not in gone or (h["count"], h["total"]) != (head["count"], head["total"]):
			continue
		if h["no"] not in best or (h["size"], cand) > best[h["no"]]:
			best[h["no"]] = (h["size"], cand)
	return [best[i][1] for i in sorted(best)]


def chosen(path, choices=None):
	return [p for p in (choices or {}).get(path) or [] if os.path.isfile(p)]


def pick(path, choices=None):
	if not path:
		return []
	return chosen(path, choices) or find(path)


def lacking(path, shards):
	gone = missing(path)
	if not gone or shards:
		return ""
	head = header(path)
	names = ", ".join(os.path.basename(p) for p in gone.values())
	return f"{os.path.basename(path)} is file 1 of {head['count']} and the rest is not there: {names} not found next to it, and no file under its folder holds the missing part. Right-click the model → CHOOSE EXTRA FILES… to point at it (what llama.cpp calls --shard or --ple)"


def args(shards):
	return [a for p in shards or [] for a in ("--shard", p)]


def text(shards):
	return ", ".join(f"{os.path.basename(p)} ({os.path.getsize(p) / 2**30:.2f} GB)" if os.path.isfile(p) else os.path.basename(p) for p in shards or [])
