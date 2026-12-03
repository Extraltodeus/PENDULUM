import json
import os
import re

import config

FORMAT = 1
KEYS = ("dock", "rows_h", "cols_w")


def slug(name):
	s = re.sub(r'[<>:"/\|?*\x00-\x1f]+', "_", str(name)).strip(" .")
	return s[:100] or "layout"


class LayoutStore:
	def __init__(self, folder):
		self.folder = folder

	def paths(self):
		if not os.path.isdir(self.folder):
			return {}
		out = {}
		for e in os.scandir(self.folder):
			if e.is_file() and e.name.lower().endswith(".json"):
				out[os.path.splitext(e.name)[0]] = e.path
		return out

	def names(self):
		return sorted(self.paths(), key=str.lower)

	def read(self, path):
		try:
			with open(path, encoding="utf-8") as f:
				d = json.load(f)
		except (OSError, ValueError):
			return None
		return d if isinstance(d, dict) and isinstance(d.get("dock"), dict) else None

	def get(self, name):
		path = self.paths().get(name)
		return self.read(path) if path else None

	def path_of(self, name):
		return os.path.join(self.folder, slug(name) + ".json")

	def save(self, name, d):
		path = self.paths().get(name) or self.path_of(name)
		config.write_json(path, {"pendulum_layout": FORMAT, **{k: d.get(k) for k in KEYS}}, indent=1)
		return os.path.splitext(os.path.basename(path))[0]

	def free_name(self, base):
		have = {n.lower() for n in self.paths()}
		base = slug(base)
		name, k = base, 2
		while name.lower() in have:
			name, k = f"{base} ({k})", k + 1
		return name

	def delete(self, name):
		path = self.paths().get(name)
		if path is None:
			return False
		os.remove(path)
		return True

	def migrate(self, old):
		have = {n.lower() for n in self.paths()}
		for name, d in (old or {}).items():
			if isinstance(d, dict) and isinstance(d.get("dock"), dict) and slug(name).lower() not in have:
				self.save(name, d)
				have.add(slug(name).lower())
