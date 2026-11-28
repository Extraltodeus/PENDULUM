import os

import numpy as np

import config
from hypno import modelkey as MK
from lens.match import family
from persona import levers as LV


def folders():
	try:
		return sorted(d for d in (os.path.join(config.PROFILES_DIR, n) for n in os.listdir(config.PROFILES_DIR)) if os.path.isdir(d))
	except OSError:
		return []


def offers(lid, fam, mine, models):
	out = []
	named = MK.by_key(models)
	for folder in folders():
		if not fam or config.same_dir(folder, mine):
			continue
		state = MK.read_json(os.path.join(folder, "state.json"))
		lever = (state.get("levers") or {}).get(lid) or {}
		if lever.get("kind") != "optimized" or lever.get("transferred") or state.get("version") != LV.VERSION:
			continue
		own, m = MK.owner(folder), MK.model_of(folder, models, named) or {}
		if (own.get("family") or family(m)) != fam:
			continue
		lora = (lever.get("lora") or {}).get("file")
		if lora and not os.path.isfile(os.path.join(folder, lora)):
			continue
		name = os.path.basename(m.get("path") or own.get("path") or folder)
		out.append({"folder": folder, "model": name, "sig": lever.get("sig"), "carrier": lever.get("carrier"), "layers": lever["layers"], "rank": (lever.get("lora") or {}).get("rank"), "kl": lever.get("kl"), "closed": lever.get("closed"), "lora": os.path.join(folder, lora) if lora else ""})
	return out


def read_lever(offer, lid):
	lever = dict(MK.read_json(os.path.join(offer["folder"], "state.json"))["levers"][lid])
	dirs = {}
	npz = os.path.join(offer["folder"], "levers.npz")
	if os.path.isfile(npz):
		with np.load(npz) as z:
			dirs = {int(k.rsplit("__", 1)[1]): z[k] for k in z.files if k.rsplit("__", 1)[0] == lid}
	if lever.get("carrier") != "lora" and not all(int(l) in dirs for l in lever["layers"]):
		raise RuntimeError(f"the vector of this goal is incomplete in the profile of {offer['model']}")
	lever.pop("variants", None)
	lever["norm"] = {int(k): float(v) for k, v in lever["norm"].items()}
	lever["sep"] = {int(k): float(v) for k, v in (lever.get("sep") or {}).items()}
	if lever.get("weights"):
		lever["weights"] = {int(k): float(v) for k, v in lever["weights"].items()}
	lever["dirs"] = dirs
	return lever
