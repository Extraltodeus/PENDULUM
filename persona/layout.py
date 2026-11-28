import numpy as np

PLACES = ("early", "band", "aim", "all")
WEIGHTS = ("uniform", "sep")
DEFAULT = {"place": "early", "weight": "uniform"}
FIELDS = ("layers", "weights", "gain", "kl", "gen_mult", "gen_by", "reads_as", "reads_as_minus")
LABELS = {"early": "EARLY", "band": "BAND", "aim": "AIM", "all": "ALL", "uniform": "UNIFORM", "sep": "SEP"}
TIPS = {
	"early": "each lever takes 7 layers in a row, looked for in the first 65% of the workspace band (as before): it pushes upstream so the change spreads through the rest of the band",
	"band": "each lever takes the 7 layers in a row where its trait separates the most, looked for in the whole workspace band",
	"aim": "each lever is placed where it measurably works best: windows of the band are tried at the same KL and read on the quick profile (its own trait moved, the others as little as possible), so where it sits and how many layers it takes are both measured, once per lever, when it is first used (about a minute) · a lever without words (images) is read through its own direction in the replies it makes",
	"all": "each lever acts on every layer of the workspace band, its push spread over all of them (same total force, calibrated like the others)",
	"uniform": "each layer of a lever gets the same share of its own activation size (as before)",
	"sep": "each layer of a lever gets a share weighted by how much the trait separates there (sep), same total force: more where the trait lives",
}


def clean(layout):
	layout = layout or {}
	return {"place": layout.get("place") if layout.get("place") in PLACES else DEFAULT["place"], "weight": layout.get("weight") if layout.get("weight") in WEIGHTS else DEFAULT["weight"]}


def key(layout):
	layout = clean(layout)
	return f"{layout['place']}/{layout['weight']}"


def of_key(k):
	place, _s, weight = (k or "").partition("/")
	return clean({"place": place, "weight": weight})


def is_default(layout):
	return key(layout) == key(DEFAULT)


def text(layout):
	layout = clean(layout)
	return f"{LABELS[layout['place']]} · {LABELS[layout['weight']]}"


def suffix(layout):
	layout = clean(layout)
	return "_".join(p for p in (layout["place"] if layout["place"] != "early" else "", "sep" if layout["weight"] == "sep" else "") if p)


def with_layout(name, layout):
	suf = suffix(layout)
	name = (name or "").strip()
	if not suf or name.lower().endswith("_" + suf) or name.lower() == suf:
		return name
	return f"{name}_{suf}" if name else suf


def weights(sep, layers, weight):
	if weight != "sep" or not layers:
		return None
	v = np.array([max(float(sep.get(l, 0.0)), 0.0) for l in layers])
	rms = float(np.sqrt(np.mean(v ** 2)))
	if rms < 1e-9:
		return None
	return {l: float(x / rms) for l, x in zip(layers, v)}


def fixed(lever):
	return lever.get("kind") == "optimized"


def stash(lever):
	cur = {k: lever[k] for k in FIELDS if k in lever}
	lever.setdefault("variants", {})[lever.get("layout", key(DEFAULT))] = cur


def step_back(old, now, k):
	if now is None or now.get("layout") != k or old.get("layout", key(DEFAULT)) == k or "gain" not in now:
		return old
	stash(now)
	out = dict(old, variants={**now["variants"], **(old.get("variants") or {})})
	out["variants"][k] = now["variants"][k]
	for part in ("dirs", "norm"):
		out[part] = {**(now.get(part) or {}), **(old.get(part) or {})}
	return out


def recall_ok(lever, k):
	v = (lever.get("variants") or {}).get(k)
	return bool(v and "gain" in v) or lever.get("layout") == k


def recall(lever, k):
	v = (lever.get("variants") or {}).get(k)
	if not v or "gain" not in v:
		return False
	for f in FIELDS:
		if f in v:
			lever[f] = v[f]
		else:
			lever.pop(f, None)
	lever["layout"] = k
	return True
