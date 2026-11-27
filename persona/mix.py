import numpy as np

MODES = ("sum", "decoupled", "capped", "sum_clamped", "dec_clamped")
DUAL = ("decoupled", "capped", "dec_clamped")
CLAMPED = ("sum_clamped", "dec_clamped")
RIDGE = 0.1
CFG = {"mode": "sum", "mult": {}, "within": None, "doses": None, "off": set()}


def configure(mode="sum", mult=None):
	new = {"mode": mode if mode in MODES else "sum", "mult": {k: float(v) for k, v in (mult or {}).items() if abs(float(v) - 1.0) > 1e-9}}
	changed = any(CFG[k] != v for k, v in new.items())
	CFG.update(new)
	return changed


def within(ids, off=None):
	CFG["within"] = None if ids is None else set(ids)
	CFG["off"] = set() if ids is None else {int(l) for l in off or ()}
	CFG["doses"] = {t: float(s) for t, s in ids.items()} if isinstance(ids, dict) else None


def fixed(lever):
	return lever.get("kind") == "optimized"


def duals(V, ridge=RIDGE):
	V = np.asarray(V, dtype=np.float64)
	n = np.linalg.norm(V, axis=1)
	keep = n > 1e-9
	if keep.sum() < 2:
		return V
	U = V[keep] / n[keep, None]
	W = (1.0 + ridge) * np.linalg.solve(U @ U.T + ridge * np.eye(len(U)), U)
	out = V.copy()
	out[keep] = n[keep, None] * W
	return out


def group(levers, strengths):
	ids = {t for t, s in strengths.items() if s and levers.get(t)}
	if CFG["within"]:
		ids |= {t for t in CFG["within"] if levers.get(t)}
	return sorted(t for t in ids if not fixed(levers[t]))


def table(levers, ids, unit_vectors, mode=None):
	mode = mode or CFG["mode"]
	layers = {}
	for tid in ids:
		for l, v in unit_vectors(levers[tid]).items():
			if l in CFG["off"]:
				continue
			layers.setdefault(l, []).append((tid, np.asarray(v, dtype=np.float64)))
	out = {tid: {} for tid in ids}
	for l, rows in layers.items():
		V = np.stack([v for _t, v in rows])
		D = duals(V) if mode in DUAL else V
		for (tid, _v), d in zip(rows, D):
			out[tid][l] = d
	return out


def caps(levers, tab, doses, unit_vectors, gain):
	total, top = {}, {}
	for tid, s in doses.items():
		lever = levers.get(tid)
		if not lever or not s or tid not in tab:
			continue
		g = gain(lever) * s * CFG["mult"].get(tid, 1.0)
		for l, v in unit_vectors(lever).items():
			if l not in tab[tid]:
				continue
			total[l] = total[l] + g * tab[tid][l] if l in total else g * tab[tid][l]
			top[l] = max(top.get(l, 0.0), abs(g) * float(np.linalg.norm(v)))
	out = {}
	for l, v in total.items():
		n = float(np.linalg.norm(v))
		if n > 1e-12 and top[l] < n:
			out[l] = top[l] / n
	return out


def clamps(levers, tab, doses, unit_vectors, gain):
	total, top = {}, {}
	for tid, s in doses.items():
		lever = levers.get(tid)
		if not lever or not s or tid not in tab:
			continue
		g = gain(lever) * s * CFG["mult"].get(tid, 1.0)
		for l, v in unit_vectors(lever).items():
			if l not in tab[tid]:
				continue
			total[l] = total[l] + g * tab[tid][l] if l in total else g * tab[tid][l]
			own = np.abs(g * np.asarray(v, dtype=np.float64))
			top[l] = np.maximum(top[l], own) if l in top else own
	out = {}
	for l, v in total.items():
		a = np.abs(v)
		over = a > top[l] + 1e-12
		if over.any():
			out[l] = np.where(over, top[l] / np.maximum(a, 1e-12), 1.0)
	return out


def clamp_kept(levers, tab, doses, unit_vectors, gain, fac):
	total = {}
	for tid, s in doses.items():
		lever = levers.get(tid)
		if not lever or not s or tid not in tab:
			continue
		g = gain(lever) * s * CFG["mult"].get(tid, 1.0)
		for l, v in tab[tid].items():
			total[l] = total[l] + g * v if l in total else g * v
	return {l: float(np.linalg.norm(total[l] * f)) / max(float(np.linalg.norm(total[l])), 1e-12) for l, f in fac.items() if l in total}


def cuts(levers, tab, doses, unit_vectors, gain):
	if CFG["mode"] == "capped":
		return caps(levers, tab, doses, unit_vectors, gain)
	if CFG["mode"] in CLAMPED:
		return clamps(levers, tab, doses, unit_vectors, gain)
	return {}


def separate(levers, strengths, unit_vectors, gain, scale=1.0):
	tab = table(levers, group(levers, strengths), unit_vectors)
	cut = cuts(levers, tab, CFG["doses"] or strengths, unit_vectors, gain)
	out = {}
	for tid, s in strengths.items():
		lever = levers.get(tid)
		if not lever or not s:
			continue
		g = gain(lever) * s * scale * CFG["mult"].get(tid, 1.0)
		if tid in tab:
			out[tid] = {l: (g * cut.get(l, 1.0) * v).astype(np.float32) for l, v in tab[tid].items()}
		else:
			out[tid] = {l: (g * np.asarray(v, dtype=np.float64)).astype(np.float32) for l, v in unit_vectors(lever).items() if l not in CFG["off"]}
	return out


def combine(levers, strengths, unit_vectors, gain, scale=1.0):
	out = {}
	for rows in separate(levers, strengths, unit_vectors, gain, scale).values():
		for l, v in rows.items():
			out[l] = out[l] + v if l in out else v.copy()
	return out


def share(levers, strengths, unit_vectors, gain):
	tab = table(levers, group(levers, strengths), unit_vectors)
	doses = CFG["doses"] or strengths
	cut = cuts(levers, tab, doses, unit_vectors, gain)
	if not cut:
		return 1.0
	if CFG["mode"] == "capped":
		return min(cut.values())
	total = {}
	for tid, s in doses.items():
		lever = levers.get(tid)
		if not lever or not s or tid not in tab:
			continue
		g = gain(lever) * s * CFG["mult"].get(tid, 1.0)
		for l, v in tab[tid].items():
			total[l] = total[l] + g * v if l in total else g * v
	return min(float(np.linalg.norm(total[l] * f)) / max(float(np.linalg.norm(total[l])), 1e-12) for l, f in cut.items() if l in total)


def gram(levers, ids, unit_vectors, mode="sum"):
	ids = [t for t in ids if levers.get(t) and not fixed(levers[t])]
	tab = table(levers, ids, unit_vectors, mode)
	own = {t: {l: np.asarray(v, dtype=np.float64) for l, v in unit_vectors(levers[t]).items()} for t in ids}
	n = len(ids)
	num, den = np.zeros((n, n)), np.zeros((n, n))
	for i, a in enumerate(ids):
		for j, b in enumerate(ids):
			for l, u in own[b].items():
				d = tab[a].get(l)
				if d is None:
					continue
				nu, nd = float(np.linalg.norm(u)), float(np.linalg.norm(own[a].get(l, d)))
				if nu < 1e-12 or nd < 1e-12:
					continue
				num[i, j] += float(d @ u) / (nu * nd)
				den[i, j] += 1.0
	return ids, np.divide(num, den, out=np.zeros_like(num), where=den > 0), den


def overlap(levers, ids, unit_vectors):
	layers = {}
	for tid in ids:
		lever = levers.get(tid)
		if lever and not fixed(lever):
			for l, v in unit_vectors(lever).items():
				layers.setdefault(l, []).append((tid, np.asarray(v, dtype=np.float64)))
	worst, best = 1.0, {}
	for rows in layers.values():
		if len(rows) < 2:
			continue
		V = np.stack([v for _t, v in rows])
		U = V / np.maximum(np.linalg.norm(V, axis=1), 1e-12)[:, None]
		G = U @ U.T
		worst = max(worst, float(np.linalg.eigvalsh(G)[-1]))
		for i in range(len(rows)):
			for j in range(i + 1, len(rows)):
				k = (rows[i][0], rows[j][0])
				if abs(G[i, j]) > abs(best.get(k, 0.0)):
					best[k] = float(G[i, j])
	return {"overcount": worst, "pairs": sorted(((a, b, c) for (a, b), c in best.items()), key=lambda p: -abs(p[2]))}

def pressure(levers, doses, unit_vectors, gain, mode):
	ids = [t for t, s in doses.items() if s and levers.get(t) and not fixed(levers[t])]
	tab = table(levers, ids, unit_vectors, mode)
	pieces, alone, total, top = {}, {}, {}, {}
	for t in ids:
		g = gain(levers[t]) * doses[t] * CFG["mult"].get(t, 1.0)
		own = unit_vectors(levers[t])
		pieces[t], alone[t] = {}, {}
		for l, v in tab[t].items():
			pieces[t][l] = g * np.asarray(v, dtype=np.float64)
			alone[t][l] = g * np.asarray(own[l], dtype=np.float64)
			total[l] = total[l] + pieces[t][l] if l in total else pieces[t][l].copy()
			top[l] = max(top.get(l, 0.0), float(np.linalg.norm(alone[t][l])))
	energy = sum(float(v @ v) for v in total.values()) or 1e-12
	pile = {l: float(np.linalg.norm(v)) / top[l] for l, v in total.items() if top.get(l, 0.0) > 1e-12}
	worst = max(pile, key=pile.get) if pile else None
	out = {}
	for t in ids:
		share = sum(float(pieces[t][l] @ total[l]) for l in pieces[t]) / energy
		size = np.sqrt(sum(float(v @ v) for v in pieces[t].values()))
		base = np.sqrt(sum(float(v @ v) for v in alone[t].values()))
		out[t] = {"share": share, "inflate": size / base if base > 1e-12 else 1.0}
	return {"pile": pile.get(worst, 1.0) if worst is not None else 1.0, "layer": worst, "levers": out}
