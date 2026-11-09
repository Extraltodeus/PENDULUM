import numpy as np

MODES = ("sum", "decoupled")
RIDGE = 0.1
CFG = {"mode": "sum", "mult": {}, "within": None}


def configure(mode="sum", mult=None):
	new = {"mode": mode if mode in MODES else "sum", "mult": {k: float(v) for k, v in (mult or {}).items() if abs(float(v) - 1.0) > 1e-9}}
	changed = any(CFG[k] != v for k, v in new.items())
	CFG.update(new)
	return changed


def within(ids):
	CFG["within"] = None if ids is None else set(ids)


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


def table(levers, ids, unit_vectors):
	layers = {}
	for tid in ids:
		for l, v in unit_vectors(levers[tid]).items():
			layers.setdefault(l, []).append((tid, np.asarray(v, dtype=np.float64)))
	out = {tid: {} for tid in ids}
	for l, rows in layers.items():
		V = np.stack([v for _t, v in rows])
		D = duals(V) if CFG["mode"] == "decoupled" else V
		for (tid, _v), d in zip(rows, D):
			out[tid][l] = d
	return out


def separate(levers, strengths, unit_vectors, gain, scale=1.0):
	tab = table(levers, group(levers, strengths), unit_vectors)
	out = {}
	for tid, s in strengths.items():
		lever = levers.get(tid)
		if not lever or not s:
			continue
		g = gain(lever) * s * scale * CFG["mult"].get(tid, 1.0)
		rows = tab[tid] if tid in tab else {l: np.asarray(v, dtype=np.float64) for l, v in unit_vectors(lever).items()}
		out[tid] = {l: (g * v).astype(np.float32) for l, v in rows.items()}
	return out


def combine(levers, strengths, unit_vectors, gain, scale=1.0):
	out = {}
	for rows in separate(levers, strengths, unit_vectors, gain, scale).values():
		for l, v in rows.items():
			out[l] = out[l] + v if l in out else v.copy()
	return out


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
