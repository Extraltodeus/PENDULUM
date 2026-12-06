import numpy as np
import torch

from hypno import wordmap as WM

CLOUD_N = 2400
EDGE_N = 40
SPOT_K = 8
TOP_N = 3
NEAR_N = 300
SEED = 7
MAP_D = 3
RIM = 0.35
REGIONS = 16
REGION_FIT = 30000
REGION_STEPS = 30
REGION_WORDS = 3
POLE_N = 40
POLE_WORDS = 3


class Axes:
	def __init__(self, s, A, wm):
		self.A = A
		self.wm = wm
		self.F = A.float()
		self.At = self.F.T.contiguous()
		self.keep = s.token_mask(A.device).float()
		self.G = None
		self.full = True
		if wm is not None:
			g, self.full = wm
			G = torch.zeros(self.At.shape[0], MAP_D, dtype=torch.float32)
			n = min(len(g), self.At.shape[0])
			G[:n] = torch.as_tensor(np.nan_to_num(g[:n]))
			r = G.norm(dim=1, keepdim=True)
			G = torch.where(r > 1.0, G / r.clamp_min(1e-6) * (1.0 + RIM * torch.tanh((r - 1.0) / RIM)), G)
			self.G = G.to(self.At.device)
		self.aug = torch.cat([self.At, shown(self.G)], 1) if self.G is not None else self.At
		self.true = torch.cat([self.At, self.G], 1) if self.G is not None else self.At
		self.gdim = MAP_D if self.G is not None else 0

	def rows(self, ids):
		return self.aug[torch.as_tensor(ids, device=self.aug.device)]

	def tags(self):
		return {"gdim": self.gdim, "map_full": self.full}


def axes(s):
	A = s.axis_stack
	if A is None:
		return None
	wm = word_map(s)
	c = getattr(s, "space_axes", None)
	if c is None or c.A is not A or c.wm is not wm:
		c = Axes(s, A, wm)
		s.space_axes = c
	return c


def word_map(s):
	W = getattr(getattr(s, "readout", None), "W", None)
	key = (s.profile_dir, int(W.shape[0])) if W is not None and s.profile_dir else None
	c = getattr(s, "word_map_cache", None)
	if c is None or c[0] != key:
		c = (key, WM.load(key[0], key[1]) if key else None)
		s.word_map_cache = c
	return c[1]


def shown(G):
	return G.sign() * G * G


def root(x):
	return x.sign() * x.abs().sqrt()


def build_map(s, stop=None, progress=None):
	W = s.readout.W
	pool = torch.nonzero(s.token_mask(W.device)[:W.shape[0]]).flatten()
	old = word_map(s)
	if old is not None and not old[1] and WM.gpu_plan(W, min(len(pool), WM.LAND_GPU)) is None:
		return {"n": int(len(pool)), "device": "cpu", "kept": True}
	try:
		g, full, where = WM.build(W, pool, stop, progress)
	finally:
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
	WM.save(s.profile_dir, g, full)
	s.word_map_cache = ((s.profile_dir, int(W.shape[0])), (g, full))
	return {"n": int(len(pool)), "device": where, "full": full}


def spots(c, p):
	v, idx = (p.to(c.keep.device) * c.keep).topk(SPOT_K, dim=-1)
	w = v / v.sum(-1, keepdim=True).clamp_min(1e-12)
	pos = (w[..., None] * c.At[idx]).sum(-2)
	if c.G is None:
		return pos, idx[..., :TOP_N]
	g = c.G[idx]
	cost = ((g[..., :, None, :] - g[..., None, :, :]).norm(dim=-1) * w[..., None, :]).sum(-1)
	mid = torch.gather(g, -2, cost.argmin(-1)[..., None, None].expand(*g.shape[:-2], 1, MAP_D)).squeeze(-2)
	return torch.cat([pos, shown(mid)], -1), idx[..., :TOP_N]


def tops(s, idx):
	rows = idx.cpu().tolist()
	return {"ids": rows, "str": [[s.strings[i].strip() for i in r] for r in rows]}


def readable(s, i):
	w = s.strings[i].strip()
	return w if len(w) >= 3 and w[0].isalpha() else ""


def pick_words(s, ids, n):
	out, seen = [], set()
	for i in ids:
		w = readable(s, int(i))
		if w and w.casefold() not in seen:
			seen.add(w.casefold())
			out.append(w)
			if len(out) >= n:
				break
	return out


@torch.no_grad()
def regions(s, c, k):
	if c.G is None or k <= 0:
		return []
	cached = getattr(c, "region_cache", None)
	if cached is not None and cached[0] == k:
		return cached[1]
	pool = torch.nonzero(c.keep > 0).flatten().cpu()
	X = c.G.cpu()[pool]
	k = min(k, len(X))
	if k <= 0:
		return []
	rng = np.random.default_rng(SEED)
	fit = X[torch.as_tensor(rng.choice(len(X), min(len(X), REGION_FIT), replace=False))]
	C = fit[torch.as_tensor(rng.choice(len(fit), k, replace=False))].clone()
	for _ in range(REGION_STEPS):
		a = torch.cdist(fit, C).argmin(1)
		n = torch.zeros(k).index_add_(0, a, torch.ones(len(fit)))
		S = torch.zeros(k, MAP_D).index_add_(0, a, fit)
		C = torch.where(n[:, None] > 0, S / n.clamp_min(1)[:, None], C)
	share = torch.bincount(torch.cdist(X, C).argmin(1), minlength=k).float() / len(X)
	eng = getattr(s, "english", None)
	ok = eng.cpu()[pool] if isinstance(eng, torch.Tensor) and len(eng) >= int(pool.max()) + 1 else torch.ones(len(pool), dtype=torch.bool)
	out = []
	for j in range(k):
		d = (X - C[j]).norm(dim=1).masked_fill(~ok, float("inf"))
		words = pick_words(s, pool[d.topk(min(60, len(d)), largest=False).indices].tolist(), REGION_WORDS)
		if words:
			out.append({"g": shown(C[j]).numpy().round(5).tolist(), "words": words, "share": round(float(share[j]), 4)})
	c.region_cache = (k, out)
	return out


@torch.no_grad()
def poles(s, c, tids):
	if c.G is None:
		return {}
	cached = getattr(c, "pole_cache", None)
	if cached is not None:
		return cached
	out = {}
	off = c.keep == 0
	for j, t in enumerate(tids):
		row = c.F[j].masked_fill(off, float("nan"))
		ends = {}
		for side, vals in (("plus", row), ("minus", -row)):
			idx = vals.nan_to_num(float("-inf")).topk(POLE_N).indices
			g = c.G[idx]
			mid = g[torch.cdist(g, g).sum(1).argmin()]
			ends[side] = shown(mid).cpu().numpy().round(5).tolist()
			ends[side[0] + "w"] = pick_words(s, idx.tolist(), POLE_WORDS)
		out[t] = ends
	c.pole_cache = out
	return out


def cloud(s, n=CLOUD_N, nreg=REGIONS):
	c = axes(s)
	if c is None or not s.scorer or not s.scorer.ids:
		return {"tids": [], "ids": [], "str": [], "edge": [], "s": []}
	A = c.F
	pool = torch.nonzero(s.token_mask(A.device)).flatten()
	if not len(pool):
		return {"tids": list(s.scorer.ids), "ids": [], "str": [], "edge": [], "s": [], **c.tags()}
	sc = A[:, pool]
	k = min(EDGE_N, len(pool))
	edge = set()
	for row in sc:
		edge.update(pool[row.topk(k).indices].tolist())
		edge.update(pool[(-row).topk(k).indices].tolist())
	rest = np.setdiff1d(pool.cpu().numpy(), np.fromiter(edge, dtype=np.int64))
	fill = np.random.default_rng(SEED).choice(rest, size=min(len(rest), max(0, n - len(edge))), replace=False) if len(rest) else np.zeros(0, dtype=np.int64)
	ids = sorted(edge | {int(i) for i in fill})
	pts = c.rows(ids).cpu().numpy()
	return {"tids": list(s.scorer.ids), "ids": ids, "str": [s.strings[i].strip() for i in ids], "edge": [i in edge for i in ids], "s": pts.round(5).tolist(), "regions": regions(s, c, int(nreg)), "poles": poles(s, c, list(s.scorer.ids)), **c.tags()}


def point(s, i, c=None):
	c = c or axes(s)
	if c is None or not 0 <= int(i) < c.A.shape[1]:
		return None
	return c.rows([int(i)])[0].cpu().numpy().round(5).tolist()


@torch.no_grad()
def live(s, layers, tok):
	c = axes(s)
	last = getattr(s.readout, "last", None)
	if c is None or last is None:
		return None
	logits, lse = last
	pos, idx = spots(c, (logits.float() - lse.float()).exp())
	return {"layers": list(layers), "path": pos.cpu().numpy().round(5).tolist(), "tok": point(s, tok, c), "top": tops(s, idx)}


@torch.no_grad()
def compare(s, reply, i):
	c = axes(s)
	if c is None:
		raise RuntimeError("no measured lever: the embedding space has no axes")
	if not s.history or s.history[-1]["role"] != "assistant":
		raise RuntimeError("no finished reply to read again")
	reply = [int(t) for t in reply]
	if not 0 <= i < len(reply):
		raise RuntimeError("this token is not in the last reply")
	toks = s.prompt_tokens(s.history[:-1])[0] + reply[:i + 1]
	eng = s.engine
	layers = list(range(eng.n_layer))
	out = {}
	try:
		for key, vec in (("with", s.current_vectors or None), ("without", None)):
			eng.set_capture(None)
			eng.set_steering(vec)
			eng.reset()
			eng.decode(toks[:-1], logits="none")
			eng.set_capture(layers)
			eng.decode(toks[-1:], logits="last")
			caps = eng.pop_capture()
			eng.set_capture(None)
			H = np.stack([caps[l][-1] for l in layers])
			lp = s.readout.layers_logprobs(H, layers)
			pos, idx = spots(c, lp.exp())
			out[key] = pos.cpu().numpy().round(5).tolist()
			out[key + "_top"] = tops(s, idx)
	finally:
		eng.set_capture(None)
		eng.reset()
		s.resteer()
	return {"i": int(i), "tid": reply[i], "layers": layers, **out}


@torch.no_grad()
def near(s, v, scale, n=NEAR_N):
	c = axes(s)
	if c is None or not s.scorer or not s.scorer.ids:
		return None
	T = c.true
	v = torch.as_tensor(v, dtype=torch.float32, device=T.device)
	sc = torch.as_tensor(scale, dtype=torch.float32, device=T.device).clamp_min(1e-6)
	if v.shape[0] != T.shape[1] or sc.shape[0] != T.shape[1]:
		return None
	L = c.At.shape[1]
	if c.gdim:
		v = torch.cat([v[:L], root(v[L:])])
		sc = torch.cat([sc[:L], root(sc[L:])])
	d = (((T - v) / sc) ** 2).sum(1).masked_fill(c.keep == 0, float("inf"))
	ids = d.topk(min(n, int((c.keep > 0).sum())), largest=False).indices.tolist()
	return {"tids": list(s.scorer.ids), "ids": ids, "str": [s.strings[i].strip() for i in ids], "edge": [False] * len(ids), "s": c.rows(ids).cpu().numpy().round(5).tolist(), **c.tags()}


@torch.no_grad()
def model(s):
	c = axes(s)
	if c is None or not s.scorer or not s.scorer.ids:
		return None
	now, base = s.token_tags()
	plain, steered = (base, now) if base else (now, None)

	def where(p):
		if not isinstance(p, torch.Tensor):
			return None
		pos, idx = spots(c, p.float()[None])
		return {"v": pos[0].cpu().numpy().round(5).tolist(), "top": tops(s, idx)["str"][0]}

	return {"tids": list(s.scorer.ids), "model": where(s.pmeans.get(plain)) if plain else None, "now": where(s.pmeans.get(steered)) if steered else None, "neutral": where((s.reference or {}).get("pmean")), "tags": [plain, steered], **c.tags()}
