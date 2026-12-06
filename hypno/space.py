import numpy as np
import torch

from hypno import wordmap as WM
from persona import levers as LV
from persona import mix as MX

CLOUD_N = 2400
EDGE_N = 40
SPOT_K = 8
TOP_N = 3
NEAR_N = 300
SEED = 7
MAP_D = 3


class Axes:
	def __init__(self, s, tids, A, by, wm):
		self.tids = list(tids)
		self.by = dict(by)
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
			self.G = G.to(self.At.device)
		self.aug = torch.cat([self.At, shown(self.G)], 1) if self.G is not None else self.At
		self.true = torch.cat([self.At, self.G], 1) if self.G is not None else self.At
		self.gdim = MAP_D if self.G is not None else 0

	def rows(self, ids):
		return self.aug[torch.as_tensor(ids, device=self.aug.device)]

	def tags(self):
		return {"gdim": self.gdim, "map_full": self.full, "by": self.by}


def row_norms(s, W):
	c = getattr(s, "space_row_norms", None)
	if c is None or c[0] is not W:
		norms = torch.empty(W.shape[0], device=W.device, dtype=torch.float32)
		for a in range(0, W.shape[0], 32768):
			norms[a:a + 32768] = W[a:a + 32768].float().norm(dim=-1)
		c = (W, norms.clamp_min(1e-8))
		s.space_row_norms = c
	return c[1]


def lever_key(t, lv):
	return (t, id(lv.get("dirs")), id(lv.get("norm")), tuple(lv.get("layers") or []), tuple(sorted((str(k), float(v)) for k, v in (lv.get("weights") or {}).items())))


@torch.no_grad()
def push_axis(ro, lv, norms):
	u = None
	for l, v in LV.unit_vectors(lv).items():
		x = ro.transport(torch.as_tensor(np.asarray(v, dtype=np.float32), device=ro.device), int(l)).float()
		u = x if u is None else u + x
	if u is None:
		return None
	u = u * ro.gamma
	n = float(u.norm())
	if n < 1e-8:
		return None
	return (ro.W @ (u / n).to(ro.W.dtype)).float() / norms


def lever_axes(s):
	ro = getattr(s, "readout", None)
	W = getattr(ro, "W", None)
	if W is None:
		return None
	measured = list(s.scorer.ids) if s.scorer and s.axis_stack is not None else []
	built = {t: lv for t, lv in (getattr(s, "levers", None) or {}).items() if isinstance(lv, dict) and lv.get("dirs") and lv.get("layers") and not MX.fixed(lv)}
	order = [d["id"] for d in s.defs if d["id"] in built or d["id"] in measured]
	key = (id(W), id(s.axis_stack), tuple(lever_key(t, built[t]) if t in built else (t,) for t in order))
	c = getattr(s, "lever_axes_cache", None)
	if c is not None and c[0] == key:
		return c[1]
	norms = row_norms(s, W)
	rows, by = [], {}
	for t in order:
		a = push_axis(ro, built[t], norms) if t in built else None
		if a is not None:
			by[t] = "push"
		elif t in measured:
			a = s.axis_stack[measured.index(t)].float()
			by[t] = "words"
		else:
			continue
		rows.append(a)
	res = ([t for t in order if t in by], torch.stack(rows).half() if rows else None, by)
	s.lever_axes_cache = (key, res)
	return res


def axes(s):
	la = lever_axes(s)
	if la is None or la[1] is None:
		return None
	tids, A, by = la
	wm = word_map(s)
	c = getattr(s, "space_axes", None)
	if c is None or c.A is not A or c.wm is not wm:
		c = Axes(s, tids, A, by, wm)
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


def cloud(s, n=CLOUD_N):
	c = axes(s)
	if c is None or not c.tids:
		return {"tids": [], "ids": [], "str": [], "edge": [], "s": []}
	A = c.F
	pool = torch.nonzero(s.token_mask(A.device)).flatten()
	if not len(pool):
		return {"tids": list(c.tids), "ids": [], "str": [], "edge": [], "s": [], **c.tags()}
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
	return {"tids": list(c.tids), "ids": ids, "str": [s.strings[i].strip() for i in ids], "edge": [i in edge for i in ids], "s": pts.round(5).tolist(), **c.tags()}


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
		raise RuntimeError("no lever to draw yet: the embedding space has no axes")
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
	if c is None or not c.tids:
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
	return {"tids": list(c.tids), "ids": ids, "str": [s.strings[i].strip() for i in ids], "edge": [False] * len(ids), "s": c.rows(ids).cpu().numpy().round(5).tolist(), **c.tags()}


@torch.no_grad()
def model(s):
	c = axes(s)
	if c is None or not c.tids:
		return None
	now, base = s.token_tags()
	plain, steered = (base, now) if base else (now, None)

	def where(p):
		if not isinstance(p, torch.Tensor):
			return None
		pos, idx = spots(c, p.float()[None])
		return {"v": pos[0].cpu().numpy().round(5).tolist(), "top": tops(s, idx)["str"][0]}

	return {"tids": list(c.tids), "model": where(s.pmeans.get(plain)) if plain else None, "now": where(s.pmeans.get(steered)) if steered else None, "neutral": where((s.reference or {}).get("pmean")), "tags": [plain, steered], **c.tags()}
