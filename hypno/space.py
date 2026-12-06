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


def axes32(s):
	A = s.axis_stack
	if A is None:
		return None
	g = word_map(s)
	c = getattr(s, "space_axes", None)
	if c is None or c[0] is not A or c[4] is not g:
		At = A.float().T.contiguous()
		G = None
		if g is not None:
			G = torch.zeros(At.shape[0], MAP_D, dtype=torch.float32)
			n = min(len(g), At.shape[0])
			G[:n] = torch.as_tensor(np.nan_to_num(g[:n]))
			G = G.to(At.device)
		c = (A, A.float(), At, s.token_mask(A.device).float(), g, G, torch.cat([At, shown(G)], 1) if G is not None else At)
		s.space_axes = c
	return c[1]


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


def gdim(s):
	return MAP_D if s.space_axes[5] is not None else 0


def rows(s, ids):
	return s.space_axes[6][torch.as_tensor(ids, device=s.space_axes[6].device)]


def build_map(s, stop=None, progress=None):
	W = s.readout.W
	pool = torch.nonzero(s.token_mask(W.device)[:W.shape[0]]).flatten()
	g, where = WM.build(W, pool, stop, progress)
	WM.save(s.profile_dir, g)
	s.word_map_cache = ((s.profile_dir, int(W.shape[0])), g)
	s.space_axes = None
	return {"n": int(len(pool)), "device": where}


def spots(s, p):
	axes32(s)
	_A, _F, At, keep, _g, G, _aug = s.space_axes
	v, idx = (p.to(keep.device) * keep).topk(SPOT_K, dim=-1)
	w = v / v.sum(-1, keepdim=True).clamp_min(1e-12)
	pos = (w[..., None] * At[idx]).sum(-2)
	if G is None:
		return pos, idx[..., :TOP_N]
	g = G[idx]
	cost = ((g[..., :, None, :] - g[..., None, :, :]).norm(dim=-1) * w[..., None, :]).sum(-1)
	mid = torch.gather(g, -2, cost.argmin(-1)[..., None, None].expand(*g.shape[:-2], 1, MAP_D)).squeeze(-2)
	return torch.cat([pos, shown(mid)], -1), idx[..., :TOP_N]


def tops(s, idx):
	rows = idx.cpu().tolist()
	return {"ids": rows, "str": [[s.strings[i].strip() for i in r] for r in rows]}


def cloud(s, n=CLOUD_N):
	A = axes32(s)
	if A is None or not s.scorer or not s.scorer.ids:
		return {"tids": [], "ids": [], "str": [], "edge": [], "s": []}
	pool = torch.nonzero(s.token_mask(A.device)).flatten()
	if not len(pool):
		return {"tids": list(s.scorer.ids), "ids": [], "str": [], "edge": [], "s": [], "gdim": gdim(s)}
	sc = A[:, pool]
	k = min(EDGE_N, len(pool))
	edge = set()
	for row in sc:
		edge.update(pool[row.topk(k).indices].tolist())
		edge.update(pool[(-row).topk(k).indices].tolist())
	rest = np.setdiff1d(pool.cpu().numpy(), np.fromiter(edge, dtype=np.int64))
	fill = np.random.default_rng(SEED).choice(rest, size=min(len(rest), max(0, n - len(edge))), replace=False) if len(rest) else np.zeros(0, dtype=np.int64)
	ids = sorted(edge | {int(i) for i in fill})
	pts = rows(s, ids).cpu().numpy()
	return {"tids": list(s.scorer.ids), "ids": ids, "str": [s.strings[i].strip() for i in ids], "edge": [i in edge for i in ids], "s": pts.round(5).tolist(), "gdim": gdim(s)}


def point(s, i):
	A = axes32(s)
	if A is None or not 0 <= int(i) < A.shape[1]:
		return None
	return rows(s, [int(i)])[0].cpu().numpy().round(5).tolist()


@torch.no_grad()
def live(s, layers, tok):
	A = axes32(s)
	last = getattr(s.readout, "last", None)
	if A is None or last is None:
		return None
	logits, lse = last
	pos, idx = spots(s, (logits.float() - lse.float()).exp())
	return {"layers": list(layers), "path": pos.cpu().numpy().round(5).tolist(), "tok": point(s, tok), "top": tops(s, idx)}


@torch.no_grad()
def compare(s, reply, i):
	A = axes32(s)
	if A is None:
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
			pos, idx = spots(s, lp.exp())
			out[key] = pos.cpu().numpy().round(5).tolist()
			out[key + "_top"] = tops(s, idx)
	finally:
		eng.set_capture(None)
		eng.reset()
		s.resteer()
	return {"i": int(i), "tid": reply[i], "layers": layers, **out}


@torch.no_grad()
def near(s, v, scale, n=NEAR_N):
	A = axes32(s)
	if A is None or not s.scorer or not s.scorer.ids:
		return None
	_A, _F, _At, keep, _g, _G, At = s.space_axes
	v = torch.as_tensor(v, dtype=torch.float32, device=At.device)
	sc = torch.as_tensor(scale, dtype=torch.float32, device=At.device).clamp_min(1e-6)
	if v.shape[0] != At.shape[1] or sc.shape[0] != At.shape[1]:
		return None
	d = (((At - v) / sc) ** 2).sum(1).masked_fill(keep == 0, float("inf"))
	ids = d.topk(min(n, int((keep > 0).sum())), largest=False).indices.tolist()
	return {"tids": list(s.scorer.ids), "ids": ids, "str": [s.strings[i].strip() for i in ids], "edge": [False] * len(ids), "s": At[ids].cpu().numpy().round(5).tolist(), "gdim": gdim(s)}


@torch.no_grad()
def model(s):
	A = axes32(s)
	if A is None or not s.scorer or not s.scorer.ids:
		return None
	now, base = s.token_tags()
	plain, steered = (base, now) if base else (now, None)

	def where(p):
		if not isinstance(p, torch.Tensor):
			return None
		pos, idx = spots(s, p.float()[None])
		return {"v": pos[0].cpu().numpy().round(5).tolist(), "top": tops(s, idx)["str"][0]}

	return {"tids": list(s.scorer.ids), "model": where(s.pmeans.get(plain)) if plain else None, "now": where(s.pmeans.get(steered)) if steered else None, "neutral": where((s.reference or {}).get("pmean")), "tags": [plain, steered], "gdim": gdim(s)}
