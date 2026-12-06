import math
import os

import numpy as np
import torch

import config

VERSION = 2
NAME = "wordmap.npz"
LAND_GPU = 400000
LAND_CPU = 40000
K = 15
PLACE_K = 8
EPOCHS = 300
NEG = 5
A, B = 1.577, 0.8951
CLIP = 4.0
CHUNKS = (2048, 1024, 512, 256)
CPU_CHUNK = 2048
SEED = 7
ROOM = 1.6
PCA_N = 20000


class Stopped(Exception):
	stopped = True


def file(folder):
	return os.path.join(folder, NAME)


def load(folder, n_vocab):
	p = file(folder) if folder else ""
	if not p or not os.path.isfile(p):
		return None
	try:
		with np.load(p) as z:
			if int(z["ver"]) != VERSION or int(z["n"]) != n_vocab:
				return None
			return z["g"].astype(np.float32), bool(z["full"])
	except (OSError, ValueError, KeyError):
		return None


def save(folder, g, full):
	with config.writing(file(folder), "wb") as f:
		np.savez(f, g=g, ver=np.int64(VERSION), n=np.int64(len(g)), full=np.bool_(full))


def check(stop):
	if stop is not None and stop.is_set():
		raise Stopped("stopped")


def gpu_plan(W, n):
	if W.device.type != "cuda":
		return None
	free, _total = torch.cuda.mem_get_info(W.device)
	for chunk in CHUNKS:
		need = n * W.shape[1] * 2 + chunk * n * 6 + n * (K * 40 + 64) + chunk * W.shape[1] * 8
		if free > need * ROOM:
			return chunk
	return None


def plan(W, n):
	chunk = gpu_plan(W, min(n, LAND_GPU))
	if chunk:
		return W.device, min(n, LAND_GPU), chunk
	return torch.device("cpu"), min(n, LAND_CPU), CPU_CHUNK


def unit_rows(W, ids, dev, chunk):
	out = torch.empty(len(ids), W.shape[1], dtype=torch.float16 if dev.type == "cuda" else torch.float32, device=dev)
	for a in range(0, len(ids), chunk):
		r = W[ids[a:a + chunk].to(W.device)].to(dev, torch.float32)
		out[a:a + len(r)] = (r / r.norm(dim=1, keepdim=True).clamp_min(1e-8)).to(out.dtype)
	return out


def knn(Q, X, k, same, chunk, stop=None, tick=None):
	n = len(Q)
	d = torch.empty(n, k, device=Q.device)
	j = torch.empty(n, k, dtype=torch.long, device=Q.device)
	for a in range(0, n, chunk):
		s = (Q[a:a + chunk] @ X.T).float()
		if same:
			r = torch.arange(len(s), device=Q.device)
			s[r, r + a] = -2.0
		v, i = s.topk(k, dim=1)
		d[a:a + len(s)] = (1.0 - v).clamp_min(0.0)
		j[a:a + len(s)] = i
		check(stop)
		if tick:
			tick((a + len(s)) / n)
	return d, j


def member(d):
	x = (d - d[:, :1]).clamp_min(0.0)
	target = math.log2(d.shape[1])
	lo = torch.zeros(len(d), 1, device=d.device)
	hi = torch.full((len(d), 1), float("inf"), device=d.device)
	mid = torch.ones(len(d), 1, device=d.device)
	for _ in range(64):
		big = torch.exp(-x / mid).sum(1, keepdim=True) > target
		hi = torch.where(big, mid, hi)
		lo = torch.where(big, lo, mid)
		mid = torch.where(torch.isinf(hi), mid * 2.0, (lo + hi) / 2.0)
	return torch.exp(-x / mid.clamp_min(1e-6))


def graph(j, w):
	n, k = j.shape
	dev = j.device
	rows = torch.arange(n, device=dev).repeat_interleave(k)
	cols = j.flatten()
	w = w.flatten()
	keys = torch.cat([rows * n + cols, cols * n + rows])
	vals = torch.cat([w, w])
	u, inv = torch.unique(keys, return_inverse=True)
	s = torch.zeros(len(u), device=dev).index_add_(0, inv, vals)
	p = torch.ones(len(u), device=dev).scatter_reduce_(0, inv, vals, "prod")
	c = torch.zeros(len(u), device=dev).index_add_(0, inv, torch.ones_like(vals))
	P = s - torch.where(c > 1, p, torch.zeros_like(p))
	keep = P > P.max() / EPOCHS
	u, P = u[keep], P[keep]
	return u // n, u % n, P


def init(X, chunk):
	S = X[torch.randperm(len(X), generator=torch.Generator().manual_seed(SEED))[:PCA_N].to(X.device)].float()
	mean = S.mean(0, keepdim=True)
	_U, _S, V = torch.pca_lowrank(S - mean, q=3, center=False, niter=4)
	V = V[:, :3]
	Y = torch.cat([X[a:a + chunk].float() @ V for a in range(0, len(X), chunk)]) - mean @ V
	return Y * (10.0 / Y.abs().max().clamp_min(1e-6))


def layout(Y, i, j, w, stop=None, tick=None):
	dev = Y.device
	gen = torch.Generator(device=dev).manual_seed(SEED)
	n = len(Y)
	pr = w / w.max()
	for e in range(EPOCHS):
		lr = 1.0 - e / EPOCHS
		m = torch.rand(len(pr), generator=gen, device=dev) < pr
		a, b = i[m], j[m]
		dv = Y[a] - Y[b]
		d2 = (dv * dv).sum(1, keepdim=True)
		g = -2.0 * A * B * d2.clamp_min(1e-12).pow(B - 1.0) / (1.0 + A * d2.pow(B))
		gv = (g * dv).clamp(-CLIP, CLIP) * lr
		upd = torch.zeros_like(Y).index_add_(0, a, gv).index_add_(0, b, -gv)
		na = a.repeat_interleave(NEG)
		nb = torch.randint(0, n, (len(na),), generator=gen, device=dev)
		dv = Y[na] - Y[nb]
		d2 = (dv * dv).sum(1, keepdim=True)
		g = 2.0 * B / ((0.001 + d2) * (1.0 + A * d2.pow(B)))
		gv = (g * dv).clamp(-CLIP, CLIP) * lr * (na != nb)[:, None]
		upd.index_add_(0, na, gv)
		Y += upd
		if e % 10 == 9:
			check(stop)
			if tick:
				tick((e + 1) / EPOCHS)
	return Y


def place(W, rest, X, Y, dev, chunk, stop=None, tick=None):
	out = torch.empty(len(rest), 3, device=dev)
	for a in range(0, len(rest), chunk):
		Q = unit_rows(W, rest[a:a + chunk], dev, chunk)
		d, j = knn(Q, X, PLACE_K, False, chunk)
		w = member(d)
		w = w / w.sum(1, keepdim=True)
		out[a:a + len(Q)] = (w[..., None] * Y[j]).sum(1)
		check(stop)
		if tick:
			tick((a + len(Q)) / len(rest))
	return out


@torch.no_grad()
def build(W, pool, stop=None, progress=None):
	say = progress or (lambda _f, _t: None)
	pool = torch.as_tensor(pool, dtype=torch.long).cpu()
	if len(pool) < K + 2:
		raise RuntimeError("too few readable words to draw a map")
	dev, n_land, chunk = plan(W, len(pool))
	order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(SEED))
	land = pool[order[:n_land]].sort().values
	inside = torch.zeros(W.shape[0], dtype=torch.bool)
	inside[land] = True
	rest = torch.nonzero(~inside).flatten()
	say(0.0, "reading the words")
	X = unit_rows(W, land, dev, chunk)
	say(0.04, "nearest words")
	d, j = knn(X, X, K, True, chunk, stop, lambda f: say(0.04 + 0.16 * f, "nearest words"))
	i, j, w = graph(j, member(d))
	say(0.2, "laying out the map")
	Y = layout(init(X, chunk), i, j, w, stop, lambda f: say(0.2 + 0.55 * f, "laying out the map"))
	say(0.75, "placing the other words")
	Z = place(W, rest, X, Y, dev, chunk, stop, lambda f: say(0.75 + 0.25 * f, "placing the other words")) if len(rest) else Y[:0]
	g = torch.empty(W.shape[0], 3)
	g[land] = Y.cpu()
	g[rest] = Z.cpu()
	P = g[pool]
	g -= P.median(0).values
	g /= torch.quantile((g[pool]).norm(dim=1), 0.99).clamp_min(1e-6)
	say(1.0, "done")
	return g.numpy().astype(np.float32), n_land == len(pool), str(dev)
