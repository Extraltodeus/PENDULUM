import torch
import torch.nn.functional as F


def unit(x):
	return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


def delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **_kw):
	dtype = query.dtype
	if use_qk_l2norm_in_kernel:
		query, key = unit(query), unit(key)
	query, key, value, beta, g = (x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g))
	b, h, n, kd = key.shape
	pad = -n % chunk_size
	query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
	beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
	query = query * kd ** -0.5
	cut = lambda x: x.reshape(b, h, -1, chunk_size, x.shape[-1])
	q, k, v, kb, vb = (cut(x) for x in (query, key, value, key * beta[..., None], value * beta[..., None]))
	g = g.reshape(b, h, -1, chunk_size).cumsum(-1)
	decay = (g[..., None] - g[..., None, :]).tril().exp().tril()
	lower = ((kb @ k.transpose(-1, -2)) * decay).tril(-1)
	eye = torch.eye(chunk_size, dtype=lower.dtype, device=lower.device)
	rhs = torch.cat((vb, kb * g.exp()[..., None]), -1)
	solved = torch.linalg.solve_triangular(eye + lower, rhs, upper=False, unitriangular=True)
	v, kc = solved.split((v.shape[-1], kd), -1)
	state = torch.zeros(b, h, kd, v.shape[-1], dtype=v.dtype, device=v.device) if initial_state is None else initial_state.to(v)
	out = []
	for i in range(v.shape[2]):
		gi = g[:, :, i]
		fresh = v[:, :, i] - kc[:, :, i] @ state
		out.append((q[:, :, i] * gi.exp()[..., None]) @ state + ((q[:, :, i] @ k[:, :, i].transpose(-1, -2)) * decay[:, :, i]) @ fresh)
		state = state * gi[..., -1, None, None].exp() + (k[:, :, i] * (gi[..., -1, None] - gi).exp()[..., None]).transpose(-1, -2) @ fresh
	out = torch.stack(out, 2).reshape(b, h, -1, v.shape[-1])[:, :, :n]
	return out.transpose(1, 2).contiguous().to(dtype), state if output_final_state else None


def speed_up(model):
	count = 0
	for m in model.modules():
		fn = getattr(m, "chunk_gated_delta_rule", None)
		if getattr(fn, "__name__", "") == "torch_chunk_gated_delta_rule":
			m.chunk_gated_delta_rule = delta_rule
			count += 1
	return count
