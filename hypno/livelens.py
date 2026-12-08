import numpy as np

K = 10
TAIL = 24
NEUTRAL = [
	{"role": "user", "content": "Tell me about your day."},
	{"role": "assistant", "content": "It was a quiet day. I read for a while, went out for a walk, cooked something simple and wrote a few notes before the evening."},
]


def unit(a):
	a = np.asarray(a, dtype=np.float32)
	return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


class LiveLens:
	def __init__(self, session):
		self.s = session
		self.key = None
		self.clear()

	def clear(self):
		self.en = {}
		self.neutral = None
		self.plan = None

	def reference(self, layers):
		if self.neutral is not None:
			return self.neutral
		eng = self.s.engine
		toks = eng.chat_tokens(NEUTRAL, add_generation_prompt=False)
		eng.set_steering(None)
		eng.reset()
		eng.set_capture(layers)
		try:
			eng.decode(toks)
			caps = eng.pop_capture()
		finally:
			eng.set_capture(None)
			eng.reset()
		self.neutral = np.stack([unit(eng.fold(caps[l][-TAIL:])).mean(0) for l in layers])
		return self.neutral

	def prepare(self, layers):
		s = self.s
		key = ((s.info or {}).get("path", ""), id(s.readout), tuple(layers))
		if key != self.key:
			self.clear()
			self.key = key
		measured = set(s.scorer.ids)
		ids = [t for t, lv in s.levers.items() if t not in measured and lv.get("dirs")]
		if not ids:
			self.plan = None
			return
		sig = tuple((t, id(s.levers[t]), tuple(sorted(s.levers[t]["dirs"]))) for t in ids)
		if self.plan is not None and self.plan["sig"] == sig:
			return
		ref = self.reference(layers)
		dirs = np.zeros((len(ids), len(layers), ref.shape[1]), dtype=np.float32)
		for a, t in enumerate(ids):
			have = s.levers[t]["dirs"]
			at = sorted(have)
			for b, l in enumerate(layers):
				dirs[a, b] = unit(have[min(at, key=lambda x: abs(x - l))])
		self.plan = {"sig": sig, "ids": ids, "dirs": dirs, "ref": np.einsum("ald,ld->al", dirs, ref)}

	def english(self, ids):
		s = self.s
		fresh = [{"id": i, "str": s.strings[i]} for i in dict.fromkeys(ids) if i not in self.en]
		if fresh:
			s.translate(fresh)
			for c in fresh:
				self.en[c["id"]] = c.get("en", "")
		return [self.en[i] for i in ids]

	def frame(self, hs, layers, ti, tp):
		s = self.s
		ids = ti.cpu().numpy()
		k = ids.shape[1]
		en = self.english(ids.reshape(-1).tolist())
		out = {"layers": list(layers), "ids": ids.tolist(), "s": [[s.strings[x] for x in row] for row in ids.tolist()], "p": tp.cpu().numpy().round(4).tolist(), "en": [en[r * k:(r + 1) * k] for r in range(len(layers))]}
		if self.plan is not None:
			proj = np.einsum("ald,ld->al", self.plan["dirs"], unit(s.engine.fold(np.asarray(hs)))) - self.plan["ref"]
			out["proj"] = {t: proj[a].round(4).tolist() for a, t in enumerate(self.plan["ids"])}
		return out
