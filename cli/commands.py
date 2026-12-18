import os

import config
from hypno import catalog
from hypno.export import export
from persona import goals as GO
from persona.target import HARD

from cli.grammar import SAMPLING, needs_model, parse


class Failed(Exception):
	code = 1


class StoppedByUser(Exception):
	code = 130


class Result:
	def __init__(self, data=None, text=""):
		self.data = data if data is not None else {}
		self.text = text


def gb(n):
	return f"{(n or 0) / 2**30:.2f} GB"


class Commands:
	def __init__(self, session, runner, out, force, no_lens=False):
		self.s = session
		self.runner = runner
		self.out = out
		self.force = force
		self.no_lens = no_lens

	def stop(self):
		return self.runner.stop

	def loaded(self):
		return self.s.engine is not None and self.s.engine.loaded

	def run(self, ns):
		if needs_model(ns) and not self.loaded():
			last = self.s.settings.get("last_model") or ""
			if not last:
				raise Failed("no model loaded, and none loaded before: `load MODEL` first")
			self.out.note(f"no model loaded in this process: loading the last one ({os.path.basename(last)})")
			self.run(parse(["load"]))
		name = ns.cmd + (f"_{ns.sub}" if getattr(ns, "sub", None) else "")
		fn = getattr(self, "do_" + name)
		try:
			res = self.runner.call(lambda: fn(ns))
		except Exception as exc:
			if getattr(exc, "stopped", False) or (self.stop().is_set() and not isinstance(exc, Failed)):
				self.after_stop()
				raise StoppedByUser("stopped")
			raise
		if self.stop().is_set():
			self.after_stop()
			raise StoppedByUser("stopped")
		return res

	def after_stop(self):
		try:
			self.runner.call(self.s.after_stop)
		except Exception as exc:
			self.out.note(f"after the stop: {exc}", "warn")

	def names(self):
		ids = {d["id"]: d["name"] for d in self.s.defs}
		for g in self.s.goals:
			ids.setdefault(GO.lever_id(g), g["name"])
		return ids

	def lever_id(self, text):
		key = text.strip()
		suffix = GO.LORA if key.endswith(GO.LORA) else ""
		key = key[:-len(suffix)] if suffix else key
		ids = self.names()
		if key in ids:
			return key + suffix
		low = key.lower()
		hits = sorted({t for t, n in ids.items() if t.lower() == low or n.lower() == low} | {GO.lever_id(g) for g in self.s.goals if g["id"].lower() == low})
		if len(hits) == 1:
			return hits[0] + suffix
		if hits:
			raise Failed(f"'{text}' names several levers: {', '.join(hits)} (use the id)")
		raise Failed(f"unknown lever '{text}' (`lever list` shows the ids)")

	def goal_id(self, text):
		low = text.strip().lower()
		hits = [g["id"] for g in self.s.goals if g["id"].lower() == low or GO.lever_id(g).lower() == low] or [g["id"] for g in self.s.goals if g["name"].lower() == low]
		if len(hits) == 1:
			return hits[0]
		if hits:
			raise Failed(f"'{text}' names several goals: {', '.join(hits)} (use the id)")
		raise Failed(f"unknown goal '{text}' (`goal list` shows the ids)")

	def model_rows(self):
		s = self.s
		return catalog.scan(s.model_dirs(), s.llama_dir() or "", s.settings.get("st_refs") or {})

	def do_models(self, ns):
		rows = [m for m in self.model_rows() if m.get("path")]
		data = [{"path": m["path"].replace("\\", "/"), "file": m.get("file") or os.path.basename(m["path"]), "size": m.get("size"), "arch": m.get("arch"), "n_layer": m.get("n_layer"), "error": m.get("error"), "source": m.get("format") == "safetensors" or bool(m.get("convert"))} for m in rows]
		text = "\n".join(f"{gb(m['size']):>10}  {str(m['arch'] or '?'):<10} {m['path']}" + (f"  (unreadable: {m['error']})" if m["error"] else "") for m in data) or "no model found: set model_dirs in settings.json"
		return Result({"models": data, "dirs": self.s.model_dirs()}, text)

	def resolve_model(self, text):
		if not text:
			last = self.s.settings.get("last_model") or ""
			if not last:
				raise Failed("no model given and none loaded before (last_model is empty)")
			text = last
		if os.path.exists(text):
			return os.path.abspath(text).replace("\\", "/")
		low = text.lower()
		rows = [m for m in self.model_rows() if m.get("path") and not m.get("error")]
		exact = [m["path"] for m in rows if os.path.basename(m["path"]).lower() == low]
		hits = exact or [m["path"] for m in rows if low in os.path.basename(m["path"]).lower()] or [m["path"] for m in rows if low in m["path"].replace("\\", "/").lower()]
		if len(hits) == 1:
			return hits[0].replace("\\", "/")
		if hits:
			raise Failed(f"'{text}' matches {len(hits)} models: " + ", ".join(os.path.basename(h) for h in hits[:8]) + (" …" if len(hits) > 8 else ""))
		raise Failed(f"no model matches '{text}' (`models` lists them)")

	def do_load(self, ns):
		s = self.s
		path = self.resolve_model(ns.model)
		stop = self.stop()
		s.load(path, None if ns.no_lens or self.no_lens else "auto", ns.ctx or None, on_progress=lambda v: s.emit("progress", {"task": "load", "value": v}), cancel=stop, keep=not ns.fresh)
		s.ensure_band(stop)
		if ns.profile and "baseline" not in s.summaries:
			s.profile("baseline", quick=False, stop=stop)
		info = s.info or {}
		data = {"path": path, "name": info.get("name"), "arch": info.get("arch"), "n_layer": info.get("n_layer"), "quant": info.get("quant"), "lens": s.lens.name if s.lens else None, "band": s.band, "strengths": {k: v for k, v in s.strengths.items() if v}}
		return Result(data, f"loaded {info.get('name')} ({info.get('arch')}, {info.get('n_layer')} layers) · band L{s.band[0]}–L{s.band[1]} · lens {data['lens']}" + (" · levers: " + self.doses(data["strengths"]) if data["strengths"] else ""))

	def do_unload(self, ns):
		if not self.loaded():
			return Result({"unloaded": False}, "no model loaded")
		self.s.unload()
		return Result({"unloaded": True}, "model unloaded")

	def doses(self, strengths):
		names = self.names()
		return ", ".join(f"{names.get(GO.base_id(k), k)}{' (LoRA)' if k.endswith(GO.LORA) else ''} {v:+.2f}" for k, v in sorted(strengths.items()))

	def coherence(self):
		cs = self.s.coh_settings()
		return {"calibrate": bool(cs["calibrate"]), "guard": bool(cs["guard"]), "judge": cs["judge"] or ""}

	def do_status(self, ns):
		s = self.s
		info = s.info or {}
		active = {k: v for k, v in s.strengths.items() if v}
		data = {"data_dir": config.DATA_DIR.replace("\\", "/"), "loaded": self.loaded(), "model": info.get("path"), "name": info.get("name"), "arch": info.get("arch"), "n_layer": info.get("n_layer"), "lens": s.lens.name if s.lens else None, "band": s.band, "strengths": active, "inactive": sorted(s.inactive()), "guard_scale": s.guard_scale, "system_prompt": s.system_prompt, "dialogue_messages": len(s.history), "sampling": dict(s.sampling), "coherence": self.coherence(), "mix": s.mix_state()}
		lines = [f"working folder: {data['data_dir']}"]
		if data["loaded"]:
			lines += [f"model: {info.get('name')} ({info.get('arch')}, {info.get('n_layer')} layers) {info.get('path')}", f"lens: {data['lens']} · band: L{s.band[0]}–L{s.band[1]}" if s.band else f"lens: {data['lens']}"]
		else:
			lines.append("model: none loaded")
		lines.append("levers: " + (self.doses(active) if active else "none") + (f" · scaled ×{s.guard_scale:.2f} by the guard" if s.guard_scale < 0.999 else ""))
		lines.append(f"mix: {data['mix']['mix']} · strength ×{data['mix']['mult']}")
		lines.append("system prompt: " + (repr(s.system_prompt) if s.system_prompt else "none"))
		lines.append(f"dialogue: {len(s.history)} messages")
		lines.append("sampling: " + " · ".join(f"{k} {v}" for k, v in s.sampling.items()))
		c = data["coherence"]
		lines.append(f"coherence tests: calibration {'on' if c['calibrate'] else 'off'} · guard {'on' if c['guard'] else 'off'} · judge {os.path.basename(c['judge']) if c['judge'] else 'off'}")
		return Result(data, "\n".join(lines))

	def do_profile(self, ns):
		s = self.s
		tag = "current" if any(s.strengths.values()) else "baseline"
		summ = s.profile(tag, quick=ns.quick and tag == "current", stop=self.stop())
		if summ is None:
			return Result({"tag": tag})
		names = self.names()
		vals = {t["id"]: t["value"] for t in summ.get("traits") or []}
		return Result({"tag": tag, "values": vals}, f"profile '{tag}':\n" + "\n".join(f"  {names.get(k, k):<20} {v:+.2f}" for k, v in vals.items()))

	def lever_rows(self):
		s = self.s
		off = s.inactive()
		rows = []
		for d in s.defs:
			rows.append({"id": d["id"], "name": d["name"], "plus": d.get("plus"), "minus": d.get("minus"), "kind": "custom" if d.get("custom") else "default", "built": d["id"] in s.levers, "value": s.strengths.get(d["id"], 0.0), "active": d["id"] not in off})
		for g in s.goals:
			lid = GO.lever_id(g)
			lv = s.levers.get(lid) or {}
			row = {"id": lid, "name": g["name"], "plus": g["name"], "minus": "default assistant", "kind": "goal", "goal": g["id"], "built": bool(lv), "trained": lv.get("kind") == "optimized", "carrier": lv.get("carrier"), "value": s.strengths.get(lid, 0.0), "active": lid not in off}
			if GO.lora_key(lid) in s.strengths:
				row["lora_value"] = s.strengths[GO.lora_key(lid)]
			rows.append(row)
		return rows

	def do_lever_list(self, ns):
		rows = self.lever_rows()
		w = max([len(r["id"]) for r in rows] + [4])
		text = "\n".join(f"{r['id']:<{w}}  {r['value']:+6.2f}  {'built' if r['built'] else '-':<5}  {'on ' if r['active'] else 'OFF'}  {r['kind']:<7}  {r['name']}: {r['plus']} <-> {r['minus']}" + (f" · LoRA {r['lora_value']:+.2f}" if "lora_value" in r else "") for r in rows)
		return Result({"levers": rows, "model_loaded": self.loaded()}, text)

	def do_lever_create(self, ns):
		if not (ns.plus or ns.seeds_plus or ns.desc_plus) or not (ns.minus or ns.seeds_minus or ns.desc_minus):
			raise Failed("a lever needs both poles: --plus / --seeds-plus / --desc-plus and --minus / --seeds-minus / --desc-minus")
		t = self.s.add_trait(ns.name, ns.seeds_plus, ns.seeds_minus, ns.plus, ns.minus, ns.desc_plus, ns.desc_minus)
		return Result({"id": t["id"], "lever": {k: t.get(k) for k in ("id", "name", "plus", "minus", "seeds_plus", "seeds_minus", "desc_plus", "desc_minus")}}, f"lever '{t['name']}' created as {t['id']} (built at its first use, or with `lever build {t['id']}`)")

	def do_lever_build(self, ns):
		ids = [self.lever_id(t) for t in ns.ids]
		if ns.again:
			for t in dict.fromkeys(GO.base_id(x) for x in ids):
				self.s.extract_again(t, self.stop())
		else:
			self.s.build_all([GO.base_id(t) for t in ids], self.stop())
		built = {t: {"layers": self.s.levers[t]["layers"], "gain": self.s.levers[t]["gain"]} for t in (GO.base_id(x) for x in ids) if t in self.s.levers}
		return Result({"built": built}, "\n".join(f"{t}: L{v['layers'][0]}–L{v['layers'][-1]} · gain {v['gain']:.3f}" for t, v in built.items()))

	def set_values(self, wanted):
		s = self.s
		off = s.inactive()
		asleep = sorted(k for k, v in wanted.items() if v and GO.base_id(k) in off)
		if asleep:
			raise Failed("inactive levers (kept at 0): " + ", ".join(asleep) + " · `lever on " + " ".join(asleep) + "` first")
		s.set_strengths(wanted, self.stop())
		missed = {k: v for k, v in wanted.items() if abs(s.strengths.get(k, 0.0) - max(-HARD, min(HARD, v))) > 1e-6}
		if missed:
			raise Failed("not applied: " + ", ".join(f"{k} (asked {v:+.2f}, now {s.strengths.get(k, 0.0):+.2f})" for k, v in missed.items()) + " · see the messages above")
		active = {k: v for k, v in s.strengths.items() if v}
		return Result({"strengths": active, "guard_scale": s.guard_scale, "kl": s.coherence_kl}, "levers: " + (self.doses(active) if active else "none") + (f" · scaled ×{s.guard_scale:.2f} by the guard" if s.guard_scale < 0.999 else "") + f" · KL {s.coherence_kl:.3f}")

	def do_lever_set(self, ns):
		wanted = {}
		for k, v in ns.values:
			if abs(v) > HARD:
				raise Failed(f"{k}={v:g}: values go from -{HARD:g} to +{HARD:g}")
			wanted[self.lever_id(k)] = float(v)
		if ns.only:
			wanted = {**{k: 0.0 for k, v in self.s.strengths.items() if v}, **wanted}
		return self.set_values(wanted)

	def do_lever_clear(self, ns):
		return self.set_values({k: 0.0 for k, v in self.s.strengths.items() if v})

	def do_lever_on(self, ns):
		ids = {GO.base_id(self.lever_id(t)) for t in ns.ids}
		left = self.s.set_active(sorted(self.s.inactive() - ids))
		return Result({"inactive": left}, "inactive levers: " + (", ".join(left) or "none"))

	def do_lever_off(self, ns):
		ids = {GO.base_id(self.lever_id(t)) for t in ns.ids}
		left = self.s.set_active(sorted(self.s.inactive() | ids))
		return Result({"inactive": left}, "inactive levers: " + (", ".join(left) or "none"))

	def do_goal_list(self, ns):
		rows = []
		for g in self.s.goals:
			lv = self.s.levers.get(GO.lever_id(g)) or {}
			rows.append({"id": g["id"], "name": g["name"], "lever": GO.lever_id(g), "who": g.get("who"), "want": g.get("want"), "me": g.get("me"), "trained": lv.get("kind") == "optimized", "carrier": lv.get("carrier"), "closed": lv.get("closed"), "value": self.s.strengths.get(GO.lever_id(g), 0.0)})
		text = "\n".join(f"{r['id']}: {r['name']} · " + (f"trained ({r['carrier']})" + (f", closes {r['closed']:.0%}" if r["closed"] is not None else "") if r["trained"] else "not trained on this model" if self.loaded() else "no model loaded") + f" · value {r['value']:+.2f}" for r in rows) or "no goal"
		return Result({"goals": rows}, text)

	def do_goal_create(self, ns):
		if not (ns.who or ns.want or ns.me):
			raise Failed("a goal needs at least one of --who, --want, --me")
		g = self.s.save_goal({"name": ns.name, "who": ns.who, "want": ns.want, "me": ns.me, "id": ns.id})
		return Result({"goal": g}, f"goal '{g['name']}' saved as {g['id']} (lever {GO.lever_id(g)})")

	def do_goal_train(self, ns):
		s = self.s
		gid = self.goal_id(ns.id)
		lid = GO.lever_id({"id": gid})
		if lid in s.inactive():
			s.set_active(sorted(s.inactive() - {lid}))
		opts = {k: getattr(ns, k) for k in ("carrier", "steps", "layers", "width", "rank", "lam") if getattr(ns, k) is not None}
		if ns.source:
			opts["source"] = os.path.abspath(ns.source).replace("\\", "/")
		res = s.optimize_goal(gid, opts, self.stop())
		lv = s.levers.get(lid) or {}
		if lv.get("kind") != "optimized":
			raise Failed("the training gave no lever (see the messages above)")
		data = {"goal": gid, "lever": lid, "carrier": lv.get("carrier"), "layers": lv.get("layers"), "closed": lv.get("closed"), "kl": lv.get("kl"), "trained": lv.get("trained"), "check": self.check_data(res)}
		cl = data["closed"]
		return Result(data, f"goal {gid} trained ({data['carrier']}, L{data['layers'][0]}–L{data['layers'][-1]})" + (f" · closes {cl:.0%} of the gap" if cl is not None else "") + f" · KL {data['kl']:.3f} · lever {lid} set to +1.00" + self.check_text(res))

	def check_data(self, res):
		if not res:
			return None
		return {"match": res.get("match"), "sense": res.get("sense"), "pull": res.get("pull"), "rows": [{k: r.get(k) for k in ("key", "question", "reply", "target", "match", "sense", "pull") if k in r} for r in res.get("rows") or []]}

	def check_text(self, res):
		if not res:
			return ""
		out = [""] + ([f"match {res['match']:.0%} · sense {res.get('sense') or 0:.0%}"] if res.get("match") is not None else []) + ([f"pull toward the character {res['pull']:.0%}"] if res.get("pull") is not None else [])
		for r in res.get("rows") or []:
			out.append(f"Q: {r.get('question', '')}")
			out.append(f"A: {(r.get('reply') or '').strip()}")
		return "\n".join(out)

	def do_goal_check(self, ns):
		res = self.s.check_goal(self.goal_id(ns.id), self.stop())
		return Result(self.check_data(res) or {}, self.check_text(res).lstrip("\n"))

	def do_system(self, ns):
		if (ns.clear or ns.text is not None) and not self.loaded():
			raise Failed("the system prompt is kept per model: load one first")
		if ns.clear or ns.text is not None:
			self.s.system_prompt = "" if ns.clear else ns.text
			self.s.persist()
		return Result({"system_prompt": self.s.system_prompt}, "system prompt: " + (repr(self.s.system_prompt) if self.s.system_prompt else "none"))

	def do_sample(self, ns):
		if ns.reset:
			self.s.sampling = dict(config.load_settings()["sampling"])
		for k, v in ns.values:
			self.s.sampling[k] = v
		return Result({"sampling": dict(self.s.sampling)}, "sampling: " + " · ".join(f"{k} {v}" for k, v in self.s.sampling.items()))

	def do_generate(self, ns):
		s = self.s
		if ns.new:
			s.reset_chat()
		if ns.system is not None:
			s.system_prompt = ns.system
		once = {k: getattr(ns, k) for k in SAMPLING if getattr(ns, k, None) is not None}
		keep = s.sampling
		s.sampling = {**keep, **once}
		try:
			res = s.chat(ns.text, stop=self.stop(), live=False, seed=ns.seed)
		finally:
			s.sampling = keep
		data = {"text": res["text"], "stats": res["stats"], "strengths": {k: v for k, v in s.strengths.items() if v}, "system_prompt": s.system_prompt, "sampling": {**keep, **once}, "seed": (self.out.chat or {}).get("seed")}
		st = res["stats"]
		self.out.end_stream()
		self.out.note(f"{st.get('tokens')} tokens · {st.get('tps')} tok/s · {st.get('seconds')} s")
		return Result(data, "" if self.out.streamed else res["text"])

	def do_reset(self, ns):
		self.s.reset_chat()
		return Result({"dialogue_messages": 0}, "dialogue cleared")

	def do_export(self, ns):
		s = self.s
		res = export(s, ns.name, ns.dose, ns.kind, on_progress=lambda v: s.emit("progress", {"task": "export", "value": v}), split=ns.split, tag=True)
		files = sorted(os.listdir(res["dir"]))
		folder = res["dir"].replace("\\", "/")
		return Result({"dir": folder, "files": files, "control_vector": res.get("cvec"), "baked": res.get("baked"), "manifest": res.get("manifest")}, f"exported to {folder}:\n" + "\n".join(f"  {f}" for f in files))

