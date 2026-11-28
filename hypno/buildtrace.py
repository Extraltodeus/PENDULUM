import os
import time

from persona import imagewords as IW

EVERY = 0.5


class BuildTrace:
	def __init__(self, emit, trait):
		self.emit = emit
		self.sent = 0.0
		self.data = {"id": f"b{time.time_ns()}", "lever": trait["name"], "context": f"building the '{trait['name']}' lever ({IW.KIND_NAMES[IW.kind_of(trait)]})", "state": "running", "told": {}, "replies": [], "total": 0, "images": {}, "skipped": []}
		self.push()

	def push(self):
		self.sent = time.monotonic()
		self.emit(**self.data)

	def expect(self, replies):
		self.data["total"] = replies

	def reply(self, pole, told, prompt, text):
		self.data["told"][pole] = told
		self.data["replies"].append({"pole": pole, "prompt": prompt, "reply": text})
		self.push()

	def expect_images(self, plus, minus):
		self.data["images"] = {pole: {"total": n, "read": 0, "reused": 0} for pole, n in (("plus", plus), ("minus", minus))}

	def image(self, pole, what):
		self.data["images"][pole][what] += 1
		if time.monotonic() - self.sent >= EVERY:
			self.push()

	def skip(self, pole, path, why):
		self.data["skipped"].append({"pole": pole, "name": os.path.basename(path), "path": path.replace("\\", "/"), "why": why})
		self.push()

	def end(self, state, **more):
		self.data.update(state=state, **more)
		self.push()

	def failed(self, exc):
		if getattr(exc, "stopped", False):
			self.end("stopped")
			return
		self.end("failed", error=f"{type(exc).__name__}: {exc}")
