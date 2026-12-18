import json
import sys
import threading
import time

LEVELS = {"error": 0, "warn": 1, "ok": 2, "info": 2}
STEP = 0.1
QUIET_EVERY = 10.0


def plain(x):
	if isinstance(x, dict):
		return {str(k): plain(v) for k, v in x.items()}
	if isinstance(x, (list, tuple, set)):
		return [plain(v) for v in x]
	if isinstance(x, (str, int, float, bool)) or x is None:
		return x
	if hasattr(x, "item"):
		try:
			return x.item()
		except Exception:
			pass
	if hasattr(x, "tolist"):
		return x.tolist()
	return str(x)


class Output:
	def __init__(self, as_json=False, quiet=False):
		self.as_json = as_json
		self.quiet = quiet
		self.lock = threading.Lock()
		self.marks = {}
		self.streaming = False
		self.streamed = False
		self.chat = None

	def err(self, text):
		with self.lock:
			sys.stderr.write(text + "\n")
			sys.stderr.flush()

	def note(self, text, level="info"):
		if self.quiet and LEVELS.get(level, 2) > 1:
			return
		self.err(f"{level}: {text}")

	def event(self, kind, payload):
		if kind == "log":
			self.note(str(payload.get("text", "")), payload.get("level", "info"))
		elif kind == "progress":
			self.progress(str(payload.get("task", "")), float(payload.get("value") or 0.0), payload.get("text"))
		elif kind == "goal_step":
			if not self.quiet:
				self.err(f"train: step {payload.get('step')}/{payload.get('steps')} · ce {float(payload.get('ce') or 0):.3f} · kl {float(payload.get('kl') or 0):.4f}")
		elif kind == "text":
			self.stream(str(payload.get("text", "")))
		elif kind == "chat_start":
			self.streamed = False
			self.chat = payload.get("config")

	def progress(self, task, value, text=None):
		if self.quiet:
			return
		now = time.time()
		last = self.marks.get(task)
		bucket = int(min(max(value, 0.0), 1.0) / STEP)
		if last is not None and last[0] == bucket and now - last[1] < QUIET_EVERY:
			return
		self.marks[task] = (bucket, now)
		self.err(f"progress: {task} {value:.0%}" + (f" · {text}" if text else ""))

	def stream(self, text):
		if self.as_json or not text:
			return
		with self.lock:
			sys.stdout.write(text)
			sys.stdout.flush()
			self.streaming = True
			self.streamed = True

	def end_stream(self):
		with self.lock:
			if self.streaming:
				sys.stdout.write("\n")
				sys.stdout.flush()
			self.streaming = False

	def result(self, command, res):
		self.end_stream()
		if self.as_json:
			self.line({"command": command, "ok": True, "result": plain(res.data)})
			return
		if res.text:
			with self.lock:
				sys.stdout.write(res.text.rstrip("\n") + "\n")
				sys.stdout.flush()

	def failure(self, command, message, code):
		self.end_stream()
		if self.as_json:
			self.line({"command": command, "ok": False, "error": message, "code": code})
		self.err(f"error: {message}" if message else "error")

	def line(self, obj):
		with self.lock:
			sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
			sys.stdout.flush()
