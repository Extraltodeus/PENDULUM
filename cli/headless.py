import os
import queue
import sys
import threading
import traceback

from hypno.session import Session

OFF = {"calibrate": False, "guard": False, "guard_auto": False, "judge": ""}


def coherence_force(calibrate=False, guard=False, judge=False, judge_model=""):
	force = dict(OFF)
	if calibrate:
		force.pop("calibrate")
	if guard:
		force.update(guard=True, guard_auto=True)
	if judge_model:
		force["judge"] = judge_model.replace("\\", "/")
	elif judge:
		force.pop("judge")
	return force


class Headless(Session):
	def __init__(self, emit, force):
		self.force = dict(force)
		super().__init__(emit)

	def coh_settings(self):
		return {**super().coh_settings(), **self.force}

	def use_gen(self):
		cs = super().coh_settings()
		on = cs["calibrate"] or "calibrate" not in self.force
		return max(0.0, min(1.0, float(cs["individual"]) / 100.0)) if on else 0.0


class Runner:
	def __init__(self, on_stop=None):
		self.stop = threading.Event()
		self.jobs = queue.Queue()
		self.on_stop = on_stop or (lambda: None)
		threading.Thread(target=self._loop, daemon=True, name="pendulum-cli").start()

	def _loop(self):
		while True:
			job = self.jobs.get()
			if job is None:
				return
			try:
				job["value"] = job["fn"]()
			except BaseException as exc:
				job["error"] = exc
				job["trace"] = traceback.format_exc()
			job["done"].set()

	def call(self, fn):
		self.stop.clear()
		job = {"fn": fn, "done": threading.Event()}
		self.jobs.put(job)
		while not job["done"].is_set():
			try:
				job["done"].wait(0.2)
			except KeyboardInterrupt:
				if self.stop.is_set():
					sys.stdout.flush()
					sys.stderr.flush()
					os._exit(130)
				self.stop.set()
				self.on_stop()
		if "error" in job:
			raise job["error"]
		return job["value"]

	def close(self):
		self.jobs.put(None)
