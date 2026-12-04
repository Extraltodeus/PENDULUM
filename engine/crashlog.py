import ctypes
import faulthandler
import os
import shutil
import sys
import threading
import time

NAME = "native_crash.log"
MAX_BYTES = 4 * 1024 * 1024
ABORT_CB = ctypes.CFUNCTYPE(None, ctypes.c_char_p)
STATE = {"file": None, "path": "", "lock": threading.Lock(), "logs": None, "keep": []}


def stamp():
	return time.strftime("%Y-%m-%d %H:%M:%S")


def install(folder):
	path = os.path.join(folder, NAME)
	if os.path.normcase(path) == os.path.normcase(STATE["path"]):
		return path
	try:
		os.makedirs(folder, exist_ok=True)
		if os.path.isfile(path) and os.path.getsize(path) > MAX_BYTES:
			shutil.move(path, path + ".old")
		f = open(path, "a", encoding="utf-8")
	except OSError:
		return ""
	old = STATE["file"]
	STATE["file"], STATE["path"] = f, path
	f.write(f"\n{stamp()} start · pid {os.getpid()} · python {sys.version.split()[0]}\n")
	f.flush()
	faulthandler.enable(file=f, all_threads=True)
	if old is not None:
		try:
			old.close()
		except OSError:
			pass
	return path


def write(text):
	f = STATE["file"]
	if f is None:
		return
	with STATE["lock"]:
		try:
			f.write(f"{stamp()} {text}\n")
			f.flush()
		except (OSError, ValueError):
			pass


def step(text):
	write(f"step · {text}")


def recent_logs(n=40):
	logs = STATE["logs"]
	if logs is None:
		return []
	return [t.rstrip() for _lvl, t in list(logs)[-n:] if t.strip()]


def _on_abort(message):
	try:
		write("ggml abort · " + (message or b"").decode("utf-8", "replace").strip())
		for line in recent_logs():
			write("  llama.cpp · " + line)
	except Exception:
		pass


def watch_ggml(libs, logs):
	STATE["logs"] = logs
	cb = ABORT_CB(_on_abort)
	for lib in libs:
		fn = getattr(lib, "ggml_set_abort_callback", None)
		if fn is None:
			continue
		fn.restype = ctypes.c_void_p
		fn.argtypes = [ctypes.c_void_p]
		fn(ctypes.cast(cb, ctypes.c_void_p))
		STATE["keep"].append(cb)
		return True
	return False
