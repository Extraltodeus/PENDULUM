import contextlib
import json
import os
import shutil
import sys
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(ROOT, "data")
WORKDIR_PATH = os.path.join(ROOT, "workdir.json")
DATA_ENV = os.environ.get("PENDULUM_DATA_DIR") or ""
CARRY_FILES = ("settings.json", "ui.json", "goals.json", "custom_traits.json", "trait_overrides.json")
CARRY_DIRS = ("layouts",)
WRITE_LOCK = threading.RLock()
GIL_SWITCH = 0.0005


def swap(tmp, path, tries=40):
	for n in range(tries):
		try:
			os.replace(tmp, path)
			return
		except PermissionError:
			if n == tries - 1:
				raise
			time.sleep(0.025 * (1 + n // 8))


@contextlib.contextmanager
def writing(path, mode="w", **kw):
	os.makedirs(os.path.dirname(path), exist_ok=True)
	tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
	try:
		with open(tmp, mode, **({} if "b" in mode else {"encoding": "utf-8"}), **kw) as f:
			yield f
		swap(tmp, path)
	finally:
		if os.path.exists(tmp):
			os.remove(tmp)


def write_json(path, data, **kw):
	held = UNREADABLE.get(os.path.abspath(path))
	if held:
		raise RuntimeError(f"{os.path.basename(path)} could not be read ({held['why']}), so it is not written over: what it holds would be lost. A copy is in {held['copy']}. Repair or move the file; it is read again at the next change")
	with writing(path) as f:
		json.dump(data, f, ensure_ascii=False, **kw)


UNREADABLE = {}
TELL = []


def read_kept(path, kind, tries=6):
	key = os.path.abspath(path)
	if not os.path.exists(path):
		UNREADABLE.pop(key, None)
		return None
	for n in range(tries):
		try:
			with open(path, encoding="utf-8") as f:
				data = json.load(f)
			if not isinstance(data, kind):
				raise ValueError(f"a {type(data).__name__} instead of a {kind.__name__}")
			UNREADABLE.pop(key, None)
			return data
		except PermissionError as exc:
			why = exc
			time.sleep(0.05 * (1 + n))
		except Exception as exc:
			why = exc
			break
	if key not in UNREADABLE:
		stamp = f"{path}.unreadable-{time.strftime('%Y%m%d-%H%M%S')}"
		copy, n = stamp, 1
		while os.path.exists(copy):
			n += 1
			copy = f"{stamp}-{n}"
		try:
			shutil.copy2(path, copy)
		except OSError as exc:
			copy = f"nowhere (copy failed: {exc})"
		UNREADABLE[key] = {"why": str(why) or type(why).__name__, "copy": copy}
		msg = f"{os.path.basename(path)} could not be read ({UNREADABLE[key]['why']}): it is kept as it is and will not be written over. A copy is in {copy}"
		for fn in TELL:
			fn(msg)
	return None


def norm_dir(path):
	path = os.path.expandvars(os.path.expanduser(str(path or "").strip().strip('"')))
	if not path:
		return ""
	path = os.path.abspath(path if os.path.isabs(path) else os.path.join(ROOT, path))
	if os.path.normcase(path) == os.path.normcase(os.path.abspath(DEFAULT_DATA_DIR)):
		return ""
	return path.replace("\\", "/")


def same_dir(a, b):
	return os.path.normcase(os.path.abspath(a or DEFAULT_DATA_DIR)) == os.path.normcase(os.path.abspath(b or DEFAULT_DATA_DIR))


def _read_boot():
	try:
		with open(WORKDIR_PATH, encoding="utf-8") as f:
			data = json.load(f)
	except FileNotFoundError:
		return {}
	if not isinstance(data, dict):
		raise ValueError("unexpected content")
	return data


def _write_boot(data):
	write_json(WORKDIR_PATH, data, indent=1)


def load_workdir():
	if DATA_ENV:
		return ""
	try:
		return norm_dir(_read_boot().get("data_dir"))
	except (OSError, ValueError):
		return ""


def save_workdir(path, carry_from=""):
	if DATA_ENV:
		return False
	data = {"data_dir": norm_dir(path)}
	if carry_from and not same_dir(carry_from, data["data_dir"]):
		data["carry_from"] = str(carry_from).replace("\\", "/")
	_write_boot(data)
	return True


def carry_over(src, dst):
	done = []
	if not src or same_dir(src, dst) or not os.path.isdir(src):
		return done
	os.makedirs(dst, exist_ok=True)
	for name in CARRY_FILES:
		a, b = os.path.join(src, name), os.path.join(dst, name)
		if os.path.isfile(a) and not os.path.exists(b):
			shutil.copy2(a, b)
			done.append(name)
	for name in CARRY_DIRS:
		a, b = os.path.join(src, name), os.path.join(dst, name)
		if not os.path.isdir(a):
			continue
		os.makedirs(b, exist_ok=True)
		for fn in os.listdir(a):
			if os.path.isfile(os.path.join(a, fn)) and not os.path.exists(os.path.join(b, fn)):
				shutil.copy2(os.path.join(a, fn), os.path.join(b, fn))
				done.append(f"{name}/{fn}")
	return done


def _data_dir():
	if DATA_ENV:
		return DATA_ENV, "", []
	try:
		boot = _read_boot()
	except (OSError, ValueError) as exc:
		return DEFAULT_DATA_DIR, f"workdir.json cannot be read ({exc}), the working folder you chose is unknown: using {DEFAULT_DATA_DIR.replace(os.sep, '/')} for this run", []
	wd = norm_dir(boot.get("data_dir"))
	target = wd or DEFAULT_DATA_DIR
	if wd:
		try:
			os.makedirs(wd, exist_ok=True)
		except OSError as exc:
			return DEFAULT_DATA_DIR, f"working folder {wd} unavailable ({exc}): using {DEFAULT_DATA_DIR.replace(os.sep, '/')} for this run", []
	if not boot.get("carry_from"):
		return target, "", []
	try:
		carried = carry_over(boot["carry_from"], target)
	except OSError:
		carried = []
	try:
		_write_boot({"data_dir": wd})
	except OSError:
		pass
	return target, "", carried


def _paths(data_dir):
	global DATA_DIR, SETTINGS_PATH, LENSES_DIR, PROFILES_DIR, EXPORTS_DIR, CACHE_DIR, CONVERTED_DIR, CUSTOM_TRAITS_PATH, TRAIT_OVERRIDES_PATH, GOALS_PATH, LEVER_IMAGES_DIR, LAYOUTS_DIR
	DATA_DIR = data_dir
	SETTINGS_PATH = os.path.join(data_dir, "settings.json")
	LENSES_DIR = os.path.join(data_dir, "lenses")
	PROFILES_DIR = os.path.join(data_dir, "profiles")
	EXPORTS_DIR = os.path.join(data_dir, "exports")
	CACHE_DIR = os.path.join(data_dir, "cache")
	CONVERTED_DIR = os.path.join(data_dir, "converted")
	CUSTOM_TRAITS_PATH = os.path.join(data_dir, "custom_traits.json")
	TRAIT_OVERRIDES_PATH = os.path.join(data_dir, "trait_overrides.json")
	GOALS_PATH = os.path.join(data_dir, "goals.json")
	LEVER_IMAGES_DIR = os.path.join(data_dir, "lever_images")
	LAYOUTS_DIR = os.path.join(data_dir, "layouts")


def use_data_dir(path):
	global DATA_DIR_ERROR, CARRIED
	wd = norm_dir(path)
	target = wd or DEFAULT_DATA_DIR
	os.makedirs(target, exist_ok=True)
	save_workdir(wd)
	_paths(target)
	DATA_DIR_ERROR, CARRIED = "", []
	return target


DATA_DIR, DATA_DIR_ERROR, CARRIED = _data_dir()
TRAITS_PATH = os.path.join(ROOT, "persona", "traits.json")
_paths(DATA_DIR)

DEFAULTS = {
	"llama_dir": "",
	"model_dirs": [],
	"n_ctx": 8192,
	"apply_delay": 3.0,
	"lever_mix": "decoupled",
	"vram_reserve_mb": 900,
	"lens_device": "auto",
	"last_model": "",
	"sampling": {"temperature": 0.7, "top_p": 0.95, "top_k": 40, "repeat_penalty": 1.05, "max_tokens": 400},
	"coherence": {"calibrate": False, "guard": False, "tolerance": 50, "absurdity": 30, "judge": ""},
}


def read_settings(tries=10):
	with WRITE_LOCK:
		for n in range(tries):
			try:
				with open(SETTINGS_PATH, encoding="utf-8") as f:
					data = json.load(f)
				if not isinstance(data, dict):
					raise ValueError("settings.json: unexpected content")
				return data
			except FileNotFoundError:
				return {}
			except PermissionError:
				if n == tries - 1:
					raise
				time.sleep(0.025)


def with_defaults(data):
	merged = {**DEFAULTS, **data}
	merged["sampling"] = {**DEFAULTS["sampling"], **(data.get("sampling") or {})}
	merged["coherence"] = {**DEFAULTS["coherence"], **(data.get("coherence") or {})}
	return merged


def load_settings():
	try:
		return with_defaults(read_settings())
	except (OSError, ValueError):
		return with_defaults({})


def save_settings(settings):
	with WRITE_LOCK:
		write_json(SETTINGS_PATH, settings, indent=1)


def change_settings(values, known=None):
	with WRITE_LOCK:
		try:
			settings = with_defaults(read_settings())
		except (OSError, ValueError):
			if known is None:
				raise
			settings = dict(known)
		settings.update(values(settings) if callable(values) else values)
		save_settings(settings)
		return settings


def setup_env():
	sys.setswitchinterval(GIL_SWITCH)
	os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
	os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
	os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
