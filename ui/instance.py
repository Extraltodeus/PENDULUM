import ctypes
import hashlib
import os
import sys

ALREADY = 183
PAGE_READWRITE = 0x04
FILE_MAP_ALL_ACCESS = 0xF001F
SIZE = 8
MB_OK, MB_YESNO, MB_ICONWARNING, MB_ICONINFORMATION, MB_DEFBUTTON2, MB_SETFOREGROUND, MB_TOPMOST = 0x0, 0x4, 0x30, 0x40, 0x100, 0x10000, 0x40000
IDYES = 6
SW_RESTORE = 9
LOADING = "loading"
HOLD = []


def key(folder):
	return "Local\\Pendulum-" + hashlib.sha1(os.path.normcase(os.path.abspath(folder)).encode("utf-8")).hexdigest()[:24]


def kernel():
	from ctypes import wintypes as WT

	k = ctypes.WinDLL("kernel32", use_last_error=True)
	k.CreateFileMappingW.restype = WT.HANDLE
	k.CreateFileMappingW.argtypes = (WT.HANDLE, ctypes.c_void_p, WT.DWORD, WT.DWORD, WT.DWORD, WT.LPCWSTR)
	k.MapViewOfFile.restype = ctypes.c_void_p
	k.MapViewOfFile.argtypes = (WT.HANDLE, WT.DWORD, WT.DWORD, WT.DWORD, ctypes.c_size_t)
	return k


def mapping(folder):
	k = kernel()
	h = k.CreateFileMappingW(ctypes.c_void_p(-1), None, PAGE_READWRITE, 0, SIZE, key(folder))
	if not h:
		return None, True
	first = ctypes.get_last_error() != ALREADY
	view = k.MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, SIZE)
	if not view:
		return None, True
	HOLD.append((h, view))
	return ctypes.c_uint32.from_address(view), first


def windows_of(pid):
	from ctypes import wintypes as WT

	u = ctypes.windll.user32
	found = []
	proc = ctypes.WINFUNCTYPE(WT.BOOL, WT.HWND, WT.LPARAM)

	def each(hwnd, _l):
		owner = WT.DWORD()
		u.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
		if owner.value != pid or not u.IsWindowVisible(hwnd) or u.GetWindow(hwnd, 4):
			return True
		buf = ctypes.create_unicode_buffer(256)
		u.GetWindowTextW(hwnd, buf, 256)
		if not buf.value.startswith("Pendulum"):
			return True
		rc = WT.RECT()
		u.GetWindowRect(hwnd, ctypes.byref(rc))
		found.append(((rc.right - rc.left) * (rc.bottom - rc.top), hwnd, buf.value))
		return True

	u.EnumWindows(proc(each), 0)
	return [(hwnd, title) for _a, hwnd, title in sorted(found, key=lambda f: (" · " in f[2], -f[0]))]


def box(text, flags):
	return ctypes.windll.user32.MessageBoxW(None, text, "Pendulum", flags | MB_SETFOREGROUND | MB_TOPMOST)


def front(hwnd):
	u = ctypes.windll.user32
	if u.IsIconic(hwnd):
		u.ShowWindow(hwnd, SW_RESTORE)
	u.SetForegroundWindow(hwnd)


def ask(cell, pid, folder):
	where = folder.replace("\\", "/")
	try:
		wins = windows_of(pid) if pid else []
	except Exception:
		wins = []
	if wins:
		hwnd, title = wins[0]
		state = "starting" if LOADING in title else "open"
		box(f"Pendulum is already {state} on this working folder:\n{where}\n\nIts window is brought to the front.\n\nTo run two Pendulums at the same time, give the second one another working folder (--data-dir).", MB_OK | MB_ICONINFORMATION)
		front(hwnd)
		return False
	who = f"process {pid}" if pid else "a process"
	if box(f"Another Pendulum ({who}) holds this working folder:\n{where}\n\nIt shows no window: it may still be starting, or be closing.\n\nStart this one anyway? Two Pendulums on one folder can write over each other's settings.", MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) != IDYES:
		return False
	cell.value = os.getpid()
	return True


def claim(folder, quiet=False):
	if not sys.platform.startswith("win") or not folder:
		return True
	try:
		cell, first = mapping(folder)
	except Exception:
		return True
	if cell is None:
		return True
	if first:
		cell.value = os.getpid()
		return True
	pid = int(cell.value)
	if pid == os.getpid():
		return True
	if quiet or os.environ.get("QT_QPA_PLATFORM", "").startswith("offscreen"):
		print(f"another Pendulum (process {pid}) already uses the working folder {folder}: this run goes on without asking", file=sys.stderr)
		return True
	try:
		return ask(cell, pid, folder)
	except Exception:
		return True
