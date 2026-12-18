import importlib
import json
import math
import os
import sys
import threading
import time

from PySide6.QtCore import QObject, QPoint, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from ui import eva, icon, theme

W, H = 460, 104
EVERY = 0.03
BACKGROUND = ("numpy", "torch", "engine.runtime", "engine.llamadist", "hypno.catalog", "lens.match", "lens.fit", "persona.layout", "persona.goals", "audio.bank")
FOREGROUND = ("ui.widgets", "ui.wizard")
STAGES = (
	("start", "STARTING", 0.1),
	("numpy", "LOADING NUMPY", 0.2),
	("torch", "LOADING TORCH", 2.6),
	("engine", "LOADING THE ENGINE", 0.4),
	("ui", "LOADING THE INTERFACE", 0.4),
	("wizard", "FIRST START", 0.1),
	("modules", "LOADING THE WINDOW MODULES", 0.4),
	("window", "BUILDING THE WINDOW", 0.15),
	("top", "BUILDING THE PANELS", 0.35),
	("layout", "PLACING THE PANELS", 0.15),
	("gpus", "READING THE GPUS", 0.2),
	("settings", "APPLYING THE SETTINGS", 0.1),
	("geometry", "RESTORING THE LAYOUT", 0.05),
	("draw", "DRAWING THE WINDOW", 0.6),
)
TOTAL = sum(s[2] for s in STAGES)


def saved(folder):
	if not folder:
		return {}
	try:
		with open(os.path.join(folder, "ui.json"), encoding="utf-8") as f:
			data = json.load(f)
	except Exception:
		return {}
	return data if isinstance(data, dict) else {}


def apply_theme(ui):
	prefs = ui.get("prefs") if isinstance(ui.get("prefs"), dict) else {}
	style, accent = prefs.get("style"), prefs.get("accent")
	theme.apply_style(style if isinstance(style, str) else "nerv")
	theme.apply_accent(accent if isinstance(accent, str) else "ember")


def screen_for(ui):
	g = ui.get("geom")
	try:
		scr = QGuiApplication.screenAt(QRect(*(int(v) for v in g)).center()) if isinstance(g, list) and len(g) == 4 else None
	except (TypeError, ValueError, OverflowError):
		scr = None
	if scr:
		return scr
	return QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()


class Pump(QObject):
	def __init__(self, splash):
		super().__init__(splash)
		self.splash = splash

	def eventFilter(self, obj, ev):
		if obj is not self.splash:
			self.splash.tick()
		return False


class Hook:
	def __init__(self, splash):
		self.splash = splash

	def find_spec(self, name, path=None, target=None):
		if threading.current_thread() is threading.main_thread():
			self.splash.detail = name
			self.splash.tick()
		return None


class Loading(QWidget):
	def __init__(self, folder=""):
		super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
		self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
		self.setWindowTitle("Pendulum · loading")
		self.setFixedSize(W, H)
		self.t0 = time.perf_counter()
		self.last = 0.0
		self.key = "start"
		self.since = self.t0
		self.detail = ""
		self.module = ""
		self.place(saved(folder))

	def place(self, ui):
		apply_theme(ui)
		self.move(screen_for(ui).availableGeometry().center() - QPoint(W // 2, H // 2))

	def open(self):
		self.show()
		app = QApplication.instance()
		end = time.perf_counter() + 0.5
		while not self.painted() and time.perf_counter() < end:
			app.processEvents()
		QApplication.setWindowIcon(icon.app_icon(icon.colors(theme.ACCENT, theme.ACCENT2, theme.PHOSPHOR)))

	def painted(self):
		return self.last > 0

	def mousePressEvent(self, e):
		e.accept()

	def stage(self, key, detail=""):
		self.key, self.since, self.detail = key, time.perf_counter(), detail
		self.tick(True)

	def tick(self, now=False):
		if not self.isVisible() or not (now or time.perf_counter() - self.last >= EVERY):
			return
		self.repaint()

	def frac(self):
		keys = [s[0] for s in STAGES]
		i = keys.index(self.key) if self.key in keys else 0
		start = sum(s[2] for s in STAGES[:i]) / TOTAL
		span = STAGES[i][2] / TOTAL
		t = time.perf_counter() - self.since
		return min(0.99, start + span * 0.9 * (1.0 - math.exp(-t / max(0.05, STAGES[i][2]))))

	def label(self):
		return next((s[1] for s in STAGES if s[0] == self.key), self.key.upper())

	def paintEvent(self, _e):
		self.last = time.perf_counter()
		t = self.last - self.t0
		p = QPainter(self)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		p.fillRect(self.rect(), QColor(theme.BG))
		p.fillRect(QRect(0, 0, 6, H), QColor(theme.ACCENT))
		p.setPen(QPen(QColor(theme.ACCENT), 1.2))
		p.drawRect(QRect(0, 0, W - 1, H - 1))
		p.setFont(theme.mono(17, True))
		p.drawText(QRect(26, 10, W - 40, 32), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "PENDULUM")
		p.setFont(theme.mono(8))
		p.setPen(QColor(theme.TEXT))
		p.drawText(QRect(26, 42, W - 110, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.label())
		p.setPen(QColor(theme.ACCENT2))
		p.drawText(QRect(W - 104, 42, 78, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{t:.1f} s")
		r = QRectF(26, 62, W - 52, 14)
		p.setPen(QPen(QColor(theme.ACCENT), 1.0))
		p.setBrush(Qt.BrushStyle.NoBrush)
		p.drawRect(r)
		inner = r.adjusted(3, 3, -3, -3)
		frac = self.frac()
		eva.seg_bar(p, inner, frac, theme.ACCENT)
		x = inner.left() + inner.width() * frac
		w = inner.right() - x
		if w > 8:
			pos = x + (t * 90.0) % w
			glow = QColor(theme.ACCENT2)
			glow.setAlpha(150)
			p.fillRect(QRectF(min(pos, inner.right() - 6), inner.top(), 6, inner.height()), glow)
		detail = self.module or self.detail
		if detail:
			p.setPen(QColor(theme.MUTED))
			p.setFont(theme.mono(7))
			p.drawText(QRect(26, 80, W - 52, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, p.fontMetrics().elidedText(detail, Qt.TextElideMode.ElideMiddle, W - 52))
		p.end()

	def preload(self):
		app = QApplication.instance()
		state = {"name": ""}

		def work():
			for name in BACKGROUND:
				state["name"] = name
				try:
					importlib.import_module(name)
				except Exception:
					break
			state["name"] = ""

		t = threading.Thread(target=work, daemon=True)
		t.start()
		while t.is_alive():
			name = state["name"]
			key = name if name in ("numpy", "torch") else "engine"
			if name and key != self.key:
				self.stage(key)
			self.module = name
			app.processEvents()
			self.tick()
			t.join(0.015)
		self.module = ""
		self.stage("ui")
		with self.pumping_imports():
			for name in FOREGROUND:
				importlib.import_module(name)

	def load_window(self):
		self.stage("modules")
		with self.pumping_imports():
			importlib.import_module("ui.window")

	def pumping_imports(self):
		return Pumping(self, Hook(self), sys.meta_path)

	def pumping_events(self):
		return Pumping(self, Pump(self), None)

	def build(self, make):
		self.stage("window")
		with self.pumping_events():
			return make()

	def hand_over(self, win):
		self.stage("draw")
		app = QApplication.instance()
		with self.pumping_events():
			win.show()
			end = time.perf_counter() + 5.0
			while time.perf_counter() < end:
				app.processEvents()
				handle = win.windowHandle()
				if not win.isVisible() or (handle and handle.isExposed()):
					break
				time.sleep(0.005)
		self.close()
		self.deleteLater()


class Pumping:
	def __init__(self, splash, hook, path):
		self.splash, self.hook, self.path = splash, hook, path

	def __enter__(self):
		if self.path is None:
			QApplication.instance().installEventFilter(self.hook)
		else:
			self.path.insert(0, self.hook)
		return self

	def __exit__(self, *_exc):
		if self.path is None:
			QApplication.instance().removeEventFilter(self.hook)
		elif self.hook in self.path:
			self.path.remove(self.hook)
		self.splash.detail = ""
		return False
