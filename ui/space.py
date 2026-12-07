import math
import time

import numpy as np
from PySide6.QtCore import QEvent, QLineF, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QStyle, QToolTip, QVBoxLayout, QWidget

from ui import eva, evahud, theme
from ui.iris import BUTTONS, CLICKS, NAMES
from ui.tokens import lever_color
from ui.widgets import toggle

LABELS = 40
LABEL_TRY = 300
CELL = 6
FRAME_MS = 33
HELP = "\n".join([
	"EMBEDDING SPACE",
	"",
	"orbit / move      the mouse buttons of the iris (settings ⚙ → NAVIGATION)",
	"wheel             zoom",
	"left + right drag up / down: move the view up or down",
	"double-click      center on a word, a reply token, a layer or a marker",
	"◎ CENTER / C      back to the middle   ⌖ RESET / Home   tilt, zoom and position",
	"⟳ ROTATE          slow turn, as the iris",
	"◉ TRACK           center on the model (NOW, else MODEL) and keep it in the middle",
	"",
	"top left          the levers in slider order, the three axes framed,",
	"                  the model's place on them; click a lever to go there",
	"slider            each axis slides on to the next lever (click it first: the wheel then moves it)",
])
CHIP_TIPS = {"reset": "reset the view: tilt, zoom and position   (Home)", "center": "back to the middle, keeping zoom and tilt   (C)", "rotate": "start / stop the slow turn", "track": "center on the model and keep it in the middle: NOW once measured with your levers, else MODEL\nits close words are brought in when it starts\nfollows it when the slider or a new measure moves it\nmoving the view yourself, CENTER or RESET stop it"}
HUD_SEG = 34
SMALL_W = 700
SMALL_H = 450
CHIP_NAMES = {"help": "HELP", "reset": "RESET", "rotate": "ROTATE", "center": "CENTER", "track": "TRACK"}
HUD_SAT = 1.3
SPIN = 0.035
MARKS = ("neutral", "model", "now")
MEMO_MAX = 4000
EASE = 6.0
LIN_RATE = 0.85
CAM_RATE = 1.2
REPLY_EMA = 0.15
FOLLOW_EVERY = 4
MAP_REPLY = "where the reply being written stands: on the word of the last token read"
MARK_TIPS = {"reply": "where the reply being written stands (running mean of its tokens)", "neutral": "neutral text", "model": "the model alone, on its profile", "now": "the model with your levers, on the last measure"}
EXTRA_MAX = 2400
TRAIL_MAX = 800
STRIP_H = 44
HIT = 7
DRAG = 4
DIST = 4.4
FOCAL = 1.45
AZ0 = 0.75
EL0 = 0.52
EL_MIN = 0.08
EL_MAX = 1.35
ZOOM_MIN = 0.02
NEAR = 0.03
CENTER_FROM = 1.0
CENTER_FULL = 0.12
CENTER_FOCUS = 0.45
ZOOM_MAX = 3.0
PAN = 2.0
FLOOR = -1.3
GRID = 1.3
GRID_N = 8
TIP_PATH = "PATH: the selected token's reading layer by layer, where the lens places each layer among the words\nfree while the model writes (the layers the lens already reads), nothing computed afterwards\noff: no layer path"
TIP_AUTO = "AUTO: the levers that tell the most come first, the axes follow them\nwhile a reply is written: from where the reply stands (every few tokens, the slider at the start)\nafter a new profile or measure: from where the model stands, NOW with your levers or else MODEL (your slider position kept)\nthe info box says which one it uses\noff: the axes stay where you put them"
TIP_SLIDE = "slide each axis on to the next lever: the cloud moves from one view of the levers to the next\nwheel over it to move it (it lights up), elsewhere the wheel zooms the view\nAUTO: from the most telling levers to the least"
PLAY_MS = 40
PLAY_STEP = 0.01
TIP_MAP = "MAP: every word of the model placed by what it is close to (UMAP of the model's output words)\nclose points = words the model treats alike, far apart = unrelated\na layer of the path and a marker stand on one of their top words: the one closest to the others, weighted by their odds\nREPLY stands on the word of the last token read\ndrawn once per model (a few seconds on the GPU; a rougher map in 2 to 3 min on the CPU when the GPU is full, redrawn on the GPU at the next MAP when it has room), then kept\noff: back to the lever axes, as you left them"
MAP_HIDE = 1e9
TIP_COLOR = "COLOUR: the words tinted by one lever, its + side in the + colour, its − side in the − colour, the stronger the brighter\nits poles are drawn bold on the map (as the poles of the levers you use)\nALL LEVERS: each word in the colour of the lever that marks it the most (each lever measured against its own spread), its + side bright, its − side darker\nNO COLOUR: plain grey words"
COLOR_GAMMA = 0.5
ALL = "*all*"
ALL_DARK = 0.45
COLOR_PCT = 90
COLOR_DIM = 0.45
COLOR_BIG = 0.5
REGION_ALPHA = 215
TIP_LINES = "LINES: the reply's tokens joined in the order they were written\noff: the tokens as points only (still clickable)"


def unit(v):
	n = np.linalg.norm(v)
	return v / n if n > 1e-9 else v


class SpaceView(QWidget):
	picked = Signal(object)
	slide_to = Signal(float)
	state_changed = Signal()
	selected = Signal(int)
	near_wanted = Signal(list, list)

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setMouseTracking(True)
		self.setMinimumSize(160, 140)
		self.tids = []
		self.names = {}
		self.colors = {}
		self.ids = []
		self.strs = []
		self.base_n = 0
		self.edge = np.zeros(0, dtype=bool)
		self.S = np.zeros((0, 0), dtype=np.float32)
		self.scale = np.ones(0, dtype=np.float32)
		self.gdim = 0
		self.map_full = True
		self.regions = []
		self.poles = {}
		self.color_tid = None
		self.map_on = False
		self.axes = []
		self.seq = []
		self.u = 0.0
		self.M = np.zeros((0, 3), dtype=np.float32)
		self.blend = []
		self.marks = {}
		self.doses = {}
		self.trail = []
		self.sel = None
		self.follow = None
		self.compare = None
		self.path_on = True
		self.lines_on = True
		self.az, self.el, self.zoom, self.pan, self.lift = AZ0, EL0, 1.0, [0.0, 0.0], 0.0
		self.press = None
		self.focused = False
		self.focus_full = None
		self.track = False
		self.follow_on = False
		self.smooth = True
		self.M_goal = None
		self.goal = None
		self.anim_t = QTimer(self)
		self.anim_t.timeout.connect(self.animate)
		self.t_anim = time.perf_counter()
		self.rotate = False
		self.spin = SPIN
		self.chips = {}
		self.chip_hover = None
		self.hud_segs = []
		self.hud_rect = QRectF()
		self.hud_geo = (8.0, HUD_SEG, 1)
		self.hud_drag = False
		self.hud_tag = ""
		self.hud_auto = False
		self.reply_t = 0.0
		self.t_last = time.perf_counter()
		self.frame_ms = FRAME_MS
		self.cam = None
		self.painting = False
		self.memo_geo, self.memo_box = None, {}
		self.cloud_img = None
		self.back_img = None
		self.back_key = None
		self.cloud_ver = 0
		self.widths = {}
		self.labelled = []
		self.labelled_mode = None
		self.rot_t = QTimer(self)
		self.rot_t.timeout.connect(self.tick)
		self.path_hits = []
		self.rdrag = None
		self.menu_block = 0.0
		self.drag = None
		self.pan_drag = None
		self.lift_drag = None
		self.set_controls("left", "right", "middle click", "middle double-click")
		self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
		self.hover = None
		self.hover_layer = None
		self.empty = "load a model: its levers become the axes"
		self.proj = None

	def set_cloud(self, d, names):
		d = d or {}
		self.cloud_ver = getattr(self, "cloud_ver", 0) + 1
		self.labelled = []
		self.names = dict(names or {})
		self.colors = {t: lever_color(n) for n, t in enumerate(self.names)}
		tids = list(d.get("tids") or [])
		gdim = int(d.get("gdim") or 0) if tids else 0
		if gdim != self.gdim or tids != self.tids:
			self.trail, self.sel, self.compare, self.marks, self.focus_full = [], None, None, {}, None
		self.tids = tids
		self.gdim = gdim
		self.map_full = d.get("map_full", True) is not False
		self.regions = list(d.get("regions") or [])
		self.poles = dict(d.get("poles") or {})
		self.ids = list(d.get("ids") or [])
		self.strs = list(d.get("str") or [])
		self.edge = np.asarray(d.get("edge") or [], dtype=bool)
		self.S = np.asarray(d.get("s") or np.zeros((0, self.dim())), dtype=np.float32).reshape(-1, self.dim()) if self.tids else np.zeros((0, 0), dtype=np.float32)
		self.scale = np.maximum(np.percentile(np.abs(self.S), 99, axis=0), 1e-3).astype(np.float32) if len(self.S) else np.ones(self.dim(), dtype=np.float32)
		if self.gdim and len(self.S):
			self.scale[len(self.tids):] = self.scale[len(self.tids):].max()
		self.base_n = len(self.ids)
		self.empty = "" if len(self.S) else "load a model: its levers become the axes" if not d else "no measured lever: a lever needs words on both sides to be an axis" if not self.tids else "no readable word in the vocabulary"
		if len(self.seq) != len(self.tids) or (self.seq and max(self.seq) >= len(self.tids)):
			self.seq = list(range(len(self.tids)))
		self.set_u(self.u)
		self.update()

	def add_points(self, d):
		if not d or list(d.get("tids") or []) != self.tids or int(d.get("gdim") or 0) != self.gdim or not len(self.S):
			return
		have = set(self.ids)
		new = [k for k, i in enumerate(d.get("ids") or []) if i not in have]
		if not new:
			return
		S = np.asarray(d["s"], dtype=np.float32)[new]
		self.ids += [d["ids"][k] for k in new]
		self.strs += [d["str"][k] for k in new]
		self.edge = np.concatenate([self.edge, np.zeros(len(new), dtype=bool)])
		self.S = np.vstack([self.S, S])
		self.cloud_ver += 1
		cut = len(self.ids) - self.base_n - EXTRA_MAX
		if cut > 0:
			self.labelled = []
			keep = np.r_[0:self.base_n, self.base_n + cut:len(self.ids)]
			self.ids = [self.ids[k] for k in keep]
			self.strs = [self.strs[k] for k in keep]
			self.edge, self.S = self.edge[keep], self.S[keep]
		self.proj = None
		self.update()

	def set_axes(self, tids, order=None, u=0.0):
		first = [self.tids.index(t) for t in tids if t in self.tids][:3]
		rest = [self.tids.index(t) for t in order or [] if t in self.tids]
		self.seq = first + [j for j in rest + list(range(len(self.tids))) if j not in first]
		self.seq = list(dict.fromkeys(self.seq))
		self.set_u(u)

	def set_u(self, u):
		n = len(self.seq)
		self.u = float(u) % n if n > 3 else 0.0
		self.blend = []
		old = self.M
		self.M = np.zeros((self.dim(), 3), dtype=np.float32)
		self.axes = []
		if n >= 3:
			k, f = int(math.floor(self.u)), self.u - math.floor(self.u)
			for a in range(3):
				j0, j1 = self.seq[(k + a) % n], self.seq[(k + a + 1) % n]
				self.blend.append((j0, j1, f))
				self.M[j0, a] += (1 - f) / self.scale[j0]
				self.M[j1, a] += f / self.scale[j1]
			self.axes = [b[0] if b[2] < 0.5 else b[1] for b in self.blend]
		if self.map_live():
			self.M = np.zeros((self.dim(), 3), dtype=np.float32)
			L = len(self.tids)
			for a in range(3):
				self.M[L + a, a] = 1.0 / self.scale[L + a]
		elif n < 3:
			self.M_goal = None
			self.update()
			return
		if old.shape == self.M.shape and np.array_equal(old, self.M):
			self.M = old
		if self.smooth and self.isVisible() and old.shape == self.M.shape and np.abs(old - self.M).max() > 1e-6:
			self.M_goal, self.M = self.M, old
			self.start_anim()
		else:
			self.M_goal = None
		self.keep_focus()
		self.follow_model()
		self.update()

	def dim(self):
		return len(self.tids) + self.gdim

	def map_live(self):
		return self.map_on and self.gdim == 3

	def can_draw(self):
		return self.map_live() or len(self.blend) == 3

	def set_map(self, on):
		self.map_on = bool(on)
		self.set_u(self.u)

	def view_scale(self):
		sc = self.scale.copy()
		if len(sc) != self.dim():
			return sc
		L = len(self.tids)
		if self.map_live():
			sc[:L] = MAP_HIDE
		else:
			sc[L:] = MAP_HIDE
		return sc

	def axis_name(self, a, short=False):
		j0, j1, f = self.blend[a]
		n0, n1 = self.names.get(self.tids[j0], self.tids[j0]).upper(), self.names.get(self.tids[j1], self.tids[j1]).upper()
		if f < 0.03:
			return n0
		if f > 0.97:
			return n1
		return f"{n0} → {n1}" + ("" if short else f" {f:.0%}")

	def axis_color(self, a):
		j0, j1, f = self.blend[a]
		c0, c1 = QColor(self.colors.get(self.tids[j0], QColor(theme.MUTED))), QColor(self.colors.get(self.tids[j1], QColor(theme.MUTED)))
		return QColor.fromRgbF(c0.redF() * (1 - f) + c1.redF() * f, c0.greenF() * (1 - f) + c1.greenF() * f, c0.blueF() * (1 - f) + c1.blueF() * f)

	def axis_mix(self, values):
		return [(1 - f) * float(values[j0]) + f * float(values[j1]) for j0, j1, f in self.blend]

	def to3(self, V):
		V = np.atleast_2d(np.asarray(V, dtype=np.float32))
		if not self.can_draw() or V.shape[-1] != self.dim():
			return np.zeros((len(V), 3), dtype=np.float32)
		X = V @ self.M
		return np.sign(X) * np.sqrt(np.abs(X))

	def set_fps(self, fps):
		self.frame_ms = max(8, int(round(1000.0 / max(1, int(fps)))))
		for tm in (self.anim_t, self.rot_t):
			if tm.isActive():
				tm.start(self.frame_ms)

	def camera(self):
		if self.cam is not None:
			return self.cam
		dist = DIST * self.zoom
		tx, tz = self.pan
		ty = self.lift
		ce, se, ca, sa = math.cos(self.el), math.sin(self.el), math.cos(self.az), math.sin(self.az)
		eye = np.array([tx + dist * ce * ca, ty + dist * se, tz + dist * ce * sa], dtype=np.float32)
		f = unit(np.array([tx, ty, tz], dtype=np.float32) - eye)
		right = unit(np.cross(f, np.array([0.0, 1.0, 0.0], dtype=np.float32)))
		return eye, right, np.cross(right, f), f, dist

	def project(self, P):
		eye, right, up, f, _dist = self.camera()
		D = np.asarray(P, dtype=np.float32).reshape(-1, 3) - eye
		z = D @ f
		r = self.room()
		k = r.height() * FOCAL / np.maximum(z, NEAR)
		return np.stack([r.center().x() + (D @ right) * k, r.center().y() - (D @ up) * k, z], 1)

	def reset_view(self):
		self.goal = None
		self.focus_full = None
		self.az, self.el, self.zoom, self.pan, self.lift = AZ0, EL0, 1.0, [0.0, 0.0], 0.0
		self.focused = False
		self.set_track(False)
		self.update()

	def center_view(self):
		self.goal = None
		self.focus_full = None
		self.pan, self.lift = [0.0, 0.0], 0.0
		self.focused = False
		self.set_track(False)
		self.update()

	def model_mark(self):
		return self.marks.get("now") or self.marks.get("model")

	def follow_model(self):
		m = self.model_mark()
		if not (self.track and m and self.can_draw() and len(m["v"]) == self.dim()):
			return
		M = self.M_goal if self.M_goal is not None else self.M
		X = np.asarray(m["v"], dtype=np.float32) @ M
		v = np.sign(X) * np.sqrt(np.abs(X))
		if self.smooth and self.isVisible():
			self.goal = [float(max(-PAN, min(PAN, v[0]))), float(max(FLOOR, min(-FLOOR, v[1]))), float(max(-PAN, min(PAN, v[2])))]
			self.focused = True
			self.start_anim()
		else:
			self.focus(v)

	def start_anim(self):
		if not self.anim_t.isActive():
			self.t_anim = time.perf_counter()
			self.anim_t.start(self.frame_ms)

	def animate(self):
		now = time.perf_counter()
		dt, self.t_anim = min(now - self.t_anim, 0.1), now
		k = 1.0 - math.exp(-EASE * dt)
		busy = False
		if self.M_goal is not None:
			if self.M_goal.shape != self.M.shape:
				self.M_goal = None
			else:
				delta = self.M_goal - self.M
				ref = max(1.0, float(np.abs(self.M_goal).max()))
				d = float(np.abs(delta).max())
				if self.follow_on:
					step = LIN_RATE * dt * ref
					self.M = self.M_goal.copy() if d <= step else self.M + delta * (step / d)
				else:
					self.M = self.M + delta * k
				if np.abs(self.M_goal - self.M).max() < 2e-3 * ref:
					self.M, self.M_goal = self.M_goal, None
				else:
					busy = True
		if self.goal is not None:
			gx, gy, gz = self.goal
			if self.follow_on:
				d = math.sqrt((gx - self.pan[0]) ** 2 + (gz - self.pan[1]) ** 2 + (gy - self.lift) ** 2)
				f = 1.0 if d <= CAM_RATE * dt else CAM_RATE * dt / d
			else:
				f = k
			self.pan = [self.pan[0] + (gx - self.pan[0]) * f, self.pan[1] + (gz - self.pan[1]) * f]
			self.lift += (gy - self.lift) * f
			if abs(gx - self.pan[0]) + abs(gz - self.pan[1]) + abs(gy - self.lift) < 1e-3:
				self.pan, self.lift, self.goal = [gx, gz], gy, None
			else:
				busy = True
		self.keep_focus()
		if not busy:
			self.anim_t.stop()
		self.update()

	def settle(self):
		if self.M_goal is not None:
			self.M, self.M_goal = self.M_goal, None
		if self.goal is not None:
			gx, gy, gz = self.goal
			self.pan, self.lift, self.goal = [gx, gz], gy, None
		self.anim_t.stop()

	def set_track(self, on):
		on = bool(on)
		if on == self.track:
			return
		self.track = on
		self.follow_model()
		m = self.model_mark()
		if on and m and len(self.scale) == len(m["v"]):
			self.near_wanted.emit([float(x) for x in m["v"]], [float(x) for x in self.view_scale()])
		self.update()
		self.state_changed.emit()

	def set_rotate(self, on):
		self.rotate = bool(on)
		self.t_last = time.perf_counter()
		if self.rotate:
			self.rot_t.start(self.frame_ms)
		else:
			self.rot_t.stop()
		self.update()
		self.state_changed.emit()

	def tick(self):
		now = time.perf_counter()
		dt, self.t_last = min(now - self.t_last, 0.1), now
		if not self.isVisible() or self.drag is not None:
			return
		self.az += self.spin * dt
		self.update()

	def help_tip(self):
		return evahud.help_html(HELP) if eva.on() else HELP

	def show_help(self):
		r = self.chips.get("help")
		at = self.mapToGlobal(r.topLeft().toPoint() if r else self.rect().center())
		QToolTip.showText(at, self.help_tip(), self, self.rect(), 30000)

	def chip_action(self, key):
		if key == "help":
			self.show_help()
		elif key == "reset":
			self.reset_view()
		elif key == "center":
			self.center_view()
		elif key == "rotate":
			self.set_rotate(not self.rotate)
		elif key == "track":
			self.set_track(not self.track)

	def chip_at(self, pos):
		return next((k for k, r in self.chips.items() if r.contains(pos)), None)

	def draw_chips(self, p):
		key = (self.rotate, self.track, self.chip_hover, self.width(), self.room().bottom(), p.font().key(), theme.ACCENT, theme.ACCENT2, theme.LINE2, theme.PANEL2, theme.MUTED)
		c = getattr(self, "chip_cache", None)
		if c is None or c[0] != key:
			c = self.chip_cache = (key, self.chip_plan(p))
		self.chips = {k: QRectF(r) for k, r, _pen, _brush, _tc, _text in c[1]}
		for _k, r, pen, brush, tc, text in c[1]:
			p.setPen(pen)
			p.setBrush(brush)
			p.drawRect(r)
			p.setBrush(Qt.BrushStyle.NoBrush)
			p.setPen(tc)
			p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

	def chip_plan(self, p):
		fm = p.fontMetrics()
		items = [("help", "?"), ("reset", "⌖ RESET"), ("rotate", "⟳ ROTATE" if self.rotate else "❚❚ ROTATE"), ("center", "◎ CENTER"), ("track", "◉ TRACK" if self.track else "○ TRACK")]
		small = self.small()
		if small:
			items = [(k, t.split(" ")[0]) for k, t in items]
		ch, pad = (16.0, 10) if small else (20.0, 16)
		x = self.width() - (5.0 if small else 8.0)
		y = self.room().bottom() - ch - (4.0 if small else 6.0)
		out = []
		for key, text in items:
			w = fm.horizontalAdvance(text) + pad
			x -= w
			hot = key == self.chip_hover
			on = (key == "rotate" and self.rotate) or (key == "track" and self.track)
			out.append((key, QRectF(x, y, w, ch), QPen(theme.qc(theme.ACCENT if hot else (theme.ACCENT2 if on else theme.LINE2), 220 if hot else 160), 1), theme.qc(theme.PANEL2, 200), theme.qc(theme.ACCENT2 if hot or on else theme.MUTED), text))
			x -= 4 if small else 6
		return out

	def draw_hud(self, p):
		self.hud_segs, self.hud_rect = [], QRectF()
		n = len(self.seq)
		if self.map_live():
			self.draw_map_hud(p)
			return
		if n < 3 or len(self.blend) < 3:
			return
		if self.hud_auto:
			src = "REPLY" if time.perf_counter() - self.reply_t < 2.0 else "NOW" if "now" in self.marks else "MODEL" if "model" in self.marks else "ACTIVE LEVERS"
			tag = f"AUTO · {src}"
		else:
			tag = self.hud_tag
		marks = tuple((k, tuple(self.marks[k]["v"])) for k in ("model", "now") if self.marks.get(k))
		key = (tag, tuple(self.seq), self.u, tuple(self.blend), tuple(self.tids), tuple(self.names.items()), tuple((t, c.name()) for t, c in self.colors.items()), marks, self.M.shape, self.M.tobytes(), self.width(), p.font().key(), theme.MUTED, theme.ACCENT, theme.TEXT, theme.LINE2, theme.PANEL)
		c = getattr(self, "hud_cache", None)
		if c is None or c[0] != key:
			c = self.hud_cache = (key, *self.hud_plan(p, tag))
		_key, run, segs, rect, geo = c
		self.hud_segs, self.hud_rect, self.hud_geo = list(segs), QRectF(rect), geo
		run(p)

	def hud_plan(self, p, tag):
		n = len(self.seq)
		fm = p.fontMetrics()
		small = self.small()
		lh = 10.0 if small else 13.0
		bar = 5.0 if small else 7.0
		seg = max(5.0 if small else 8.0, min(HUD_SEG * (0.5 if small else 1.0), min(self.width() * (0.28 if small else 0.55), 380.0) / n))
		k = int(math.floor(self.u)) % n
		head = (f"{k + 1}–{(k + 2) % n + 1}/{n}" if small else f"LEVERS {k + 1}–{(k + 2) % n + 1} OF {n}") + (f" · {tag}" if tag else "")
		lines = [(head, QColor(theme.MUTED))]
		for a in range(3):
			lines.append(("XYZ"[a] + "  " + self.axis_name(a), vivid(self.axis_color(a))))
		for key in ("model", "now"):
			m = self.marks.get(key)
			if m and len(m["v"]) == self.M.shape[0]:
				c = np.asarray(m["v"], dtype=np.float32) @ self.M
				lines.append((f"{key.upper():<6} " + "  ".join(f"{'XYZ'[a]} {c[a]:+.2f}" for a in range(3)), QColor(theme.ACCENT if key == "now" else theme.TEXT)))
		x0, y0 = (5.0, 5.0) if small else (8.0, 8.0)
		geo = (x0, seg, n)
		w = max(n * seg, max(fm.horizontalAdvance(s) for s, _c in lines)) + (8 if small else 12)
		h = lh + 1 + bar + 3 + lh * (len(lines) - 1) + (3 if small else 4)
		rect = QRectF(x0 - (3 if small else 4), y0 - (3 if small else 4), w, h)
		box_pen, box_brush = QPen(theme.qc(theme.LINE2, 160), 1), theme.qc(theme.PANEL, 190)
		head_at = QPointF(x0, y0 + lh - 4)
		ys = y0 + lh + 1
		fills, segs = [], []
		for i, j in enumerate(self.seq):
			r = QRectF(x0 + i * seg, ys, seg - (1 if small else 2), bar)
			inside = (i - self.u) % n < 3 or (i + 1 - self.u) % n < 1
			col = vivid(QColor(self.colors.get(self.tids[j], QColor(theme.MUTED))))
			col.setAlpha(230 if inside else 70)
			fills.append((r, col))
			segs.append((r.adjusted(0, -3, 0, 3), i))
		frame_pen = QPen(theme.qc(theme.ACCENT), 1.2)
		start = self.u * seg
		frames = [QRectF(x0 + a - 1, ys - 2, b - a, bar + 4) for a, b in ((start, min(start + 3 * seg, n * seg)), (0.0, max(0.0, start + 3 * seg - n * seg))) if b - a > 0.5]
		texts = []
		y = ys + bar + 3 + lh - 1
		for s, c in lines[1:]:
			texts.append((c, QPointF(x0, y), s))
			y += lh

		def run(q):
			q.setPen(box_pen)
			q.setBrush(box_brush)
			q.drawRect(rect)
			q.setBrush(Qt.BrushStyle.NoBrush)
			q.setPen(lines[0][1])
			q.drawText(head_at, lines[0][0])
			for r, col in fills:
				q.fillRect(r, col)
			q.setPen(frame_pen)
			for r in frames:
				q.drawRect(r)
			for c, at, s in texts:
				q.setPen(c)
				q.drawText(at, s)
		return run, segs, rect, geo

	def draw_map_hud(self, p):
		fm = p.fontMetrics()
		lines = [("WORD MAP · UMAP OF THE MODEL'S WORDS", QColor(theme.MUTED)), ("close points: words used alike", QColor(theme.MUTED))]
		for key in ("model", "now"):
			m = self.marks.get(key)
			if m and m.get("top"):
				lines.append((f"{key.upper():<6} " + " · ".join(shown(w) for w in m["top"]), QColor(theme.ACCENT if key == "now" else theme.TEXT)))
		small = self.small()
		lh = 10.0 if small else 13.0
		x0, y0 = (5.0, 5.0) if small else (8.0, 8.0)
		w = max(fm.horizontalAdvance(s) for s, _c in lines) + (8 if small else 12)
		self.hud_rect = QRectF(x0 - (3 if small else 4), y0 - (3 if small else 4), w, lh * len(lines) + (6 if small else 8))
		p.setPen(QPen(theme.qc(theme.LINE2, 160), 1))
		p.setBrush(theme.qc(theme.PANEL, 190))
		p.drawRect(self.hud_rect)
		p.setBrush(Qt.BrushStyle.NoBrush)
		y = y0 + lh - 4
		for s, c in lines:
			p.setPen(c)
			p.drawText(QPointF(x0, y), s)
			y += lh

	def hud_u(self, x):
		x0, seg, n = self.hud_geo
		return min(n - 0.01, max(0.0, (x - x0) / seg - 0.5))

	def hud_at(self, pos):
		return next((i for r, i in self.hud_segs if r.contains(pos)), None)

	def center_weight(self):
		start = CENTER_FROM * (CENTER_FOCUS if self.focused else 1.0)
		full = CENTER_FULL * (CENTER_FOCUS if self.focused else 1.0)
		x = min(1.0, max(0.0, (start - self.zoom) / max(start - full, 1e-6)))
		return x * x * (3 - 2 * x)

	def focus(self, v, full=None):
		self.goal = None
		self.focus_full = None if full is None else np.asarray(full, dtype=np.float32)
		self.pan = [float(max(-PAN, min(PAN, v[0]))), float(max(-PAN, min(PAN, v[2])))]
		self.lift = float(max(FLOOR, min(-FLOOR, v[1])))
		self.focused = True
		self.update()

	def keep_focus(self):
		f = getattr(self, "focus_full", None)
		if f is None or self.track or len(f) != self.dim() or not self.can_draw():
			return
		X = f @ self.M
		v = np.sign(X) * np.sqrt(np.abs(X))
		self.pan = [float(max(-PAN, min(PAN, v[0]))), float(max(-PAN, min(PAN, v[2])))]
		self.lift = float(max(FLOOR, min(-FLOOR, v[1])))

	def drop_focus(self):
		self.focus_full = None

	def set_controls(self, orbit, pan, center, reset, spin=None):
		if spin is not None:
			self.spin = float(spin)
		self.orbit_name = orbit if orbit in BUTTONS else "left"
		self.pan_name = pan if pan in BUTTONS and pan != self.orbit_name else ("right" if self.orbit_name != "right" else "left")
		center = center if center in CLICKS else "none"
		reset = reset if reset in CLICKS and reset != center else "none"
		self.click_map = {CLICKS[n]: action for n, action in ((center, "center"), (reset, "reset")) if CLICKS.get(n)}

	def small(self):
		return self.width() < SMALL_W or self.room().height() < SMALL_H

	def nav_font(self):
		return theme.mono(6.5) if self.small() else theme.mono(7.5)

	def room(self):
		h = self.height() - (STRIP_H if self.strip() is not None else 0)
		return QRectF(0, 0, self.width(), max(40, h))

	def sel_index(self):
		if not self.trail:
			return None
		return self.sel if self.sel is not None and 0 <= self.sel < len(self.trail) else len(self.trail) - 1

	def sel_paths(self):
		k = self.sel_index()
		if k is None:
			return None, None, []
		c = self.compare
		if c and c.get("i") == k:
			return np.asarray(c["with"], dtype=np.float32), np.asarray(c["without"], dtype=np.float32), list(c["layers"])
		t = self.trail[k]
		return (np.asarray(t["path"], dtype=np.float32) if t.get("path") is not None else None), None, list(t.get("layers") or [])

	def sel_tops(self):
		k = self.sel_index()
		if k is None:
			return None, None
		c = self.compare
		if c and c.get("i") == k:
			return c.get("with_top"), c.get("without_top")
		return self.trail[k].get("top"), None

	def strip(self):
		w, wo, layers = self.sel_paths() if self.path_on else (None, None, [])
		if w is None or wo is None or w.shape != wo.shape:
			return None
		d = np.linalg.norm((w - wo) / self.view_scale(), axis=1) if len(self.scale) == w.shape[1] else np.linalg.norm(w - wo, axis=1)
		return d, layers

	def geo_key(self):
		r = self.room()
		return (self.az, self.el, self.zoom, tuple(self.pan), self.lift, self.M.shape, self.M.tobytes(), r.width(), r.height())

	def memo(self, key, fn):
		if not self.painting:
			return fn()
		box = self.memo_box
		if key not in box:
			if len(box) > MEMO_MAX:
				box.clear()
			box[key] = fn()
		return box[key]

	def paintEvent(self, e):
		self.cam = None
		geo = self.geo_key()
		if getattr(self, "memo_geo", None) != geo:
			self.memo_geo, self.memo_box = geo, {}
		self.cam = self.camera()
		self.painting = True
		try:
			self.paint(e)
		finally:
			self.cam = None
			self.painting = False

	def paint(self, _e):
		p = QPainter(self)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		p.setFont(theme.mono(7.5))
		fm = QFontMetricsF(p.font())
		if self.empty or not self.can_draw():
			p.setPen(theme.qc(theme.MUTED))
			p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.empty or "needs three measured levers to pick the axes from")
			return
		self.draw_back(p, fm)
		self.draw_arrow(p)
		self.draw_trail(p)
		self.path_hits = []
		if self.path_on:
			self.draw_paths(p)
		self.draw_marks(p)
		self.draw_follow(p, fm)
		p.setFont(self.nav_font())
		self.draw_hud(p)
		self.draw_chips(p)
		p.setFont(theme.mono(7.5))
		self.draw_hover(p, fm)
		self.draw_strip(p)

	def back_key_now(self):
		return (self.az, self.el, self.zoom, tuple(self.pan), self.lift, self.map_live(), self.color_tid, len(self.regions), id(self.poles), tuple(sorted((k, round(float(v), 3)) for k, v in self.doses.items())), id(self.M), float(self.M.sum()) if self.M.size else 0.0, len(self.S), self.cloud_ver, self.width(), self.height(), self.room().height(), self.devicePixelRatioF(), self.focused, theme.MUTED, theme.TEXT, theme.LINE2, theme.HANDLE, tuple(self.names.items()), tuple(sorted((k, v.name()) for k, v in self.colors.items())))

	def draw_back(self, p, fm):
		key = self.back_key_now()
		if key != self.back_key or self.back_img is None:
			dpr = self.devicePixelRatioF()
			img = self.back_img
			W, H = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
			if img is None or img.width() != W or img.height() != H:
				img = self.back_img = QImage(W, H, QImage.Format.Format_ARGB32_Premultiplied)
			img.setDevicePixelRatio(dpr)
			img.fill(Qt.GlobalColor.transparent)
			q = QPainter(img)
			q.setRenderHint(QPainter.RenderHint.Antialiasing)
			q.setFont(p.font())
			self.draw_floor(q)
			self.draw_axes(q)
			self.reserved = []
			if self.map_live():
				self.draw_poles(q)
				self.draw_regions(q)
			self.draw_cloud(q, fm)
			q.end()
			self.back_key = key
		p.drawImage(QPointF(0, 0), self.back_img)

	def draw_floor(self, p):
		ticks = np.linspace(-GRID, GRID, GRID_N + 1, dtype=np.float32)
		segs = []
		for t in ticks:
			segs.append(((t, FLOOR, -GRID), (t, FLOOR, GRID)))
			segs.append(((-GRID, FLOOR, t), (GRID, FLOOR, t)))
		ends = self.project(np.array([pt for s in segs for pt in s], dtype=np.float32))
		depth = ends[:, 2]
		lo, hi = float(depth.min()), float(depth.max())
		groups = {}
		for k in range(len(segs)):
			a, b = ends[2 * k], ends[2 * k + 1]
			if a[2] <= NEAR or b[2] <= NEAR:
				continue
			near = 1.0 - ((a[2] + b[2]) / 2 - lo) / max(hi - lo, 1e-6)
			edge = k in (0, 1, 2 * GRID_N, 2 * GRID_N + 1)
			groups.setdefault((edge, min(3, int(near * 4))), []).append(QLineF(float(a[0]), float(a[1]), float(b[0]), float(b[1])))
		for (edge, band), lines in groups.items():
			p.setPen(QPen(theme.qc(theme.HANDLE if edge else theme.LINE2, int(70 + 120 * (band + 0.5) / 4)), 1.0))
			p.drawLines(lines)
		o, f = self.project(np.array([[0, 0, 0], [0, FLOOR, 0]], dtype=np.float32))
		p.setPen(QPen(theme.qc(theme.HANDLE, 140), 1.0, Qt.PenStyle.DotLine))
		seg(p, o, f)

	def drop(self, p, v, color):
		a, b = self.project(np.array([v, [v[0], FLOOR, v[2]]], dtype=np.float32))
		self.drop_at(p, a, b, color)

	def drop_full(self, p, v, color):
		a, b = self.memo(("drop", tuple(v)), lambda: self.project(np.array([w := self.to3([v])[0], [w[0], FLOOR, w[2]]], dtype=np.float32)))
		self.drop_at(p, a, b, color)

	def drop_at(self, p, a, b, color):
		p.setPen(QPen(color, 1.0, Qt.PenStyle.DotLine))
		seg(p, a, b)
		p.drawEllipse(QPointF(b[0], b[1]), 2.5, 1.2)

	def draw_axes(self, p):
		if self.map_live():
			return
		for k in range(len(self.blend)):
			e = np.zeros((2, 3), dtype=np.float32)
			e[0, k], e[1, k] = -1.25, 1.25
			a, b = self.project(e)
			col = self.axis_color(k)
			col.setAlpha(150)
			p.setPen(QPen(col, 1.2))
			seg(p, a, b)
			col.setAlpha(255)
			p.setPen(col)
			name = "+ " + self.axis_name(k)
			x = max(2.0, min(b[0] + 4, self.width() - p.fontMetrics().horizontalAdvance(name) - 2))
			if b[2] > NEAR:
				p.drawText(QPointF(x, b[1] + 3), name)
			if a[2] > NEAR:
				p.drawText(QPointF(max(2.0, a[0] - 10), a[1] + 3), "−")

	def draw_cloud(self, p, fm):
		P = self.to3(self.S)
		q = self.project(P)
		self.proj = q
		seen = np.nonzero(q[:, 2] > NEAR)[0]
		if not len(seen):
			return
		self.paint_points(p, q, seen)
		r0 = self.room()
		w = self.center_weight()
		z = q[seen, 2]
		depth = (z - z.min()) / max(float(z.max() - z.min()), 1e-6)
		half = math.hypot(r0.width(), r0.height()) / 2
		center = np.hypot(q[seen, 0] - r0.center().x(), q[seen, 1] - r0.center().y()) / max(half, 1.0)
		score = (1 - w) * depth + w * center + (1 - w) * (~self.edge[seen]).astype(np.float32)
		cand = seen[np.argsort(score)][:LABEL_TRY]
		best = set(int(i) for i in cand)
		keep = [i for i in self.labelled if i in best]
		held = set(keep)
		cand = keep + [int(i) for i in cand if int(i) not in held]
		shown_now = []
		W, H = self.width(), self.height()
		grid = np.zeros((H // CELL + 2, W // CELL + 2), dtype=bool)
		for r in getattr(self, "reserved", []):
			grid[max(0, int(r.top()) // CELL):max(0, int(r.bottom()) // CELL + 1), max(0, int(r.left()) // CELL):max(0, int(r.right()) // CELL + 1)] = True
		n = 0
		p.setPen(theme.qc(theme.TEXT, 150))
		for i in cand:
			if n >= LABELS:
				break
			s = self.strs[i]
			w = self.widths.get(s)
			if w is None:
				w = self.widths[s] = fm.horizontalAdvance(s) + 2
			x, y = float(q[i, 0]) + 3, float(q[i, 1]) - 11
			if x < 0 or y < 0 or x + w > W or y + 11 > H:
				continue
			c0, c1, r0_, r1 = int(x) // CELL, int(x + w) // CELL + 1, int(y) // CELL, int(y + 11) // CELL + 1
			if grid[r0_:r1, c0:c1].any():
				continue
			grid[r0_:r1, c0:c1] = True
			n += 1
			shown_now.append(int(i))
			p.drawText(QPointF(x, float(q[i, 1]) - 2), s)
		self.labelled = shown_now

	def paint_points(self, p, q, seen):
		dpr = self.devicePixelRatioF()
		W, H = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
		img = self.cloud_img
		if img is None or img.width() != W or img.height() != H:
			img = self.cloud_img = QImage(W, H, QImage.Format.Format_ARGB32_Premultiplied)
		img.setDevicePixelRatio(dpr)
		arr = np.ndarray((H, img.bytesPerLine() // 4), dtype=np.uint32, buffer=img.bits())
		arr[:] = 0
		order = seen[np.argsort(-q[seen, 2])]
		z = q[order, 2]
		lo, hi = float(z.min()), float(z.max())
		a = 200 - 150 * (z - lo) / max(hi - lo, 1e-6)
		r, g, b, w = self.point_rgb(order)
		if w is not None:
			a = np.maximum(a * (COLOR_DIM + (1 - COLOR_DIM) * np.minimum(1.0, w / COLOR_BIG)), 255 * w)
		a = np.clip(a, 0, 255).astype(np.uint32)
		val = (a << 24) | ((a * r // 255) << 16) | ((a * g // 255) << 8) | (a * b // 255)
		base = max(1, int(round(2 * dpr)))
		big = np.zeros(len(order), dtype=bool) if w is None else w >= COLOR_BIG
		for sel, size in ((~big, base), (big, base + max(1, int(round(dpr))))):
			if not sel.any():
				continue
			xs = np.round(q[order[sel], 0] * dpr - size / 2).astype(np.int64)
			ys = np.round(q[order[sel], 1] * dpr - size / 2).astype(np.int64)
			ok = (xs >= 0) & (ys >= 0) & (xs <= W - size) & (ys <= H - size)
			xs, ys, v = xs[ok], ys[ok], val[sel][ok]
			for dy in range(size):
				for dx in range(size):
					arr[ys + dy, xs + dx] = v
		p.drawImage(QPointF(0, 0), img)

	def point_rgb(self, order):
		c = QColor(theme.MUTED)
		base = np.array([c.red(), c.green(), c.blue()], dtype=np.float32)
		t = self.color_tid
		if self.map_live() and t == ALL and self.tids:
			return self.all_rgb(order, base)
		if not (self.map_live() and t in self.tids):
			return tuple(np.full(len(order), int(x), dtype=np.uint32) for x in base) + (None,)
		j = self.tids.index(t)
		key = (self.cloud_ver, len(self.S), j)
		if getattr(self, "color_ref", (None, 0))[0] != key:
			self.color_ref = (key, max(float(np.percentile(np.abs(self.S[:, j]), COLOR_PCT)), 1e-6))
		x = np.clip(self.S[order, j] / self.color_ref[1], -1.0, 1.0)
		w = np.abs(x) ** COLOR_GAMMA
		pc, mc = vivid(QColor(theme.PLUS)), vivid(QColor(theme.MINUS))
		tip = np.where(x[:, None] >= 0, np.array([pc.red(), pc.green(), pc.blue()], dtype=np.float32), np.array([mc.red(), mc.green(), mc.blue()], dtype=np.float32))
		rgb = (base * (1 - w[:, None]) + tip * w[:, None]).clip(0, 255).astype(np.uint32)
		return rgb[:, 0], rgb[:, 1], rgb[:, 2], w

	def all_rgb(self, order, base):
		L = len(self.tids)
		key = (self.cloud_ver, len(self.S), ALL)
		if getattr(self, "color_ref", (None, 0))[0] != key:
			self.color_ref = (key, np.maximum(np.percentile(np.abs(self.S[:, :L]), COLOR_PCT, axis=0), 1e-6))
		X = np.clip(self.S[order, :L] / self.color_ref[1], -1.0, 1.0)
		j = np.abs(X).argmax(1)
		x = X[np.arange(len(order)), j]
		w = np.abs(x) ** COLOR_GAMMA
		bg = QColor(theme.BG)
		dark = np.array([bg.red(), bg.green(), bg.blue()], dtype=np.float32)
		pal = np.array([[c.red(), c.green(), c.blue()] for c in (vivid(QColor(self.colors.get(tid, QColor(theme.MUTED)))) for tid in self.tids)], dtype=np.float32)
		tip = pal[j]
		tip = np.where(x[:, None] >= 0, tip, tip * (1 - ALL_DARK) + dark * ALL_DARK)
		rgb = (base * (1 - w[:, None]) + tip * w[:, None]).clip(0, 255).astype(np.uint32)
		return rgb[:, 0], rgb[:, 1], rgb[:, 2], w

	def map_vecs(self, gs):
		V = np.zeros((len(gs), self.dim()), dtype=np.float32)
		if len(gs):
			V[:, len(self.tids):] = np.asarray(gs, dtype=np.float32)
		return V

	def draw_poles(self, p):
		keys = [t for t in self.tids if t in self.poles]
		if not keys:
			return
		ends = self.project(self.to3(self.map_vecs([self.poles[t][s] for t in keys for s in ("minus", "plus")])))
		fm = p.fontMetrics()
		for k, t in enumerate(keys):
			a, b = ends[2 * k], ends[2 * k + 1]
			if a[2] <= NEAR or b[2] <= NEAR:
				continue
			hot = abs(float(self.doses.get(t, 0.0))) > 1e-6 or t == self.color_tid
			col = QColor(self.colors.get(t, QColor(theme.MUTED)))
			col.setAlpha(230 if hot else 60)
			p.setPen(QPen(col, 1.8 if hot else 0.8))
			seg(p, a, b)
			p.setBrush(col)
			p.drawEllipse(QPointF(b[0], b[1]), 3.2 if hot else 2.0, 3.2 if hot else 2.0)
			p.setBrush(Qt.BrushStyle.NoBrush)
			p.drawEllipse(QPointF(a[0], a[1]), 3.0 if hot else 1.8, 3.0 if hot else 1.8)
			if not hot:
				continue
			name = self.names.get(t, t).upper()
			for (x, y, _z), sign, words in ((b, "+", self.poles[t].get("pw") or []), (a, "−", self.poles[t].get("mw") or [])):
				label = (f"+{name}" + (f"  {' · '.join(words[:2])}" if words else "")) if sign == "+" else (f"−  {' · '.join(words[:2])}" if words else "−")
				w = fm.horizontalAdvance(label)
				lx = max(2.0, min(x + 6, self.width() - w - 2))
				p.setPen(col)
				p.drawText(QPointF(lx, y - 4), label)
				self.reserved.append(QRectF(lx, y - 15, w, 13))

	def draw_regions(self, p):
		if not self.regions:
			return
		q = self.project(self.to3(self.map_vecs([r["g"] for r in self.regions])))
		old = p.font()
		f = theme.mono(9)
		f.setBold(True)
		p.setFont(f)
		fm = p.fontMetrics()
		p.setPen(theme.qc(theme.TEXT, REGION_ALPHA))
		for (x, y, z), r in sorted(zip(q, self.regions), key=lambda e: -e[1].get("share", 0.0)):
			if z <= NEAR:
				continue
			label = " · ".join(r["words"][:2]).upper()
			w = fm.horizontalAdvance(label)
			box = QRectF(x - w / 2, y - 12, w, 15)
			if any(box.intersects(o) for o in self.reserved):
				continue
			p.drawText(QPointF(box.left(), y), label)
			self.reserved.append(box)
		p.setFont(old)

	def draw_arrow(self, p):
		if self.map_live():
			return
		d = np.array(self.axis_mix([float(self.doses.get(t, 0.0)) for t in self.tids]), dtype=np.float32)
		if not np.any(np.abs(d) > 1e-6):
			return
		end = d / max(1.0, float(np.abs(d).max())) * 0.9
		a, b = self.project(np.stack([np.zeros(3, dtype=np.float32), end]))
		p.setPen(QPen(theme.qc(theme.TEXT), 1.8))
		seg(p, a, b)
		ang = math.atan2(b[1] - a[1], b[0] - a[0])
		tip = QPolygonF([QPointF(b[0], b[1]), QPointF(b[0] - 8 * math.cos(ang - 0.4), b[1] - 8 * math.sin(ang - 0.4)), QPointF(b[0] - 8 * math.cos(ang + 0.4), b[1] - 8 * math.sin(ang + 0.4))])
		p.setBrush(theme.qc(theme.TEXT))
		p.drawPolygon(tip)
		p.setBrush(Qt.BrushStyle.NoBrush)
		p.drawText(QPointF(b[0] + 6, b[1] + 12), "LEVERS")

	def trail_pts(self):
		tr = self.trail
		c = getattr(self, "trail_cache", None)
		if c is None or c["src"] is not tr or c["n"] > len(tr):
			c = self.trail_cache = {"src": tr, "n": 0, "pts": [], "arr": None, "rows": 0}
		if c["n"] < len(tr):
			c["pts"].extend(t["tok"] for t in tr[c["n"]:] if t.get("tok") is not None)
			c["n"] = len(tr)
		pts = c["pts"]
		if not pts:
			return pts, None
		if c["arr"] is None or c["rows"] != len(pts):
			try:
				new = np.asarray(pts[c["rows"]:], dtype=np.float32)
				arr = new if c["arr"] is None else np.concatenate([c["arr"], new])
			except ValueError:
				arr = None
			c["arr"], c["rows"] = arr, len(pts) if arr is not None else 0
		return pts, c["arr"]

	def trail_q(self):
		pts, arr = self.trail_pts()
		if not pts:
			return None
		return self.project(self.to3(arr if arr is not None else pts))

	def trail_shapes(self, q):
		front = q[:, 2] > NEAR
		c = getattr(self, "shape_cache", None)
		m = len(c["q"]) if c is not None else 0
		if c is None or m > len(q) or not np.array_equal(q[:m], c["q"]):
			c = self.shape_cache = {"q": q[:0], "lines": [], "dots": []}
			m = 0
		if m == len(q):
			return c["lines"], c["dots"]
		xy = q[:, :2].tolist()
		c["dots"].extend(QPointF(xy[k][0], xy[k][1]) for k in range(m, len(q)) if front[k])
		c["lines"].extend(QLineF(xy[k][0], xy[k][1], xy[k + 1][0], xy[k + 1][1]) for k in range(max(0, m - 1), len(q) - 1) if front[k] and front[k + 1])
		c["q"] = q.copy()
		return c["lines"], c["dots"]

	def draw_trail(self, p):
		q = self.trail_q()
		if q is None:
			return
		lines, dots = self.trail_shapes(q)
		if self.lines_on:
			p.setPen(QPen(over(theme.qc(theme.CYAN), theme.qc(theme.PANEL), 120 / 255), 1.0))
			p.drawLines(lines)
		pen = QPen(theme.qc(theme.CYAN, 200), 4.4)
		pen.setCapStyle(Qt.PenCapStyle.RoundCap)
		p.setPen(pen)
		p.drawPoints(QPolygonF(dots))
		k = self.sel_index()
		p.setBrush(Qt.BrushStyle.NoBrush)
		if k is not None and k < len(q):
			pts = self.trail_pts()[0]
			self.drop_full(p, pts[k], theme.qc(theme.CYAN, 160))
			p.setPen(QPen(theme.qc(theme.CYAN), 1.4))
			p.drawEllipse(QPointF(float(q[k, 0]), float(q[k, 1])), 6, 6)
			p.drawText(QPointF(float(q[k, 0]) + 8, float(q[k, 1]) + 12), shown(self.trail[k]["str"]))

	def path_pens(self, color, width, n):
		box = self.__dict__.setdefault("pen_box", {})
		key = (QColor(color).rgba(), width, n)
		if key not in box:
			pens = []
			for k in range(1, n):
				c = QColor(color)
				c.setAlpha(int(60 + 195 * k / max(1, n - 1)))
				pens.append(QPen(c, width))
			box[key] = pens
		return box[key]

	def draw_path(self, p, V, layers, color, width, marks):
		A = np.asarray(V, dtype=np.float32)
		q = self.memo(("path", A.shape, A.tobytes()), lambda: self.project(self.to3(V)))
		n = len(q)
		for k, pen in enumerate(self.path_pens(color, width, n), 1):
			p.setPen(pen)
			seg(p, q[k - 1], q[k])
		if not n:
			return q
		p.setPen(Qt.PenStyle.NoPen)
		p.setBrush(QColor(color))
		p.drawEllipse(QPointF(q[-1, 0], q[-1, 1]), 4, 4)
		p.setBrush(Qt.BrushStyle.NoBrush)
		if marks:
			p.setPen(QColor(color))
			for k in sorted({0, n // 2, n - 1}):
				if q[k, 2] > NEAR and k < len(layers):
					p.drawText(QPointF(q[k, 0] - 16, q[k, 1] - 6), f"L{layers[k]}")
			k = self.sel_index()
			if q[-1, 2] > NEAR and k is not None:
				p.drawText(QPointF(q[-1, 0] + 8, q[-1, 1] + 12), "→ " + shown(self.trail[k]["str"]))
		p.setPen(Qt.PenStyle.NoPen)
		p.setBrush(QColor(color))
		for k in range(n - 1):
			if q[k, 2] > NEAR:
				p.drawEllipse(QPointF(q[k, 0], q[k, 1]), 2.0, 2.0)
		p.setBrush(Qt.BrushStyle.NoBrush)
		return q

	def draw_paths(self, p):
		w, wo, layers = self.sel_paths()
		if w is None or not len(w):
			return
		qs = []
		wt, wot = self.sel_tops()
		if wo is not None:
			qs.append(self.draw_path(p, wo, layers, theme.qc(theme.MUTED), 1.4, False))
			self.path_hits.append((qs[-1], wo, layers, wot, " · without levers"))
		qs.append(self.draw_path(p, w, layers, theme.qc(theme.ACCENT), 2.0, True))
		self.path_hits.insert(0, (qs[-1], w, layers, wt, ""))
		h = self.hover_layer
		if h is not None and h < len(layers):
			p.setPen(QPen(theme.qc(theme.TEXT), 1.2))
			for q in qs:
				if h < len(q):
					p.drawEllipse(QPointF(q[h, 0], q[h, 1]), 6, 6)

	def set_marks(self, d):
		d = d or {}
		keep = {"reply": self.marks["reply"]} if "reply" in self.marks and len(self.marks["reply"]["v"]) == self.dim() else {}
		self.marks = keep | {k: d[k] for k in MARKS if isinstance(d.get(k), dict) and d[k].get("v") is not None and len(d[k]["v"]) == self.dim()} if list(d.get("tids") or []) == self.tids else {}
		self.follow_model()
		self.update()

	def mark_q(self):
		keys = [k for k in MARKS + ("reply",) if k in self.marks]
		if not keys or not self.can_draw():
			return {}
		vs = [self.marks[k]["v"] for k in keys]
		q = self.memo(("marks", tuple(keys), tuple(tuple(v) for v in vs)), lambda: self.project(self.to3(vs)))
		return dict(zip(keys, q))

	def draw_marks(self, p):
		q = self.mark_q()
		if not q:
			return
		look = {"neutral": (theme.MUTED, 3.5), "model": (theme.TEXT, 6.0), "now": (theme.ACCENT, 6.0), "reply": (theme.CYAN, 5.0)}
		if "model" in q and "now" in q:
			a, b = q["model"], q["now"]
			p.setPen(QPen(theme.qc(theme.ACCENT, 200), 1.6, Qt.PenStyle.DashLine))
			seg(p, a, b)
		for k, (x, y, z) in q.items():
			if z <= NEAR:
				continue
			color, r = look[k]
			self.drop_full(p, self.marks[k]["v"], theme.qc(color, 120))
			p.setPen(QPen(theme.qc(color), 1.8))
			p.setBrush(theme.qc(theme.PANEL, 200))
			p.drawRect(QRectF(x - r, y - r, 2 * r, 2 * r))
			p.setBrush(Qt.BrushStyle.NoBrush)
			lx = x - r - 4 - p.fontMetrics().horizontalAdvance(k.upper()) if k == "model" else x + r + 4
			p.drawText(QPointF(lx, y - r), k.upper())

	def hit_mark(self, pos):
		for k, (x, y, z) in self.mark_q().items():
			if z > NEAR and math.hypot(x - pos.x(), y - pos.y()) <= HIT + 3:
				return k
		return None

	def draw_follow(self, p, fm):
		f = self.follow
		if not f or f.get("v") is None:
			return
		v = self.to3([f["v"]])[0]
		self.drop(p, v, theme.qc(theme.ACCENT2, 160))
		x, y, _z = self.project(v[None])[0]
		p.setPen(QPen(theme.qc(theme.ACCENT2), 1.6))
		p.drawEllipse(QPointF(x, y), 7, 7)
		p.drawText(QPointF(x + 10, y + 4), shown(f["str"]))

	def draw_hover(self, p, fm):
		h = self.hover
		if h is None:
			return
		x, y, s = h
		p.setPen(Qt.PenStyle.NoPen)
		p.setBrush(theme.qc(theme.PANEL2, 230))
		r = QRectF(x + 8, y - 16, fm.horizontalAdvance(s) + 8, 14)
		p.drawRect(r)
		p.setBrush(Qt.BrushStyle.NoBrush)
		p.setPen(theme.qc(theme.TEXT))
		p.drawText(QPointF(r.x() + 4, r.y() + 11), s)

	def draw_strip(self, p):
		st = self.strip()
		if st is None:
			return
		d, layers = st
		top = self.height() - STRIP_H
		p.setPen(QPen(theme.qc(theme.LINE2), 1))
		p.drawLine(QPointF(0, top), QPointF(self.width(), top))
		mx = float(d.max()) if len(d) else 0.0
		bw = self.width() / max(1, len(d))
		split = next((k for k, v in enumerate(d) if mx > 0 and v >= 0.25 * mx), None)
		for k, v in enumerate(d):
			h = (v / mx) * (STRIP_H - 18) if mx > 0 else 0
			col = theme.qc(theme.TEXT) if k == self.hover_layer else theme.qc(theme.ACCENT if split is not None and k >= split else theme.MUTED, 200)
			p.fillRect(QRectF(k * bw + 1, self.height() - 12 - h, max(1.0, bw - 2), h), col)
		p.setPen(theme.qc(theme.MUTED))
		h = self.hover_layer
		text = f"L{layers[h]} · apart {d[h]:.2f}" if h is not None and h < len(layers) else (f"SPLIT FROM L{layers[split]}" if split is not None and mx > 1e-3 else "LEVERS BARELY MOVE IT")
		p.drawText(QPointF(4, top + 11), text)

	def eventFilter(self, obj, e):
		if e.type() == QEvent.Type.ContextMenu and ((self.rdrag is not None and self.rdrag[1]) or time.perf_counter() < self.menu_block):
			e.accept()
			return True
		return False

	def unfilter(self):
		if self.rdrag is None:
			QApplication.instance().removeEventFilter(self)

	def mousePressEvent(self, e):
		b = e.button()
		if b == Qt.MouseButton.LeftButton and self.hud_rect.contains(e.position()) and len(self.seq) > 3 and not self.map_live():
			self.hud_drag = True
			self.press = None
			i = self.hud_at(e.position())
			self.slide_to.emit(float(i) if i is not None else self.hud_u(e.position().x()))
			return
		if b == Qt.MouseButton.LeftButton and self.chip_at(e.position()):
			self.chip_action(self.chip_at(e.position()))
			self.press = None
			return
		if b == Qt.MouseButton.RightButton:
			self.rdrag = [e.position(), False]
			QApplication.instance().installEventFilter(self)
		both = Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton
		if (e.buttons() & both) == both:
			self.drag = self.pan_drag = None
			self.press = None
			self.lift_drag = (e.position(), self.lift)
			if self.rdrag is not None:
				self.rdrag[1] = True
			self.setCursor(Qt.CursorShape.SizeVerCursor)
			return
		self.press = (e.position(), b, 1)
		if b == BUTTONS[self.orbit_name]:
			self.drag = (e.position(), self.az, self.el)
		elif b == BUTTONS[self.pan_name]:
			self.pan_drag = (e.position(), list(self.pan))
			self.setCursor(Qt.CursorShape.ClosedHandCursor)

	def mouseMoveEvent(self, e):
		pos = e.position()
		if self.hud_drag:
			self.slide_to.emit(self.hud_u(pos.x()))
			return
		if self.rdrag is not None and not self.rdrag[1] and (pos - self.rdrag[0]).manhattanLength() > DRAG:
			self.rdrag[1] = True
		if self.lift_drag is not None:
			start, lift = self.lift_drag
			self.goal = None
			self.focus_full = None
			self.lift = max(FLOOR, min(-FLOOR, lift + (pos.y() - start.y()) * DIST * self.zoom * 0.0016))
			self.focused = False
			self.set_track(False)
			self.update()
			return
		if self.pan_drag is not None:
			self.goal = None
			start, (px, pz) = self.pan_drag
			self.focus_full = None
			dx, dy = pos.x() - start.x(), pos.y() - start.y()
			k = DIST * self.zoom * 0.0016
			sa, ca = math.sin(self.az), math.cos(self.az)
			self.pan = [max(-PAN, min(PAN, px - sa * dx * k - ca * dy * k)), max(-PAN, min(PAN, pz + ca * dx * k - sa * dy * k))]
			self.focused = False
			self.set_track(False)
			self.update()
			return
		if self.drag is not None:
			start, az, el = self.drag
			self.az = az + (pos.x() - start.x()) * 0.006
			self.el = max(EL_MIN, min(EL_MAX, el + (pos.y() - start.y()) * 0.005))
			self.update()
			return
		chip = self.chip_at(pos)
		if chip != self.chip_hover:
			self.chip_hover = chip
			QToolTip.hideText()
			self.setToolTip(self.help_tip() if chip == "help" else (CHIP_NAMES.get(chip, "") + ": " + CHIP_TIPS.get(chip, "") if chip and self.small() else CHIP_TIPS.get(chip, "")))
			if chip:
				self.setCursor(Qt.CursorShape.PointingHandCursor)
			else:
				self.unsetCursor()
		self.hover, self.hover_layer = (None, None) if chip else (self.hit_text(pos), self.strip_layer(pos))
		self.update()

	def mouseReleaseEvent(self, e):
		b = e.button()
		if self.hud_drag and b == Qt.MouseButton.LeftButton:
			self.hud_drag = False
			return
		if b == Qt.MouseButton.RightButton and self.rdrag is not None:
			if self.rdrag[1] or (e.position() - self.rdrag[0]).manhattanLength() > DRAG:
				self.menu_block = time.perf_counter() + 0.5
			self.rdrag = None
			QTimer.singleShot(700, self.unfilter)
		if self.lift_drag is not None:
			if not (e.buttons() & (Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton)):
				self.lift_drag = None
				self.unsetCursor()
			self.press = None
			return
		press = self.press
		if self.pan_drag is not None and b == BUTTONS[self.pan_name]:
			self.pan_drag = None
			self.unsetCursor()
		if self.drag is not None and b == BUTTONS[self.orbit_name]:
			self.drag = None
		if press is None or press[1] != b:
			return
		self.press = None
		pos = e.position()
		if (pos - press[0]).manhattanLength() > DRAG:
			return
		if b == Qt.MouseButton.LeftButton and press[2] == 1 and self.hud_at(pos) is not None:
			self.slide_to.emit(float(self.hud_at(pos)))
			return
		action = self.click_map.get((NAMES.get(b), press[2]))
		if action == "center":
			self.center_view()
			return
		if action == "reset":
			self.reset_view()
			return
		if b != Qt.MouseButton.LeftButton:
			return
		if press[2] == 2:
			k = self.strip_layer(pos)
			if k is not None:
				w, _wo, _layers = self.sel_paths()
				if w is not None and k < len(w) and len(w[k]) == self.dim():
					self.focus(self.to3([w[k]])[0], w[k])
					self.near_wanted.emit([float(x) for x in w[k]], [float(x) for x in self.view_scale()])
				return
			v = self.full_at(pos)
			if v is not None:
				self.focus(self.to3([v])[0], v)
				self.near_wanted.emit([float(x) for x in v], [float(x) for x in self.view_scale()])
			return
		h = self.hit_path(pos)
		if h is not None:
			if h["ids"]:
				self.picked.emit({"id": int(h["ids"][0]), "str": h["words"][0]})
			return
		k = self.hit_trail(pos)
		if k is not None:
			self.sel = k
			self.selected.emit(k)
			self.update()
			return
		i = self.hit_cloud(pos)
		if i is not None:
			self.picked.emit({"id": int(self.ids[i]), "str": self.strs[i]})

	def mouseDoubleClickEvent(self, e):
		self.mousePressEvent(e)
		if self.press is not None and self.press[1] == e.button():
			self.press = (self.press[0], self.press[1], 2)

	def keyPressEvent(self, e):
		if e.key() == Qt.Key.Key_Home:
			self.reset_view()
		elif e.key() == Qt.Key.Key_C and not e.modifiers():
			self.center_view()
		else:
			super().keyPressEvent(e)

	def contextMenuEvent(self, e):
		e.accept()

	def wheelEvent(self, e):
		self.zoom = max(ZOOM_MIN, min(ZOOM_MAX, self.zoom * (0.88 if e.angleDelta().y() > 0 else 1 / 0.88)))
		self.update()
		e.accept()

	def leaveEvent(self, _e):
		self.hover = self.hover_layer = None
		if self.chip_hover:
			QToolTip.hideText()
			self.setToolTip("")
			self.unsetCursor()
		self.chip_hover = None
		self.update()

	def full_at(self, pos):
		m = self.hit_mark(pos)
		if m:
			return np.asarray(self.marks[m]["v"], dtype=np.float32)
		h = self.hit_path(pos)
		if h is not None:
			return h["v"]
		k = self.hit_trail(pos)
		if k is not None:
			return np.asarray(self.trail_pts()[0][k], dtype=np.float32)
		i = self.hit_cloud(pos)
		if i is not None:
			return self.S[i]
		f = self.follow
		if f and f.get("v") is not None:
			x, y, z = self.project(self.to3([f["v"]]))[0]
			if z > NEAR and math.hypot(x - pos.x(), y - pos.y()) <= HIT + 4:
				return np.asarray(f["v"], dtype=np.float32)
		return None

	def hit_trail(self, pos):
		q = self.trail_q()
		if q is None:
			return None
		d = np.where(q[:, 2] > NEAR, np.hypot(q[:, 0] - pos.x(), q[:, 1] - pos.y()), np.inf)
		k = int(np.argmin(d))
		return k if d[k] <= HIT else None

	def hit_cloud(self, pos):
		q = self.proj
		if q is None or not len(q) or len(q) != len(self.ids):
			return None
		d = np.where(q[:, 2] > NEAR, np.hypot(q[:, 0] - pos.x(), q[:, 1] - pos.y()), np.inf)
		i = int(np.argmin(d))
		return i if d[i] <= HIT else None

	def hit_path(self, pos):
		best = None
		for q, V, layers, top, tag in self.path_hits:
			if not len(q):
				continue
			d = np.where(q[:, 2] > NEAR, np.hypot(q[:, 0] - pos.x(), q[:, 1] - pos.y()), np.inf)
			k = int(np.argmin(d))
			if d[k] <= HIT and (best is None or d[k] < best[0]):
				best = (d[k], k, V, layers, top, tag)
		if best is None:
			return None
		_d, k, V, layers, top, tag = best
		words = (top or {}).get("str") or []
		ids = (top or {}).get("ids") or []
		return {"layer": layers[k] if k < len(layers) else k, "v": np.asarray(V[k], dtype=np.float32), "words": words[k] if k < len(words) else [], "ids": ids[k] if k < len(ids) else [], "tag": tag}

	def hit_text(self, pos):
		i = self.hud_at(pos)
		if i is not None:
			t = self.tids[self.seq[i]]
			return (pos.x(), pos.y(), f"{self.names.get(t, t)} · {i + 1} of {len(self.seq)} in the slider order · click: go there")
		m = self.hit_mark(pos)
		if m:
			return (pos.x(), pos.y(), f"{m.upper()} · {MAP_REPLY if m == "reply" and self.map_live() else MARK_TIPS[m]} · " + " · ".join(shown(w) for w in self.marks[m].get("top") or []))
		h = self.hit_path(pos)
		if h is not None:
			return (pos.x(), pos.y(), f"L{h['layer']}{h['tag']} · " + (" · ".join(shown(w) for w in h["words"]) or "words not read") + ("  (click: follow the first)" if h["ids"] else ""))
		k = self.hit_trail(pos)
		if k is not None:
			return (pos.x(), pos.y(), shown(self.trail[k]["str"]) + f" · reply token {k + 1}")
		i = self.hit_cloud(pos)
		if i is not None:
			return (pos.x(), pos.y(), self.strs[i] + ("" if self.map_live() else "  " + " · ".join(f"{self.axis_name(a, True)} {x:+.2f}" for a, x in enumerate(self.axis_mix(self.S[i])))))
		return None

	def strip_layer(self, pos):
		st = self.strip()
		if st is None or pos.y() < self.height() - STRIP_H:
			return None
		n = len(st[0])
		return max(0, min(n - 1, int(pos.x() / max(1.0, self.width()) * n)))


def over(c, ground, a):
	return QColor.fromRgbF(c.redF() * a + ground.redF() * (1 - a), c.greenF() * a + ground.greenF() * (1 - a), c.blueF() * a + ground.blueF() * (1 - a))


def vivid(c, gain=HUD_SAT):
	h, s, v, a = c.getHsvF()
	if h < 0:
		return QColor(c)
	return QColor.fromHsvF(h, min(1.0, s * gain), v, a)


def seg(p, a, b):
	if a[2] > NEAR and b[2] > NEAR:
		p.drawLine(QPointF(float(a[0]), float(a[1])), QPointF(float(b[0]), float(b[1])))


def shown(s):
	t = " ".join((s or "").replace("\n", "↵").split())
	return t or "␠"


class SlideBar(QSlider):
	def wheelEvent(self, e):
		d = e.angleDelta().y() or e.angleDelta().x()
		if d:
			step = self.singleStep() * QApplication.wheelScrollLines()
			self.setValue(self.value() - (step if d > 0 else -step))
		e.accept()

	def at(self, x):
		return QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), int(x), max(1, self.width()))

	def mousePressEvent(self, e):
		if e.button() != Qt.MouseButton.LeftButton or self.maximum() <= self.minimum():
			super().mousePressEvent(e)
			return
		self.held = True
		self.setSliderDown(True)
		self.setValue(self.at(e.position().x()))
		e.accept()

	def mouseMoveEvent(self, e):
		if getattr(self, "held", False):
			self.setValue(self.at(e.position().x()))
			e.accept()
			return
		super().mouseMoveEvent(e)

	def mouseReleaseEvent(self, e):
		if getattr(self, "held", False) and e.button() == Qt.MouseButton.LeftButton:
			self.held = False
			self.setSliderDown(False)
			e.accept()
			return
		super().mouseReleaseEvent(e)


class SpaceBox(QWidget):
	follow = Signal(object)
	compare_wanted = Signal(int, list)
	near_wanted = Signal(list, list)
	map_wanted = Signal()
	changed = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.names = {}
		self.active = []
		self.picked_axes = []
		self.order = []
		self.auto = True
		self.auto_key = None
		self.cloud = None
		self.model = None
		self.map_building = False
		lay = QVBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		lay.setSpacing(4)
		bar = QHBoxLayout()
		bar.setContentsMargins(0, 0, 0, 0)
		bar.setSpacing(6)
		self.combos = []
		for k, tag in enumerate("XYZ"):
			c = QComboBox()
			c.setFont(theme.mono(8))
			c.setMinimumWidth(70)
			c.setToolTip(f"lever on the {tag} axis")
			c.currentIndexChanged.connect(lambda _i, k=k: self.on_axis(k))
			c.setMinimumWidth(40)
			bar.addWidget(c, 1)
			self.combos.append(c)
		self.c_color = QComboBox()
		self.c_color.setFont(theme.mono(8))
		self.c_color.setToolTip(TIP_COLOR)
		self.c_color.setVisible(False)
		self.c_color.currentIndexChanged.connect(self.on_color)
		bar.addWidget(self.c_color, 3)
		self.b_auto = toggle("AUTO", TIP_AUTO, True)
		self.b_auto.setFont(theme.mono(8))
		self.b_auto.clicked.connect(self.set_auto)
		bar.addWidget(self.b_auto)
		lay.addLayout(bar)
		bar2 = QHBoxLayout()
		bar2.setContentsMargins(0, 0, 0, 0)
		bar2.setSpacing(6)
		self.b_path = toggle("PATH", TIP_PATH, True)
		self.b_path.setFont(theme.mono(8))
		self.b_path.clicked.connect(lambda on: self.set_path("on" if on else "off"))
		bar2.addWidget(self.b_path)
		self.b_lines = toggle("LINES", TIP_LINES, True)
		self.b_lines.setFont(theme.mono(8))
		self.b_lines.clicked.connect(lambda on: self.set_lines("lines" if on else "dots"))
		bar2.addWidget(self.b_lines)
		self.b_map = toggle("MAP", TIP_MAP, False)
		self.b_map.setFont(theme.mono(8))
		self.b_map.clicked.connect(self.set_map)
		bar2.addWidget(self.b_map)
		bar2.addStretch(1)
		self.b_cmp = QPushButton("COMPARE")
		self.b_cmp.setFont(theme.mono(8))
		self.b_cmp.setToolTip("reads the selected token again with and without the levers, every layer\none extra pass over the dialogue, on this token only\nthe grey path is without levers, the strip below shows how far apart they are per layer")
		self.b_cmp.clicked.connect(self.ask_compare)
		bar2.addWidget(self.b_cmp)
		lay.addLayout(bar2)
		bar3 = QHBoxLayout()
		bar3.setContentsMargins(0, 0, 0, 0)
		bar3.setSpacing(6)
		self.slide = SlideBar(Qt.Orientation.Horizontal)
		self.slide.setFocusPolicy(Qt.FocusPolicy.NoFocus)
		self.slide.setToolTip(TIP_SLIDE)
		self.slide.valueChanged.connect(self.on_slide)
		bar3.addWidget(self.slide, 1)
		self.b_play = toggle("▶", "slide through the levers on its own, one lever every few seconds", False)
		self.b_play.setFont(theme.mono(8))
		self.b_play.setFixedWidth(34)
		self.b_play.clicked.connect(self.set_play)
		bar3.addWidget(self.b_play)
		lay.addLayout(bar3)
		self.play_wanted = False
		self.play_t = QTimer(self)
		self.play_t.timeout.connect(self.step_play)
		self.save_t = QTimer(self)
		self.save_t.setSingleShot(True)
		self.save_t.timeout.connect(self.changed.emit)
		self.view = SpaceView()
		self.view.follow_on = self.view.hud_auto = self.auto
		self.view.picked.connect(self.follow.emit)
		self.view.near_wanted.connect(self.near_wanted.emit)
		self.view.slide_to.connect(lambda x: self.slide.setValue(int(round(x * 100))))
		self.view.state_changed.connect(self.changed.emit)
		self.view.selected.connect(lambda _k: self.update_buttons())
		lay.addWidget(self.view, 1)
		self.note = QLabel("")
		theme.tag_font(self.note, 7.5)
		self.note.setMinimumWidth(20)
		lay.addWidget(self.note)
		self.busy = False
		self.restyle()
		self.update_buttons()

	def restyle(self):
		self.note.setStyleSheet(f"color: {theme.MUTED};")
		a = theme.qc(theme.ACCENT)
		self.slide.setStyleSheet(f"QSlider {{ border: 1px solid {theme.LINE2}; padding: 1px 4px; background: transparent; }} QSlider:hover {{ border: 1px solid {theme.ACCENT}; background: rgba({a.red()}, {a.green()}, {a.blue()}, 46); }}")
		self.view.update()

	def state(self):
		return {"axes": list(self.picked_axes), "order": list(self.order), "auto": self.auto, "u": round(self.view.u, 3), "path": self.view.path_on, "lines": self.view.lines_on, "track": self.view.track, "rotate": self.view.rotate, "play": self.play_wanted, "map": self.view.map_on, "map_color": self.view.color_tid}

	def load_state(self, d):
		d = d if isinstance(d, dict) else {}
		self.picked_axes = [str(t) for t in d.get("axes") or []][:3]
		self.order = [str(x) for x in d.get("order") or []]
		self.auto = bool(d.get("auto", not self.picked_axes)) or bool(d.get("follow"))
		self.b_auto.setChecked(self.auto)
		self.u0 = float(d.get("u") or 0.0)
		self.view.path_on = d.get("path", True) is not False
		self.b_path.setChecked(self.view.path_on)
		self.view.lines_on = d.get("lines", True) is not False
		self.b_lines.setChecked(self.view.lines_on)
		self.view.track = bool(d.get("track", False))
		self.view.follow_on = self.auto
		self.play_wanted = bool(d.get("play", False))
		self.set_play(self.play_wanted, save=False)
		self.view.set_rotate(bool(d.get("rotate", False)))
		self.view.map_on = bool(d.get("map", False))
		self.view.color_tid = d.get("map_color") or None
		self.b_map.setChecked(self.view.map_on)
		self.map_ui()

	def set_levers(self, names, active, doses, order=None):
		self.lever_order = [t for t in order or [] if t]
		self.names = {k: v for k, v in (names or {}).items() if k}
		self.active = [t for t in active or [] if t in self.names]
		self.view.doses = dict(doses or {})
		if self.cloud is not None:
			self.view.set_cloud(self.cloud, self.names)
		self.fill_combos()

	def set_cloud(self, d):
		self.cloud = d
		self.view.set_cloud(d, self.names)
		self.fill_combos()
		if self.view.gdim:
			self.map_building = False
			if getattr(self, "note_text", "").startswith("MAP:"):
				self.note_text = ""
				self.update_buttons()
			if self.view.map_live() and not self.view.map_full:
				self.set_note("MAP: rough word map (drawn on the CPU while the GPU was full): MAP off and on again redraws it on the GPU when it has room")
		elif d and self.view.map_on and not self.map_building and self.view.tids:
			self.view.set_map(False)
			self.b_map.setChecked(False)
			self.set_note("MAP: no word map for this model yet, press MAP to draw it")
		self.map_ui()

	def set_map(self, on):
		on = bool(on)
		self.view.set_map(on)
		self.b_map.setChecked(on)
		if on and not self.view.gdim and self.cloud:
			self.map_building = True
			self.set_note("MAP: drawing the word map of this model (once, then kept)…")
			self.map_wanted.emit()
		elif on and self.view.gdim and not self.view.map_full and not self.map_building:
			self.map_building = True
			self.set_note("MAP: rough word map (drawn on the CPU while the GPU was full): trying to redraw it on the GPU…")
			self.map_wanted.emit()
		elif not on and self.map_building:
			self.set_note("MAP: the word map is still drawn in the background, it is kept for this model")
		elif getattr(self, "note_text", "").startswith("MAP:"):
			self.note_text = ""
			self.update_buttons()
		self.sync_slide()
		self.map_ui()
		self.changed.emit()

	def map_failed(self, why):
		self.map_building = False
		if not self.view.gdim:
			self.view.set_map(False)
			self.b_map.setChecked(False)
		self.set_note(f"MAP: the word map could not be drawn ({why})" if why else "MAP: the word map could not be drawn")
		self.map_ui()

	def tint(self, c, col):
		css = f"QComboBox {{ color: {col.name()}; }}" if col else ""
		held = getattr(self, "held", None)
		if held is not None:
			held["css"][c] = css
			return
		if c.styleSheet() != css:
			c.setStyleSheet(css)

	def pick(self, c, i):
		held = getattr(self, "held", None)
		if held is not None:
			held["idx"][c] = i
			return
		c.setCurrentIndex(i)

	def flush(self, held):
		self.held = None
		for c, i in held["idx"].items():
			if c.currentIndex() != i:
				c.blockSignals(True)
				c.setCurrentIndex(i)
				c.blockSignals(False)
		for c, css in held["css"].items():
			if c.styleSheet() != css:
				c.setStyleSheet(css)

	def item_colors(self, c):
		for i in range(c.count()):
			col = self.view.colors.get(c.itemData(i))
			c.setItemData(i, vivid(QColor(col)) if col else QColor(theme.TEXT), Qt.ItemDataRole.ForegroundRole)

	def fill_color(self):
		c = self.c_color
		c.blockSignals(True)
		items = self.combo_items()
		if items != getattr(self, "color_key", None) or c.count() != len(items) + 1:
			self.color_key = items
			c.clear()
			c.addItem("NO COLOUR", None)
			c.addItem("COLOUR · ALL LEVERS", ALL)
			for t in self.listed():
				c.addItem("COLOUR · " + self.names.get(t, t).upper(), t)
			self.item_colors(c)
		self.pick(c, max(0, c.findData(self.view.color_tid)) if self.view.color_tid in self.view.tids or self.view.color_tid == ALL else 0)
		self.tint(c, self.view.colors.get(self.view.color_tid) if self.view.color_tid in self.view.tids else None)
		c.blockSignals(False)

	def on_color(self, _i):
		self.view.color_tid = self.c_color.currentData()
		self.tint(self.c_color, self.view.colors.get(self.view.color_tid))
		self.view.update()
		self.changed.emit()

	def map_ui(self):
		live = self.view.map_live()
		for w in self.combos + [self.b_auto]:
			w.setVisible(not live)
		self.c_color.setVisible(live)
		if live:
			self.fill_color()
		for w in self.combos + [self.b_auto]:
			w.setEnabled(not live)
		n = len(self.view.seq)
		self.slide.setEnabled(n > 3 and not live)
		self.b_play.setEnabled(n > 3 and not live)
		tip = "\nMAP is on: the word map has no lever axes (off to use them)" if live else ""
		self.slide.setToolTip(TIP_SLIDE + tip)
		self.b_auto.setToolTip(TIP_AUTO + tip)
		css = f"QPushButton {{ color: {theme.DIM}; border: 1px dashed {theme.LINE}; background: transparent; }}" if live else ""
		if self.b_auto.styleSheet() != css:
			self.b_auto.setStyleSheet(css)
		if live:
			for c in self.combos:
				self.tint(c, None)

	def add_near(self, d):
		self.view.add_points(d)

	def clear_cloud(self):
		self.cloud = None
		self.view.set_cloud(None, self.names)
		self.clear_trail()
		self.fill_combos()

	def ranking(self, cur=None):
		tids = list(self.view.tids)
		m = self.view.marks
		ref, cur = m.get("neutral") or ({"v": [0.0] * len(tids)} if cur else None), cur or m.get("now") or m.get("model")
		if ref and cur and len(self.view.scale) >= len(tids):
			gap = {t: abs(float(cur["v"][j]) - float(ref["v"][j])) / float(self.view.scale[j]) for j, t in enumerate(tids)}
			return sorted(tids, key=lambda t: -gap[t])
		return sorted(tids, key=lambda t: (t not in self.active, -abs(float(self.view.doses.get(t, 0.0)))))

	def default_axes(self):
		have = self.listed()
		on = set(self.active)
		live = sorted([t for t in have if t in on], key=lambda t: -abs(float(self.view.doses.get(t, 0.0))))
		out = [t for t in self.picked_axes if t in have]
		for t in live + have:
			if len(out) >= 3:
				break
			if t not in out:
				out.append(t)
		return out[:3]

	def listed(self):
		rank = {t: k for k, t in enumerate(getattr(self, "lever_order", []) or [])}
		tids = list(self.view.tids)
		return sorted(tids, key=lambda t: (rank.get(t, len(rank)), tids.index(t)))

	def set_order(self, order):
		self.lever_order = [t for t in order or [] if t]
		self.fill_combos()

	def combo_items(self):
		return tuple((self.names.get(t, t).upper(), t, self.view.colors[t].name() if self.view.colors.get(t) else None) for t in self.listed()) + (theme.TEXT,)

	def fill_combos(self):
		held = self.held = {"css": {}, "idx": {}}
		try:
			self.fill_combos_now()
		finally:
			self.flush(held)

	def fill_combos_now(self):
		axes = self.default_axes()
		items = self.combo_items()
		same = items == getattr(self, "combo_key", None)
		self.combo_key = items
		for k, c in enumerate(self.combos):
			c.blockSignals(True)
			if not same or c.count() != len(items) - 1:
				c.clear()
				for t in self.listed():
					c.addItem(self.names.get(t, t).upper(), t)
				self.item_colors(c)
			elif c.count():
				self.pick(c, 0)
			if k < len(axes):
				self.pick(c, max(0, c.findData(axes[k])))
				self.tint(c, self.view.colors.get(axes[k]))
			c.blockSignals(False)
		self.view.set_axes(axes, self.order or self.listed(), getattr(self, "u0", self.view.u))
		if len(self.view.seq) > 3:
			self.u0 = self.view.u
		self.sync_slide()

	def sync_slide(self):
		n = len(self.view.seq)
		self.slide.blockSignals(True)
		self.slide.setRange(0, max(0, n * 100 - 1) if n > 3 else 0)
		self.slide.setValue(int(round(self.view.u * 100)))
		self.slide.blockSignals(False)
		live = self.view.map_live()
		self.slide.setEnabled(n > 3 and not live)
		self.view.hud_tag = ""
		self.view.hud_auto = self.auto
		self.b_play.setEnabled(n > 3 and not live)
		if n <= 3 and self.b_play.isChecked() and n:
			self.set_play(False, save=False)
		elif n > 3 and self.play_wanted and not self.play_t.isActive():
			self.set_play(True, save=False)
		for a, c in enumerate(self.combos):
			if a < len(self.view.blend):
				j0, j1, f = self.view.blend[a]
				c.blockSignals(True)
				self.pick(c, max(0, c.findData(self.view.tids[j0 if f < 0.5 else j1])))
				self.tint(c, self.view.axis_color(a))
				c.blockSignals(False)
				c.setToolTip(f"{'XYZ'[a]} axis: {self.view.axis_name(a)}")
		if live:
			self.map_ui()

	def on_slide(self, v):
		self.view.set_u(v / 100.0)
		self.u0 = self.view.u
		self.sync_slide()
		self.save_t.start(600)

	def set_play(self, on, save=True):
		if save:
			self.play_wanted = bool(on)
		self.b_play.setChecked(bool(on))
		if on:
			self.play_t.start(PLAY_MS)
		else:
			self.play_t.stop()
		if save:
			self.changed.emit()

	def replying(self):
		return self.auto and time.perf_counter() - self.view.reply_t < 2.0

	def step_play(self):
		n = len(self.view.seq)
		if n <= 3 or not self.isVisible() or self.replying() or self.view.map_live():
			return
		self.slide.setValue(int(round(((self.view.u + PLAY_STEP) % n) * 100)))

	def set_auto(self, on):
		self.auto = bool(on)
		self.b_auto.setChecked(self.auto)
		self.view.follow_on = self.auto
		self.view.hud_auto = self.auto
		if self.auto:
			self.apply_auto()
		self.changed.emit()

	def place_order(self, order):
		n = len(order)
		if n < 3:
			return
		u = self.view.u if len(self.view.seq) == n else 0.0
		k = int(math.floor(u)) % n
		now = [self.view.tids[self.view.seq[(k + a) % n]] for a in range(3)] if len(self.view.seq) == n else []
		if set(now) == set(order[:3]):
			return
		turned = order[-k:] + order[:-k] if k else list(order)
		self.order = turned
		self.picked_axes = turned[:3]
		self.u0 = u
		self.fill_combos()

	def apply_auto(self):
		if not self.view.tids:
			return
		r = self.ranking()
		self.place_order(r)
		self.set_note(("axes set on " if self.view.marks else "no profile yet: axes set on the active levers, ") + ", ".join(self.names.get(x, x) for x in r[:3]))
		self.changed.emit()

	def set_model(self, d):
		self.model = d
		self.view.set_marks(d)
		key = tuple((k, tuple(round(float(x), 4) for x in m["v"])) for k, m in sorted(self.view.marks.items()))
		if self.auto and self.view.marks and key != self.auto_key:
			self.auto_key = key
			self.apply_auto()
			self.changed.emit()

	def on_axis(self, k):
		axes = [c.currentData() for c in self.combos]
		t = axes[k]
		for j, c in enumerate(self.combos):
			if j != k and axes[j] == t:
				old = self.view.tids[self.view.axes[k]] if k < len(self.view.axes) else None
				if old is not None:
					c.blockSignals(True)
					c.setCurrentIndex(max(0, c.findData(old)))
					c.blockSignals(False)
					axes[j] = old
		self.picked_axes = [a for a in axes if a]
		self.auto = False
		self.b_auto.setChecked(False)
		self.view.follow_on = False
		self.view.hud_auto = False
		self.u0 = 0.0
		self.fill_combos()
		self.changed.emit()

	def set_lines(self, v):
		self.b_lines.setChecked(v == "lines")
		self.view.lines_on = v == "lines"
		self.view.update()
		self.changed.emit()

	def set_path(self, v):
		self.b_path.setChecked(v == "on")
		self.view.path_on = v == "on"
		self.view.update()
		self.update_buttons()
		self.changed.emit()

	def set_follow(self, word, info=None):
		self.view.follow = {"str": word, "v": (info or {}).get("space")} if word else None
		self.view.update()

	def clear_trail(self):
		self.view.trail, self.view.sel, self.view.compare = [], None, None
		self.view.update()
		self.update_buttons()

	def add_frame(self, p):
		sp = p.get("space") if isinstance(p, dict) else None
		if sp is None:
			return
		if int(p.get("i", 0)) == 0:
			self.clear_trail()
			self.reply = None
		self.follow_reply(sp, int(p.get("i", 0)))
		if len(self.view.trail) >= TRAIL_MAX:
			return
		self.view.trail.append({"tid": int(p.get("tid", -1)), "str": p.get("tok") or "", "tok": sp.get("tok"), "path": sp.get("path"), "layers": sp.get("layers"), "top": sp.get("top")})
		self.view.update()
		self.update_buttons()

	def follow_reply(self, sp, i):
		path = sp.get("path") or []
		if not path or len(path[-1]) != self.view.dim():
			return
		last = np.asarray(path[-1], dtype=np.float32)
		old = getattr(self, "reply", None)
		self.reply = last if old is None or old.shape != last.shape else old * (1 - REPLY_EMA) + last * REPLY_EMA
		L = len(self.view.tids)
		self.reply[L:] = last[L:]
		self.view.marks["reply"] = {"v": self.reply.tolist(), "top": (sp.get("top") or {}).get("str", [[]])[-1] if sp.get("top") else []}
		self.view.reply_t = time.perf_counter()
		if not self.auto or i % FOLLOW_EVERY:
			return
		order = self.ranking(self.view.marks["reply"])
		if order[:3] == [self.view.tids[j] for j in self.view.seq[:3]]:
			if self.view.u != 0.0:
				self.slide.setValue(0)
			return
		self.order = order
		self.picked_axes = order[:3]
		self.u0 = 0.0
		self.fill_combos()

	def ask_compare(self):
		k = self.view.sel_index()
		if k is None or self.busy:
			return
		self.busy = True
		self.update_buttons()
		m = self.view.model_mark()
		if m and not self.view.track:
			self.view.focus(self.view.to3([m["v"]])[0], m["v"])
		self.compare_wanted.emit(k, [t["tid"] for t in self.view.trail])

	def set_compare(self, res, error=""):
		self.busy = False
		if res:
			self.view.compare = res
			self.view.sel = int(res.get("i", 0))
		self.set_note(error)
		self.view.update()
		self.update_buttons()

	def set_note(self, text):
		self.note_text = text
		self.note.setToolTip(text)
		self.elide_note()

	def elide_note(self):
		t = getattr(self, "note_text", "")
		self.note.setText(QFontMetricsF(self.note.font()).elidedText(t, Qt.TextElideMode.ElideRight, max(20, self.note.width())))

	def resizeEvent(self, e):
		super().resizeEvent(e)
		self.elide_note()

	def update_buttons(self):
		k = self.view.sel_index()
		self.b_cmp.setEnabled(k is not None and self.view.path_on and not self.busy)
		self.b_cmp.setText("READING…" if self.busy else "COMPARE")
		if self.busy or getattr(self, "note_text", "").startswith(("could not", "MAP:")):
			return
		n = len(self.view.trail)
		self.set_note((f"token {k + 1} of {n} · " if n else "") + (f"{len(self.view.ids)} words · " if self.view.ids else "") + ("click a cyan point to pick a token of the reply · " if n else "the reply draws its trail here · ") + "mouse as in the iris (SETTINGS), wheel to zoom, double-click a word to center on it, Home: reset, C: center")
