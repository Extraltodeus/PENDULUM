import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QMenu, QToolTip, QWidget

from ui import eva, evahud, theme
from ui.sync import polyline

STYLES = (("bands", "BANDS"), ("tube", "TUBES"), ("round", "ROUND TUBES"))
DEFAULTS = {"style": "bands", "push": True, "sign": True, "glow": True, "theme": False, "size": 100}
SIZES = (50, 75, 100, 125, 150, 200, 250)
BASE_COL = 90


def opts_from(prefs):
	return {k: prefs.get("scope_" + k, v) for k, v in DEFAULTS.items()}


def prefs_from(opts):
	return {"scope_" + k: v for k, v in opts.items()}


def legacy(st):
	st = st if isinstance(st, dict) else {}
	out = {}
	if "style" in st:
		out["style"] = st["style"]
	for k in ("push", "sign", "glow"):
		if k in st:
			out[k] = bool(st[k])
	if "colors" in st:
		out["theme"] = st["colors"] == "theme"
	if st.get("width"):
		out["size"] = int(round(int(st["width"]) / BASE_COL * 100))
	return prefs_from(out)
LANE = 16
MAX_COL = 24
RULER = 30
TOP = 22
FOOT = 26
EASE = 3.0
HELP = "\n".join([
	"LEVER SCOPE",
	"",
	"What it shows: where, inside the model, each lever acts.",
	"",
	"column          one lever (a trait), its name written beside it",
	"top → bottom    the model's layers, from the first (top) to the last",
	"                (layer numbers on the ruler at the left)",
	"wavy trace      calm = the lever changes little at that height",
	"                shaking = the lever changes a lot there",
	"                leaning right / left = toward its + / - pole",
	"lit band        where the push is applied, brighter = pushed harder",
	"",
	"Where the numbers come from",
	"measured        last profile with the levers on, minus without them",
	"push only       not measured yet: only the push you apply is shown",
	"AUTO            no lever on: the traits the model leans toward",
	"                the most on its own (furthest from neutral)",
	"",
	"bright line     the layer where the levers act the most",
	"                (follows the mouse when you hover a column)",
	"-01 -02 …       column numbers, repeated on the bright line",
	"bottom number   average effect of the column (+ or - pole)",
	"",
	"right-click     look: bands or tubes, push, drift, glow, colours,",
	"                column size (also in settings ⚙ → STYLE)",
])
KINDS = {"profile": "measured: last profile with the levers minus the one without", "model": "the model on its own: baseline profile minus neutral text", "push": "not measured: the push applied at each layer"}


def spread(push, L):
	v = np.zeros(L, dtype=np.float32)
	for l, x in (push or {}).items():
		l = int(l)
		if 0 <= l < L:
			v[l] = abs(float(x))
	return v


def deltas(summary):
	if not summary or not summary.get("delta"):
		return {}
	return {t["id"]: np.asarray(row, dtype=np.float32) for t, row in zip(summary.get("traits") or [], summary["delta"])}


def plan(L, applied, push_by, names, base, cur, ref):
	if L < 2:
		return [], False
	active = sorted((t for t, v in applied.items() if abs(v) > 1e-6), key=lambda t: -float(spread(push_by.get(t), L).sum()))
	cols = []
	cd, rd, bd = deltas(cur), deltas(ref), deltas(base)
	for t in active:
		pu = spread(push_by.get(t), L)
		if t in cd and t in rd and len(cd[t]) == L and len(rd[t]) == L:
			cols.append({"id": t, "kind": "profile", "effect": cd[t] - rd[t], "push": pu, "auto": False})
		else:
			cols.append({"id": t, "kind": "push", "effect": pu * (1.0 if applied[t] >= 0 else -1.0), "push": pu, "auto": False})
	value = {t["id"]: abs(float(t.get("value", 0.0))) for t in (base or {}).get("traits") or []}
	for t in sorted(bd, key=lambda t: -value.get(t, 0.0)):
		if t not in active and len(bd[t]) == L:
			cols.append({"id": t, "kind": "model", "effect": bd[t], "push": None, "auto": True})
	for kind in KINDS:
		got = [np.abs(c["effect"]) for c in cols if c["kind"] == kind]
		top = max([float(g.max()) for g in got] or [0.0])
		for c in cols:
			if c["kind"] == kind:
				c["effect"] = c["effect"] / top if top > 1e-6 else c["effect"] * 0.0
	pmax = max([float(c["push"].max()) for c in cols if c["push"] is not None] or [0.0])
	for c in cols:
		c["name"] = names.get(c["id"], c["id"])
		c["raw_push"] = c["push"]
		c["push"] = c["push"] / pmax if c["push"] is not None and pmax > 1e-9 else None
	return cols, not active


class ScopeView(QWidget):
	changed = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setMouseTracking(True)
		self.setMinimumSize(120, 140)
		self.opts = dict(DEFAULTS)
		self.L = 0
		self.cols = []
		self.auto = False
		self.cur = {}
		self.busy = False
		self.fps = (30, 8)
		self.hover = None
		self.help_hot = False
		self.help_r = QRectF()
		self.scan = None
		self.bg = None
		self.bg_key = None
		self.polys = {}
		self.t0 = time.perf_counter()
		self.last = self.t0
		self.timer = QTimer(self)
		self.timer.timeout.connect(self.tick)

	def load_state(self, st):
		st = st if isinstance(st, dict) else {}
		self.opts = {k: type(v)(st[k]) if st.get(k) is not None else v for k, v in DEFAULTS.items()}
		if self.opts["style"] not in dict(STYLES):
			self.opts["style"] = DEFAULTS["style"]
		self.opts["size"] = max(SIZES[0], min(SIZES[-1], int(self.opts["size"])))
		self.bg_key = None
		self.update()

	def state(self):
		return dict(self.opts)

	def set_opt(self, key, value):
		self.opts[key] = value
		self.bg_key = None
		self.update()
		self.changed.emit()

	def set_fps(self, active, idle):
		self.fps = (max(0, int(active)), max(0, int(idle)))
		self.wake()

	def set_busy(self, on):
		self.busy = bool(on)
		self.wake()

	def restyle(self):
		self.bg_key = None
		self.update()

	def set_data(self, cols, auto, L):
		if L != self.L:
			self.cur = {}
		self.L = L
		self.cols = list(cols)
		self.auto = bool(auto)
		self.bg_key = None
		self.wake()

	def room(self):
		return max(1, min(MAX_COL, int((self.width() - RULER - 8) // (BASE_COL * self.opts["size"] / 100))))

	def columns(self):
		return self.cols[:self.room()]

	def wake(self):
		fps = self.fps[1] if self.busy else self.fps[0]
		if not self.isVisible() or fps <= 0 or not self.cols:
			self.timer.stop()
			self.update()
			return
		ms = int(1000 / fps)
		if self.timer.interval() != ms:
			self.timer.setInterval(ms)
		if not self.timer.isActive():
			self.last = time.perf_counter()
			self.timer.start()

	def tick(self):
		now = time.perf_counter()
		dt = min(0.2, now - self.last)
		self.last = now
		a = 1.0 - math.exp(-EASE * dt)
		want = {c["id"]: c["effect"] for c in self.columns()}
		for t in set(want) | set(self.cur):
			g = want.get(t)
			c = self.cur.get(t)
			if c is None or len(c) != self.L:
				c = self.cur[t] = np.zeros(self.L, dtype=np.float32)
			if g is None:
				c *= 1.0 - a
				if float(np.abs(c).max()) < 0.01:
					del self.cur[t]
			else:
				c += (g - c) * a
		self.update()

	def showEvent(self, e):
		super().showEvent(e)
		self.wake()

	def hideEvent(self, e):
		super().hideEvent(e)
		self.timer.stop()

	def resizeEvent(self, e):
		super().resizeEvent(e)
		self.polys = {}
		self.bg_key = None

	def colors(self):
		if self.opts["theme"]:
			return {"trace": theme.COOL, "band": theme.ACCENT, "label": theme.ACCENT2}
		return {"trace": theme.PHOSPHOR, "band": theme.ALARM, "label": theme.AMBER}

	def geometry_(self, n):
		n = max(1, min(n, self.room()))
		return (self.width() - RULER - 8) / n, TOP + 6, self.height() - FOOT - 6

	def tube_rect(self, k, cw, y0, y1):
		x0 = RULER + 4 + k * cw
		if self.opts["style"] == "bands":
			bw = max(8.0, cw * 0.2)
			return QRectF(x0 + cw - 4 - bw, y0 - 6, bw, y1 - y0 + 12)
		left = x0 + LANE + 3
		return QRectF(left, y0 - 6, x0 + cw - 6 - left, y1 - y0 + 12)

	def lane_x(self, k, cw, y0, y1):
		if self.opts["style"] == "bands":
			return self.tube_rect(k, cw, y0, y1).left() - LANE - 1
		return RULER + 4 + k * cw + 1

	def trace_box(self, k, cw, y0=0.0, y1=1.0):
		r = self.tube_rect(k, cw, y0, y1)
		if self.opts["style"] == "bands":
			left, right = RULER + 4 + k * cw + 2, self.lane_x(k, cw, y0, y1) - 3
			return (left + right) / 2, max(4.0, (right - left) / 2 * 0.95)
		return r.center().x(), r.width() / 2 * 0.85

	def shape(self, r):
		path = QPainterPath()
		if self.opts["style"] == "round":
			rad = r.width() / 2
			path.addRoundedRect(r, rad, rad)
		else:
			path.addRect(r)
		return path

	def layer_y(self, l, y0, y1):
		return y0 + (y1 - y0) * l / max(1, self.L - 1)

	def background(self, cols):
		w, h, dpr = self.width(), self.height(), self.devicePixelRatioF()
		key = (w, h, dpr, theme.ACCENT, theme.COOL, theme.BG, theme.nerv(), tuple(sorted(self.opts.items())), self.L, tuple((c["id"], c["name"], c["auto"], None if c["push"] is None else tuple(np.round(c["push"], 2))) for c in cols))
		if key == self.bg_key and self.bg is not None:
			return self.bg
		self.bg_key = key
		self.bg = eva.bake(("scope",) + key, w, h, dpr, lambda p: self.draw_back(p, cols))
		return self.bg

	def draw_back(self, p, ids):
		c = self.colors()
		w, h = self.width(), self.height()
		p.fillRect(QRectF(0, 0, w, h), QColor(theme.BG))
		n = max(1, len(ids))
		cw, y0, y1 = self.geometry_(n)
		band = QColor(c["band"])
		lab = QColor(c["label"])
		fl = eva.font(11)
		fn = theme.mono(8)
		for k, col in enumerate(ids):
			r = self.tube_rect(k, cw, y0, y1)
			path = self.shape(r)
			p.save()
			p.setClipPath(path)
			pu = col["push"] if self.opts["push"] else None
			has = pu is not None and len(pu) == self.L and float(pu.max()) > 0
			band.setAlpha(26 if has else (58 if self.opts["style"] != "bands" else 48))
			p.fillRect(r, band)
			if has:
				grad = QLinearGradient(0, r.top(), 0, r.bottom())
				for l in range(self.L):
					q = QColor(band)
					q.setAlpha(int(150 * pu[l]))
					grad.setColorAt(min(1.0, max(0.0, (self.layer_y(l, y0, y1) - r.top()) / r.height())), q)
				p.fillRect(r, grad)
			if self.opts["style"] != "bands":
				p.fillRect(QRectF(r.left() + r.width() * 0.12, r.top(), r.width() * 0.09, r.height()), QColor(255, 255, 255, 12))
				cx, _amp = self.trace_box(k, cw, y0, y1)
				p.setPen(QPen(QColor(255, 255, 255, 22), 1))
				p.drawLine(QPointF(cx, r.top()), QPointF(cx, r.bottom()))
			p.restore()
			if self.opts["style"] != "bands":
				band.setAlpha(150)
				p.setPen(QPen(band, 1))
				p.setBrush(Qt.BrushStyle.NoBrush)
				p.drawPath(self.shape(r.adjusted(0.5, 0.5, -0.5, -0.5)))
			name = col["name"] + ("  · AUTO" if col["auto"] else "")
			lab.setAlpha(150 if col["auto"] else 255)
			p.save()
			p.translate(self.lane_x(k, cw, y0, y1), y0)
			p.rotate(90)
			p.setFont(fl)
			p.setPen(lab)
			room = max(0, int(y1 - y0 - 34))
			p.drawText(QPointF(0, -2), eva.elide(fl, name, room))
			p.restore()
			lab.setAlpha(255)
			p.setFont(fn)
			p.setPen(lab)
			p.drawText(QPointF(self.lane_x(k, cw, y0, y1) - 2, y1 + 12), f"-{k + 1:02d}")
		p.setPen(QPen(lab, 1))
		p.drawLine(QPointF(RULER - 4, y0), QPointF(RULER - 4, y1))
		big = 10 if self.L > 20 else 5
		for l in range(self.L):
			y = round(self.layer_y(l, y0, y1)) + 0.5
			p.drawLine(QPointF(RULER - 4 - (9 if l % big == 0 else 4), y), QPointF(RULER - 4, y))
		p.setFont(fn)
		for l in range(0, self.L, big):
			p.drawText(QPointF(2, self.layer_y(l, y0, y1) + 4), str(l))

	def poly(self, n):
		q = self.polys.get(n)
		if q is None:
			q = self.polys[n] = polyline(n)
		return q

	def paintEvent(self, e):
		p = QPainter(self)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		cols = self.columns()
		if not cols or self.L < 2:
			p.fillRect(self.rect(), QColor(theme.BG))
			eva.standby(p, QRectF(self.rect()), "NO MODEL" if self.L < 2 else "NO PROFILE YET", "LEVER SCOPE")
			self.draw_help(p)
			return
		ids = [c["id"] for c in cols]
		p.drawPixmap(0, 0, self.background(cols))
		c = self.colors()
		cw, y0, y1 = self.geometry_(len(ids))
		t = time.perf_counter() - self.t0
		S = max(40, min(220, int((y1 - y0) / 2)))
		u = np.linspace(0.0, 1.0, S)
		ys = y0 + (y1 - y0) * u
		at = u * (self.L - 1)
		lay = np.arange(self.L)
		trace = QColor(c["trace"])
		glow = QColor(c["trace"])
		glow.setAlpha(46)
		thin = QPen(trace, 1.4)
		wide = QPen(glow, 4.0)
		lab = QColor(c["label"])
		fn = theme.mono(8)
		mean = []
		zero = np.zeros(self.L, dtype=np.float32)
		for k, tid in enumerate(ids):
			cur = self.cur.get(tid)
			cur = zero if cur is None or len(cur) != self.L else cur
			ev = np.interp(at, lay, cur)
			m = np.minimum(1.0, np.abs(ev))
			ph = u * 40.0 - t * 3.0 + k * 9.0
			calm = 0.11 * np.sin(u * 7.0 + t * 0.9 + k)
			jit = m * (0.32 * np.sin(ph * 1.9) + 0.17 * np.sin(ph * 4.7 + 1.3) + 0.12 * np.sin(ph * 9.1 + t * 7.0))
			drift = 0.30 * np.clip(ev, -1.0, 1.0) if self.opts["sign"] else 0.0
			cx, amp = self.trace_box(k, cw, y0, y1)
			q, buf = self.poly(S)
			buf[:, 0] = cx + amp * (calm + jit + drift)
			buf[:, 1] = ys
			if self.opts["glow"]:
				p.setPen(wide)
				p.drawPolyline(q)
			p.setPen(thin)
			p.drawPolyline(q)
			mean.append(float(cur.mean()))
		hl = self.hover[1] if self.hover else None
		if hl is None:
			tot = sum(np.abs(self.cur[t]) for t in ids if t in self.cur and len(self.cur[t]) == self.L)
			best = float(np.argmax(tot)) if isinstance(tot, np.ndarray) and float(tot.max()) > 0.05 else (self.L - 1) / 2
			self.scan = best if self.scan is None else self.scan + (best - self.scan) * 0.08
			hl = self.scan
		y = self.layer_y(hl, y0, y1)
		band = QColor(c["band"])
		band.setAlpha(60)
		p.setPen(QPen(band, 5))
		p.drawLine(QPointF(RULER, y), QPointF(self.width(), y))
		band.setAlpha(220)
		p.setPen(QPen(band, 1.6))
		p.drawLine(QPointF(RULER, y), QPointF(self.width(), y))
		p.setFont(fn)
		for k, tid in enumerate(ids):
			lx = self.lane_x(k, cw, y0, y1)
			tag = f"{k + 1:02d}"
			ty = y + 3 if y + 22 < y1 else y - 17
			p.fillRect(QRectF(lx, ty, p.fontMetrics().horizontalAdvance(tag) + 3, 14), QColor(theme.BG))
			p.setPen(lab)
			p.drawText(QPointF(lx + 1, ty + 11), tag)
			v = mean[k]
			p.setPen(QColor(theme.PLUS if v >= 0 else theme.MINUS))
			p.drawText(QPointF(RULER + 6 + k * cw, self.height() - 6), f"{v:+.2f}")
		p.setPen(lab)
		p.drawText(QPointF(RULER, 13), eva.elide(fn, f"LAYER {int(round(hl))}" + ("   · NO ACTIVE LEVER: TRAITS FURTHEST FROM NEUTRAL" if self.auto else "   · AUTO = TRAITS FURTHEST FROM NEUTRAL" if any(c["auto"] for c in cols) else ""), max(0, self.help_rect().left() - RULER - 6)))
		self.draw_help(p)

	def help_rect(self):
		return QRectF(self.width() - 26.0, 2.0, 22.0, 17.0)

	def draw_help(self, p):
		r = self.help_r = self.help_rect()
		hot = self.help_hot
		if eva.on():
			evahud.draw_plate(p, r, theme.NEON if hot else theme.ACCENT, 255 if hot else 125, 1.0, theme.ACCENT if hot else "#000000", 70 if hot else 190, 3.0)
			p.setFont(eva.font(12, 700))
			p.setPen(eva.col("#ffffff" if hot else theme.MUTED))
		else:
			p.setPen(QPen(theme.qc(theme.ACCENT if hot else theme.LINE2, 220 if hot else 160), 1))
			p.setBrush(theme.qc(theme.PANEL2, 200))
			p.drawRect(r)
			p.setBrush(Qt.BrushStyle.NoBrush)
			p.setFont(theme.mono(7.5))
			p.setPen(theme.qc(theme.ACCENT2 if hot else theme.MUTED))
		p.drawText(r, Qt.AlignmentFlag.AlignCenter, "?")

	def help_tip(self):
		return evahud.help_html(HELP) if eva.on() else HELP

	def show_help(self):
		QToolTip.showText(self.mapToGlobal(self.help_r.topLeft().toPoint()), self.help_tip(), self, self.rect(), 30000)

	def set_help_hot(self, on):
		if on == self.help_hot:
			return
		self.help_hot = on
		self.setToolTip(self.help_tip() if on else "")
		if on:
			self.setCursor(Qt.CursorShape.PointingHandCursor)
		else:
			self.unsetCursor()
		self.update()

	def at_pos(self, pos):
		cols = self.columns()
		if not cols or self.L < 2:
			return None
		cw, y0, y1 = self.geometry_(len(cols))
		k = int((pos.x() - RULER - 4) // cw)
		l = int(round((pos.y() - y0) / max(1.0, y1 - y0) * (self.L - 1)))
		if not 0 <= l < self.L:
			return None
		return (cols[k] if 0 <= k < len(cols) else None), l

	def mouseMoveEvent(self, e):
		on = self.help_rect().contains(e.position())
		self.set_help_hot(on)
		self.hover = None if on else self.at_pos(e.position())
		self.update()

	def mousePressEvent(self, e):
		if e.button() == Qt.MouseButton.LeftButton and self.help_rect().contains(e.position()):
			self.show_help()
			return
		super().mousePressEvent(e)

	def leaveEvent(self, e):
		self.set_help_hot(False)
		self.hover = None
		self.update()

	def contextMenuEvent(self, e):
		menu = QMenu(self)
		grp = QActionGroup(menu)
		for key, label in STYLES:
			a = QAction(label, menu, checkable=True, checked=self.opts["style"] == key)
			a.triggered.connect(lambda _c=False, k=key: self.set_opt("style", k))
			grp.addAction(a)
			menu.addAction(a)
		menu.addSeparator()
		for key, label in (("push", "PUSH SHOWN IN THE BANDS"), ("sign", "SIGN AS DRIFT"), ("glow", "GLOW")):
			a = QAction(label, menu, checkable=True, checked=bool(self.opts[key]))
			a.triggered.connect(lambda on, k=key: self.set_opt(k, bool(on)))
			menu.addAction(a)
		a = QAction("COLOURS FROM THE THEME", menu, checkable=True, checked=bool(self.opts["theme"]))
		a.triggered.connect(lambda on: self.set_opt("theme", bool(on)))
		menu.addAction(a)
		sub = menu.addMenu("COLUMN SIZE")
		g2 = QActionGroup(sub)
		for n in SIZES:
			a = QAction(f"{n} %", sub, checkable=True, checked=self.opts["size"] == n)
			a.triggered.connect(lambda _c=False, n=n: self.set_opt("size", n))
			g2.addAction(a)
			sub.addAction(a)
		menu.exec(e.globalPos())
