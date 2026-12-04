import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ui import theme
from ui.tokens import lever_color
from ui.widgets import SegSwitch, guard_wheel

LABELS = 40
TRAIL_MAX = 800
STRIP_H = 44
HIT = 7
DRAG = 4
PATHS = (("off", "PATH OFF", "no layer path: the cloud, the levers and the reply only"), ("on", "PATH", "the selected token's reading layer by layer: where the lens places each layer among the words\nfree while the model writes (the layers the lens already reads), nothing computed afterwards"))


def unit(v):
	n = np.linalg.norm(v)
	return v / n if n > 1e-9 else v


class SpaceView(QWidget):
	picked = Signal(object)
	selected = Signal(int)

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setMouseTracking(True)
		self.setMinimumSize(160, 140)
		self.tids = []
		self.names = {}
		self.colors = {}
		self.ids = []
		self.strs = []
		self.edge = np.zeros(0, dtype=bool)
		self.S = np.zeros((0, 0), dtype=np.float32)
		self.scale = np.ones(0, dtype=np.float32)
		self.axes = []
		self.doses = {}
		self.trail = []
		self.sel = None
		self.follow = None
		self.compare = None
		self.path_on = True
		self.ry, self.rx, self.zoom = 0.7, -0.35, 1.0
		self.press = None
		self.moved = False
		self.hover = None
		self.hover_layer = None
		self.empty = "load a model: its levers become the axes"
		self.proj = None

	def set_cloud(self, d, names):
		d = d or {}
		self.names = dict(names or {})
		self.colors = {t: lever_color(n) for n, t in enumerate(self.names)}
		self.tids = list(d.get("tids") or [])
		self.ids = list(d.get("ids") or [])
		self.strs = list(d.get("str") or [])
		self.edge = np.asarray(d.get("edge") or [], dtype=bool)
		self.S = np.asarray(d.get("s") or np.zeros((0, len(self.tids))), dtype=np.float32).reshape(-1, len(self.tids)) if self.tids else np.zeros((0, 0), dtype=np.float32)
		self.scale = np.maximum(np.percentile(np.abs(self.S), 99, axis=0), 1e-3).astype(np.float32) if len(self.S) else np.ones(len(self.tids), dtype=np.float32)
		self.empty = "" if len(self.S) else "load a model: its levers become the axes" if not d else "no measured lever: a lever needs words on both sides to be an axis" if not self.tids else "no readable word in the vocabulary"
		self.update()

	def set_axes(self, tids):
		self.axes = [self.tids.index(t) for t in tids if t in self.tids][:3]
		self.update()

	def to3(self, V):
		V = np.atleast_2d(np.asarray(V, dtype=np.float32))
		if len(self.axes) < 3 or V.shape[-1] != len(self.tids):
			return np.zeros((len(V), 3), dtype=np.float32)
		X = V[:, self.axes] / self.scale[self.axes]
		return np.sign(X) * np.sqrt(np.abs(X))

	def project(self, P):
		cy, sy, cx, sx = math.cos(self.ry), math.sin(self.ry), math.cos(self.rx), math.sin(self.rx)
		x = P[:, 0] * cy - P[:, 2] * sy
		z = P[:, 0] * sy + P[:, 2] * cy
		y = P[:, 1] * cx - z * sx
		z = P[:, 1] * sx + z * cx
		r = self.room()
		f = r.height() * 0.95 * self.zoom / (z + 4.0)
		return np.stack([r.center().x() + x * f, r.center().y() - y * f, z], 1)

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

	def strip(self):
		w, wo, layers = self.sel_paths() if self.path_on else (None, None, [])
		if w is None or wo is None or w.shape != wo.shape:
			return None
		d = np.linalg.norm((w - wo) / self.scale, axis=1) if len(self.scale) == w.shape[1] else np.linalg.norm(w - wo, axis=1)
		return d, layers

	def paintEvent(self, _e):
		p = QPainter(self)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		p.setFont(theme.mono(7.5))
		fm = QFontMetricsF(p.font())
		if self.empty or len(self.axes) < 3:
			p.setPen(theme.qc(theme.MUTED))
			p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.empty or "needs three measured levers to pick the axes from")
			return
		self.draw_axes(p)
		self.draw_cloud(p, fm)
		self.draw_arrow(p)
		self.draw_trail(p)
		if self.path_on:
			self.draw_paths(p)
		self.draw_follow(p, fm)
		self.draw_hover(p, fm)
		self.draw_strip(p)

	def draw_axes(self, p):
		for k, j in enumerate(self.axes):
			tid = self.tids[j]
			e = np.zeros((2, 3), dtype=np.float32)
			e[0, k], e[1, k] = -1.25, 1.25
			a, b = self.project(e)
			col = QColor(self.colors.get(tid, QColor(theme.MUTED)))
			col.setAlpha(150)
			p.setPen(QPen(col, 1.2))
			p.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
			col.setAlpha(255)
			p.setPen(col)
			name = "+ " + self.names.get(tid, tid).upper()
			x = max(2.0, min(b[0] + 4, self.width() - p.fontMetrics().horizontalAdvance(name) - 2))
			p.drawText(QPointF(x, b[1] + 3), name)
			p.drawText(QPointF(max(2.0, a[0] - 10), a[1] + 3), "−")

	def draw_cloud(self, p, fm):
		P = self.to3(self.S)
		q = self.project(P)
		self.proj = q
		order = np.argsort(-q[:, 2])
		col = QColor(theme.MUTED)
		near = q[:, 2]
		lo, hi = float(near.min()), float(near.max())
		buckets = 4
		for b in range(buckets):
			a, z = lo + (hi - lo) * b / buckets, lo + (hi - lo) * (b + 1) / buckets
			sel = order[(near[order] >= a) & (near[order] <= z)]
			if not len(sel):
				continue
			col.setAlpha(int(200 - 150 * b / (buckets - 1)))
			p.setPen(QPen(col, 2.0 if b == 0 else 1.6))
			p.drawPoints(QPolygonF([QPointF(float(q[i, 0]), float(q[i, 1])) for i in sel]))
		cand = [i for i in np.argsort(q[:, 2]) if self.edge[i]]
		taken = []
		p.setPen(theme.qc(theme.TEXT, 150))
		for i in cand:
			if len(taken) >= LABELS:
				break
			s = self.strs[i]
			r = QRectF(q[i, 0] + 3, q[i, 1] - 11, fm.horizontalAdvance(s) + 2, 11)
			if not self.rect().contains(r.toRect()) or any(r.intersects(t) for t in taken):
				continue
			taken.append(r)
			p.drawText(QPointF(r.x(), q[i, 1] - 2), s)

	def draw_arrow(self, p):
		d = np.array([float(self.doses.get(self.tids[j], 0.0)) for j in self.axes], dtype=np.float32)
		if not np.any(np.abs(d) > 1e-6):
			return
		end = d / max(1.0, float(np.abs(d).max())) * 0.9
		a, b = self.project(np.stack([np.zeros(3, dtype=np.float32), end]))
		p.setPen(QPen(theme.qc(theme.TEXT), 1.8))
		p.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
		ang = math.atan2(b[1] - a[1], b[0] - a[0])
		tip = QPolygonF([QPointF(b[0], b[1]), QPointF(b[0] - 8 * math.cos(ang - 0.4), b[1] - 8 * math.sin(ang - 0.4)), QPointF(b[0] - 8 * math.cos(ang + 0.4), b[1] - 8 * math.sin(ang + 0.4))])
		p.setBrush(theme.qc(theme.TEXT))
		p.drawPolygon(tip)
		p.setBrush(Qt.BrushStyle.NoBrush)
		p.drawText(QPointF(b[0] + 6, b[1] + 12), "LEVERS")

	def trail_q(self):
		pts = [t["tok"] for t in self.trail if t.get("tok") is not None]
		if not pts:
			return None
		return self.project(self.to3(pts))

	def draw_trail(self, p):
		q = self.trail_q()
		if q is None:
			return
		col = theme.qc(theme.CYAN, 120)
		p.setPen(QPen(col, 1.0))
		p.drawPolyline(QPolygonF([QPointF(float(x), float(y)) for x, y, _z in q]))
		p.setPen(Qt.PenStyle.NoPen)
		p.setBrush(theme.qc(theme.CYAN, 200))
		for x, y, _z in q:
			p.drawEllipse(QPointF(float(x), float(y)), 2.2, 2.2)
		k = self.sel_index()
		p.setBrush(Qt.BrushStyle.NoBrush)
		if k is not None and k < len(q):
			p.setPen(QPen(theme.qc(theme.CYAN), 1.4))
			p.drawEllipse(QPointF(float(q[k, 0]), float(q[k, 1])), 6, 6)
			p.drawText(QPointF(float(q[k, 0]) + 8, float(q[k, 1]) + 12), shown(self.trail[k]["str"]))

	def draw_path(self, p, V, layers, color, width, marks):
		q = self.project(self.to3(V))
		n = len(q)
		for k in range(1, n):
			c = QColor(color)
			c.setAlpha(int(60 + 195 * k / max(1, n - 1)))
			p.setPen(QPen(c, width))
			p.drawLine(QPointF(q[k - 1, 0], q[k - 1, 1]), QPointF(q[k, 0], q[k, 1]))
		if not n:
			return q
		p.setPen(Qt.PenStyle.NoPen)
		p.setBrush(QColor(color))
		p.drawEllipse(QPointF(q[-1, 0], q[-1, 1]), 4, 4)
		p.setBrush(Qt.BrushStyle.NoBrush)
		if marks:
			p.setPen(QColor(color))
			for k in sorted({0, n // 2, n - 1}):
				p.drawText(QPointF(q[k, 0] - 16, q[k, 1] - 6), f"L{layers[k]}" if k < len(layers) else "")
		return q

	def draw_paths(self, p):
		w, wo, layers = self.sel_paths()
		if w is None or not len(w):
			return
		qs = []
		if wo is not None:
			qs.append(self.draw_path(p, wo, layers, theme.qc(theme.MUTED), 1.4, False))
		qs.append(self.draw_path(p, w, layers, theme.qc(theme.ACCENT), 2.0, True))
		h = self.hover_layer
		if h is not None and h < len(layers):
			p.setPen(QPen(theme.qc(theme.TEXT), 1.2))
			for q in qs:
				if h < len(q):
					p.drawEllipse(QPointF(q[h, 0], q[h, 1]), 6, 6)

	def draw_follow(self, p, fm):
		f = self.follow
		if not f or f.get("v") is None:
			return
		x, y, _z = self.project(self.to3([f["v"]]))[0]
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

	def mousePressEvent(self, e):
		if e.button() == Qt.MouseButton.LeftButton:
			self.press = e.position()
			self.moved = False

	def mouseMoveEvent(self, e):
		pos = e.position()
		if self.press is not None and e.buttons() & Qt.MouseButton.LeftButton:
			dx, dy = pos.x() - self.press.x(), pos.y() - self.press.y()
			if self.moved or abs(dx) + abs(dy) > DRAG:
				self.moved = True
				self.ry += dx * 0.01
				self.rx = max(-1.45, min(1.45, self.rx + dy * 0.01))
				self.press = pos
				self.update()
			return
		self.hover, self.hover_layer = self.hit_text(pos), self.strip_layer(pos)
		self.update()

	def mouseReleaseEvent(self, e):
		if e.button() != Qt.MouseButton.LeftButton or self.press is None:
			return
		self.press = None
		if self.moved:
			return
		pos = e.position()
		k = self.hit_trail(pos)
		if k is not None:
			self.sel = k
			self.selected.emit(k)
			self.update()
			return
		i = self.hit_cloud(pos)
		if i is not None:
			self.picked.emit({"id": int(self.ids[i]), "str": self.strs[i]})

	def mouseDoubleClickEvent(self, _e):
		self.ry, self.rx, self.zoom = 0.7, -0.35, 1.0
		self.update()

	def wheelEvent(self, e):
		self.zoom = max(0.4, min(6.0, self.zoom * (1.12 if e.angleDelta().y() > 0 else 1 / 1.12)))
		self.update()
		e.accept()

	def leaveEvent(self, _e):
		self.hover = self.hover_layer = None
		self.update()

	def hit_trail(self, pos):
		q = self.trail_q()
		if q is None:
			return None
		d = np.hypot(q[:, 0] - pos.x(), q[:, 1] - pos.y())
		k = int(np.argmin(d))
		return k if d[k] <= HIT else None

	def hit_cloud(self, pos):
		q = self.proj
		if q is None or not len(q) or len(q) != len(self.ids):
			return None
		d = np.hypot(q[:, 0] - pos.x(), q[:, 1] - pos.y())
		i = int(np.argmin(d))
		return i if d[i] <= HIT else None

	def hit_text(self, pos):
		k = self.hit_trail(pos)
		if k is not None:
			return (pos.x(), pos.y(), shown(self.trail[k]["str"]) + f" · reply token {k + 1}")
		i = self.hit_cloud(pos)
		if i is not None:
			return (pos.x(), pos.y(), self.strs[i] + "  " + " · ".join(f"{self.names.get(self.tids[j], self.tids[j])} {self.S[i, j]:+.2f}" for j in self.axes))
		return None

	def strip_layer(self, pos):
		st = self.strip()
		if st is None or pos.y() < self.height() - STRIP_H:
			return None
		n = len(st[0])
		return max(0, min(n - 1, int(pos.x() / max(1.0, self.width()) * n)))


def shown(s):
	t = " ".join((s or "").replace("\n", "↵").split())
	return t or "␠"


class SpaceBox(QWidget):
	follow = Signal(object)
	compare_wanted = Signal(int, list)
	changed = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.names = {}
		self.active = []
		self.picked_axes = []
		self.cloud = None
		lay = QVBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		lay.setSpacing(4)
		bar = QHBoxLayout()
		bar.setContentsMargins(0, 0, 0, 0)
		bar.setSpacing(6)
		self.combos = []
		for k, tag in enumerate("XYZ"):
			c = guard_wheel(QComboBox())
			c.setFont(theme.mono(8))
			c.setMinimumWidth(70)
			c.setToolTip(f"lever on the {tag} axis")
			c.currentIndexChanged.connect(lambda _i, k=k: self.on_axis(k))
			c.setMinimumWidth(40)
			bar.addWidget(c, 1)
			self.combos.append(c)
		lay.addLayout(bar)
		bar2 = QHBoxLayout()
		bar2.setContentsMargins(0, 0, 0, 0)
		bar2.setSpacing(6)
		self.paths = SegSwitch(PATHS)
		self.paths.set_value("on")
		self.paths.picked.connect(self.set_path)
		bar2.addWidget(self.paths)
		bar2.addStretch(1)
		self.b_cmp = QPushButton("COMPARE")
		self.b_cmp.setFont(theme.mono(8))
		self.b_cmp.setToolTip("reads the selected token again with and without the levers, every layer\none extra pass over the dialogue, on this token only\nthe grey path is without levers, the strip below shows how far apart they are per layer")
		self.b_cmp.clicked.connect(self.ask_compare)
		bar2.addWidget(self.b_cmp)
		lay.addLayout(bar2)
		self.view = SpaceView()
		self.view.picked.connect(self.follow.emit)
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
		self.view.update()

	def state(self):
		return {"axes": list(self.picked_axes), "path": self.view.path_on}

	def load_state(self, d):
		d = d if isinstance(d, dict) else {}
		self.picked_axes = [str(t) for t in d.get("axes") or []][:3]
		self.view.path_on = d.get("path", True) is not False
		self.paths.set_value("on" if self.view.path_on else "off")

	def set_levers(self, names, active, doses):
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

	def clear_cloud(self):
		self.cloud = None
		self.view.set_cloud(None, self.names)
		self.clear_trail()
		self.fill_combos()

	def default_axes(self):
		have = list(self.view.tids)
		live = sorted([t for t in self.active if t in have], key=lambda t: -abs(float(self.view.doses.get(t, 0.0))))
		out = [t for t in self.picked_axes if t in have]
		for t in live + have:
			if len(out) >= 3:
				break
			if t not in out:
				out.append(t)
		return out[:3]

	def fill_combos(self):
		axes = self.default_axes()
		for k, c in enumerate(self.combos):
			c.blockSignals(True)
			c.clear()
			for t in self.view.tids:
				c.addItem(self.names.get(t, t).upper(), t)
			if k < len(axes):
				c.setCurrentIndex(max(0, c.findData(axes[k])))
				col = self.view.colors.get(axes[k])
				c.setStyleSheet(f"color: {col.name()};" if col else "")
			c.setToolTip(f"{'XYZ'[k]} axis: {c.currentText()}")
			c.blockSignals(False)
		self.view.set_axes(axes)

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
		self.fill_combos()
		self.changed.emit()

	def set_path(self, v):
		self.paths.set_value(v)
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
		if len(self.view.trail) >= TRAIL_MAX:
			return
		self.view.trail.append({"tid": int(p.get("tid", -1)), "str": p.get("tok") or "", "tok": sp.get("tok"), "path": sp.get("path"), "layers": sp.get("layers")})
		self.view.update()
		self.update_buttons()

	def ask_compare(self):
		k = self.view.sel_index()
		if k is None or self.busy:
			return
		self.busy = True
		self.update_buttons()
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
		if self.busy or getattr(self, "note_text", "").startswith("could not"):
			return
		n = len(self.view.trail)
		self.set_note((f"token {k + 1} of {n} · " if n else "") + (f"{len(self.view.ids)} words · " if self.view.ids else "") + ("click a cyan point to pick a token of the reply · " if n else "the reply draws its trail here · ") + "drag to turn, wheel to zoom, double-click to reset")
