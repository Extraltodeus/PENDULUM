import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QImage, QPainter, QPen
from PySide6.QtWidgets import QAbstractScrollArea, QFrame, QHBoxLayout, QLabel, QToolTip, QVBoxLayout, QWidget

from ui import eva, theme
from ui.widgets import toggle

HEAD = 20
FOOT = HEAD
GUT = 36
ROW = 17
ROW_MAX = 30
CELL = 66
CELL_MIN = 34
CELL_MAX = 180
HISTORY = 4096
CACHE_SPARE = 96
SCALE_STEP = math.log(1.15)
SHADES = 32
FLOORS = {"odds": 0.2, "proj": 0.03}
LEAN = 0.15
EMPTY = "lens grid: chat with the model to see what each layer reads at each token\nhover a cell: the 10 tokens it reads next · hover a lever: the cells it leans on light up"


def shown(s):
	t = s.strip()
	if t:
		return t
	if "\n" in s:
		return "⏎"
	return "␣" if s else "∅"


class LensCard(QWidget):
	W = 340
	LINE = 16

	picked = Signal(object)

	def __init__(self):
		super().__init__(None, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
		self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
		self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
		self.setMouseTracking(True)
		self.data = None
		self.frozen = False
		self.pinned = None
		self.over = -1

	def freeze(self, on):
		on = bool(on)
		if on == self.frozen:
			return
		self.frozen = on
		self.over = -1
		self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, not on)
		if self.windowHandle() is not None:
			self.windowHandle().setFlag(Qt.WindowType.WindowTransparentForInput, not on)
		self.setCursor(Qt.CursorShape.PointingHandCursor if on else Qt.CursorShape.ArrowCursor)
		self.update()

	def row_at(self, y):
		if self.data is None:
			return -1
		k = int((y - 28) // self.LINE)
		return k if y >= 28 and 0 <= k < len(self.data["rows"]) else -1

	def mouseMoveEvent(self, e):
		k = self.row_at(e.position().y()) if self.frozen else -1
		if k != self.over:
			self.over = k
			self.update()

	def leaveEvent(self, e):
		self.over = -1
		self.update()

	def mousePressEvent(self, e):
		k = self.row_at(e.position().y()) if self.frozen else -1
		if k >= 0 and e.button() == Qt.MouseButton.LeftButton:
			r = self.data["rows"][k]
			self.picked.emit({"tid": r["tid"], "s": r["s"]})
			self.update()

	def show_at(self, data, gpos):
		self.data = data
		h = 30 + self.LINE * len(data["rows"]) + (8 + 15 * len(data["notes"]) if data["notes"] else 0) + 8
		self.resize(self.W, h)
		screen = QGuiApplication.screenAt(gpos) or self.screen()
		a = screen.availableGeometry()
		x, y = gpos.x() + 16, gpos.y() + 18
		if x + self.W > a.right():
			x = gpos.x() - self.W - 12
		if y + h > a.bottom():
			y = gpos.y() - h - 12
		self.move(max(a.left(), x), max(a.top(), y))
		self.show()
		self.update()

	def paintEvent(self, e):
		d = self.data
		if d is None:
			return
		p = QPainter(self)
		w, h = self.width(), self.height()
		p.fillRect(self.rect(), theme.qc("#000000" if eva.on() else theme.PANEL2))
		p.setPen(QPen(theme.qc(theme.ACCENT2 if self.frozen else (theme.ACCENT if eva.on() else theme.LINE2)), 2 if self.frozen else 1))
		p.drawRect(0, 0, w - 1, h - 1)
		bold, font, small = theme.mono(8.5, True), theme.mono(8.5), theme.mono(7.5)
		p.setFont(bold)
		p.setPen(theme.qc(theme.ACCENT2))
		p.drawText(QRectF(8, 5, 60, 16), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, d["layer"])
		p.setPen(theme.qc(theme.TEXT))
		p.drawText(QRectF(52, 5, w - 60, 16), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, eva.elide(bold, d["title"], w - 62))
		p.setPen(QPen(theme.qc(theme.LINE2), 1))
		p.drawLine(6, 24, w - 7, 24)
		y = 28
		top = max((r["p"] for r in d["rows"]), default=1.0) or 1.0
		for k, r in enumerate(d["rows"]):
			pin = self.pinned is not None and r["tid"] == self.pinned
			if pin or k == self.over:
				p.fillRect(QRectF(2, y, w - 4, self.LINE), theme.qc(theme.ACCENT2, 70 if pin else 36))
			color = theme.OK if r["hit"] else theme.TEXT
			p.setFont(small)
			p.setPen(theme.qc(theme.DIM))
			p.drawText(QRectF(8, y, 16, self.LINE), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, str(r["rank"]))
			p.setFont(bold if r["hit"] else font)
			p.setPen(theme.qc(color))
			p.drawText(QRectF(30, y, 112, self.LINE), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, eva.elide(font, r["s"], 110))
			if r["en"]:
				p.setFont(small)
				p.setPen(theme.qc(theme.MUTED))
				p.drawText(QRectF(144, y, 84, self.LINE), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, eva.elide(small, "→ " + r["en"], 82))
			bar = QRectF(232, y + 5, 50, self.LINE - 10)
			p.fillRect(bar, theme.qc(theme.LINE))
			p.fillRect(QRectF(bar.x(), bar.y(), bar.width() * min(1.0, r["p"] / top), bar.height()), theme.qc(theme.OK if r["hit"] else theme.ACCENT))
			p.setFont(small)
			p.setPen(theme.qc(color if r["hit"] else theme.MUTED))
			p.drawText(QRectF(284, y, w - 292, self.LINE), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{r['p'] * 100:.1f}%")
			y += self.LINE
		if d["notes"]:
			y += 3
			p.setPen(QPen(theme.qc(theme.LINE2), 1))
			p.drawLine(6, y, w - 7, y)
			y += 5
			for parts in d["notes"]:
				x = 8.0
				for text, color in parts:
					p.setFont(small)
					text = eva.elide(small, text, max(10.0, w - 8 - x))
					p.setPen(theme.qc(color))
					p.drawText(QRectF(x, y, w - 8 - x, 15), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
					x += eva.text_w(small, text)
				y += 15
		p.end()


class LensGrid(QAbstractScrollArea):
	changed = Signal()
	zoomed = Signal(int)

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setFrameShape(QFrame.Shape.NoFrame)
		self.viewport().setMouseTracking(True)
		self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
		self.setMinimumHeight(HEAD + FOOT + 3 * ROW)
		self.frames = []
		self.layers = []
		self.trait_ids = []
		self.names = {}
		self.ref = None
		self.band = None
		self.lever = None
		self.tint = None
		self.scale = 1.0
		self.kind = None
		self.cell = CELL
		self.follow = True
		self.hover = None
		self.dirty = False
		self.fits = {}
		self.pick = None
		self.pin = None
		self.counted = None
		self.cache = {}
		self.cache_key = None
		self.tok_cache = {}
		self.gut_cache = None
		self.vcache = None
		self.style_ver = 0
		self.card = LensCard()
		self.card.picked.connect(self.pin_token)
		self.poll = QTimer(self)
		self.poll.setInterval(50)
		self.poll.timeout.connect(self.watch_shift)
		self.timer = QTimer(self)
		self.timer.setInterval(66)
		self.timer.timeout.connect(self.flush)
		self.horizontalScrollBar().valueChanged.connect(self.on_hscroll)
		self.horizontalScrollBar().setSingleStep(CELL)
		self.verticalScrollBar().setSingleStep(ROW)
		self.restyle()

	def restyle(self):
		self.style_ver = getattr(self, "style_ver", 0) + 1
		self.font = theme.mono(8)
		self.bold = theme.mono(8, True)
		self.fits = {}
		k = [i / SHADES for i in range(SHADES + 1)]
		self.lut = {"conf": [theme.mix(theme.PANEL2, "#ffffff", 0.03 + 0.3 * v) for v in k], "plus": [theme.mix(theme.PANEL2, theme.PLUS, 0.9 * v) for v in k], "minus": [theme.mix(theme.PANEL2, theme.MINUS, 0.9 * v) for v in k], "ink": [theme.mix(theme.DIM, theme.TEXT, min(1.0, 0.25 + 1.6 * v)) for v in k]}
		self.ink = {name: [QColor("#000000") if theme.luma(c) > 0.42 else QColor(theme.TEXT) for c in self.lut[name]] for name in ("plus", "minus")}
		self.viewport().update()

	def clear(self):
		self.frames = []
		self.tint = None
		self.hover = None
		self.follow = True
		self.card.hide()
		self.sync_bars()
		self.viewport().update()
		self.changed.emit()

	def set_names(self, rows):
		self.names = {r["id"]: {"name": r.get("name", r["id"]), "plus": r.get("plus", "+"), "minus": r.get("minus", "−")} for r in rows}

	def set_ref(self, ref):
		self.ref = np.asarray(ref, dtype=np.float32) if ref is not None else None
		self.retint()

	def set_band(self, band):
		self.band = list(band) if band else None
		self.viewport().update()

	def set_lever(self, tid):
		if tid == self.lever:
			return
		self.lever = tid
		self.retint()
		self.changed.emit()

	def set_cell(self, w):
		w = int(max(CELL_MIN, min(CELL_MAX, w)))
		if w == self.cell:
			return
		bar = self.horizontalScrollBar()
		at = (bar.value() + (self.viewport().width() - GUT) / 2) / max(1, self.cell)
		self.cell = w
		self.fits = {}
		self.sync_bars()
		if not self.follow:
			bar.setValue(int(at * w - (self.viewport().width() - GUT) / 2))
		self.viewport().update()

	def add(self, p):
		lens = p.get("lens")
		if not lens:
			return
		if list(lens["layers"]) != self.layers:
			self.frames = []
			self.layers = list(lens["layers"])
		if len(self.frames) >= HISTORY:
			del self.frames[0]
		odds = np.asarray(p["odds"], dtype=np.float32)
		self.trait_ids = list(p.get("ids") or [])
		self.frames.append({"tok": p["tok"], "tid": p.get("tid"), "ids": lens["ids"], "s": lens["s"], "p": lens["p"], "en": lens["en"], "proj": lens.get("proj") or {}, "odds": odds[:, self.layers] if odds.ndim == 2 and odds.shape[1] > max(self.layers) else None})
		self.dirty = True
		if not self.timer.isActive():
			self.timer.start()

	def flush(self):
		if not self.dirty:
			self.timer.stop()
			return
		self.dirty = False
		if self.lever is not None:
			self.retint(False)
		self.sync_bars()
		self.viewport().update()
		self.changed.emit()

	def values(self, tid):
		n = len(self.layers)
		if not self.frames or tid is None:
			return None, None
		if tid in self.trait_ids:
			k = self.trait_ids.index(tid)
			key = (tid, k, id(self.frames[0]), n)
			vc = self.vcache
			if vc is None or vc[0] != key or vc[1] > len(self.frames):
				vc = (key, 0, [])
			row = lambda f: f["odds"][k] if f["odds"] is not None and len(f["odds"]) > k else np.zeros(n, dtype=np.float32)
			rows = vc[2] + [row(f) for f in self.frames[vc[1]:]]
			self.vcache = (key, len(self.frames), rows)
			v = np.stack(rows)
			if self.ref is not None and self.ref.ndim == 2 and self.ref.shape[0] > k and self.ref.shape[1] > max(self.layers):
				self.center = None
				return v - self.ref[k][self.layers][None, :], "odds"
			self.center = np.median(v, axis=0, keepdims=True)
			return v - self.center, "odds"
		if tid in self.frames[-1]["proj"]:
			return np.stack([np.asarray(f["proj"].get(tid) or [0.0] * n, dtype=np.float32) for f in self.frames]), "proj"
		return None, None

	def retint(self, repaint=True):
		self.center = None
		self.tint, self.kind = self.values(self.lever)
		if self.tint is not None:
			self.scale = max(FLOORS[self.kind], float(np.percentile(np.abs(self.tint), 95)))
		if repaint:
			self.viewport().update()

	def in_band(self, li):
		return bool(self.band) and self.band[0] <= self.layers[li] <= self.band[1]

	def shown_rows(self):
		every = list(range(len(self.layers)))
		if self.pick is None:
			return every
		return [li for li in every if self.layers[li] in self.pick]

	def set_pick(self, pick):
		self.pick = None if pick is None else set(pick)
		self.hover = None
		self.sync_bars()
		self.viewport().update()
		self.changed.emit()

	def pin_token(self, tok):
		tid = None if tok is None else int(tok["tid"])
		self.pin = None if tid is None or (self.pin is not None and self.pin["tid"] == tid) else {"tid": tid, "s": tok["s"]}
		self.card.pinned = self.pin["tid"] if self.pin else None
		self.card.update()
		self.viewport().update()
		self.changed.emit()

	def set_pin(self, tok):
		pin = None if tok is None else {"tid": int(tok["tid"]), "s": tok["s"]}
		if pin == self.pin:
			return
		self.pin = pin
		self.card.pinned = pin["tid"] if pin else None
		self.card.update()
		self.viewport().update()
		self.changed.emit()

	def pin_count(self):
		rows, tid = self.shown_rows(), self.pin["tid"]
		key = (tid, tuple(rows), id(self.frames[0]) if self.frames else None)
		_k, seen, n = self.counted if self.counted is not None and self.counted[0] == key else (None, 0, 0)
		if seen > len(self.frames):
			seen, n = 0, 0
		n += sum(1 for fr in self.frames[seen:] for li in rows if tid in fr["ids"][li])
		self.counted = (key, len(self.frames), n)
		return n

	def pin_hits(self, fr, li):
		ids = fr["ids"][li]
		tid = self.pin["tid"]
		for k, t in enumerate(ids):
			if t == tid:
				return k, float(fr["p"][li][k])
		return None, 0.0

	def watch_shift(self):
		shift = bool(QGuiApplication.queryKeyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
		if not self.card.isVisible():
			self.card.freeze(False)
			self.poll.stop()
			return
		if shift:
			self.card.freeze(True)
			return
		if not self.card.frozen:
			return
		self.card.freeze(False)
		pos = self.viewport().mapFromGlobal(QCursor.pos())
		hit = self.cell_at(pos) if self.viewport().rect().contains(pos) else None
		if hit is None:
			self.hover = None
			self.card.hide()
			self.viewport().update()
			return
		self.hover = hit
		self.card.show_at(self.card_data(*hit), QCursor.pos())
		self.viewport().update()

	def row_h(self):
		n = len(self.shown_rows())
		if not n:
			return ROW
		return max(ROW, min(ROW_MAX, (self.viewport().height() - HEAD - FOOT) // n))

	def sync_bars(self):
		vw, vh = self.viewport().width(), self.viewport().height()
		hb, vb = self.horizontalScrollBar(), self.verticalScrollBar()
		follow = self.follow
		hb.setRange(0, max(0, len(self.frames) * self.cell - (vw - GUT)))
		hb.setPageStep(max(1, vw - GUT))
		vb.setRange(0, max(0, len(self.shown_rows()) * self.row_h() - (vh - HEAD - FOOT)))
		vb.setPageStep(max(1, vh - HEAD - FOOT))
		if follow:
			hb.setValue(hb.maximum())
			self.follow = True

	def on_hscroll(self, v):
		self.follow = v >= self.horizontalScrollBar().maximum() - 2

	def resizeEvent(self, e):
		super().resizeEvent(e)
		self.sync_bars()

	def scrollContentsBy(self, dx, dy):
		self.viewport().update()

	def fit(self, s, room):
		key = (s, room)
		t = self.fits.get(key)
		if t is None:
			if len(self.fits) > 30000:
				self.fits = {}
			t = self.fits[key] = eva.elide(self.font, shown(s), room)
		return t

	def foot_y(self):
		vh = self.viewport().height()
		return min(vh - FOOT, HEAD + len(self.shown_rows()) * self.row_h() - self.verticalScrollBar().value())

	def cell_at(self, pos):
		if not self.frames or pos.x() < GUT or pos.y() < HEAD or pos.y() >= self.foot_y():
			return None
		c = int((pos.x() - GUT + self.horizontalScrollBar().value()) // self.cell)
		r = int((pos.y() - HEAD + self.verticalScrollBar().value()) // self.row_h())
		rows = self.shown_rows()
		if 0 <= c < len(self.frames) and 0 <= r < len(rows):
			return c, rows[r]
		return None

	def status(self):
		if not self.frames:
			return ""
		if self.pin is not None:
			n = self.pin_count()
			return f"pinned {shown(self.pin['s'])!r}: in the top 10 of {n} cells · click it again or Esc to unpin"
		if self.lever is not None:
			name = (self.names.get(self.lever) or {}).get("name", self.lever)
			if self.tint is None:
				return f"{name}: no reading here (not measured and no direction on this model)"
			return f"{name} · " + ("read through the lens" if self.kind == "odds" else "its direction in the layers") + f" · full colour at ±{self.scale:.2f}"
		n = len(self.shown_rows())
		return f"{len(self.frames)} tok · {n} layers" + ("" if n == len(self.layers) else f" shown of {len(self.layers)} read")

	def paintEvent(self, e):
		p = QPainter(self.viewport())
		vw, vh = self.viewport().width(), self.viewport().height()
		p.fillRect(0, 0, vw, vh, theme.qc(theme.PANEL))
		if not self.frames:
			if eva.on():
				p.setRenderHint(QPainter.RenderHint.Antialiasing)
				eva.standby(p, QRectF(0, 0, vw, vh), EMPTY, "NO SIGNAL")
			else:
				p.setFont(self.font)
				p.setPen(theme.qc(theme.DIM))
				p.drawText(QRectF(6, 0, vw - 12, vh), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, EMPTY)
			p.end()
			return
		rows, ch, cw = self.shown_rows(), self.row_h(), self.cell
		n = len(rows)
		at = {li: r for r, li in enumerate(rows)}
		ox, oy = self.horizontalScrollBar().value(), self.verticalScrollBar().value()
		c0, c1 = max(0, ox // cw), min(len(self.frames), (ox + vw - GUT) // cw + 1)
		r0, r1 = max(0, oy // ch), min(n, (oy + vh - HEAD - FOOT) // ch + 1)
		fy = self.foot_y()
		left = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
		tint = self.tint
		p.setClipRect(GUT, HEAD, vw - GUT, fy - HEAD)
		key = self.col_key(rows, ch)
		if key != self.cache_key:
			self.cache, self.cache_key, self.tok_cache, self.gut_cache = {}, key, {}, None
		used = set()
		for c in range(c0, c1):
			fr = self.frames[c]
			nxt = self.frames[c + 1]["tid"] if c + 1 < len(self.frames) else None
			k = id(fr)
			got = self.cache.get(k)
			if got is None or (got[1] is not None and got[1] != nxt):
				got = self.cache[k] = [self.render_col(c, fr, nxt, rows, cw, ch), nxt]
			elif got[1] != nxt:
				self.mark_next(got[0], fr, nxt, rows, cw, ch)
				got[1] = nxt
			used.add(k)
			p.drawImage(QPointF(GUT + c * cw - ox, HEAD - oy), got[0])
		if len(self.cache) > len(used) + CACHE_SPARE:
			self.cache = {k: v for k, v in self.cache.items() if k in used}
			self.tok_cache = {k: v for k, v in self.tok_cache.items() if k[0] in used}
		if self.hover is not None and self.hover[1] in at:
			c, li = self.hover
			p.setPen(QPen(theme.qc(theme.TEXT), 1))
			p.drawRect(GUT + c * cw - ox, HEAD + at[li] * ch - oy, cw - 2, ch - 2)
		if self.band:
			p.setPen(eva.pen(theme.ACCENT, 170, 1.0, Qt.PenStyle.DashLine) if eva.on() else QPen(theme.qc(theme.ACCENT, 110), 1, Qt.PenStyle.DashLine))
			for r in range(1, n):
				if self.in_band(rows[r]) != self.in_band(rows[r - 1]):
					y = HEAD + r * ch - oy - 1
					p.drawLine(GUT, y, vw, y)
		p.setClipping(False)
		p.fillRect(0, 0, vw, HEAD, theme.qc(theme.PANEL))
		p.fillRect(0, HEAD, GUT, vh - HEAD, theme.qc(theme.PANEL))
		p.fillRect(0, fy, vw, vh - fy, theme.qc(theme.PANEL))
		self.tokens(p, 0, HEAD, c0, c1, left)
		self.tokens(p, fy, FOOT, c0, c1, left)
		gk = (tuple(rows), ch, oy, fy, self.hover[1] if self.hover is not None else None, tuple(self.band or ()), r0, r1)
		if self.gut_cache is None or self.gut_cache[0] != gk:
			dpr = self.devicePixelRatioF()
			img = QImage(max(1, int(round(GUT * dpr))), max(1, int(round(max(1, fy - HEAD) * dpr))), QImage.Format.Format_ARGB32_Premultiplied)
			img.setDevicePixelRatio(dpr)
			img.fill(Qt.GlobalColor.transparent)
			q = QPainter(img)
			lo, hi = self.band or (-1, -1)
			for r in range(r0, r1):
				li = rows[r]
				layer = self.layers[li]
				hot = self.hover is not None and self.hover[1] == li
				q.setFont(self.bold if hot else self.font)
				q.setPen(theme.qc(theme.TEXT if hot else (theme.ACCENT2 if lo <= layer <= hi else theme.MUTED)))
				q.drawText(QRectF(0, r * ch - oy, GUT - 5, ch - 1), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"L{layer}")
			q.end()
			self.gut_cache = (gk, img)
		p.drawImage(QPointF(0, HEAD), self.gut_cache[1])
		p.setPen(QPen(theme.qc(theme.LINE2), 1))
		p.drawLine(0, HEAD - 1, vw, HEAD - 1)
		p.drawLine(0, fy, vw, fy)
		p.drawLine(GUT - 1, 0, GUT - 1, fy + FOOT)
		if self.lever is not None and tint is not None:
			self.legend(p, vw, fy)
		p.end()

	def col_key(self, rows, ch):
		tinted = self.tint is not None
		center = getattr(self, "center", None)
		drift = tuple(np.round(center[0] / max(self.scale, 1e-9) * SHADES * 2).astype(int).tolist()) if tinted and center is not None else None
		return (self.cell, ch, tuple(rows), self.pin["tid"] if self.pin else None, self.lever if tinted else None, self.kind if tinted else None, round(math.log(max(self.scale, 1e-9)) / SCALE_STEP) if tinted else None, drift, self.style_ver, self.devicePixelRatioF(), self.ref is not None)

	def mark_next(self, img, fr, nxt, rows, cw, ch):
		p = QPainter(img)
		ok = theme.qc(theme.OK)
		for r, li in enumerate(rows):
			if fr["ids"][li][0] == nxt:
				p.fillRect(0, r * ch + ch - 3, cw - 1, 2, ok)
		p.end()

	def render_col(self, c, fr, nxt, rows, cw, ch):
		dpr = self.devicePixelRatioF()
		img = QImage(max(1, int(round(cw * dpr))), max(1, int(round(len(rows) * ch * dpr))), QImage.Format.Format_ARGB32_Premultiplied)
		img.setDevicePixelRatio(dpr)
		img.fill(theme.qc(theme.PANEL))
		p = QPainter(img)
		pin = self.pin
		veil, ring = theme.qc("#000000", 150), theme.ACCENT2
		small = theme.mono(6.5, True)
		left = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
		tint, scale = self.tint, self.scale
		ok = theme.qc(theme.OK)
		p.setFont(self.font)
		x = 0
		for r, li in enumerate(rows):
			y = r * ch
			prob = fr["p"][li][0]
			if tint is not None and c < len(tint):
				v = float(tint[c, li])
				k = int(round(min(1.0, abs(v) / scale) ** 0.8 * SHADES))
				side = "plus" if v >= 0 else "minus"
				bg, fg = self.lut[side][k], self.ink[side][k] if k > SHADES // 3 else self.lut["ink"][min(SHADES, int(prob * SHADES))]
			else:
				k = min(SHADES, int(round(prob * SHADES)))
				bg, fg = self.lut["conf"][k], self.lut["ink"][k]
			p.fillRect(x, y, cw - 1, ch - 1, bg)
			if nxt is not None and fr["ids"][li][0] == nxt:
				p.fillRect(x, y + ch - 3, cw - 1, 2, ok)
			p.setPen(fg)
			p.drawText(QRectF(x + 3, y, cw - 6, ch - 1), left, self.fit(fr["s"][li][0], cw - 7))
			if pin is not None:
				rank, pp = self.pin_hits(fr, li)
				if rank is None:
					p.fillRect(x, y, cw - 1, ch - 1, veil)
				else:
					p.setPen(QPen(theme.qc(ring, int(90 + 165 * min(1.0, pp / 0.5) ** 0.5)), 2))
					p.drawRect(x + 1, y + 1, cw - 3, ch - 3)
					p.setFont(small)
					p.setPen(theme.qc(ring))
					p.drawText(QRectF(x, y, cw - 4, ch - 1), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight, f"{rank + 1}" if rank else "")
					p.setFont(self.font)
		p.end()
		return img

	def tokens(self, p, y, h, c0, c1, left):
		cw, ox = self.cell, self.horizontalScrollBar().value()
		p.setClipRect(GUT, y, self.viewport().width() - GUT, h)
		dpr = self.devicePixelRatioF()
		for c in range(c0, c1):
			hot = self.hover is not None and self.hover[0] == c
			k = (id(self.frames[c]), hot, h)
			img = self.tok_cache.get(k)
			if img is None:
				img = QImage(max(1, int(round(cw * dpr))), max(1, int(round(h * dpr))), QImage.Format.Format_ARGB32_Premultiplied)
				img.setDevicePixelRatio(dpr)
				img.fill(Qt.GlobalColor.transparent)
				q = QPainter(img)
				q.setFont(self.bold if hot else self.font)
				q.setPen(theme.qc(theme.TEXT if hot else theme.ACCENT2))
				q.drawText(QRectF(3, 1, cw - 6, h - 2), left, self.fit(self.frames[c]["tok"], cw - 7))
				q.end()
				self.tok_cache[k] = img
			p.drawImage(QPointF(GUT + c * cw - ox, y), img)

	def legend(self, p, vw, vh):
		names = self.names.get(self.lever) or {}
		parts = [(names.get("plus", "+"), self.lut["plus"][SHADES]), (names.get("minus", "−"), self.lut["minus"][SHADES])]
		font = theme.mono(7.5, True)
		w = sum(eva.text_w(font, t) + 26 for t, _c in parts) + 6
		r = QRectF(GUT + 6, vh - 22, w, 17)
		p.fillRect(r, theme.qc("#000000", 225))
		p.setPen(QPen(theme.qc(theme.LINE2), 1))
		p.drawRect(r)
		x = r.x() + 6
		p.setFont(font)
		for text, color in parts:
			p.fillRect(QRectF(x, r.y() + 4, 9, 9), color)
			p.setPen(theme.qc(theme.TEXT))
			p.drawText(QRectF(x + 13, r.y(), eva.text_w(font, text) + 4, r.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
			x += eva.text_w(font, text) + 26

	def card_data(self, c, li):
		fr = self.frames[c]
		nxt = self.frames[c + 1] if c + 1 < len(self.frames) else None
		rows = []
		for k, (tid, s, prob, en) in enumerate(zip(fr["ids"][li], fr["s"][li], fr["p"][li], fr["en"][li])):
			text = shown(s)
			rows.append({"tid": int(tid), "rank": k + 1, "s": text, "en": en if en and en.strip().lower() != text.lower() else "", "p": float(prob), "hit": nxt is not None and tid == nxt["tid"]})
		notes = []
		if nxt is not None:
			rank = next((r["rank"] for r in rows if r["hit"]), None)
			notes.append([("written next: ", theme.MUTED), (shown(nxt["tok"]), theme.OK if rank else theme.TEXT), (f" · rank {rank} at this layer" if rank else " · not in this layer's top 10", theme.MUTED)])
		lean = self.leanings(fr, li)
		if lean:
			notes.append([("leans: ", theme.MUTED)] + lean)
		if self.lever is not None and self.tint is not None and c < len(self.tint):
			v = float(self.tint[c, li])
			notes.append([((self.names.get(self.lever) or {}).get("name", self.lever) + f": {v:+.3f}", theme.PLUS if v >= 0 else theme.MINUS)])
		return {"layer": f"L{self.layers[li]}", "title": f"after {shown(fr['tok'])!r} · token {c + 1} · reads next:", "rows": rows, "notes": notes}

	def leanings(self, fr, li):
		if fr["odds"] is None or self.ref is None or self.ref.ndim != 2 or self.ref.shape[1] <= max(self.layers):
			return []
		k = min(len(self.trait_ids), fr["odds"].shape[0], self.ref.shape[0])
		v = fr["odds"][:k, li] - self.ref[:k, self.layers[li]]
		out = []
		for i in np.argsort(-np.abs(v))[:3]:
			if abs(v[i]) < LEAN:
				break
			names = self.names.get(self.trait_ids[i]) or {}
			out.append((("" if not out else " · ") + f"{names.get('plus' if v[i] > 0 else 'minus', self.trait_ids[i])} {abs(v[i]):.2f}", theme.PLUS if v[i] > 0 else theme.MINUS))
		return out

	def mouseMoveEvent(self, e):
		if self.card.frozen:
			return
		hit = self.cell_at(e.position().toPoint())
		if hit != self.hover:
			self.hover = hit
			self.viewport().update()
		if hit is None:
			self.card.hide()
			return
		self.card.pinned = self.pin["tid"] if self.pin else None
		self.card.show_at(self.card_data(*hit), e.globalPosition().toPoint())
		if not self.poll.isActive():
			self.poll.start()

	def mousePressEvent(self, e):
		if e.button() != Qt.MouseButton.LeftButton:
			return super().mousePressEvent(e)
		hit = self.cell_at(e.position().toPoint())
		if hit is None:
			return super().mousePressEvent(e)
		c, li = hit
		fr = self.frames[c]
		self.pin_token({"tid": fr["ids"][li][0], "s": fr["s"][li][0]})
		e.accept()

	def leaveEvent(self, e):
		if self.card.frozen:
			return
		self.hover = None
		self.card.hide()
		self.viewport().update()

	def hideEvent(self, e):
		self.card.freeze(False)
		self.card.hide()
		super().hideEvent(e)

	def wheelEvent(self, e):
		dy = e.angleDelta().y()
		if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
			self.set_cell(round(self.cell * (1.15 if dy > 0 else 1 / 1.15)))
			self.zoomed.emit(self.cell)
			e.accept()
			return
		if not self.card.frozen:
			self.card.hide()
		if self.verticalScrollBar().maximum() > 0 and not e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
			super().wheelEvent(e)
			return
		bar = self.horizontalScrollBar()
		bar.setValue(bar.value() - int(dy / 120 * 3 * self.cell))
		e.accept()

	def keyPressEvent(self, e):
		bar = self.horizontalScrollBar()
		if e.key() == Qt.Key.Key_End:
			bar.setValue(bar.maximum())
			return
		if e.key() == Qt.Key.Key_Home:
			bar.setValue(0)
			return
		if e.key() == Qt.Key.Key_Escape and self.pin is not None:
			self.pin_token(None)
			return
		super().keyPressEvent(e)


def default_pick(n):
	return sorted(set(range(0, n, 1 if n <= 40 else 2)) | {n - 1}) if n else []


class LayerStrip(QWidget):
	CW = 26
	CH = 17
	GAP = 2

	picked = Signal(object)
	done = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setMouseTracking(True)
		self.n = 0
		self.band = None
		self.on = set()
		self.read = None
		self.paint_to = None
		self.over = -1
		sp = self.sizePolicy()
		sp.setHeightForWidth(True)
		self.setSizePolicy(sp)

	def set_model(self, n, pick):
		self.n = int(n or 0)
		self.on = {l for l in (default_pick(self.n) if pick is None else pick) if 0 <= l < self.n}
		self.updateGeometry()
		self.update()

	def set_band(self, band):
		self.band = list(band) if band else None
		self.update()

	def set_read(self, layers):
		read = set(layers) if layers else None
		if read == self.read:
			return
		self.read = read
		self.update()

	def in_band(self, l):
		return bool(self.band) and self.band[0] <= l <= self.band[1]

	def set_many(self, on):
		on = {l for l in on if 0 <= l < self.n}
		if on == self.on:
			return
		self.on = on
		self.update()
		self.picked.emit(sorted(self.on))

	def cols(self, w=None):
		return max(1, ((self.width() if w is None else w) + self.GAP) // (self.CW + self.GAP))

	def hasHeightForWidth(self):
		return True

	def heightForWidth(self, w):
		if not self.n:
			return 0
		rows = -(-self.n // self.cols(w))
		return rows * self.CH + (rows - 1) * self.GAP

	def sizeHint(self):
		return QSize(self.n * (self.CW + self.GAP), self.heightForWidth(max(1, self.width())))

	def minimumSizeHint(self):
		return QSize(self.CW, self.heightForWidth(max(1, self.width())) if self.n else 0)

	def resizeEvent(self, e):
		super().resizeEvent(e)
		self.updateGeometry()

	def rect_of(self, l):
		c = self.cols()
		return QRectF((l % c) * (self.CW + self.GAP), (l // c) * (self.CH + self.GAP), self.CW, self.CH)

	def at(self, pos):
		c = self.cols()
		x, y = int(pos.x()), int(pos.y())
		if x < 0 or y < 0:
			return -1
		col, row = x // (self.CW + self.GAP), y // (self.CH + self.GAP)
		if col >= c or x % (self.CW + self.GAP) >= self.CW or y % (self.CH + self.GAP) >= self.CH:
			return -1
		l = row * c + col
		return l if l < self.n else -1

	def tip(self, l):
		on = l in self.on
		where = "in the workspace band" if self.in_band(l) else ("outside the workspace band" if self.band else "no workspace band measured")
		lines = [f"L{l} · {where} · {'shown' if on else 'hidden'} in the grid"]
		if on and self.read is not None and l not in self.read:
			lines.append("not read in the current reply: it fills from the next one")
		lines.append("click: show / hide · hold the click and slide over other layers to give them the same state")
		return "\n".join(lines)

	def paintEvent(self, e):
		if not self.n:
			return
		p = QPainter(self)
		font, bold = theme.mono(7.5), theme.mono(7.5, True)
		for l in range(self.n):
			r = self.rect_of(l)
			on, band, hot = l in self.on, self.in_band(l), l == self.over
			pending = on and self.read is not None and l not in self.read
			p.fillRect(r, theme.qc(theme.ACCENT if band else theme.ACCENT2, 70 if pending else 150) if on else theme.qc(theme.PANEL2))
			p.setPen(QPen(theme.qc(theme.TEXT if hot else (theme.ACCENT if band else theme.LINE2)), 1, Qt.PenStyle.DashLine if pending else Qt.PenStyle.SolidLine))
			p.drawRect(r.adjusted(0.5, 0.5, -0.5, -0.5))
			p.setFont(bold if on else font)
			p.setPen(theme.qc(theme.TEXT if on else (theme.MUTED if band else theme.DIM)))
			p.drawText(r, Qt.AlignmentFlag.AlignCenter, str(l))
		p.end()

	def mousePressEvent(self, e):
		if e.button() != Qt.MouseButton.LeftButton:
			return super().mousePressEvent(e)
		l = self.at(e.position())
		if l < 0:
			return
		self.paint_to = l not in self.on
		self.apply(l)
		e.accept()

	def apply(self, l):
		on = set(self.on)
		if self.paint_to:
			on.add(l)
		else:
			on.discard(l)
		self.set_many(on)

	def mouseMoveEvent(self, e):
		l = self.at(e.position())
		if l != self.over:
			self.over = l
			self.update()
			if l >= 0:
				QToolTip.showText(e.globalPosition().toPoint(), self.tip(l), self)
			else:
				QToolTip.hideText()
		if self.paint_to is not None and l >= 0:
			self.apply(l)

	def mouseReleaseEvent(self, e):
		if e.button() != Qt.MouseButton.LeftButton or self.paint_to is None:
			return super().mouseReleaseEvent(e)
		self.paint_to = None
		self.done.emit()

	def leaveEvent(self, e):
		self.over = -1
		QToolTip.hideText()
		self.update()


class LensGridBox(QWidget):
	picked = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		lay = QVBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		lay.setSpacing(3)
		self.grid = LensGrid()
		lay.addWidget(self.grid, 1)
		self.strip = LayerStrip()
		self.strip.picked.connect(self.on_pick)
		self.strip.done.connect(self.on_done)
		self.fresh = False
		lay.addWidget(self.strip)
		self.grid.changed.connect(lambda: self.strip.set_read(self.grid.layers if self.grid.frames else None))
		row = QHBoxLayout()
		row.setContentsMargins(0, 0, 0, 0)
		row.setSpacing(6)
		self.b_keep = toggle("KEEP TINT", "keep the last lever you hovered lit in the grid, so you can read its cells at leisure\noff: the tint goes when the pointer leaves the lever")
		self.b_keep.toggled.connect(self.on_keep)
		row.addWidget(self.b_keep)
		self.b_band = toggle("WORKSPACE ONLY", "on: every layer of the workspace band (between the dashed lines) shown, every other one hidden\noff: the layers outside the band shown again\nthe numbered buttons below the grid pick the layers one by one")
		self.b_band.clicked.connect(self.on_band)
		row.addWidget(self.b_band)
		self.hint = QLabel("click a cell: pin its token · hold Shift on a cell: freeze its card, click a token in it to pin that one · Esc: unpin · Ctrl+wheel: zoom · End: latest token")
		theme.tag_font(self.hint, 7.5)
		self.hint.setMinimumWidth(20)
		self.hint.setToolTip(self.hint.text() + "\neach cell: what that layer reads as the next token, at that point of the reply (top = last layer) · green line: the token written next\nhover a lever: its cells light up; orange = the lever's + side, the other colour = its − side; a measured lever is read through the lens, the others by their direction in the layers\npinned token: framed where it is in the top 10 of the cell (brighter = likelier, small number = its rank), the other cells are dimmed; only the top 10 of each cell is kept, so a dimmed cell means 'not in the top 10', not 'zero'")
		row.addWidget(self.hint, 1)
		lay.addLayout(row)
		self.wanted = None
		self.restyle()

	def restyle(self):
		self.hint.setStyleSheet(f"color: {theme.MUTED};")
		self.grid.restyle()
		self.strip.update()

	def set_model(self, n, band, pick):
		self.strip.set_band(band)
		self.strip.set_model(n, pick)
		self.fresh = pick is None
		if self.fresh and self.b_band.isChecked() and band:
			self.strip.on = set(range(band[0], min(n - 1, band[1]) + 1))
			self.fresh = False
		self.on_pick(sorted(self.strip.on))

	def set_band(self, band):
		was = self.strip.band
		self.strip.set_band(band)
		if band and list(band) != list(was or []) and self.b_band.isChecked() and (was or self.fresh):
			self.on_band(True)
			return
		self.sync_band()

	def on_pick(self, pick):
		self.grid.set_pick(pick if self.strip.n else None)
		self.sync_band()

	def on_band(self, on):
		band, n = self.strip.band, self.strip.n
		if not band or not n:
			self.sync_band()
			return
		inside = set(range(band[0], min(n - 1, band[1]) + 1))
		self.fresh = False
		self.strip.set_many(inside if on else self.strip.on | set(range(n)) - inside)
		self.sync_band()
		self.picked.emit()

	def sync_band(self):
		band, on = self.strip.band, self.strip.on
		if not band or not self.strip.n:
			return
		checked = bool(band) and bool(on) and all(band[0] <= l <= band[1] for l in on)
		if checked != self.b_band.isChecked():
			self.b_band.blockSignals(True)
			self.b_band.setChecked(checked)
			self.b_band.blockSignals(False)
			self.picked.emit()

	def on_done(self):
		self.fresh = False
		self.picked.emit()

	def pick(self):
		return sorted(self.strip.on) if self.strip.n else None

	def on_keep(self, on):
		if not on:
			self.grid.set_lever(self.wanted)

	def set_lever(self, tid):
		self.wanted = tid
		if tid is None and self.b_keep.isChecked():
			return
		self.grid.set_lever(tid)
