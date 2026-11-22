import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QAbstractScrollArea, QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ui import eva, theme
from ui.widgets import toggle

HEAD = 20
GUT = 36
ROW = 17
ROW_MAX = 30
CELL = 66
CELL_MIN = 34
CELL_MAX = 180
HISTORY = 4096
SHADES = 32
FLOORS = {"odds": 0.2, "proj": 0.03}
LEAN = 0.15
EMPTY = "lens grid: chat with the model (live readout on) to see what each layer reads at each token\nhover a cell: the 10 tokens it reads next · hover a lever: the cells it leans on light up"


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

	def __init__(self, parent):
		super().__init__(parent, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
		self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
		self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
		self.data = None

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
		p.setPen(QPen(theme.qc(theme.ACCENT if eva.on() else theme.LINE2), 1))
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
		for r in d["rows"]:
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
		self.setMinimumHeight(HEAD + 3 * ROW)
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
		self.card = LensCard(self)
		self.timer = QTimer(self)
		self.timer.setInterval(66)
		self.timer.timeout.connect(self.flush)
		self.horizontalScrollBar().valueChanged.connect(self.on_hscroll)
		self.horizontalScrollBar().setSingleStep(CELL)
		self.verticalScrollBar().setSingleStep(ROW)
		self.restyle()

	def restyle(self):
		self.font = theme.mono(8)
		self.bold = theme.mono(8, True)
		self.fits = {}
		k = [i / SHADES for i in range(SHADES + 1)]
		self.lut = {"conf": [theme.mix(theme.PANEL2, "#ffffff", 0.03 + 0.3 * v) for v in k], "plus": [theme.mix(theme.PANEL2, theme.ACCENT, 0.9 * v) for v in k], "minus": [theme.mix(theme.PANEL2, theme.COOL, 0.9 * v) for v in k], "ink": [theme.mix(theme.DIM, theme.TEXT, min(1.0, 0.25 + 1.6 * v)) for v in k]}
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
			rows = [f["odds"][k] if f["odds"] is not None and len(f["odds"]) > k else np.zeros(n, dtype=np.float32) for f in self.frames]
			v = np.stack(rows)
			if self.ref is not None and self.ref.ndim == 2 and self.ref.shape[0] > k and self.ref.shape[1] > max(self.layers):
				return v - self.ref[k][self.layers][None, :], "odds"
			return v - np.median(v, axis=0, keepdims=True), "odds"
		if tid in self.frames[-1]["proj"]:
			return np.stack([np.asarray(f["proj"].get(tid) or [0.0] * n, dtype=np.float32) for f in self.frames]), "proj"
		return None, None

	def retint(self, repaint=True):
		self.tint, self.kind = self.values(self.lever)
		if self.tint is not None:
			self.scale = max(FLOORS[self.kind], float(np.percentile(np.abs(self.tint), 95)))
		if repaint:
			self.viewport().update()

	def row_h(self):
		n = len(self.layers)
		if not n:
			return ROW
		return max(ROW, min(ROW_MAX, (self.viewport().height() - HEAD) // n))

	def sync_bars(self):
		vw, vh = self.viewport().width(), self.viewport().height()
		hb, vb = self.horizontalScrollBar(), self.verticalScrollBar()
		follow = self.follow
		hb.setRange(0, max(0, len(self.frames) * self.cell - (vw - GUT)))
		hb.setPageStep(max(1, vw - GUT))
		vb.setRange(0, max(0, len(self.layers) * self.row_h() - (vh - HEAD)))
		vb.setPageStep(max(1, vh - HEAD))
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

	def cell_at(self, pos):
		if not self.frames or pos.x() < GUT or pos.y() < HEAD:
			return None
		c = int((pos.x() - GUT + self.horizontalScrollBar().value()) // self.cell)
		r = int((pos.y() - HEAD + self.verticalScrollBar().value()) // self.row_h())
		n = len(self.layers)
		if 0 <= c < len(self.frames) and 0 <= r < n:
			return c, n - 1 - r
		return None

	def status(self):
		if not self.frames:
			return ""
		if self.lever is not None:
			name = (self.names.get(self.lever) or {}).get("name", self.lever)
			if self.tint is None:
				return f"{name}: no reading here (not measured and no direction on this model)"
			return f"{name} · " + ("read through the lens" if self.kind == "odds" else "its direction in the layers") + f" · full colour at ±{self.scale:.2f}"
		return f"{len(self.frames)} tok · {len(self.layers)} layers"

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
		n, ch, cw = len(self.layers), self.row_h(), self.cell
		ox, oy = self.horizontalScrollBar().value(), self.verticalScrollBar().value()
		c0, c1 = max(0, ox // cw), min(len(self.frames), (ox + vw - GUT) // cw + 1)
		r0, r1 = max(0, oy // ch), min(n, (oy + vh - HEAD) // ch + 1)
		left = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
		tint, scale = self.tint, self.scale
		ok = theme.qc(theme.OK)
		p.setClipRect(GUT, HEAD, vw - GUT, vh - HEAD)
		p.setFont(self.font)
		for c in range(c0, c1):
			fr = self.frames[c]
			x = GUT + c * cw - ox
			nxt = self.frames[c + 1]["tid"] if c + 1 < len(self.frames) else None
			for r in range(r0, r1):
				li = n - 1 - r
				y = HEAD + r * ch - oy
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
		if self.hover is not None:
			c, li = self.hover
			p.setPen(QPen(theme.qc(theme.TEXT), 1))
			p.drawRect(GUT + c * cw - ox, HEAD + (n - 1 - li) * ch - oy, cw - 2, ch - 2)
		if self.band:
			p.setPen(eva.pen(theme.ACCENT, 170, 1.0, Qt.PenStyle.DashLine) if eva.on() else QPen(theme.qc(theme.ACCENT, 110), 1, Qt.PenStyle.DashLine))
			for edge in (sum(1 for l in self.layers if l > self.band[1]), sum(1 for l in self.layers if l >= self.band[0])):
				y = HEAD + edge * ch - oy - 1
				p.drawLine(GUT, y, vw, y)
		p.setClipping(False)
		p.fillRect(0, 0, vw, HEAD, theme.qc(theme.PANEL))
		p.fillRect(0, HEAD, GUT, vh - HEAD, theme.qc(theme.PANEL))
		p.setClipRect(GUT, 0, vw - GUT, HEAD)
		for c in range(c0, c1):
			hot = self.hover is not None and self.hover[0] == c
			p.setFont(self.bold if hot else self.font)
			p.setPen(theme.qc(theme.TEXT if hot else theme.ACCENT2))
			p.drawText(QRectF(GUT + c * cw - ox + 3, 0, cw - 6, HEAD - 2), left, self.fit(self.frames[c]["tok"], cw - 7))
		p.setClipRect(0, HEAD, GUT, vh - HEAD)
		lo, hi = self.band or (-1, -1)
		for r in range(r0, r1):
			li = n - 1 - r
			layer = self.layers[li]
			hot = self.hover is not None and self.hover[1] == li
			p.setFont(self.bold if hot else self.font)
			p.setPen(theme.qc(theme.TEXT if hot else (theme.ACCENT2 if lo <= layer <= hi else theme.MUTED)))
			p.drawText(QRectF(0, HEAD + r * ch - oy, GUT - 5, ch - 1), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"L{layer}")
		p.setClipping(False)
		p.setPen(QPen(theme.qc(theme.LINE2), 1))
		p.drawLine(0, HEAD - 1, vw, HEAD - 1)
		p.drawLine(GUT - 1, 0, GUT - 1, vh)
		if self.lever is not None and tint is not None:
			self.legend(p, vw, vh)
		p.end()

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
			rows.append({"rank": k + 1, "s": text, "en": en if en and en.strip().lower() != text.lower() else "", "p": float(prob), "hit": nxt is not None and tid == nxt["tid"]})
		notes = []
		if nxt is not None:
			rank = next((r["rank"] for r in rows if r["hit"]), None)
			notes.append([("written next: ", theme.MUTED), (shown(nxt["tok"]), theme.OK if rank else theme.TEXT), (f" · rank {rank} at this layer" if rank else " · not in this layer's top 10", theme.MUTED)])
		lean = self.leanings(fr, li)
		if lean:
			notes.append([("leans: ", theme.MUTED)] + lean)
		if self.lever is not None and self.tint is not None and c < len(self.tint):
			v = float(self.tint[c, li])
			notes.append([((self.names.get(self.lever) or {}).get("name", self.lever) + f": {v:+.3f}", theme.ACCENT if v >= 0 else theme.COOL)])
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
			out.append((("" if not out else " · ") + f"{names.get('plus' if v[i] > 0 else 'minus', self.trait_ids[i])} {abs(v[i]):.2f}", theme.ACCENT if v[i] > 0 else theme.COOL))
		return out

	def mouseMoveEvent(self, e):
		hit = self.cell_at(e.position().toPoint())
		if hit != self.hover:
			self.hover = hit
			self.viewport().update()
		if hit is None:
			self.card.hide()
			return
		self.card.show_at(self.card_data(*hit), e.globalPosition().toPoint())

	def leaveEvent(self, e):
		self.hover = None
		self.card.hide()
		self.viewport().update()

	def hideEvent(self, e):
		self.card.hide()
		super().hideEvent(e)

	def wheelEvent(self, e):
		dy = e.angleDelta().y()
		if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
			self.set_cell(round(self.cell * (1.15 if dy > 0 else 1 / 1.15)))
			self.zoomed.emit(self.cell)
			e.accept()
			return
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
		super().keyPressEvent(e)


class LensGridBox(QWidget):
	def __init__(self, parent=None):
		super().__init__(parent)
		lay = QVBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		lay.setSpacing(3)
		self.grid = LensGrid()
		lay.addWidget(self.grid, 1)
		row = QHBoxLayout()
		row.setContentsMargins(0, 0, 0, 0)
		row.setSpacing(6)
		self.b_keep = toggle("KEEP TINT", "keep the last lever you hovered lit in the grid, so you can read its cells at leisure\noff: the tint goes when the pointer leaves the lever")
		self.b_keep.toggled.connect(self.on_keep)
		row.addWidget(self.b_keep)
		self.hint = QLabel("hover a lever: its cells light up · green line: the token written next · Ctrl+wheel: zoom · End: latest token")
		theme.tag_font(self.hint, 7.5)
		self.hint.setMinimumWidth(20)
		self.hint.setToolTip(self.hint.text() + "\neach cell: what that layer reads as the next token, at that point of the reply (top = last layer)\ntint: orange = the lever's + side, the other colour = its − side; a measured lever is read through the lens, the others by their direction in the layers")
		row.addWidget(self.hint, 1)
		lay.addLayout(row)
		self.wanted = None
		self.restyle()

	def restyle(self):
		self.hint.setStyleSheet(f"color: {theme.MUTED};")
		self.grid.restyle()

	def on_keep(self, on):
		if not on:
			self.grid.set_lever(self.wanted)

	def set_lever(self, tid):
		self.wanted = tid
		if tid is None and self.b_keep.isChecked():
			return
		self.grid.set_lever(tid)
