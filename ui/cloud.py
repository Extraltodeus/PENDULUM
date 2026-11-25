import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QToolTip, QVBoxLayout, QWidget

from ui import eva, theme
from ui.widgets import button, hscroll

PER_CLOUD = 16
NEUTRAL = 22
EXTRA = 10
NO_AXIS = 0.005
EMPTY = "concept cloud: every lever is a cloud of the words it is read with\nprofile a model to fill it with the concepts the model itself brings up"


def clean(s):
	return s.strip()


class CloudView(QWidget):
	traitHovered = Signal(int)
	traitPinned = Signal(int)
	pinsChanged = Signal(object)
	found = Signal(int)

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setMouseTracking(True)
		self.setMinimumSize(260, 200)
		self.state = None
		self.clouds = []
		self.words = []
		self.live = None
		self.glow = None
		self.hover = -1
		self.pinned = -1
		self.word_at = None
		self.pins = []
		self.query = ""
		self.extra = []
		self.t0 = time.time()
		self.stale = True
		self.timer = QTimer(self)
		self.timer.setInterval(50)
		self.timer.timeout.connect(self.tick)

	def showEvent(self, e):
		self.timer.start()

	def hideEvent(self, e):
		self.timer.stop()

	def resizeEvent(self, e):
		self.stale = True

	def restyle(self):
		self.stale = True
		self.update()

	def set_state(self, st):
		self.state = st
		self.stale = True
		self.update()

	def set_hover(self, i):
		if i != self.hover:
			self.hover = i
			self.update()

	def set_pins(self, pins, tell=False):
		self.pins = list(dict.fromkeys(str(w).strip().lower() for w in pins or [] if str(w).strip()))
		self.stale = True
		self.update()
		if tell:
			self.pinsChanged.emit(list(self.pins))

	def set_query(self, text):
		text = (text or "").strip().lower()
		if text != self.query:
			self.query = text
			self.extra = [c for c in self.extra if text and text in clean(c["str"]).lower()]
			self.stale = True
			self.update()

	def set_extra(self, res):
		if (res.get("query") or "").strip().lower() != self.query:
			return
		self.extra = list(res.get("items") or [])
		self.stale = True
		self.update()

	def matches(self, it):
		q = self.query
		return bool(q) and (q in it["text"].lower() or q in (it.get("en") or "").lower())

	def keep(self, it):
		return it["text"].lower() in self.pins or self.matches(it)

	def chosen(self, items, n):
		items = sorted(items, key=lambda w: (not self.keep(w), -w["w"]))
		forced = sum(1 for w in items if self.keep(w))
		return items[:max(n, min(forced, n + EXTRA))]

	def set_live(self, delta):
		d = np.asarray(delta, dtype=np.float32)
		band = (self.state or {}).get("band")
		if d.ndim != 2 or not len(d):
			return
		lo, hi = (band[0], band[1]) if band else (0, d.shape[1] - 1)
		v = d[:, max(0, lo):min(d.shape[1], hi + 1)].mean(1)
		self.live = v if self.live is None or len(self.live) != len(v) else 0.6 * self.live + 0.4 * v
		self.glow = 1.0

	def tick(self):
		if self.glow:
			self.glow = max(0.0, self.glow - 0.012)
		self.update()

	def size_of(self, weight):
		return 9.0 + 11.0 * max(0.0, min(1.0, weight)) ** 0.7

	def collect(self):
		st = self.state or {}
		traits = st.get("traits") or []
		concepts = st.get("concepts") or []
		top = max([c.get("lift", 0.0) for c in concepts] + [1e-6])
		out = [[] for _ in traits]
		rest = []
		for c in concepts:
			k, tv = c.get("trait", -1), float(c.get("tv") or 0.0)
			text = clean(c["str"])
			if not text:
				continue
			item = {"text": text, "en": c.get("en") or "", "w": max(0.0, c.get("lift", 0.0)) / top, "tv": tv, "lift": c.get("lift", 0.0), "p": c.get("p", 0.0), "own": True}
			if 0 <= k < len(traits) and abs(tv) >= NO_AXIS:
				out[k].append(item)
			else:
				rest.append(item)
		known = {w["text"].lower() for ws in out for w in ws} | {w["text"].lower() for w in rest}
		for c in self.extra:
			k, tv = c.get("trait", -1), float(c.get("tv") or 0.0)
			text = clean(c["str"])
			if not text or text.lower() in known:
				continue
			known.add(text.lower())
			item = {"text": text, "en": c.get("en") or "", "w": 0.1, "tv": tv, "lift": None, "p": None, "own": False, "vocab": True}
			if 0 <= k < len(traits) and abs(tv) >= NO_AXIS:
				out[k].append(item)
			else:
				rest.append(item)
		for k, tr in enumerate(traits):
			have = {w["text"].lower() for w in out[k]}
			for side, sign in (("lex_plus", 1.0), ("lex_minus", -1.0)):
				for n, s in enumerate(tr.get(side) or []):
					text = clean(s)
					if text and text.lower() not in have and (sum(1 for w in out[k] if (w["tv"] > 0) == (sign > 0)) < PER_CLOUD // 2 or text.lower() in self.pins or (self.query and self.query in text.lower())):
						have.add(text.lower())
						out[k].append({"text": text, "en": "", "w": 0.12 * (1.0 - n / 30.0), "tv": sign * 0.02, "lift": None, "p": None, "own": False})
			out[k] = self.chosen(out[k], PER_CLOUD)
		return traits, out, self.chosen(rest, NEUTRAL)

	def pack(self, items, cx, cy, radius, taken):
		placed = []
		for it in items:
			f = theme.mono(it["px"], it["own"])
			w, h = eva.text_w(f, it["text"]) + 6, it["px"] * 1.55
			a, spot = 0.0, None
			while a < 60.0:
				r = 2.2 * a
				if r > radius:
					break
				x, y = cx + r * math.cos(a) * 1.35 - w / 2, cy + r * math.sin(a) * 0.8 - h / 2
				box = QRectF(x, y, w, h)
				if 2 <= x and x + w <= self.width() - 2 and 2 <= y and y + h <= self.height() - 2 and not any(box.intersects(o) for o in taken):
					spot = box
					break
				a += 0.35
			if spot is None:
				continue
			taken.append(spot)
			placed.append(dict(it, rect=spot, font=f))
		return placed

	def layout(self):
		self.stale = False
		self.clouds, self.words = [], []
		traits, per, rest = self.collect()
		n = len(traits)
		if not n:
			return
		w, h = self.width(), self.height()
		cx, cy = w / 2, h / 2 + 4
		rx, ry = w * 0.37, h * 0.36
		cell = max(48.0, min(2 * math.pi * min(rx, ry) / n * 0.62, min(w, h) * 0.3))
		taken = []
		for k, tr in enumerate(traits):
			ang = -math.pi / 2 + 2 * math.pi * k / n
			ux, uy = math.cos(ang), math.sin(ang)
			x, y = cx + rx * ux, cy + ry * uy
			f = theme.ui(8.5, True)
			tw = eva.text_w(f, tr["name"].upper()) + 10
			label = QRectF(x - tw / 2, y - 9, tw, 18)
			taken.append(label)
			self.clouds.append({"k": k, "x": x, "y": y, "ux": ux, "uy": uy, "r": cell, "label": label, "font": f, "tr": tr})
		for c in self.clouds:
			k = c["k"]
			for sign in (1.0, -1.0):
				items = [dict(it, px=self.size_of(it["w"]), k=k) for it in per[k] if (it["tv"] > 0) == (sign > 0)]
				d = c["r"] * 0.34 * sign
				self.words += self.pack(items, c["x"] + c["ux"] * d, c["y"] + c["uy"] * d, c["r"] * 0.78, taken)
		items = [dict(it, px=self.size_of(it["w"]) * 0.9, k=-1) for it in rest]
		self.words += self.pack(items, cx, cy, min(rx, ry) * 0.55, taken)
		n = sum(1 for w in self.words if self.matches(w)) if self.query else -1
		QTimer.singleShot(0, lambda n=n: self.found.emit(n))

	def drift(self, k, t):
		return 3.0 * math.sin(t * 0.31 + k * 1.3), 2.2 * math.cos(t * 0.23 + k * 2.1)

	def paintEvent(self, e):
		p = QPainter(self)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		p.fillRect(self.rect(), theme.qc(theme.PANEL))
		if self.stale:
			self.layout()
		if not self.clouds:
			if eva.on():
				eva.standby(p, QRectF(self.rect()), EMPTY, "NO DATA")
			else:
				p.setFont(theme.mono(8))
				p.setPen(theme.qc(theme.DIM))
				p.drawText(self.rect().adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, EMPTY)
			p.end()
			return
		t = time.time() - self.t0
		focus = self.hover if self.hover >= 0 else self.pinned
		p.setPen(Qt.PenStyle.NoPen)
		for c in self.clouds:
			tr = c["tr"]
			dx, dy = self.drift(c["k"], t)
			dose = float(tr.get("applied") or 0.0)
			live = float(self.live[c["k"]]) * (self.glow or 0.0) if self.live is not None and c["k"] < len(self.live) else 0.0
			for value, strong in ((dose / 1.5, 0.5), (live * 1.4, 0.35)):
				if abs(value) < 0.02:
					continue
				s = 1.0 if value > 0 else -1.0
				gx, gy = c["x"] + dx + c["ux"] * c["r"] * 0.34 * s, c["y"] + dy + c["uy"] * c["r"] * 0.34 * s
				g = QRadialGradient(QPointF(gx, gy), c["r"] * 0.85)
				col = QColor(theme.ACCENT if s > 0 else theme.COOL)
				col.setAlphaF(min(0.6, strong * min(1.0, abs(value))))
				g.setColorAt(0.0, col)
				col = QColor(col)
				col.setAlpha(0)
				g.setColorAt(1.0, col)
				p.setBrush(g)
				p.drawEllipse(QPointF(gx, gy), c["r"] * 0.85, c["r"] * 0.7)
		for wd in self.words:
			k = wd["k"]
			dx, dy = self.drift(k, t) if k >= 0 else (2.0 * math.sin(t * 0.2), 1.5 * math.cos(t * 0.17))
			pin, hit = wd["text"].lower() in self.pins, self.matches(wd)
			dim = (focus >= 0 and k != focus and not pin) or (bool(self.query) and not hit and not pin)
			if k < 0:
				col, alpha = theme.TEXT, 70 + int(110 * wd["w"])
			else:
				col = (theme.ACCENT2 if wd["own"] else theme.ACCENT) if wd["tv"] > 0 else (theme.COOL2 if wd["own"] else theme.COOL)
				alpha = (150 + int(105 * wd["w"])) if wd["own"] else 120
			if dim:
				alpha = int(alpha * 0.28)
			hot = self.word_at is wd or hit
			box = wd["rect"].translated(dx, dy)
			if pin or hit:
				p.setBrush(theme.qc("#000000", 200))
				p.setPen(QPen(theme.qc(theme.TEXT if pin else theme.ACCENT2, 230), 1.0, Qt.PenStyle.SolidLine if pin else Qt.PenStyle.DotLine))
				p.drawRect(box.adjusted(-1, 0, 1, 0))
			p.setFont(wd["font"])
			p.setPen(theme.qc("#ffffff" if hot or pin else col, 255 if hot or pin else alpha))
			p.drawText(box, Qt.AlignmentFlag.AlignCenter, wd["text"])
		for c in self.clouds:
			tr = c["tr"]
			dx, dy = self.drift(c["k"], t)
			on = c["k"] == focus
			r = c["label"].translated(dx, dy)
			p.setPen(QPen(theme.qc(theme.ACCENT if on else theme.LINE2), 1))
			p.setBrush(theme.qc("#000000", 215))
			p.drawRect(r)
			p.setFont(c["font"])
			p.setPen(theme.qc(theme.TEXT if on or focus < 0 else theme.MUTED))
			p.drawText(r, Qt.AlignmentFlag.AlignCenter, tr["name"].upper())
			now, base = tr.get("v_now"), tr.get("v_base")
			v = now if now is not None else base
			if v is not None:
				d = (now - base) if now is not None and base is not None else 0.0
				p.setFont(theme.mono(7.5))
				p.setPen(theme.qc(theme.ACCENT2 if d > 0.005 else (theme.COOL2 if d < -0.005 else theme.MUTED), 255 if not (focus >= 0 and not on) else 90))
				p.drawText(QRectF(r.x() - 30, r.bottom() + 1, r.width() + 60, 13), Qt.AlignmentFlag.AlignCenter, f"{v:+.2f}" + (f"  {'▲' if d >= 0 else '▼'}{abs(d):.2f}" if abs(d) > 0.005 else ""))
		p.end()

	def cloud_at(self, pos):
		best, dist = -1, 1e9
		for c in self.clouds:
			d = math.hypot(pos.x() - c["x"], pos.y() - c["y"])
			if d < c["r"] * 0.9 and d < dist:
				best, dist = c["k"], d
		return best

	def mouseMoveEvent(self, e):
		pos = e.position()
		wd = next((w for w in self.words if w["rect"].adjusted(-3, -3, 3, 3).contains(pos)), None)
		k = wd["k"] if wd is not None and wd["k"] >= 0 else self.cloud_at(pos)
		if wd is not self.word_at:
			self.word_at = wd
			self.update()
		if k != self.hover:
			self.hover = k
			self.traitHovered.emit(k)
			self.update()
		if wd is None:
			QToolTip.hideText()
			return
		traits = (self.state or {}).get("traits") or []
		tr = traits[wd["k"]] if 0 <= wd["k"] < len(traits) else None
		lines = [wd["text"] + (f"  →  {wd['en']}" if wd["en"] else "")]
		if tr is not None:
			lines.append(f"{tr['name']}: {'+ ' + str(tr.get('plus') or '') if wd['tv'] > 0 else '− ' + str(tr.get('minus') or '')}" + (f" ({wd['tv']:+.2f})" if wd["own"] else ""))
		lines.append(f"brought up by the model itself: lift {wd['lift']:.2f} · p {wd['p']:.4f}" if wd["own"] else (f"found in the model's vocabulary: this is the lever it leans on most ({wd['tv']:+.3f})" if wd.get("vocab") else "one of the words this lever is measured with (not a concept of the profile)"))
		lines.append("click: unpin it" if wd["text"].lower() in self.pins else "click: pin it (it stays lit and is always kept in its cloud)")
		QToolTip.showText(e.globalPosition().toPoint(), "\n".join(lines), self)

	def mousePressEvent(self, e):
		if e.button() != Qt.MouseButton.LeftButton:
			return
		wd = next((w for w in self.words if w["rect"].adjusted(-3, -3, 3, 3).contains(e.position())), None)
		if wd is not None:
			key = wd["text"].lower()
			self.set_pins([w for w in self.pins if w != key] if key in self.pins else self.pins + [key], True)
			return
		k = self.cloud_at(e.position())
		self.pinned = -1 if k == self.pinned else k
		self.traitPinned.emit(self.pinned)
		self.update()

	def leaveEvent(self, e):
		self.word_at = None
		if self.hover != -1:
			self.hover = -1
			self.traitHovered.emit(-1)
		self.update()


class CloudBox(QWidget):
	asked = Signal(str)

	def __init__(self, parent=None):
		super().__init__(parent)
		lay = QVBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		lay.setSpacing(3)
		self.view = CloudView()
		lay.addWidget(self.view, 1)
		row = QHBoxLayout()
		row.setContentsMargins(0, 0, 0, 0)
		row.setSpacing(6)
		self.find = QLineEdit()
		self.find.setFont(theme.mono(8.5))
		self.find.setPlaceholderText("find a word…")
		self.find.setClearButtonEnabled(True)
		self.find.setMaximumWidth(220)
		self.find.setToolTip("type a part of a word (or of its English reading): the matching words light up and are brought into their cloud, the others dim\nit looks in the concepts of the profile, in the words each lever is measured with and, once a model is loaded, in its whole vocabulary: a word found there joins the cloud of the lever it leans on most\na word the model splits into several tokens cannot be found")
		hscroll(self.find)
		self.find.textChanged.connect(self.view.set_query)
		self.ask = QTimer(self)
		self.ask.setSingleShot(True)
		self.ask.timeout.connect(lambda: self.asked.emit(self.view.query))
		self.find.textChanged.connect(lambda _t: self.ask.start(350))
		row.addWidget(self.find, 1)
		self.info = QLabel("")
		theme.tag_font(self.info, 7.5)
		self.info.setMinimumWidth(20)
		row.addWidget(self.info, 2)
		self.b_unpin = button("UNPIN ALL", "release every pinned word")
		self.b_unpin.clicked.connect(lambda: self.view.set_pins([], True))
		row.addWidget(self.b_unpin)
		lay.addLayout(row)
		self.count = -1
		self.view.found.connect(self.on_found)
		self.view.pinsChanged.connect(lambda _p: self.show_info())
		self.restyle()
		self.show_info()

	def restyle(self):
		self.info.setStyleSheet(f"color: {theme.MUTED};")
		self.view.restyle()

	def on_found(self, n):
		self.count = n
		self.show_info()

	def show_info(self):
		pins = self.view.pins
		parts = []
		if self.count >= 0:
			parts.append(f"{self.count} found" if self.count else "nothing found")
		if pins:
			parts.append("pinned: " + " · ".join(pins))
		text = "   ".join(parts) if parts else "click a word to pin it"
		self.info.setText(eva.elide(self.info.font(), text, max(40, self.info.width() - 4)))
		self.info.setToolTip(text)
		self.b_unpin.setVisible(bool(pins))

	def resizeEvent(self, e):
		super().resizeEvent(e)
		self.show_info()
