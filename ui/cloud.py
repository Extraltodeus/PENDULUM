import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QToolTip, QWidget

from ui import eva, theme

PER_CLOUD = 16
NEUTRAL = 22
NO_AXIS = 0.005
EMPTY = "concept cloud: every lever is a cloud of the words it is read with\nprofile a model to fill it with the concepts the model itself brings up"


def clean(s):
	return s.strip()


class CloudView(QWidget):
	traitHovered = Signal(int)
	traitPinned = Signal(int)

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
		for k, tr in enumerate(traits):
			have = {w["text"].lower() for w in out[k]}
			for side, sign in (("lex_plus", 1.0), ("lex_minus", -1.0)):
				for n, s in enumerate(tr.get(side) or []):
					text = clean(s)
					if text and text.lower() not in have and sum(1 for w in out[k] if (w["tv"] > 0) == (sign > 0)) < PER_CLOUD // 2:
						have.add(text.lower())
						out[k].append({"text": text, "en": "", "w": 0.12 * (1.0 - n / 30.0), "tv": sign * 0.02, "lift": None, "p": None, "own": False})
			out[k] = sorted(out[k], key=lambda w: -w["w"])[:PER_CLOUD]
		return traits, out, sorted(rest, key=lambda w: -w["w"])[:NEUTRAL]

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
			dim = focus >= 0 and k != focus
			if k < 0:
				col, alpha = theme.TEXT, 70 + int(110 * wd["w"])
			else:
				col = (theme.ACCENT2 if wd["own"] else theme.ACCENT) if wd["tv"] > 0 else (theme.COOL2 if wd["own"] else theme.COOL)
				alpha = (150 + int(105 * wd["w"])) if wd["own"] else 120
			if dim:
				alpha = int(alpha * 0.28)
			hot = self.word_at is wd
			p.setFont(wd["font"])
			p.setPen(theme.qc("#ffffff" if hot else col, 255 if hot else alpha))
			p.drawText(wd["rect"].translated(dx, dy), Qt.AlignmentFlag.AlignCenter, wd["text"])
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
		lines.append(f"brought up by the model itself: lift {wd['lift']:.2f} · p {wd['p']:.4f}" if wd["own"] else "one of the words this lever is measured with (not a concept of the profile)")
		QToolTip.showText(e.globalPosition().toPoint(), "\n".join(lines), self)

	def mousePressEvent(self, e):
		if e.button() != Qt.MouseButton.LeftButton:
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
