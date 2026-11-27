import time

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QFontMetrics, QPainter
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QProgressBar, QSizePolicy, QVBoxLayout, QWidget

from ui import theme


class Elided(QLabel):
	def __init__(self, text="", parent=None):
		super().__init__(text, parent)
		self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

	def minimumSizeHint(self):
		return QSize(0, super().minimumSizeHint().height())

	def sizeHint(self):
		return QSize(QFontMetrics(self.font()).horizontalAdvance(self.text()) + 2, super().sizeHint().height())

	def setText(self, text):
		if text == self.text():
			return
		super().setText(text)
		self.tip()

	def resizeEvent(self, e):
		super().resizeEvent(e)
		self.tip()

	def tip(self):
		self.setToolTip(self.text() if QFontMetrics(self.font()).horizontalAdvance(self.text()) > self.width() else "")

	def paintEvent(self, e):
		p = QPainter(self)
		p.setFont(self.font())
		p.setPen(self.palette().color(self.foregroundRole()))
		p.drawText(self.rect(), int(self.alignment() | Qt.AlignmentFlag.AlignVCenter), p.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width()))


class StatusBox(QWidget):
	def __init__(self, parent=None):
		super().__init__(parent)
		self.key = None
		self.hud = {}
		root = QVBoxLayout(self)
		root.setContentsMargins(0, 0, 0, 0)
		root.setSpacing(4)
		self.grid = QGridLayout()
		self.grid.setContentsMargins(0, 0, 0, 0)
		self.grid.setHorizontalSpacing(8)
		self.grid.setVerticalSpacing(0)
		self.names = [Elided() for _ in range(5)]
		self.subs = [Elided() for _ in range(5)]
		self.wide = None
		root.addLayout(self.grid)
		line = QHBoxLayout()
		line.setContentsMargins(0, 4, 0, 0)
		line.setSpacing(8)
		self.title = Elided()
		self.clock = QLabel()
		line.addWidget(self.title, 1)
		line.addWidget(self.clock)
		root.addLayout(line)
		self.detail = Elided()
		root.addWidget(self.detail)
		self.bar = self.make_bar()
		root.addWidget(self.bar)
		side = QHBoxLayout()
		side.setContentsMargins(0, 4, 0, 0)
		side.setSpacing(8)
		self.side_title = QLabel()
		self.side_detail = Elided()
		side.addWidget(self.side_title)
		side.addWidget(self.side_detail, 1)
		root.addLayout(side)
		self.side_bar = self.make_bar()
		root.addWidget(self.side_bar)
		self.keep(self.side_title)
		self.keep(self.side_detail)
		root.addStretch(1)
		self.ticker = QTimer(self)
		self.ticker.setInterval(1000)
		self.ticker.timeout.connect(self.tick)
		self.place(False)
		self.restyle()

	def place(self, wide):
		if wide == self.wide:
			return
		self.wide = wide
		g = self.grid
		for w in self.names + self.subs:
			g.removeWidget(w)
		for i in range(5):
			g.setColumnStretch(i, 0)
		for i, (n, s) in enumerate(zip(self.names, self.subs)):
			g.addWidget(n, 0 if wide else i, i if wide else 0)
			g.addWidget(s, 1 if wide else i, i if wide else 1)
			if wide:
				g.setColumnStretch(i, 1)
		g.setVerticalSpacing(0 if wide else 2)
		if not wide:
			g.setColumnStretch(1, 1)
			w = max(QFontMetrics(theme.mono(7.5, True)).horizontalAdvance("◉ " + t) for t in ("MODEL", "WORKSPACE", "PROFILE", "LEVERS", "DIALOGUE")) + 4
			for n in self.names:
				n.setFixedWidth(w)
				n.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
		else:
			for n in self.names:
				n.setMinimumWidth(0)
				n.setMaximumWidth(16777215)
				n.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

	def resizeEvent(self, e):
		super().resizeEvent(e)
		self.place(self.width() >= 560)

	def make_bar(self):
		b = QProgressBar()
		b.setTextVisible(False)
		b.setFixedHeight(3)
		b.setRange(0, 1000)
		self.keep(b)
		return b

	def keep(self, w):
		sp = w.sizePolicy()
		sp.setRetainSizeWhenHidden(True)
		w.setSizePolicy(sp)

	def restyle(self):
		for n in self.names + [self.title, self.side_title]:
			n.setFont(theme.mono(7.5, True))
		for s in self.subs + [self.detail, self.clock, self.side_detail]:
			s.setFont(theme.mono(7.2))
		for w in self.names + self.subs + [self.title, self.side_title, self.detail, self.clock, self.side_detail]:
			w.setFixedHeight(QFontMetrics(w.font()).height() + 1)
		self.bar.setStyleSheet(f"QProgressBar {{ background: {theme.LINE2}; border: none; }} QProgressBar::chunk {{ background: {theme.ACCENT}; }}")
		self.side_bar.setStyleSheet(f"QProgressBar {{ background: {theme.LINE2}; border: none; }} QProgressBar::chunk {{ background: {theme.COOL}; }}")
		self.key = None
		self.set_state(self.hud)

	def color(self, w, c, alpha=255):
		css = f"color: {theme.rgba(c, alpha) if alpha < 255 else c}; background: transparent;"
		if w.styleSheet() != css:
			w.setStyleSheet(css)

	def set_state(self, hud):
		self.hud = hud or {}
		h = self.hud
		side = h.get("side") or {}
		busy = bool(h.get("busy"))
		prog = h.get("progress")
		key = (tuple(tuple(s) for s in h.get("stages") or []), h.get("title"), h.get("detail"), busy, None if prog is None else round(prog, 3), h.get("t0"), h.get("queued"), side.get("title"), side.get("detail"), round(side.get("progress") or 0.0, 3))
		if key == self.key:
			return
		self.key = key
		stages = h.get("stages") or []
		for i, (n, s) in enumerate(zip(self.names, self.subs)):
			label, state, sub = stages[i] if i < len(stages) else ("", "idle", "")
			n.setText(("● " if state == "done" else ("◉ " if state == "active" else "○ ")) + label if label else "")
			s.setText(sub or "")
			self.color(n, theme.TEXT if state == "active" else (theme.ACCENT2 if state == "done" else theme.MUTED))
			self.color(s, theme.TEXT, 150) if state != "idle" else self.color(s, theme.MUTED)
		self.title.setText(h.get("title") or "")
		self.detail.setText(h.get("detail") or "")
		self.color(self.title, theme.ACCENT) if busy else self.color(self.title, theme.TEXT, 170)
		self.color(self.detail, theme.TEXT, 200) if busy else self.color(self.detail, theme.TEXT, 140)
		self.color(self.clock, theme.TEXT, 150)
		self.bar.setVisible(busy)
		if busy and prog is None:
			if self.bar.maximum():
				self.bar.setRange(0, 0)
		elif busy:
			if not self.bar.maximum():
				self.bar.setRange(0, 1000)
			self.bar.setValue(int(1000 * max(0.0, min(1.0, prog))))
		for w in (self.side_title, self.side_detail, self.side_bar):
			w.setVisible(bool(side))
		if side:
			self.side_title.setText(side.get("title") or "")
			self.side_detail.setText(side.get("detail") or "")
			self.color(self.side_title, theme.COOL2)
			self.color(self.side_detail, theme.TEXT, 180)
			self.side_bar.setValue(int(1000 * max(0.0, min(1.0, side.get("progress") or 0.0))))
		self.tick()

	def tick(self):
		h = self.hud
		t0 = h.get("t0") if h.get("busy") else None
		queued = h.get("queued") or 0
		clock = ""
		if t0:
			el = max(0.0, time.time() - t0)
			clock = f"{int(el // 60):02d}:{int(el % 60):02d}"
		text = clock + (f"  ·  +{queued} queued" if queued and h.get("busy") else "")
		if text != self.clock.text():
			self.clock.setText(text)
		run = bool(t0) and self.isVisible()
		if run and not self.ticker.isActive():
			self.ticker.start()
		elif not run and self.ticker.isActive():
			self.ticker.stop()

	def showEvent(self, e):
		super().showEvent(e)
		self.tick()

	def hideEvent(self, e):
		super().hideEvent(e)
		self.ticker.stop()
