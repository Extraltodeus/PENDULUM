from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ui import eva, theme
from ui.widgets import StepSlider, guard_wheel, toggle

TYPES = (("words", "WORDS", "every lever made from words (default and custom)"), ("images", "IMAGES", "every lever made from images"), ("goals", "GOALS", "every goal lever, vector and LoRA parts"))
ALL = ("all", "ALL", "every lever")
KEYS = tuple(k for k, _l, _t in TYPES) + (ALL[0],)
TOP = 3.0
STEP = 5


def clean(values):
	return {k: max(0.0, min(TOP, round(float((values or {}).get(k, 1.0)), 2))) for k in KEYS}


def summary(values):
	v = clean(values)
	return " · ".join(f"{label} ×{v[k]:.2f}" for k, label, _t in TYPES + (ALL,) if abs(v[k] - 1.0) > 1e-6)


class Value(QLabel):
	reset = Signal()

	def mouseDoubleClickEvent(self, e):
		self.reset.emit()


class ScaleSlider(StepSlider):
	PAD = 7

	def __init__(self, big=False, parent=None):
		super().__init__(STEP, parent)
		self.big = big
		self.setRange(0, int(TOP * 100))
		self.setSingleStep(STEP)
		self.setPageStep(25)
		self.setFixedHeight(30 if big else 24)
		self.setMinimumWidth(120 if big else 60)
		self.setCursor(Qt.CursorShape.PointingHandCursor)
		self.held = False

	def x_of(self, v):
		w = self.width() - 2 * self.PAD
		return self.PAD + w * (v - self.minimum()) / max(1, self.maximum() - self.minimum())

	def v_of(self, x):
		w = max(1, self.width() - 2 * self.PAD)
		v = self.minimum() + (x - self.PAD) / w * (self.maximum() - self.minimum())
		return int(round(max(self.minimum(), min(self.maximum(), v)) / STEP) * STEP)

	def mousePressEvent(self, e):
		if e.button() != Qt.MouseButton.LeftButton:
			return super().mousePressEvent(e)
		self.setFocus()
		self.held = True
		self.setValue(self.v_of(e.position().x()))
		e.accept()

	def mouseMoveEvent(self, e):
		if self.held:
			self.setValue(self.v_of(e.position().x()))
		e.accept()

	def mouseReleaseEvent(self, e):
		self.held = False
		e.accept()

	def mouseDoubleClickEvent(self, e):
		self.setValue(100)
		e.accept()

	def paintEvent(self, e):
		p = QPainter(self)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		h = self.height()
		y = 9 if self.big else 7
		small = theme.mono(7)
		p.setFont(small)
		for k in range(0, int(TOP * 100) + 1, 25):
			x = self.x_of(k)
			whole = k % 100 == 0
			p.setPen(QPen(theme.qc(theme.MUTED if whole else theme.DIM), 1))
			p.drawLine(int(x), y + 4, int(x), y + (9 if whole else 7))
			if whole:
				p.setPen(theme.qc(theme.TEXT if k == 100 else theme.MUTED))
				p.drawText(QRectF(x - 12, y + 9, 24, h - y - 9), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, f"{k // 100}")
		p.fillRect(QRectF(self.PAD, y, self.width() - 2 * self.PAD, 3), theme.qc(theme.LINE2))
		one, at = self.x_of(100), self.x_of(self.value())
		off = abs(self.value() - 100) > 0
		color = theme.WARN if off else theme.ACCENT
		p.fillRect(QRectF(min(one, at), y, abs(at - one), 3), theme.qc(color))
		p.setPen(QPen(theme.qc(theme.TEXT), 1))
		p.drawLine(int(one), y - 3, int(one), y + 5)
		r = 5 if self.big else 4
		p.setPen(QPen(theme.qc(theme.TEXT if self.hasFocus() else color), 1.5))
		p.setBrush(theme.qc("#000000" if eva.on() else theme.PANEL2))
		p.drawEllipse(QRectF(at - r, y + 1.5 - r, 2 * r, 2 * r))
		p.end()


class MultBar(QWidget):
	changed = Signal(object)
	opened = Signal(bool)

	def __init__(self, values=None, kinds=False, parent=None):
		super().__init__(parent)
		self.quiet = False
		self.sliders, self.labels = {}, {}
		col = QVBoxLayout(self)
		col.setContentsMargins(0, 0, 0, 0)
		col.setSpacing(1)
		top = QHBoxLayout()
		top.setContentsMargins(0, 0, 0, 0)
		top.setSpacing(6)
		head = QLabel("STRENGTH ×")
		theme.tag_font(head, 8, True)
		head.setStyleSheet(f"color: {theme.MUTED};")
		head.setToolTip("one multiplier for every lever, on top of the sliders: 1 = as set, 2 = twice as strong\nthe sliders keep their values · click the scale to set it · double-click: back to 1")
		top.addWidget(head)
		self.add(top, ALL, True)
		self.b_kinds = toggle("BY KIND", "a multiplier per kind of lever (words, images, goals), applied together with the one above", kinds)
		self.b_kinds.toggled.connect(self.show_kinds)
		top.addWidget(self.b_kinds)
		col.addLayout(top)
		self.kinds = QWidget()
		row = QHBoxLayout(self.kinds)
		row.setContentsMargins(0, 0, 0, 0)
		row.setSpacing(5)
		for t in TYPES:
			self.add(row, t, False)
		col.addWidget(self.kinds)
		self.timer = QTimer(self)
		self.timer.setSingleShot(True)
		self.timer.timeout.connect(lambda: self.changed.emit(self.values()))
		self.set_values(values)
		self.kinds.setVisible(self.b_kinds.isChecked())

	def add(self, row, t, big):
		key, label, tip = t
		name = QLabel(label)
		theme.tag_font(name, 8 if big else 7.5, big)
		name.setStyleSheet(f"color: {theme.TEXT if big else theme.MUTED};")
		s = guard_wheel(ScaleSlider(big))
		val = Value("")
		val.setFont(theme.mono(9 if big else 8, big))
		val.setFixedWidth(val.fontMetrics().horizontalAdvance("×0.00") + 4)
		full = f"{tip}: multiplies its dose, whatever the sliders say\nclick or drag on the scale: that value · wheel when focused: ±0.05 · double-click: back to 1"
		for w in (name, s, val):
			w.setToolTip(full)
		s.valueChanged.connect(lambda v, k=key: self.moved(k, v))
		val.reset.connect(lambda k=key: self.sliders[k].setValue(100))
		row.addWidget(name)
		row.addWidget(s, 1)
		row.addWidget(val)
		self.sliders[key], self.labels[key] = s, val

	def show_kinds(self, on):
		self.kinds.setVisible(bool(on))
		self.opened.emit(bool(on))

	def values(self):
		return {k: round(round(s.value() / STEP) * STEP / 100.0, 2) for k, s in self.sliders.items()}

	def show_value(self, key):
		v = self.values()[key]
		off = abs(v - 1.0) > 1e-6
		self.labels[key].setText(f"×{v:.2f}")
		self.labels[key].setStyleSheet(f"color: {theme.WARN if off else theme.DIM};")

	def moved(self, key, _v):
		self.show_value(key)
		self.sliders[key].update()
		if not self.quiet:
			self.timer.start(450)

	def set_values(self, values):
		v = clean(values)
		self.quiet = True
		try:
			for k, s in self.sliders.items():
				s.setValue(int(round(v[k] * 100)))
				self.show_value(k)
		finally:
			self.quiet = False
		if any(abs(v[k] - 1.0) > 1e-6 for k, _l, _t in TYPES) and not self.b_kinds.isChecked():
			self.b_kinds.setChecked(True)
