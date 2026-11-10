from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from ui import theme
from ui.widgets import StepSlider, guard_wheel

TYPES = (("words", "WORDS", "every lever made from words (default and custom)"), ("images", "IMAGES", "every lever made from images"), ("goals", "GOALS", "every goal lever, vector and LoRA parts"))
TOP = 3.0


def clean(values):
	return {k: max(0.0, min(TOP, round(float((values or {}).get(k, 1.0)), 2))) for k, _l, _t in TYPES}


def summary(values):
	v = clean(values)
	return " · ".join(f"{label} ×{v[k]:.2f}" for k, label, _t in TYPES if abs(v[k] - 1.0) > 1e-6)


class Value(QLabel):
	reset = Signal()

	def mouseDoubleClickEvent(self, e):
		self.reset.emit()


class MultBar(QWidget):
	changed = Signal(object)

	def __init__(self, values=None, parent=None):
		super().__init__(parent)
		self.quiet = False
		self.sliders, self.labels = {}, {}
		row = QHBoxLayout(self)
		row.setContentsMargins(0, 0, 0, 0)
		row.setSpacing(5)
		head = QLabel("STRENGTH ×")
		theme.tag_font(head, 7.5)
		head.setStyleSheet(f"color: {theme.MUTED};")
		head.setToolTip("one multiplier per kind of lever, on top of the sliders: 1 = as set\nthe sliders keep their values · double-click a number to put it back to 1")
		row.addWidget(head)
		for key, label, tip in TYPES:
			name = QLabel(label)
			theme.tag_font(name, 7.5)
			name.setStyleSheet(f"color: {theme.MUTED};")
			s = guard_wheel(StepSlider(5))
			s.setRange(0, int(TOP * 100))
			s.setSingleStep(5)
			s.setPageStep(25)
			s.setMinimumWidth(46)
			val = Value("")
			val.setFont(theme.mono(8))
			val.setFixedWidth(val.fontMetrics().horizontalAdvance("×0.00") + 4)
			full = f"{tip}: multiplies its dose, whatever the sliders say\nwheel when focused: ±0.05 · double-click the number: back to 1"
			for w in (name, s, val):
				w.setToolTip(full)
			s.valueChanged.connect(lambda v, k=key: self.moved(k, v))
			val.reset.connect(lambda k=key: self.sliders[k].setValue(100))
			row.addWidget(name)
			row.addWidget(s, 1)
			row.addWidget(val)
			self.sliders[key], self.labels[key] = s, val
		self.timer = QTimer(self)
		self.timer.setSingleShot(True)
		self.timer.timeout.connect(lambda: self.changed.emit(self.values()))
		self.set_values(values)

	def values(self):
		return {k: round(round(s.value() / 5) * 5 / 100.0, 2) for k, s in self.sliders.items()}

	def show_value(self, key):
		v = self.values()[key]
		off = abs(v - 1.0) > 1e-6
		self.labels[key].setText(f"×{v:.2f}")
		self.labels[key].setStyleSheet(f"color: {theme.WARN if off else theme.DIM};")

	def moved(self, key, _v):
		self.show_value(key)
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
