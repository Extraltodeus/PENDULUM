from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontMetricsF
from PySide6.QtWidgets import QHBoxLayout, QInputDialog, QLineEdit, QMenu, QWidget

from ui import theme
from ui.widgets import button

TIPS = {"empty": "empty slot: click to open this window\nright-click: rename", "hidden": "hidden: click to show it again, exactly as it was\nright-click: rename", "shown": "shown: click brings it to the front when the main window covers it or when it is minimized,\notherwise hides it with its panels, as they are\nright-click: rename"}


class WindowsBox(QWidget):
	shown = Signal(str, bool)
	added = Signal(str)
	named = Signal(str, str)

	def __init__(self, parent=None):
		super().__init__(parent)
		self.lay = QHBoxLayout(self)
		self.lay.setContentsMargins(0, 0, 0, 0)
		self.lay.setSpacing(6)
		self.buttons = {}
		self.states = {}

	def restyle(self):
		for k in self.buttons:
			self.paint_button(k)

	def button_for(self, key):
		b = self.buttons.get(key)
		if b is None:
			b = self.buttons[key] = button("", "")
			b.setMinimumWidth(40)
			b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
			b.clicked.connect(lambda _c=False, k=key: self.on_click(k))
			b.customContextMenuRequested.connect(lambda pos, k=key: self.on_menu(k, pos))
			self.lay.addWidget(b, 1)
		return b

	def label(self, s):
		return (s["name"] or f"WINDOW {s['number']}").upper()

	def set_state(self, slots):
		for s in slots:
			self.states[s["key"]] = dict(s)
			self.button_for(s["key"])
			self.paint_button(s["key"])

	def paint_button(self, key):
		s, b = self.states.get(key), self.buttons.get(key)
		if s is None or b is None:
			return
		mode = "empty" if not s["exists"] else "hidden" if s["hidden"] else "shown"
		full = ("+ " if mode == "empty" else "") + self.label(s)
		text = QFontMetricsF(b.font()).elidedText(full, Qt.TextElideMode.ElideRight, max(20, b.width() - 30))
		b.setText(text)
		b.setToolTip((full + "\n" if text != full else "") + TIPS[mode])
		b.setProperty("accent", mode == "shown")
		color = theme.ACCENT2 if mode == "shown" else theme.MUTED if mode == "hidden" else theme.DIM
		b.setStyleSheet(f"color: {color};" + (" border-style: dashed;" if mode == "empty" else ""))
		b.style().unpolish(b)
		b.style().polish(b)

	def on_click(self, key):
		s = self.states.get(key) or {}
		if not s.get("exists"):
			self.added.emit(key)
		else:
			self.shown.emit(key, bool(s.get("hidden")))

	def on_menu(self, key, pos):
		s = self.states.get(key) or {}
		m = QMenu(self)
		m.addAction("RENAME…").triggered.connect(lambda _c=False: self.rename(key))
		if s.get("name"):
			m.addAction("DEFAULT NAME").triggered.connect(lambda _c=False: self.named.emit(key, ""))
		m.exec(self.buttons[key].mapToGlobal(pos))

	def rename(self, key):
		s = self.states.get(key) or {}
		text, ok = QInputDialog.getText(self, "Rename window", f"name of window {s.get('number', '')} (empty: default name)", QLineEdit.EchoMode.Normal, s.get("name", ""))
		if ok:
			self.named.emit(key, " ".join(text.split()))

	def resizeEvent(self, e):
		super().resizeEvent(e)
		for k in self.buttons:
			self.paint_button(k)
