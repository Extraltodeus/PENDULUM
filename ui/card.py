from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QTextCharFormat, QTextCursor, QTextFrameFormat, QTextLength, QTextOption, QTextTableFormat
from PySide6.QtWidgets import QTextEdit, QToolButton, QVBoxLayout, QWidget

from ui import eva, evahud, theme

HINT = "hover a lever, a concept or a band edge of the iris, or pin one: its card shows here"
NARROW = 320


class CardText(QTextEdit):
	def minimumSizeHint(self):
		return QSize(40, 26)


class CardBox(QWidget):
	closed = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.card = None
		self.live = False
		self.narrow = None
		self.title = ""
		root = QVBoxLayout(self)
		root.setContentsMargins(0, 0, 0, 0)
		self.b_close = QToolButton()
		self.b_close.setText("×")
		self.b_close.setToolTip("release the pinned card")
		self.b_close.setCursor(Qt.CursorShape.PointingHandCursor)
		self.b_close.setFixedSize(20, 20)
		self.b_close.clicked.connect(self.closed)
		self.view = CardText()
		self.view.setReadOnly(True)
		self.view.setUndoRedoEnabled(False)
		self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
		self.view.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
		self.view.document().setDocumentMargin(0)
		root.addWidget(self.view, 1)
		self.restyle()

	def restyle(self):
		self.view.setStyleSheet("QTextEdit, QTextEdit:focus { background: transparent; border: none; padding: 0; }")
		self.b_close.setStyleSheet(f"QToolButton {{ background: transparent; border: 1px solid {theme.LINE2}; color: {theme.MUTED}; padding: 0; }} QToolButton:hover {{ color: {theme.ACCENT2}; border-color: {theme.ACCENT}; }}")
		self.draw()

	def set_card(self, card, keep=True):
		live = card is not None
		if not live and keep:
			card = self.card
		if card == self.card and live == self.live:
			return
		self.card, self.live = card, live
		self.draw()

	def resizeEvent(self, e):
		super().resizeEvent(e)
		if (self.width() < NARROW) != self.narrow:
			self.draw()

	def draw(self):
		self.narrow = self.width() < NARROW
		card = self.card
		pinned = bool(card) and self.live and card["pinned"]
		self.b_close.setVisible(pinned)
		title = card["title"] if card else ""
		same = bool(card) and title == self.title
		self.title = title
		bar = self.view.verticalScrollBar()
		at = bar.value() if same else 0
		self.fill(card["rows"] if card else [("", HINT, theme.MUTED)], theme.ACCENT if pinned else theme.COOL2 if self.live else theme.MUTED)
		bar.setValue(at)

	def fill(self, rows, title_color):
		kf, vf, tf = evahud.card_fonts()[:3]
		key_color = evahud.dim_accent(0.78).name() if eva.on() else theme.MUTED
		doc = self.view.document()
		doc.clear()
		cur = QTextCursor(doc)
		if self.title:
			cur.insertText(self.title, self.look(tf, title_color))
		keys = not self.narrow and any(k for k, _v, _c in rows)
		if not keys:
			first = not self.title
			for k, v, c in rows:
				for text, font, color in ((k, kf, key_color), (v, vf, self.readable(c))):
					if not text:
						continue
					if not first:
						cur.insertBlock()
					first = False
					cur.insertText(text, self.look(font, color))
			return
		f = QTextTableFormat()
		f.setBorder(0)
		f.setBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_None)
		f.setCellSpacing(0)
		f.setCellPadding(1)
		f.setWidth(QTextLength(QTextLength.Type.PercentageLength, 100))
		room = max(eva.text_w(kf, k) for k, _v, _c in rows) + 16
		f.setColumnWidthConstraints([QTextLength(QTextLength.Type.FixedLength, room), QTextLength(QTextLength.Type.VariableLength, 0)])
		table = cur.insertTable(len(rows), 2, f)
		for i, (k, v, c) in enumerate(rows):
			table.cellAt(i, 0).firstCursorPosition().insertText(k, self.look(kf, key_color))
			table.cellAt(i, 1).firstCursorPosition().insertText(v, self.look(vf, self.readable(c)))

	def readable(self, color):
		return theme.mix(theme.DIM, theme.MUTED, 0.6).name() if color == theme.DIM else color

	def look(self, font, color):
		f = QTextCharFormat()
		f.setFont(font)
		f.setForeground(theme.qc(color))
		return f
