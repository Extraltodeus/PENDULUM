import re

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QImage, QPainter, QPen, QPolygonF, QTextBlockFormat, QTextCharFormat, QTextCursor, QTextDocument, QTextFrameFormat, QTextImageFormat, QTextLength, QTextOption, QTextTableFormat
from PySide6.QtWidgets import QTextEdit, QToolButton, QVBoxLayout, QWidget

from ui import eva, evahud, theme

HINT = "hover a lever, a concept or a band edge of the iris, or pin one: its card shows here"
NARROW = 320
TINY = 200
GAUGE_H = 16
NUMBER = re.compile(r"[+\-−]?\d+(?:\.\d+)?%?")


class CardText(QTextEdit):
	def minimumSizeHint(self):
		return QSize(40, 26)


class CardBox(QWidget):
	closed = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.card = None
		self.live = False
		self.drawn_w = -1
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
		if self.width() != self.drawn_w:
			self.draw()

	def draw(self):
		self.drawn_w = self.width()
		card = self.card
		pinned = bool(card) and self.live and card["pinned"]
		self.b_close.setVisible(pinned)
		title = card["title"] if card else ""
		same = bool(card) and title == self.title
		self.title = title
		bar = self.view.verticalScrollBar()
		at = bar.value() if same else 0
		self.fill(card or {"rows": [("", HINT, theme.MUTED)]}, theme.ACCENT if pinned else theme.COOL2 if self.live else theme.MUTED)
		bar.setValue(at)

	def entries(self, card, pairs):
		rows = list(card["rows"])
		out = []
		poles = card.get("poles")
		if poles:
			rows = rows[1:]
			out.append(("poles", "", (f"– {poles[0]}", theme.COOL), (f"+ {poles[1]}", theme.ACCENT)))
		by_key = {k: (v, c) for k, v, c in rows if k}
		done = set()
		for k, v, c in rows:
			base = k[:-2] if k.endswith((" +", " −")) else ""
			if not base or not pairs:
				out.append(("one", k, (v, c), None))
				continue
			if base in done:
				continue
			done.add(base)
			out.append(("pair", base, by_key.get(base + " −", ("", c)), by_key.get(base + " +", ("", c))))
		return out

	def fill(self, card, title_color):
		kf, vf, tf = evahud.card_fonts()[:3]
		key_color = evahud.dim_accent(0.78).name() if eva.on() else theme.MUTED
		doc = self.view.document()
		doc.clear()
		cur = QTextCursor(doc)
		if self.title:
			cur.insertText(self.title, self.look(tf, title_color))
		pairs = self.drawn_w >= TINY
		entries = self.entries(card, pairs)
		scales = card.get("scales") or {}
		side = self.drawn_w >= NARROW and any(k for _kind, k, _a, _b in entries)
		room = int(max(eva.text_w(kf, k) for _kind, k, _a, _b in entries)) + 16 if side else 0
		half = max(24, (self.drawn_w - self.view.verticalScrollBar().sizeHint().width() - room - 12) // 2)
		lines = []
		for kind, k, a, b in entries:
			if kind == "poles" and not pairs:
				lines += [("one", "", a, None), ("one", "", b, None)]
				continue
			if k and not side:
				lines.append(("key", k, None, None))
			lines.append((kind, k, a, b))
		f = QTextTableFormat()
		f.setBorder(0)
		f.setBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_None)
		f.setCellSpacing(0)
		f.setCellPadding(2)
		f.setColumnWidthConstraints([QTextLength(QTextLength.Type.FixedLength, w) for w in ([room] if side else []) + [half, half]])
		at = int(side)
		table = cur.insertTable(len(lines), at + 2, f)
		for i, (kind, k, a, b) in enumerate(lines):
			if side and k:
				table.cellAt(i, 0).firstCursorPosition().insertText(k, self.look(kf, key_color))
			if kind in ("poles", "pair"):
				self.pole(table, i, at, a, vf, kind, theme.COOL)
				self.pole(table, i, at + 1, b, vf, kind, theme.ACCENT)
				continue
			table.mergeCells(i, at, 1, 2)
			c = table.cellAt(i, at).firstCursorPosition()
			if kind == "key":
				c.insertText(k, self.look(kf, key_color))
				continue
			scale = scales.get(k)
			self.value(c, a[0], self.readable(a[1]), vf, scale)
			if scale:
				c.insertBlock()
				self.gauge(c, i, 2 * half - 8, scale, kf)

	def pole(self, table, i, column, item, font, kind, tint):
		cell = table.cellAt(i, column)
		if kind == "pair":
			f = cell.format()
			f.setBackground(theme.qc(tint, 34 if eva.on() else 16))
			cell.setFormat(f)
		c = cell.firstCursorPosition()
		if kind == "poles" and tint == theme.ACCENT:
			b = QTextBlockFormat()
			b.setAlignment(Qt.AlignmentFlag.AlignRight)
			c.setBlockFormat(b)
		c.insertText(item[0] or "—", self.look(font, self.readable(item[1]), kind == "poles"))

	def value(self, c, text, color, font, scale):
		m = NUMBER.match(text) if scale else None
		if m is None:
			c.insertText(text, self.look(font, color))
			return
		c.insertText(m.group(), self.look(font, color, True))
		c.insertText(text[m.end():], self.look(font, theme.MUTED if color in (theme.TEXT, theme.ACCENT2) else color))

	def gauge(self, c, i, width, scale, font):
		dpr = self.devicePixelRatioF()
		img = QImage(int(width * dpr), int(GAUGE_H * dpr), QImage.Format.Format_ARGB32_Premultiplied)
		img.setDevicePixelRatio(dpr)
		img.fill(Qt.GlobalColor.transparent)
		p = QPainter(img)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		self.paint_gauge(p, width, scale, font)
		p.end()
		name = f"gauge{i}"
		c.document().addResource(QTextDocument.ResourceType.ImageResource.value, QUrl(name), img)
		f = QTextImageFormat()
		f.setName(name)
		f.setWidth(width)
		f.setHeight(GAUGE_H)
		c.insertImage(f)

	def paint_gauge(self, p, width, scale, font):
		span = scale["span"]
		left, right = f"-{span:g}", f"+{span:g}"
		end = max(eva.text_w(font, left), eva.text_w(font, right)) + 8
		x0, x1, y = end, width - end, GAUGE_H / 2
		mid, reach = (x0 + x1) / 2, (x1 - x0) / 2
		at = lambda v: mid + max(-1.0, min(1.0, v / span)) * reach
		p.setFont(font)
		p.setPen(theme.qc(self.readable(theme.DIM)))
		p.drawText(QRectF(0, 0, end, GAUGE_H), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, left)
		p.drawText(QRectF(x1, 0, end, GAUGE_H), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, right)
		nerv = eva.on()
		p.setPen(QPen(theme.qc(theme.LINE2), 1))
		p.drawLine(QPointF(x0, y), QPointF(x1, y))
		for x in (x0, x1):
			p.drawLine(QPointF(x, y - 2), QPointF(x, y + 2))
		p.setPen(QPen(theme.qc(theme.MUTED), 1))
		p.drawLine(QPointF(mid, y - 4), QPointF(mid, y + 4))
		v = scale["value"]
		color = theme.signed_color(v)
		bar = 4.0 if nerv else 2.0
		p.fillRect(QRectF(min(mid, at(v)), y - bar / 2, abs(at(v) - mid), bar), color)
		ref, goal, mark = scale.get("ref"), scale.get("goal"), scale.get("mark")
		if ref is not None:
			p.setPen(QPen(theme.qc(theme.MUTED), 1.2))
			p.setBrush(theme.qc(theme.PANEL))
			p.drawEllipse(QPointF(at(ref), y), 3.0, 3.0)
		if goal is not None:
			p.setPen(QPen(theme.qc(theme.CYAN), 1.6))
			p.drawLine(QPointF(at(goal), y - 6), QPointF(at(goal), y + 6))
		m = v if mark is None else mark
		x, color = at(m), theme.qc(theme.MUTED) if abs(m) < 1e-3 else theme.signed_color(m)
		p.setPen(Qt.PenStyle.NoPen)
		p.setBrush(color)
		if abs(m) > span + 1e-6:
			d = 5.0 if m > 0 else -5.0
			p.drawPolygon(QPolygonF([QPointF(x + d, y), QPointF(x - d, y - 5), QPointF(x - d, y + 5)]))
		elif nerv:
			p.drawRect(QRectF(x - 2, y - 5, 4, 10))
		else:
			p.drawEllipse(QPointF(x, y), 3.5, 3.5)

	def readable(self, color):
		return theme.mix(theme.DIM, theme.MUTED, 0.6).name() if color == theme.DIM else color

	def look(self, font, color, bold=False):
		f = QTextCharFormat()
		f.setFont(font)
		if bold:
			f.setFontWeight(700)
		f.setForeground(theme.qc(color))
		return f
