import html
import math
import re

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QFont, QFontMetricsF, QImage, QPainter, QPen, QPolygonF, QTextBlockFormat, QTextCharFormat, QTextCursor, QTextDocument, QTextFrameFormat, QTextImageFormat, QTextLength, QTextOption, QTextTableFormat
from PySide6.QtWidgets import QTextEdit, QToolButton, QVBoxLayout, QWidget

from ui import cardtext as CT
from ui import eva, evahud, theme
from ui.layerchart import LayerChart

HINT = "hover a lever, a concept or a band edge of the iris, or pin one: its card shows here"
NARROW = 320
PAD = 2
KEYS = ("measured with", "model concepts", "closest axis")
GAUGE_H = 16
NUMBER = re.compile(r"[+\-−]?\d+(?:\.\d+)?%?")


class CardText(QTextEdit):
	def minimumSizeHint(self):
		return QSize(40, 26)


class CardBox(QWidget):
	closed = Signal()
	token_closed = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.card = None
		self.live = False
		self.drawn_w = -1
		self.gauges = 0
		self.title = ""
		root = QVBoxLayout(self)
		root.setContentsMargins(0, 0, 0, 0)
		self.b_close = QToolButton()
		self.b_close.setText("×")
		self.b_close.setToolTip("release the pinned card")
		self.b_close.setCursor(Qt.CursorShape.PointingHandCursor)
		self.b_close.setFixedSize(20, 20)
		self.b_close.clicked.connect(self.on_close)
		self.token = None
		self.showing_token = False
		self.view = CardText()
		self.view.setReadOnly(True)
		self.view.setUndoRedoEnabled(False)
		self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
		self.view.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
		self.view.document().setDocumentMargin(0)
		root.addWidget(self.view, 1)
		self.chart = LayerChart()
		self.chart.hide()
		root.addWidget(self.chart)
		root.addStretch(0)
		self.root = root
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

	def set_token(self, card):
		if card == self.token:
			return
		bare = lambda c: {k: v for k, v in c.items() if k != "chart"} if c else c
		chart_only = card is not None and self.token is not None and bare(card) == bare(self.token)
		self.token = card
		if chart_only:
			if self.showing_token:
				self.chart.set_data(card.get("chart"))
			return
		self.draw()

	def on_close(self):
		if self.showing_token:
			self.token_closed.emit()
		else:
			self.closed.emit()

	def resizeEvent(self, e):
		super().resizeEvent(e)
		if self.width() != self.drawn_w:
			self.draw()

	def draw(self):
		self.drawn_w = self.width()
		card = self.card
		pinned = bool(card) and self.live and card["pinned"]
		self.showing_token = self.token is not None and not (self.live and card and not card["pinned"])
		if self.showing_token:
			card, pinned = dict(self.token, pinned=True), True
		self.chart.setVisible(self.showing_token)
		self.chart.set_data(card.get("chart") if self.showing_token else None)
		self.b_close.setToolTip("stop following this word" if self.showing_token else "release the pinned card")
		self.b_close.setVisible(pinned)
		title = card["title"] if card else ""
		same = bool(card) and title == self.title
		self.title = title
		bar = self.view.verticalScrollBar()
		at = bar.value() if same else 0
		self.fill(card or {"rows": [("", HINT, theme.MUTED)]}, theme.ACCENT if pinned else theme.COOL2 if self.live else theme.MUTED)
		bar.setValue(at)
		fit = self.showing_token and self.view.document().size().height() + 8 < self.height() - self.chart.height()
		self.view.setMaximumHeight(int(self.view.document().size().height()) + 8 if fit else 16777215)
		self.root.setStretch(0, 0 if fit else 1)
		self.root.setStretch(2, 1 if fit else 0)

	def room(self, font):
		return int(max(eva.text_w(font, k) for k in KEYS)) + 16

	def fill(self, card, title_color):
		self.gauges = 0
		kf, vf, tf = evahud.card_fonts()[:3]
		wide = self.drawn_w - self.view.verticalScrollBar().sizeHint().width() - 12
		side = self.drawn_w >= NARROW
		room = self.room(kf) if side else 0
		half = max(24, (wide - room) // 2)
		self.view.document().clear()
		cur = QTextCursor(self.view.document())
		if self.title:
			self.line(cur, self.title, tf, title_color, wide)
		rows = list(card["rows"])
		poles, slots, words = card.get("poles"), card.get("slots") or (), card.get("words") or []
		if poles:
			rows = rows[1:]
		pairs = {f"{name} {sign}" for name, _m, _p in words for sign in "+−"}
		by_key = {k: (v, c) for k, v, c in rows if k}
		out = [("poles", "", (poles, card.get("typed") or poles))] if poles else []
		out += [("slot", k, (by_key.get(k, ("—", theme.MUTED)), k in (card.get("gauges") or ()))) for k in slots]
		out += [("words", name, (minus, plus)) for name, minus, plus in words]
		out += [("text", k, (v, c)) for k, v, c in rows if k not in slots and k not in pairs]
		lines = []
		for kind, k, data in out:
			if not side and (k or kind in ("slot", "words")):
				lines.append(("key", k, None))
			lines.append((kind, k, data))
		f = QTextTableFormat()
		f.setBorder(0)
		f.setBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_None)
		f.setCellSpacing(0)
		f.setCellPadding(PAD)
		f.setColumnWidthConstraints([QTextLength(QTextLength.Type.FixedLength, w) for w in ([room] if side else []) + [half, half]])
		at = int(side)
		table = cur.insertTable(len(lines), at + 2, f)
		scales = card.get("scales") or {}
		key_color = evahud.dim_accent(0.78).name() if eva.on() else theme.MUTED
		for i, (kind, k, data) in enumerate(lines):
			if side and k:
				self.line(table.cellAt(i, 0).firstCursorPosition(), k, kf, key_color, room - 2 * PAD)
			if kind in ("poles", "words"):
				for n, tint in enumerate((theme.MINUS, theme.PLUS)):
					cell = table.cellAt(i, at + n)
					if kind == "poles":
						self.pole(cell, data[0][n], data[1][n], n, vf, tint, half)
					else:
						self.words(cell, data[n], (theme.MINUS2, theme.PLUS2)[n], vf, tint, half)
				continue
			table.mergeCells(i, at, 1, 2)
			c = table.cellAt(i, at).firstCursorPosition()
			if kind == "key":
				self.line(c, k, kf, key_color, 2 * half - 2 * PAD)
			elif kind == "text":
				c.insertText(data[0], self.look(vf, self.readable(data[1])))
			else:
				(text, color), gauge = data
				self.value(c, text, self.readable(color), vf, scales.get(k), 2 * half - 2 * PAD)
				if gauge:
					c.insertBlock(QTextBlockFormat())
					self.gauge(c, 2 * half - 8, scales.get(k) or {"span": None}, kf)

	def flat(self, font, right=False):
		b = QTextBlockFormat()
		b.setNonBreakableLines(True)
		b.setLineHeight(math.ceil(eva.metrics(font).height()) + 1, QTextBlockFormat.LineHeightTypes.FixedHeight.value)
		if right:
			b.setAlignment(Qt.AlignmentFlag.AlignRight)
		return b

	def short(self, font, text, width, bold=False):
		if bold:
			font = QFont(font)
			font.setWeight(QFont.Weight.Bold)
		return QFontMetricsF(font).elidedText(text, Qt.TextElideMode.ElideRight, max(8.0, width - 2))

	def line(self, c, text, font, color, width, bold=False, tip="", right=False):
		shown = self.short(font, text, width, bold)
		c.setBlockFormat(self.flat(font, right))
		c.insertText(shown, self.look(font, color, bold, tip or (text if shown != text else "")))

	def pole(self, cell, name, typed, n, font, color, half):
		sign = "–+"[n]
		full, room = f"{sign} {name}", half - 2 * PAD
		shown = full if typed == name or self.short(font, full, room, True) == full else f"{sign} {name.split(', ')[0]}"
		tip = "\n".join(dict.fromkeys((full, f"{sign} {typed}")))
		self.line(cell.firstCursorPosition(), shown, font, color, room, True, tip if typed != name else "", bool(n))

	def words(self, cell, items, color, font, tint, half):
		f = cell.format()
		f.setBackground(theme.qc(tint, 34 if eva.on() else 16))
		cell.setFormat(f)
		c = cell.firstCursorPosition()
		more = items[CT.LINES - 1:] if len(items) > CT.LINES else []
		shown = list(items[:CT.LINES - 1] if more else items) or [("—", "—")]
		for n in range(CT.LINES):
			if n:
				c.insertBlock()
			if more and n == CT.LINES - 1:
				self.line(c, f"+{len(more)}", font, theme.MUTED, half - 2 * PAD, tip="\n".join(w if w == raw else f"{w}   ({raw})" for w, raw in more))
			elif n < len(shown):
				word, raw = shown[n]
				self.line(c, word, font, color, half - 2 * PAD, tip=f"{word}   ({raw})" if raw != word else "")
			else:
				self.line(c, " ", font, color, half)

	def value(self, c, text, color, font, scale, width):
		shown = self.short(font, text, width - 6)
		tip = text if shown != text else ""
		c.setBlockFormat(self.flat(font))
		m = NUMBER.match(shown) if scale else None
		if m is None:
			c.insertText(shown, self.look(font, color, False, tip))
			return
		c.insertText(m.group(), self.look(font, color, True, tip))
		c.insertText(shown[m.end():], self.look(font, theme.MUTED if color in (theme.TEXT, theme.ACCENT2) else color, False, tip))

	def gauge(self, c, width, scale, font):
		dpr = self.devicePixelRatioF()
		img = QImage(int(width * dpr), int(GAUGE_H * dpr), QImage.Format.Format_ARGB32_Premultiplied)
		img.setDevicePixelRatio(dpr)
		img.fill(Qt.GlobalColor.transparent)
		p = QPainter(img)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		self.paint_gauge(p, width, scale, font)
		p.end()
		self.gauges += 1
		name = f"gauge{self.gauges}"
		c.document().addResource(QTextDocument.ResourceType.ImageResource.value, QUrl(name), img)
		f = QTextImageFormat()
		f.setName(name)
		f.setWidth(width)
		f.setHeight(GAUGE_H)
		c.insertImage(f)

	def paint_gauge(self, p, width, scale, font):
		span = scale["span"]
		left, right = (f"-{span:g}", f"+{span:g}") if span else ("", "")
		end = eva.text_w(font, "+1.5") + 8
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
		if not span:
			return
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

	def look(self, font, color, bold=False, tip=""):
		f = QTextCharFormat()
		f.setFont(font)
		if tip:
			f.setToolTip(html.escape(tip).replace("\n", "<br>"))
		if bold:
			f.setFontWeight(700)
		f.setForeground(theme.qc(color))
		return f
