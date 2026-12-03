import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFontMetricsF, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QLineEdit, QMenu, QScrollArea, QToolTip, QVBoxLayout, QWidget

from ui import theme
from ui.widgets import SegSwitch, guard_wheel, hscroll

ROW = 18
HEAD = 16
CARD_H = 150
P_FLOOR = 1e-6
MODES = (("profile", "PROFILE", "what your settings make the model inclined to say, read on the last profile (or measure), compared with neutral text"), ("live", "LIVE", "what the lens reads in the workspace band while the model writes, token after token"))
SIDES = (("pushed", "PUSHED", "words the model says more than on neutral text", "PUSHED"), ("held", "HELD BACK", "words the model says less than on neutral text", "HELD"))


def shown(s):
	t = " ".join((s or "").replace("\n", "↵").split())
	return t or "␠"


def pct(p):
	if p is None:
		return "—"
	v = p * 100
	return f"{v:.0f}%" if v >= 10 else f"{v:.1f}%" if v >= 0.1 else f"{v:.2f}%" if v >= 0.01 else "<0.01%"


def ratio(lift):
	if lift is None:
		return "—"
	r = math.exp(max(-30.0, min(30.0, lift)))
	if r >= 1:
		return f"×{r:.0f}" if r >= 10 else f"×{r:.1f}"
	d = 1 / max(r, 1e-12)
	return f"÷{d:.0f}" if d >= 10 else f"÷{d:.1f}"


def word_of(row):
	return shown(row.get("str")).lower()




class Columns:
	def __init__(self, width, mode):
		self.mark = (4, 22)
		x = 28
		tok = max(80, min(190, int(width * 0.32)))
		self.tok = (x, tok)
		x += tok + 6
		self.p = (x, 50)
		x += 56
		self.x = (x, 58)
		x += 64
		lever = 104 if width >= 300 else 0
		graph = width - x - lever - 12 if width >= 340 else 0
		self.graph = (x, graph) if graph >= 40 else None
		x += (graph + 8) if self.graph else 0
		self.lever = (x, lever) if lever else None


class TokenList(QWidget):
	picked = Signal(object)
	searched = Signal(str)

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setMouseTracking(True)
		self.rows = []
		self.mode = "profile"
		self.side = "pushed"
		self.names = {}
		self.followed = ""
		self.hover = -1
		self.empty = ""
		self.top = math.log(10.0)
		self.cut = {}
		self.layers = []
		self.band = None

	def set_rows(self, rows, mode, side, empty=""):
		self.rows, self.mode, self.side, self.empty = list(rows), mode, side, empty
		self.top = max([abs(r.get("lift") or 0.0) for r in self.rows] + [math.log(10.0)])
		self.hover = min(self.hover, len(self.rows) - 1)
		self.cut = {}
		self.setMinimumHeight(self.sizeHint().height())
		self.update()

	def sizeHint(self):
		return QSize(240, max(ROW * 2, len(self.rows) * ROW + 4))

	def minimumSizeHint(self):
		return QSize(120, ROW * 2)

	def lever_text(self, row):
		tid, tv = row.get("tid"), float(row.get("tv") or 0.0)
		if not tid or abs(tv) < 0.005:
			return "—", theme.DIM
		name = (self.names.get(tid) or tid).upper()
		return f"{name} {'+' if tv > 0 else '−'}", theme.signed_color(tv)

	def paintEvent(self, e):
		p = QPainter(self)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		w = self.width()
		if not self.rows:
			p.setFont(theme.mono(8))
			p.setPen(theme.qc(theme.MUTED))
			p.drawText(QRectF(8, 0, w - 16, ROW * 2), Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap, self.empty)
			p.end()
			return
		c = Columns(w, self.mode)
		font = theme.mono(8)
		fm = QFontMetricsF(font)
		p.setFont(font)
		for i, row in enumerate(self.rows):
			y = i * ROW
			if y > e.rect().bottom() or y + ROW < e.rect().top():
				continue
			mine = self.followed and word_of(row) == self.followed
			if mine:
				p.fillRect(QRectF(0, y, w, ROW), theme.qc(theme.ACCENT, 40))
				p.setPen(QPen(theme.qc(theme.ACCENT), 1))
				p.drawRect(QRectF(0.5, y + 0.5, w - 1, ROW - 1))
			elif i == self.hover:
				p.fillRect(QRectF(0, y, w, ROW), theme.qc(theme.PANEL2))
			cy = y + ROW / 2 + fm.capHeight() / 2
			p.setPen(theme.qc(theme.ACCENT if mine else theme.DIM))
			p.drawText(QPointF(c.mark[0], cy), "◆" if mine else "≈" if row.get("near") else str(i + 1))
			word = shown(row.get("str"))
			en = row.get("en") or ""
			extra = f" · {en}" if en and en.lower() != word.lower() else ""
			room = c.tok[1]
			t1 = fm.elidedText(word, Qt.TextElideMode.ElideRight, room)
			p.setPen(theme.qc(theme.MUTED if row.get("near") else theme.TEXT))
			p.drawText(QPointF(c.tok[0], cy), t1)
			left = room - fm.horizontalAdvance(t1)
			t2 = fm.elidedText(extra, Qt.TextElideMode.ElideRight, left) if extra and left > 24 else ""
			if t2:
				p.setPen(theme.qc(theme.DIM))
				p.drawText(QPointF(c.tok[0] + fm.horizontalAdvance(t1), cy), t2)
			if t1 != word or t2 != extra:
				self.cut[i] = word + extra
			p.setPen(theme.qc(theme.MUTED))
			p.drawText(QPointF(c.p[0], cy), pct(row.get("p")))
			if self.mode == "live":
				p.drawText(QPointF(c.x[0], cy), f"#{i + 1}")
			else:
				lift = row.get("lift")
				p.setPen(theme.signed_color(lift or 0.0))
				p.drawText(QPointF(c.x[0], cy), ratio(lift))
			if c.graph:
				self.graph(p, row, QRectF(c.graph[0], y + 4, c.graph[1], ROW - 8), mine)
			if c.lever:
				text, col = self.lever_text(row)
				p.setPen(col if text != "—" else theme.qc(theme.DIM))
				p.drawText(QPointF(c.lever[0], cy), fm.elidedText(text, Qt.TextElideMode.ElideRight, c.lever[1]))
		p.end()

	def graph(self, p, row, r, mine):
		if self.mode in ("live", "avg"):
			vals = list(row.get("spark") or [])
			layers = self.layers if len(self.layers) == len(vals) else list(range(len(vals)))
			if len(vals) < 2:
				return
			last = max(layers[-1], 1)
			xl = lambda l: r.left() + r.width() * l / last
			if self.band:
				lo, hi = self.band
				p.fillRect(QRectF(xl(lo), r.top() - 2, xl(hi) - xl(lo), r.height() + 4), theme.qc(theme.ACCENT, 22))
			top = max(max(vals), 1e-9)
			p.setPen(QPen(theme.qc(theme.ACCENT if mine else theme.PLUS), 1.3))
			p.drawPolyline(QPolygonF([QPointF(xl(l), r.bottom() - r.height() * v / top) for l, v in zip(layers, vals)]))
			return
		mid = r.center().x()
		p.fillRect(QRectF(r.left(), r.center().y() - 2, r.width(), 4), theme.qc(theme.LINE))
		p.fillRect(QRectF(mid, r.top(), 1, r.height()), theme.qc(theme.LINE2))
		lift = row.get("lift") or 0.0
		v = max(-1.0, min(1.0, lift / self.top))
		half = r.width() / 2
		bar = QRectF(mid, r.center().y() - 2, half * v, 4).normalized()
		p.fillRect(bar, theme.signed_color(lift))

	def row_at(self, pos):
		i = int(pos.y() // ROW)
		return i if 0 <= i < len(self.rows) else -1

	def mouseMoveEvent(self, e):
		i = self.row_at(e.position())
		if i != self.hover:
			self.hover = i
			self.update()
		if i in self.cut:
			QToolTip.showText(e.globalPosition().toPoint(), self.cut[i], self)
		else:
			QToolTip.hideText()

	def leaveEvent(self, e):
		self.hover = -1
		self.update()

	def mousePressEvent(self, e):
		if e.button() != Qt.MouseButton.LeftButton:
			return
		i = self.row_at(e.position())
		if i >= 0:
			self.picked.emit(self.rows[i])

	def contextMenuEvent(self, e):
		i = self.row_at(e.pos())
		if i < 0:
			return
		row = self.rows[i]
		word = shown(row.get("str"))
		m = QMenu(self)
		a = m.addAction(f"SEARCH «{word}»")
		a.setToolTip("put it in the search: the words that contain it come first, then the closest words")
		a.triggered.connect(lambda _c=False, w=word: self.searched.emit(w))
		f = m.addAction(f"FOLLOW «{word}»")
		f.triggered.connect(lambda _c=False, r=row: self.picked.emit(r))
		m.setToolTipsVisible(True)
		m.exec(e.globalPos())


class Header(QWidget):
	def __init__(self, view):
		super().__init__()
		self.view = view
		self.setFixedHeight(HEAD)

	def paintEvent(self, e):
		p = QPainter(self)
		c = Columns(self.view.width(), self.view.mode)
		font = theme.mono(7.5)
		fm = QFontMetricsF(font)
		p.setFont(font)
		p.setPen(theme.qc(theme.DIM))
		y = HEAD / 2 + fm.capHeight() / 2
		mode = self.view.mode
		cols = [(c.tok, "TOKEN"), (c.p, {"live": "BAND P", "avg": "MEAN P"}.get(mode, "P")), (c.x, "RANK" if mode == "live" else "×")]
		if c.graph:
			cols.append((c.graph, {"live": "per layer · last token", "avg": "per layer · mean over the reply"}.get(mode, "held back · vs neutral · pushed")))
		if c.lever:
			cols.append((c.lever, "CLOSEST LEVER"))
		for (x, w), text in cols:
			p.drawText(QPointF(x, y), fm.elidedText(text, Qt.TextElideMode.ElideRight, w))
		p.fillRect(QRectF(0, HEAD - 1, self.width(), 1), theme.qc(theme.LINE))
		p.end()


class FollowCard(QWidget):
	closed = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setMouseTracking(True)
		self.setFixedHeight(CARD_H)
		self.info = None
		self.word = ""
		self.curve = None
		self.band = None
		self.names = {}
		self.hits = 0
		self.close_r = QRectF()
		self.close_hot = False
		self.plot = None
		self.hover_x = None
		self.cut = []

	def lever_name(self, tid):
		return (self.names.get(tid) or tid or "").upper()

	def text_rows(self):
		info = self.info or {}
		rows = []
		now, base, ref = info.get("now"), info.get("base"), info.get("ref")
		if now:
			rank = f"#{now['rank']:,}".replace(",", " ")
			extra = []
			if base:
				extra.append(f"without the levers #{base['rank']:,}".replace(",", " "))
			if ref:
				extra.append(f"neutral text #{ref['rank']:,}".replace(",", " "))
			rows.append(("rank", rank + ("   " + " · ".join(extra) if extra else ""), theme.TEXT))
			rows.append(("probability", f"{pct(now['p'])}" + (f"   neutral text {pct(ref['p'])}" if ref else ""), theme.TEXT))
		elif ref:
			rows.append(("neutral text", f"{pct(ref['p'])} · rank #{ref['rank']}", theme.TEXT))
		cl = info.get("closest") or {}
		if cl.get("tid") and abs(cl.get("tv") or 0.0) >= 0.005:
			rows.append(("closest lever", f"{self.lever_name(cl['tid'])} {'+' if cl['tv'] > 0 else '−'}", theme.signed_color(cl["tv"])))
		lev = info.get("levers") or []
		up = [e for e in lev if e["effect"] > 0]
		down = [e for e in lev if e["effect"] < 0]
		if up:
			rows.append(("pushed by", " · ".join(f"{self.lever_name(e['tid'])} {e['dose']:+.2f}" for e in up), theme.PLUS))
		if down:
			rows.append(("held back by", " · ".join(f"{self.lever_name(e['tid'])} {e['dose']:+.2f}" for e in down), theme.MINUS))
		if info.get("near"):
			rows.append(("close words", " · ".join(info["near"]), theme.MUTED))
		rows.append(("in the dialogue", f"{self.hits}×" if self.hits else "not yet", theme.MUTED))
		return rows

	def paintEvent(self, e):
		p = QPainter(self)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		w, h = self.width(), self.height()
		p.fillRect(QRectF(0, 0, w, h), theme.qc(theme.PANEL2))
		p.fillRect(QRectF(0, 0, w, 1), theme.qc(theme.ACCENT))
		title = theme.mono(8.5, True)
		p.setFont(title)
		fmt = QFontMetricsF(title)
		info = self.info or {}
		en = info.get("en") or ""
		head = "◆ " + shown(info.get("str") or self.word) + (f"  ·  {en}" if en and en.lower() != shown(info.get("str") or self.word).lower() else "")
		self.close_r = QRectF(w - 22, 4, 18, 18)
		p.setPen(theme.qc(theme.TEXT))
		p.drawText(QPointF(8, 18), fmt.elidedText(head, Qt.TextElideMode.ElideRight, w - 40))
		p.setPen(QPen(theme.qc(theme.ACCENT if self.close_hot else theme.MUTED), 1.2))
		c = self.close_r.center()
		p.drawLine(QPointF(c.x() - 4, c.y() - 4), QPointF(c.x() + 4, c.y() + 4))
		p.drawLine(QPointF(c.x() - 4, c.y() + 4), QPointF(c.x() + 4, c.y() - 4))
		split = w >= 420
		chart = QRectF(8, 30, (w - 24) * 0.46, h - 40) if split else None
		text_x = chart.right() + 14 if split else 8
		if chart is not None:
			self.chart(p, chart)
		font = theme.mono(7.5)
		fm = QFontMetricsF(font)
		p.setFont(font)
		key_w = max(fm.horizontalAdvance(k) for k, _v, _c in self.text_rows()) + 10
		y = 34
		self.cut = []
		for k, v, col in self.text_rows():
			if y > h - 6:
				break
			p.setPen(theme.qc(theme.DIM))
			p.drawText(QPointF(text_x, y + fm.capHeight()), k)
			p.setPen(col if not isinstance(col, str) else theme.qc(col))
			room = max(20, w - text_x - key_w - 8)
			t = fm.elidedText(v, Qt.TextElideMode.ElideRight, room)
			p.drawText(QPointF(text_x + key_w, y + fm.capHeight()), t)
			if t != v:
				self.cut.append((QRectF(text_x, y - 2, w - text_x, 15), v))
			y += 15
		p.end()

	def chart(self, p, r):
		font = theme.mono(7)
		fm = QFontMetricsF(font)
		p.setFont(font)
		cap = r.top() + fm.capHeight()
		plot = QRectF(r.left() + 26, r.top() + 12, r.width() - 30, r.height() - 26)
		p.fillRect(plot, theme.qc(theme.BG))
		ylog = lambda v: plot.bottom() - plot.height() * (math.log10(max(v, P_FLOOR)) - math.log10(P_FLOOR)) / -math.log10(P_FLOOR)
		p.setPen(theme.qc(theme.DIM))
		for v, t in ((1.0, "100%"), (1e-2, "1%"), (1e-4, ".01%")):
			yy = ylog(v)
			p.fillRect(QRectF(plot.left(), yy, plot.width(), 1), theme.qc(theme.LINE))
			p.drawText(QPointF(r.left(), yy + fm.capHeight() / 2), t)
		curve = self.curve
		self.plot = None
		if curve and len(curve["layers"]) > 1:
			layers, vals = curve["layers"], curve["p"]
			top = max(layers[-1], 1)
			xl = lambda l: plot.left() + plot.width() * l / top
			self.plot = (QRectF(plot), top)
			if self.band:
				lo, hi = self.band
				p.fillRect(QRectF(xl(lo), plot.top(), xl(hi) - xl(lo), plot.height()), theme.qc(theme.ACCENT, 26))
			p.setPen(QPen(theme.qc(theme.PLUS), 1.6))
			p.drawPolyline(QPolygonF([QPointF(xl(l), ylog(v)) for l, v in zip(layers, vals)]))
			if self.hover_x is not None and plot.left() <= self.hover_x <= plot.right():
				want = (self.hover_x - plot.left()) / max(plot.width(), 1) * top
				k = min(range(len(layers)), key=lambda j: abs(layers[j] - want))
				x, yy = xl(layers[k]), ylog(vals[k])
				p.setPen(QPen(theme.qc(theme.TEXT, 140), 1, Qt.PenStyle.DotLine))
				p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
				p.setPen(Qt.PenStyle.NoPen)
				p.setBrush(theme.qc(theme.TEXT))
				p.drawEllipse(QPointF(x, yy), 2.5, 2.5)
				label = f"L{layers[k]} · {pct(vals[k])}"
				lw = fm.horizontalAdvance(label) + 8
				lx = min(max(plot.left(), x - lw / 2), plot.right() - lw)
				p.fillRect(QRectF(lx, plot.top() + 1, lw, fm.height() + 2), theme.qc(theme.PANEL2, 230))
				p.setPen(theme.qc(theme.TEXT))
				p.drawText(QPointF(lx + 4, plot.top() + 2 + fm.ascent()), label)
			p.setPen(theme.qc(theme.MUTED))
			p.drawText(QPointF(r.left(), cap), fm.elidedText("PER LAYER · mean over the reply" if curve.get("avg") else "PER LAYER · last token written (LIVE)", Qt.TextElideMode.ElideRight, r.width()))
			p.setPen(theme.qc(theme.DIM))
			p.drawText(QPointF(plot.left(), plot.bottom() + 11), "L0")
			end = f"L{layers[-1]}"
			p.drawText(QPointF(plot.right() - fm.horizontalAdvance(end), plot.bottom() + 11), end)
			return
		info = self.info or {}
		bars = [(k, label, col) for k, label, col in (("ref", "neutral", theme.MUTED), ("base", "no levers", theme.TEXT), ("now", "now", theme.PLUS)) if info.get(k)]
		p.setPen(theme.qc(theme.MUTED))
		p.drawText(QPointF(r.left(), cap), fm.elidedText("WORKSPACE BAND · profile (per layer: LIVE)", Qt.TextElideMode.ElideRight, r.width()))
		if not bars:
			return
		step = plot.width() / len(bars)
		for n, (k, label, col) in enumerate(bars):
			x = plot.left() + step * n + step * 0.25
			yy = ylog(info[k]["p"])
			p.fillRect(QRectF(x, yy, step * 0.5, plot.bottom() - yy), theme.qc(col, 200))
			p.setPen(theme.qc(theme.DIM))
			p.drawText(QPointF(x + step * 0.25 - fm.horizontalAdvance(label) / 2, plot.bottom() + 11), label)

	def mouseMoveEvent(self, e):
		hot = self.close_r.contains(e.position())
		if hot != self.close_hot:
			self.close_hot = hot
			self.update()
		pos = e.position()
		over = self.plot is not None and self.plot[0].adjusted(-4, 0, 4, 0).contains(pos)
		x = pos.x() if over else None
		if x != self.hover_x:
			self.hover_x = x
			self.update()
		cut = next((v for r, v in self.cut if r.contains(pos)), None)
		if cut is not None:
			QToolTip.showText(e.globalPosition().toPoint(), cut, self)
		elif hot:
			QToolTip.showText(e.globalPosition().toPoint(), "stop following this word", self)
		else:
			QToolTip.hideText()

	def leaveEvent(self, e):
		self.close_hot = False
		self.hover_x = None
		self.update()

	def mousePressEvent(self, e):
		if e.button() == Qt.MouseButton.LeftButton and self.close_r.contains(e.position()):
			self.closed.emit()


class TokenBox(QWidget):
	asked = Signal(object)
	follow = Signal(object)
	changed = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.mode = "profile"
		self.side = "pushed"
		self.lever = ""
		self.query = ""
		self.names = {}
		self.order = []
		self.profile_rows = []
		self.profile_note = ""
		self.live = {}
		self.live_order = []
		self.steps = 0
		self.done = False
		self.watch_sum = None
		self.watch_n = 0
		self.active = None
		self.watch = None
		self.band = None
		self.stale = True
		lay = QVBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		lay.setSpacing(4)
		bar = QHBoxLayout()
		bar.setContentsMargins(0, 0, 0, 0)
		bar.setSpacing(6)
		self.modes = SegSwitch(MODES)
		self.modes.set_value("profile")
		self.modes.picked.connect(self.set_mode)
		bar.addWidget(self.modes)
		self.sides = SegSwitch(SIDES)
		self.sides.set_value("pushed")
		self.sides.picked.connect(self.set_side)
		bar.addWidget(self.sides)
		self.levers = guard_wheel(QComboBox())
		self.levers.setFont(theme.mono(8))
		self.levers.setMinimumWidth(90)
		self.levers.setToolTip("only the words closest to this lever's axis")
		self.levers.addItem("ALL LEVERS", "")
		self.levers.currentIndexChanged.connect(self.on_lever)
		bar.addWidget(self.levers)
		self.find = hscroll(QLineEdit())
		self.find.setFont(theme.mono(8))
		self.find.setPlaceholderText("find in the whole vocabulary…")
		self.find.setClearButtonEnabled(True)
		self.find.setToolTip("PROFILE: looks in the whole vocabulary, sorted the same way\nLIVE: keeps the rows that match")
		self.find.setMinimumWidth(80)
		self.ask_t = QTimer(self)
		self.ask_t.setSingleShot(True)
		self.ask_t.timeout.connect(self.on_query)
		self.find.textChanged.connect(lambda _t: self.ask_t.start(350))
		bar.addWidget(self.find, 1)
		lay.addLayout(bar)
		self.list = TokenList()
		self.list.picked.connect(self.on_pick)
		self.list.searched.connect(self.find.setText)
		self.head = Header(self.list)
		lay.addWidget(self.head)
		self.scroll = QScrollArea()
		self.scroll.setWidgetResizable(True)
		self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
		self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
		self.scroll.setWidget(self.list)
		lay.addWidget(self.scroll, 1)
		self.card = FollowCard()
		self.card.closed.connect(lambda: self.follow.emit(None))
		self.card.hide()
		lay.addWidget(self.card)
		self.note = QLabel("")
		theme.tag_font(self.note, 7.5)
		self.note.setMinimumWidth(20)
		lay.addWidget(self.note)
		self.paint_t = QTimer(self)
		self.paint_t.setSingleShot(True)
		self.paint_t.timeout.connect(self.show_rows)
		self.restyle()
		self.show_rows()

	def restyle(self):
		self.note.setStyleSheet(f"color: {theme.MUTED};")
		for w in (self.list, self.head, self.card):
			w.update()

	def state(self):
		return {"mode": self.mode, "side": self.side, "lever": self.lever, "follow": self.list.followed}

	def load_state(self, d):
		d = d if isinstance(d, dict) else {}
		self.mode = d.get("mode") if d.get("mode") in ("profile", "live") else "profile"
		self.side = d.get("side") if d.get("side") in ("pushed", "held") else "pushed"
		self.lever = str(d.get("lever") or "")
		self.modes.set_value(self.mode)
		self.sides.set_value(self.side)
		self.sides.setVisible(self.mode == "profile")
		self.show_rows()

	def set_levers(self, names, active=None):
		names = {k: v for k, v in (names or {}).items() if k}
		active = list(names) if active is None else [k for k in names if k in set(active)]
		if names == self.names and active == self.active:
			return
		self.names, self.active = dict(names), active
		self.list.names = self.card.names = self.names
		self.levers.blockSignals(True)
		self.levers.clear()
		self.levers.addItem("ALL LEVERS", "")
		for tid in active:
			self.levers.addItem(self.names[tid].upper(), tid)
		if self.lever and self.lever not in active:
			self.lever = ""
		self.levers.setCurrentIndex(max(0, self.levers.findData(self.lever)))
		self.levers.blockSignals(False)
		self.levers.setToolTip("only the words closest to this lever's axis\n" + self.levers.currentText())
		self.update()

	def set_band(self, band):
		self.band = list(band) if band else None
		self.card.band = self.list.band = self.band
		self.card.update()

	def query_args(self):
		return {"side": self.side, "lever": self.lever, "query": self.query}

	def want_rows(self):
		self.stale = True
		if self.isVisible() and self.mode == "profile":
			self.stale = False
			self.asked.emit(self.query_args())

	def showEvent(self, e):
		super().showEvent(e)
		if self.stale:
			self.want_rows()

	def set_mode(self, mode):
		self.modes.set_value(mode)
		if mode == self.mode:
			return
		self.mode = mode
		self.sides.setVisible(mode == "profile")
		if mode == "profile":
			self.want_rows()
		self.show_rows()
		self.changed.emit()

	def set_side(self, side):
		self.sides.set_value(side)
		if side == self.side:
			return
		self.side = side
		self.want_rows()
		self.changed.emit()

	def on_lever(self, _i):
		self.lever = self.levers.currentData() or ""
		self.levers.setToolTip("only the words closest to this lever's axis\n" + self.levers.currentText())
		self.want_rows()
		self.show_rows()
		self.changed.emit()

	def on_query(self):
		q = self.find.text().strip()
		if q == self.query:
			return
		self.query = q
		self.want_rows()
		self.show_rows()

	def set_rows(self, res):
		res = res or {}
		if (res.get("side"), res.get("lever"), res.get("query")) != (self.side, self.lever, self.query):
			return
		self.profile_rows = list(res.get("items") or [])
		if res.get("why"):
			self.profile_note = res["why"]
		else:
			what = "quick measure" if res.get("quick") else "profile"
			self.profile_note = f"{what} of {res['at']}" if res.get("at") else what
			self.profile_note += " · compared with neutral text" + (" · one row per word, word pieces hidden" if not self.query else "")
			if self.query and not self.profile_rows:
				self.profile_note = f"no word with '{self.query}' (a word the model splits into several tokens cannot be found)"
		self.show_rows()

	def live_start(self):
		self.live, self.live_order, self.steps, self.done = {}, [], 0, False
		self.watch_sum, self.watch_n = None, 0
		self.schedule()

	def add_frame(self, tok):
		if not tok:
			return
		rows = tok.get("band")
		if rows is not None:
			self.steps += 1
			now = set()
			for row in rows:
				k = row["id"]
				now.add(k)
				cur = self.live.get(k)
				if cur is None:
					cur = self.live[k] = {"id": k, "sum": 0.0, "pr": None, "lsum": None}
				cur.update({key: row[key] for key in ("p", "lift", "tid", "tv", "en", "str") if key in row})
				cur["sum"] += row["p"]
				pl = row.get("pl") or []
				cur["pl"] = pl
				cur["lsum"] = list(pl) if cur["lsum"] is None or len(cur["lsum"]) != len(pl) else [a + b for a, b in zip(cur["lsum"], pl)]
				if row.get("lift") is not None:
					cur["pr"] = row["p"] / math.exp(max(-30.0, min(30.0, row["lift"])))
			for k, cur in self.live.items():
				if k not in now:
					cur["p"] = 0.0
					cur["pl"] = []
			self.live_order = [r["id"] for r in rows]
			if tok.get("layers"):
				self.list.layers = list(tok["layers"])
		w = tok.get("watch")
		if w and w.get("p"):
			per = [sum(v) for v in zip(*w["p"])]
			self.watch = {"layers": w["layers"], "p": per}
			self.watch_sum = per if self.watch_sum is None or len(self.watch_sum) != len(per) else [a + b for a, b in zip(self.watch_sum, per)]
			self.watch_n += 1
			self.card.curve = self.watch
			self.card.update()
		if self.mode == "live" and self.isVisible():
			self.schedule()

	def live_done(self):
		if not self.steps:
			return
		self.done = True
		if self.watch_sum and self.watch:
			self.card.curve = {"layers": self.watch["layers"], "p": [v / self.watch_n for v in self.watch_sum], "avg": True}
			self.card.update()
		self.show_rows()

	def schedule(self):
		if not self.paint_t.isActive():
			self.paint_t.start(120)

	def lever_ok(self, row):
		return not self.lever or (row.get("tid") == self.lever and abs(row.get("tv") or 0.0) >= 0.005)

	def query_ok(self, row):
		q = self.query.lower()
		return not q or q in shown(row.get("str")).lower() or q in (row.get("en") or "").lower()

	def show_rows(self):
		if self.mode == "live" and self.done:
			rows = []
			for cur in self.live.values():
				mean = cur["sum"] / self.steps
				lift = math.log((mean + 1e-9) / (cur["pr"] + 1e-9)) if cur.get("pr") else None
				rows.append(dict(cur, p=mean, lift=lift, spark=[v / self.steps for v in cur["lsum"] or []]))
			rows.sort(key=lambda r: -r["p"])
			rows = [r for r in rows if self.lever_ok(r) and self.query_ok(r)]
			seen, out = set(), []
			for r in rows:
				key = word_of(r)
				if key not in seen:
					seen.add(key)
					out.append(r)
			band = f"band L{self.band[0]}–L{self.band[1]}" if self.band else "workspace band"
			note = f"{band} · mean over the whole reply ({self.steps} tokens) · × compared with neutral text"
			self.list.set_rows(out[:200], "avg", self.side, "nothing matches")
		elif self.mode == "live":
			rows = [dict(self.live[k], spark=self.live[k].get("pl") or []) for k in self.live_order if k in self.live]
			rows = [r for r in rows if self.lever_ok(r) and self.query_ok(r)]
			seen, out = set(), []
			for r in rows:
				key = word_of(r)
				if key not in seen:
					seen.add(key)
					out.append(r)
			band = f"band L{self.band[0]}–L{self.band[1]}" if self.band else "workspace band"
			note = f"{band} · token {self.steps} of the reply" if self.steps else f"{band} · waiting for the model to write"
			empty = "the list fills while the model writes a reply" if not self.steps else "nothing matches"
			self.list.set_rows(out, "live", self.side, empty)
		else:
			self.list.set_rows(self.profile_rows, "profile", self.side, self.profile_note or "load a model and run a profile")
			note = self.profile_note
		self.note.setText(QFontMetricsF(self.note.font()).elidedText(note, Qt.TextElideMode.ElideRight, max(40, self.note.width() - 4)))
		self.note.setToolTip(note)
		self.head.update()

	def resizeEvent(self, e):
		super().resizeEvent(e)
		self.sides.setVisible(self.mode == "profile" and self.width() >= 360)
		self.levers.setVisible(self.width() >= 260)
		self.show_rows()

	def on_pick(self, row):
		self.follow.emit({"id": row["id"], "str": row.get("str") or ""})

	def set_follow(self, word, info=None):
		self.list.followed = (word or "").strip().lower()
		if not word:
			self.card.info, self.card.word, self.card.curve, self.watch = None, "", None, None
			self.card.hide()
		else:
			self.card.word = word
			if info is not None:
				self.card.info = info
			self.card.show()
		self.list.update()
		self.card.update()
		self.changed.emit()

	def set_hits(self, n):
		self.card.hits = int(n)
		self.card.update()
