import html

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSplitter, QTextBrowser, QToolTip, QVBoxLayout, QWidget

from ui import eva, theme
from ui.widgets import EvaDialog, button

MODES = (
	("sum", "SUM", "the levers' vectors are simply added: what they share is pushed once per lever\nseveral levers pushing together can derail the model"),
	("decoupled", "DECOUPLED", "each lever is corrected so that its dose moves its own direction and not the others': what they share is counted once\nseveral levers still add up: twelve at full push about as hard as twelve separate ones"),
	("capped", "CAPPED", "decoupled, and at every layer the whole never pushes harder than its strongest lever does alone\nadding levers shares the push instead of piling it up: each one weighs less the more of them push together\n(the sliders then set proportions, the strongest one sets the overall strength)"),
)
LABELS = {k: label for k, label, _t in MODES}
SIDE = 96
TOP = 86


class MixMatrix(QWidget):
	picked = Signal(int)

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setMouseTracking(True)
		self.setMinimumSize(260, 240)
		self.names = []
		self.before = []
		self.after = []
		self.kept = []
		self.hover = None

	def set_data(self, rep):
		rows = rep.get("rows") or []
		self.names = [r["name"] for r in rows]
		self.kept = [r["kept"] for r in rows]
		self.before = rep.get("before") or []
		self.after = rep.get("after") or []
		self.hover = None
		self.update()

	def cell(self):
		n = max(1, len(self.names))
		return max(8.0, min(84.0, (self.width() - SIDE - 4) / n, (self.height() - TOP - 4) / n))

	def at(self, pos):
		c = self.cell()
		i, j = int((pos.y() - TOP) // c), int((pos.x() - SIDE) // c)
		n = len(self.names)
		return (i, j) if pos.x() >= SIDE and pos.y() >= TOP and 0 <= i < n and 0 <= j < n else None

	def value(self, i, j):
		if i == j:
			return self.kept[i]
		return self.before[i][j] if j > i else self.after[i][j]

	def paintEvent(self, e):
		p = QPainter(self)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		n = len(self.names)
		if not n:
			p.setFont(theme.mono(8))
			p.setPen(theme.qc(theme.DIM))
			p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, "no lever built on this model yet")
			p.end()
			return
		c = self.cell()
		font = theme.mono(7.5)
		small = theme.mono(max(5.5, min(7.5, c / 4.2)))
		p.setFont(font)
		for i, name in enumerate(self.names):
			hot = self.hover is not None and i in self.hover
			p.setPen(theme.qc(theme.TEXT if hot else theme.MUTED))
			p.drawText(QRectF(0, TOP + i * c, SIDE - 6, c), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, eva.elide(font, name, SIDE - 8))
			p.save()
			p.translate(SIDE + i * c + c / 2 + 4, TOP - 5)
			p.rotate(-55)
			p.drawText(QRectF(0, -8, TOP * 1.15, 16), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, eva.elide(font, name, TOP * 1.1))
			p.restore()
		for i in range(n):
			for j in range(n):
				v = self.value(i, j)
				r = QRectF(SIDE + j * c, TOP + i * c, c - 1, c - 1)
				if i == j:
					p.fillRect(r, theme.mix(theme.PANEL2, theme.TEXT, 0.08 + 0.5 * max(0.0, min(1.0, v))))
				else:
					p.fillRect(r, theme.mix(theme.PANEL2, theme.ACCENT if v >= 0 else theme.COOL, min(1.0, abs(v) * 1.6)))
				if c >= 26:
					p.setFont(small)
					p.setPen(theme.qc("#000000" if (i == j and v > 0.75) or (i != j and abs(v) > 0.45 and theme.luma(theme.ACCENT if v >= 0 else theme.COOL) > 0.4) else theme.TEXT, 235 if abs(v) >= 0.05 or i == j else 90))
					p.drawText(r, Qt.AlignmentFlag.AlignCenter, f"{v * 100:.0f}" if i == j else f"{v:+.2f}"[:5])
		if self.hover is not None:
			i, j = self.hover
			p.setPen(QPen(theme.qc(theme.TEXT), 1))
			p.drawRect(QRectF(SIDE + j * c, TOP + i * c, c - 1, c - 1))
		p.setFont(font)
		p.setPen(theme.qc(theme.DIM))
		p.drawText(QRectF(0, 2, SIDE - 4, TOP - 8), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, "above the diagonal:\nas they are\nbelow: after\ndecoupling")
		p.end()

	def mouseMoveEvent(self, e):
		hit = self.at(e.position())
		if hit != self.hover:
			self.hover = hit
			self.update()
		if hit is None:
			QToolTip.hideText()
			return
		i, j = hit
		a, b = self.names[i], self.names[j]
		if i == j:
			text = f"{a}: {self.kept[i]:.0%} of its direction is left once what it shares with the others is removed\n(100% = it shares nothing with them)"
		else:
			lo, hi = min(i, j), max(i, j)
			text = f"{a} × {b}\nas they are: overlap {self.before[lo][hi]:+.2f} (cosine of their directions, +1 = the same direction)\nafter decoupling: {self.after[hi][lo]:+.2f} of {self.names[hi]}'s push still lands on {self.names[lo]} · {self.after[lo][hi]:+.2f} the other way"
		QToolTip.showText(e.globalPosition().toPoint(), text, self)

	def mousePressEvent(self, e):
		hit = self.at(e.position())
		if hit is not None:
			self.picked.emit(hit[0])

	def leaveEvent(self, e):
		self.hover = None
		self.update()


class MixDialog(EvaDialog):
	refresh = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setWindowTitle("What the levers share")
		self.resize(1080, 720)
		self.setMinimumSize(620, 420)
		lay = QVBoxLayout(self)
		lay.setSpacing(6)
		lay.addWidget(self.frameless("WHAT THE LEVERS SHARE", "", "how much the levers overlap, and what is left of each one once the shared part is removed (DECOUPLED and CAPPED mixing)"))
		self.head = QLabel("")
		self.head.setWordWrap(True)
		theme.tag_font(self.head, 8)
		lay.addWidget(self.head)
		split = QSplitter(Qt.Orientation.Horizontal)
		split.setChildrenCollapsible(False)
		self.matrix = MixMatrix()
		split.addWidget(self.matrix)
		self.view = QTextBrowser()
		self.view.setFont(theme.mono(8.5))
		self.view.setOpenLinks(False)
		split.addWidget(self.view)
		split.setStretchFactor(0, 5)
		split.setStretchFactor(1, 6)
		split.setSizes([470, 580])
		lay.addWidget(split, 1)
		row = QHBoxLayout()
		self.note = QLabel("")
		self.note.setWordWrap(True)
		theme.tag_font(self.note, 7.5)
		row.addWidget(self.note, 1)
		b = button("REFRESH", "read it again with the levers as they are now")
		b.clicked.connect(self.refresh.emit)
		row.addWidget(b)
		close = button("CLOSE")
		close.clicked.connect(self.close)
		row.addWidget(close)
		lay.addLayout(row)
		self.matrix.picked.connect(lambda i: self.view.scrollToAnchor(f"lever{i}"))
		self.rep = None
		self.restyle()

	def restyle(self):
		super().restyle()
		if not hasattr(self, "view"):
			return
		self.view.setStyleSheet(f"QTextBrowser {{ background: {theme.PANEL}; border: 1px solid {theme.LINE}; }}")
		self.head.setStyleSheet(f"color: {theme.TEXT};")
		self.note.setStyleSheet(f"color: {theme.MUTED};")
		if self.rep is not None:
			self.set_report(self.rep)

	def words(self, alone, mixed):
		had = set(alone)
		kept = [f'<span style="color:{theme.TEXT}">{html.escape(w)}</span>' if w in had else f'<span style="color:{theme.ACCENT2}"><b>{html.escape(w)}</b></span>' for w in mixed]
		gone = [f'<span style="color:{theme.DIM}"><s>{html.escape(w)}</s></span>' for w in alone if w not in set(mixed)]
		return " ".join(kept) + ("&nbsp;&nbsp; " + " ".join(gone) if gone else "")

	def set_report(self, rep):
		self.rep = rep
		rows = rep.get("rows") or []
		self.matrix.set_data(rep)
		n = len(rows)
		scope = f"the {n} levers at work" if rep.get("scope") == "active" else f"the {n} levers built on this model (fewer than two are at work, so all of them are compared)"
		self.head.setText(f"{scope} · mixing now: {LABELS.get(rep.get('mode'), '?')}")
		cap = rep.get("cap") or {}
		parts = ["matrix: above the diagonal the overlap as the levers are, below it what is left after decoupling, on it how much of each lever is its own (%) · click a row to see its words"]
		if cap:
			lo = min(cap.values())
			parts.append(f"CAPPED would scale this mix down to ×{lo:.2f} at its most crowded layer ({len(cap)} layers touched)")
		elif rep.get("scope") == "active":
			parts.append("CAPPED would change nothing here: no layer is pushed harder than by its strongest lever")
		self.note.setText("\n".join(parts))
		out = [f'<p style="color:{theme.MUTED}">for each lever: the tokens its direction reads as through the lens, <b>alone</b> then <b>once decoupled from the others</b> · <span style="color:{theme.ACCENT2}"><b>new</b></span> tokens appear, <span style="color:{theme.DIM}"><s>struck</s></span> ones were carried by what it shared</p>']
		pairs = []
		before, after = rep.get("before") or [], rep.get("after") or []
		for i in range(n):
			for j in range(i + 1, n):
				pairs.append((abs(before[i][j]), i, j))
		pairs.sort(reverse=True)
		if pairs:
			out.append(f'<p><span style="color:{theme.ACCENT2}"><b>CLOSEST PAIRS</b></span><br>' + "<br>".join(f'{html.escape(rows[i]["name"])} × {html.escape(rows[j]["name"])} <span style="color:{theme.MUTED}">overlap</span> {before[i][j]:+.2f} <span style="color:{theme.MUTED}">→ after decoupling</span> {after[j][i]:+.2f} / {after[i][j]:+.2f}' for _v, i, j in pairs[:8]) + "</p>")
		for i, r in enumerate(rows):
			out.append(f'<p><a name="lever{i}"></a><span style="color:{theme.ACCENT2}"><b>{html.escape(r["name"].upper())}</b></span> <span style="color:{theme.MUTED}">· {r["kept"]:.0%} its own · read at L{r["layer"]}' + (f' · dose {r["dose"]:+.2f}' if r.get("dose") else "") + f'</span><br><span style="color:{theme.ACCENT}">+ {html.escape(r["plus"])}</span> <span style="color:{theme.MUTED}">alone:</span> {" ".join(html.escape(w) for w in r["alone"])}<br><span style="color:{theme.ACCENT}">+ {html.escape(r["plus"])}</span> <span style="color:{theme.MUTED}">decoupled:</span> {self.words(r["alone"], r["mixed"])}<br><span style="color:{theme.COOL}">− {html.escape(r["minus"])}</span> <span style="color:{theme.MUTED}">alone:</span> {" ".join(html.escape(w) for w in r["alone_minus"])}<br><span style="color:{theme.COOL}">− {html.escape(r["minus"])}</span> <span style="color:{theme.MUTED}">decoupled:</span> {self.words(r["alone_minus"], r["mixed_minus"])}</p>')
		self.view.setHtml("".join(out))

	def set_busy(self, text):
		self.note.setText(text)
