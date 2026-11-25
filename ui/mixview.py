import html
import math

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QSplitter, QTextBrowser, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from persona.mix import duals
from ui import theme
from ui.widgets import EvaDialog, button

MODES = (
	("sum", "SUM", "the levers' vectors are simply added: what they share is pushed once per lever\nseveral levers pushing together can derail the model"),
	("decoupled", "DECOUPLED", "each lever is corrected so that its dose moves its own direction and not the others': what they share is counted once\nseveral levers still add up: twelve at full push about as hard as twelve separate ones"),
	("capped", "CAPPED", "decoupled, and at every layer the whole never pushes harder than its strongest lever does alone\nadding levers shares the push instead of piling it up: each one weighs less the more of them push together\n(the sliders then set proportions, the strongest one sets the overall strength)"),
	("sum_clamped", "SUM · CLAMPED", "summed, then capped value by value: no single value of the whole (layer × dimension) gets bigger than the biggest value one lever has there alone\na value only one lever touches is left as it is: only where levers pile up on the same values is it cut back · each lever keeps its own direction"),
	("dec_clamped", "DEC · CLAMPED", "decoupled, then capped value by value like SUM · CLAMPED: the shared parts are counted once, and the pairs that fight cannot be inflated past what one lever does alone"),
)
LABELS = {k: label for k, label, _t in MODES}
ALONE = 0.1


def push_ratio(c, a, b):
	s = math.sqrt(max(0.0, 1.0 - c * c))
	U = np.array([[1.0, 0.0], [c, s]])
	D = duals(U)
	dec = np.linalg.norm(a * D[0] + b * D[1])
	plain = np.linalg.norm(a * U[0] + b * U[1])
	return dec / plain if plain > 1e-9 else 1.0


def verdict(c, a, b):
	if abs(c) < ALONE:
		return "independent: they barely touch", theme.DIM, None
	if not a or not b:
		return ("share a direction" if c > 0 else "point opposite ways") + " (one of them is at 0)", theme.MUTED, None
	if c * a * b > 0:
		return "push the same way: SUM counts the shared part twice, DECOUPLED once", theme.ACCENT2, push_ratio(c, a, b)
	return "fight each other: DECOUPLED pushes harder to hold both doses, CAPPED keeps it bounded", theme.WARN, push_ratio(c, a, b)


class Tree(QTreeWidget):
	def __init__(self, heads, parent=None):
		super().__init__(parent)
		self.setHeaderLabels(heads)
		self.setRootIsDecorated(False)
		self.setUniformRowHeights(True)
		self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
		self.setFont(theme.mono(8.5))
		self.setSortingEnabled(True)
		self.header().setStretchLastSection(True)
		self.header().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)


class Num(QTreeWidgetItem):
	def __lt__(self, other):
		col = self.treeWidget().sortColumn()
		a, b = self.data(col, Qt.ItemDataRole.UserRole), other.data(col, Qt.ItemDataRole.UserRole)
		if a is not None and b is not None:
			return a < b
		return self.text(col).lower() < other.text(col).lower()


class MixDialog(EvaDialog):
	refresh = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setWindowTitle("What the levers share")
		self.resize(1180, 720)
		self.setMinimumSize(720, 440)
		lay = QVBoxLayout(self)
		lay.setSpacing(6)
		lay.addWidget(self.frameless("WHAT THE LEVERS SHARE", "", "how much the levers overlap, and what is left of each one once the shared part is removed (DECOUPLED and CAPPED mixing)"))
		self.head = QLabel("")
		self.head.setWordWrap(True)
		theme.tag_font(self.head, 8)
		lay.addWidget(self.head)
		split = QSplitter(Qt.Orientation.Horizontal)
		split.setChildrenCollapsible(False)
		self.levers = Tree(["LEVER", "OWN", "DOSE", "SUM", "DEC", "DEC ×"])
		self.levers.currentItemChanged.connect(lambda cur, _old: self.pick(cur.data(0, Qt.ItemDataRole.UserRole + 1) if cur is not None else None))
		split.addWidget(self.levers)
		right = QSplitter(Qt.Orientation.Vertical)
		right.setChildrenCollapsible(False)
		box = QWidget()
		col = QVBoxLayout(box)
		col.setContentsMargins(0, 0, 0, 0)
		col.setSpacing(2)
		self.pairs_title = QLabel("")
		theme.tag_font(self.pairs_title, 8, True)
		col.addWidget(self.pairs_title)
		self.pairs = Tree(["WITH", "OVERLAP", "AFTER", "PUSH", "WHAT IT MEANS"])
		col.addWidget(self.pairs, 1)
		right.addWidget(box)
		wbox = QWidget()
		wcol = QVBoxLayout(wbox)
		wcol.setContentsMargins(0, 0, 0, 0)
		wcol.setSpacing(2)
		self.words_title = QLabel("")
		theme.tag_font(self.words_title, 8, True)
		wcol.addWidget(self.words_title)
		self.view = QTextBrowser()
		self.view.setFont(theme.mono(8.5))
		self.view.setOpenLinks(False)
		wcol.addWidget(self.view, 1)
		right.addWidget(wbox)
		right.setSizes([330, 300])
		split.addWidget(right)
		split.setStretchFactor(0, 2)
		split.setStretchFactor(1, 7)
		split.setSizes([400, 760])
		lay.addWidget(split, 1)
		self.legend = QLabel("OWN: what is left of a lever once what it shares is removed (100% = it shares nothing) · DOSE: its slider now · SUM / DEC: its part of the whole push with SUM / DECOUPLED (the parts add up to 100%; orange = far above an even share) · DEC ×: how much DECOUPLED inflates it compared with its own push alone · OVERLAP: cosine of the two directions (+1 the same, −1 opposite, 0 unrelated) · AFTER: what is left of it with DECOUPLED · PUSH: how hard the pair pushes with DECOUPLED compared with SUM at the current doses, above ×1 = harder (an estimate for the two levers alone with equal gains)")
		self.legend.setWordWrap(True)
		theme.tag_font(self.legend, 7.5)
		lay.addWidget(self.legend)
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
		self.rep = None
		self.sel = None
		self.restyle()

	def restyle(self):
		super().restyle()
		if not hasattr(self, "view"):
			return
		self.view.setStyleSheet(f"QTextBrowser {{ background: {theme.PANEL}; border: 1px solid {theme.LINE}; }}")
		self.head.setStyleSheet(f"color: {theme.TEXT};")
		self.note.setStyleSheet(f"color: {theme.MUTED};")
		self.legend.setStyleSheet(f"color: {theme.MUTED};")
		for w in (self.pairs_title, self.words_title):
			w.setStyleSheet(f"color: {theme.ACCENT2};")
		if self.rep is not None:
			self.set_report(self.rep)

	def words(self, alone, mixed):
		had = set(alone)
		kept = [f'<span style="color:{theme.TEXT}">{html.escape(w)}</span>' if w in had else f'<span style="color:{theme.ACCENT2}"><b>{html.escape(w)}</b></span>' for w in mixed]
		gone = [f'<span style="color:{theme.DIM}"><s>{html.escape(w)}</s></span>' for w in alone if w not in set(mixed)]
		return " · ".join(kept) + ("<br>" + f'<span style="color:{theme.MUTED}">gone: </span>' + " · ".join(gone) if gone else "")

	def set_report(self, rep):
		self.rep = rep
		rows = rep.get("rows") or []
		n = len(rows)
		scope = f"the {n} levers at work" if rep.get("scope") == "active" else f"the {n} levers built on this model (fewer than two are at work, so all of them are compared)"
		press = rep.get("pressure") or {}
		pile = " · ".join(f"{LABELS[m]} piles up ×{press[m]['pile']:.2f} the strongest lever alone (at L{press[m]['layer']})" for m in ("sum", "decoupled") if m in press and press[m].get("layer") is not None)
		self.head.setText(f"{scope} · mixing now: {LABELS.get(rep.get('mode'), '?')} · pick a lever on the left" + (f"\n{pile}" if pile else ""))
		cap = rep.get("cap") or {}
		clamps = rep.get("clamp") or {}
		parts = []
		if cap:
			parts.append(f"CAPPED would scale this mix down to ×{min(cap.values()):.2f} at its most crowded layer ({len(cap)} layers touched)")
		elif rep.get("scope") == "active":
			parts.append("CAPPED would change nothing here: no layer is pushed harder than by its strongest lever")
		for key in ("sum_clamped", "dec_clamped"):
			c = clamps.get(key) or {}
			if c.get("values"):
				parts.append(f"{LABELS[key]} would cut {c['values']} values back ({c['share']:.1%} of the values the levers touch), keeping ×{c['kept']:.2f} of the push at its most crowded layer (L{c['layer']})")
			elif rep.get("scope") == "active":
				parts.append(f"{LABELS[key]} would change nothing here: no value is bigger than one lever makes it alone")
		self.note.setText("\n".join(parts))
		keep = self.sel
		self.levers.blockSignals(True)
		self.levers.setSortingEnabled(False)
		self.levers.clear()
		pick = None
		for i, r in enumerate(rows):
			ps, pd = ((press.get(m) or {}).get("levers", {}).get(r.get("id")) for m in ("sum", "decoupled"))
			it = Num([r["name"], f"{r['kept']:.0%}", f"{r['dose']:+.2f}" if r.get("dose") else "·", f"{ps['share']:.0%}" if ps else "·", f"{pd['share']:.0%}" if pd else "·", f"×{pd['inflate']:.2f}" if pd else "·"])
			for c, v in ((3, ps and ps["share"]), (4, pd and pd["share"]), (5, pd and pd["inflate"])):
				it.setData(c, Qt.ItemDataRole.UserRole, float(v or 0.0))
			fair = 1.0 / max(1, sum(1 for x in rows if x.get("dose")))
			for c, v in ((3, ps and ps["share"]), (4, pd and pd["share"])):
				if v is not None and v > 1.6 * fair:
					it.setForeground(c, QBrush(theme.qc(theme.WARN)))
			if pd and pd["inflate"] > 1.25:
				it.setForeground(5, QBrush(theme.qc(theme.WARN)))
			it.setData(0, Qt.ItemDataRole.UserRole + 1, i)
			it.setData(1, Qt.ItemDataRole.UserRole, float(r["kept"]))
			it.setData(2, Qt.ItemDataRole.UserRole, abs(float(r.get("dose") or 0.0)))
			it.setToolTip(0, r["name"])
			it.setForeground(1, QBrush(theme.qc(theme.TEXT if r["kept"] > 0.85 else (theme.ACCENT2 if r["kept"] > 0.6 else theme.WARN))))
			self.levers.addTopLevelItem(it)
			if keep is not None and r.get("id") == keep:
				pick = it
		self.levers.setSortingEnabled(True)
		if press:
			self.levers.sortItems(4 if rep.get("mode") != "sum" else 3, Qt.SortOrder.DescendingOrder)
		else:
			self.levers.sortItems(1, Qt.SortOrder.AscendingOrder)
		for c in range(6):
			self.levers.resizeColumnToContents(c)
		self.levers.blockSignals(False)
		item = pick or self.levers.topLevelItem(0)
		if item is not None:
			self.levers.setCurrentItem(item)
			self.pick(item.data(0, Qt.ItemDataRole.UserRole + 1))
		else:
			self.pick(None)

	def pick(self, i):
		rep = self.rep or {}
		rows = rep.get("rows") or []
		self.pairs.setSortingEnabled(False)
		self.pairs.clear()
		if i is None or not 0 <= i < len(rows):
			self.sel = None
			self.pairs_title.setText("")
			self.words_title.setText("")
			self.view.setHtml(f'<p style="color:{theme.DIM}">no lever built on this model yet</p>')
			return
		r = rows[i]
		self.sel = r.get("id")
		before, after = rep.get("before") or [], rep.get("after") or []
		self.pairs_title.setText(f"{r['name'].upper()} AND THE OTHERS")
		for j, o in enumerate(rows):
			if j == i:
				continue
			lo, hi = min(i, j), max(i, j)
			c = float(before[lo][hi])
			left = float(after[hi][lo] if i == lo else after[lo][hi])
			text, color, ratio = verdict(c, float(r.get("dose") or 0.0), float(o.get("dose") or 0.0))
			it = Num([o["name"], f"{c:+.2f}", f"{left:+.2f}", f"×{ratio:.2f}" if ratio is not None else "·", text])
			it.setData(1, Qt.ItemDataRole.UserRole, abs(c))
			it.setData(2, Qt.ItemDataRole.UserRole, abs(left))
			it.setData(3, Qt.ItemDataRole.UserRole, ratio or 0.0)
			for k in range(5):
				it.setToolTip(k, "" if k in (1, 2, 3) else f"{r['name']} × {o['name']}\noverlap {c:+.2f} · after decoupling {left:+.2f}" + (f" · DECOUPLED pushes ×{ratio:.2f} as hard as SUM" if ratio is not None else "") + f"\n{text}")
			tone = theme.qc(theme.ACCENT if c > 0 else theme.COOL) if abs(c) >= ALONE else theme.qc(theme.DIM)
			it.setForeground(1, QBrush(tone))
			it.setForeground(4, QBrush(theme.qc(color)))
			if ratio is not None and ratio > 1.05:
				it.setForeground(3, QBrush(theme.qc(theme.WARN)))
			self.pairs.addTopLevelItem(it)
		self.pairs.setSortingEnabled(True)
		self.pairs.sortItems(1, Qt.SortOrder.DescendingOrder)
		for c in range(4):
			self.pairs.resizeColumnToContents(c)
		self.words_title.setText(f"WHAT {r['name'].upper()} READS AS · {r['kept']:.0%} ITS OWN · AT L{r['layer']}")
		m = theme.MUTED
		out = [f'<p style="color:{m}">the tokens its direction reads as through the lens, alone and once what it shares is removed · <span style="color:{theme.ACCENT2}"><b>new</b></span> ones appear, the <s>gone</s> ones were carried by what it shared<br>a decoupled reading shows the lever without its neighbours: it is never applied on its own, so odd words here do not mean they get pushed</p>']
		for sign, color, alone, mixed in (("+ " + r["plus"], theme.ACCENT, r["alone"], r["mixed"]), ("− " + r["minus"], theme.COOL, r["alone_minus"], r["mixed_minus"])):
			out.append(f'<p><span style="color:{color}"><b>{html.escape(sign)}</b></span><br><span style="color:{m}">alone </span>{" · ".join(html.escape(w) for w in alone)}<br><span style="color:{m}">decoupled </span>{self.words(alone, mixed)}</p>')
		self.view.setHtml("".join(out))

	def set_busy(self, text):
		self.note.setText(text)
