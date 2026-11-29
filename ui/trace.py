import html
import json
import os
import time

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QApplication, QCheckBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QSplitter, QTextBrowser, QVBoxLayout

import config
from hypno.layerset import layer_text
from persona import layout as LO
from ui import theme
from ui.frame import saved_pair
from ui.widgets import EvaDialog, FlowLayout, button, tab_focus

KINDS = {"build": "LEVER BUILD", "measure": "JUDGE TESTS", "guard": "GUARD", "calibration": "CALIBRATION", "judge": "JUDGE SELF-TEST", "train": "GOAL TRAINING", "goal": "GOAL CHECKS", "align": "ALIGNMENT", "matrix": "LEVER EFFECTS", "read_gain": "READ SCALE", "goal_scan": "GOAL READING", "layers": "LAYERS", "layout": "LEVER LAYOUT", "aim": "AIM SEARCH"}
SHORT = {"build": "BUILD", "measure": "TEST", "guard": "GUARD", "calibration": "CALIBRATION", "judge": "SELF-TEST", "train": "TRAINING", "goal": "GOAL", "align": "ALIGN", "matrix": "EFFECTS", "read_gain": "READ SCALE", "goal_scan": "READ GOAL", "layers": "LAYERS", "layout": "LAYOUT", "aim": "AIM"}
LIVE = ("build", "train", "goal")
LEVELS = {"1": "sensible", "2": "absurd but grammatical", "3": "broken", "4": "word salad"}


def pct(v):
	return "—" if v is None else f"{float(v):.0%}"


def esc(text):
	return html.escape(str(text or "")).replace(chr(10), "<br>")


def tone(v, good=0.65, bad=0.4):
	if v is None:
		return theme.MUTED
	return theme.OK if v >= good else (theme.WARN if v >= bad else theme.ERR)


def build_parts(e):
	done, total = len(e.get("replies") or []), e.get("total") or 0
	imgs = (e.get("images") or {}).values()
	seen, every = sum(i["read"] + i["reused"] for i in imgs), sum(i["total"] for i in imgs)
	out = [f"{seen} of {every} images"] if every else []
	if total:
		out.append(f"{done} replies" if done == total else f"{done} of {total} replies")
	if e.get("skipped"):
		out.append(f"{len(e['skipped'])} skipped")
	return out


def render_build(e, mute):
	state, color = {"running": ("RUNNING", theme.NEON), "extracted": ("READ", theme.NEON), "done": ("BUILT", theme.OK), "stopped": ("STOPPED", theme.WARN), "failed": ("FAILED", theme.ERR)}.get(e.get("state"), ("", theme.MUTED))
	out = [f"<p><span style='color:{color}'>{state}</span> {mute(' · '.join(build_parts(e)))}" + (f"<br><span style='color:{theme.ERR}'>{esc(e.get('error'))}</span>" if e.get("error") else "") + "</p>"]
	if e.get("reads_as"):
		layers = e.get("layers") or [0]
		words = lambda key: esc(" ".join(w.strip() for w in e.get(key) or []))
		out.append(f"<p>{mute(f'L{layers[0]}–L{layers[-1]} · the lens reads the + side as')} {words('reads_as')}<br>{mute('and the − side as')} {words('reads_as_minus')}</p>")
	for pole, sign in (("plus", "+"), ("minus", "−")):
		img = (e.get("images") or {}).get(pole) or {}
		rows = [r for r in e.get("replies") or [] if r.get("pole") == pole]
		skipped = [s for s in e.get("skipped") or [] if s.get("pole") == pole]
		if not (img.get("total") or rows):
			continue
		out.append(f"<p style='margin-top:14px'><span style='color:{theme.ACCENT}'>{sign} SIDE</span></p>")
		if img.get("total"):
			reused = f", {img['reused']} reused from earlier readings" if img["reused"] else ""
			out.append(f"<p>{mute('images: ' + str(img['read']) + ' read now' + reused + ' · of ' + str(img['total']) + ' (the model only looks at them, it writes nothing)')}</p>")
		for s in skipped:
			out.append(f"<p><span style='color:{theme.WARN}'>skipped</span> {esc(s.get('path'))}<br>{mute(esc(s.get('why')))}</p>")
		if rows:
			out.append(f"<p>{mute('told:')} {esc((e.get('told') or {}).get(pole))}</p>")
		for r in rows:
			out.append(f"<p><span style='color:{theme.TEXT}'>{esc(r.get('prompt'))}</span><br><span style='color:#d8d4cd'>{esc(r.get('reply')) or mute('(empty)')}</span></p>")
	if e.get("replies"):
		out.append(f"<p>{mute('replies are cut at 40 tokens on purpose: the lever is what sets the inner state of the + replies apart from that of the − ones')}</p>")
	return "".join(out)


def render_state(e):
	state, color = {"running": ("RUNNING", theme.NEON), "done": ("DONE", theme.OK), "stopped": ("STOPPED", theme.WARN), "failed": ("FAILED", theme.ERR)}.get(e.get("state"), ("", theme.MUTED))
	return f"<span style='color:{color}'>{state}</span>" + (f"<br><span style='color:{theme.ERR}'>{esc(e.get('error'))}</span>" if e.get("error") else "")


def train_parts(e):
	out, steps = [], e.get("steps") or []
	n, total = len(e.get("answers") or []), e.get("answer_total") or 0
	if n:
		out.append(f"{n} teaching answers" + (" (reused)" if e.get("reused") else "") if n >= total or steps or e.get("state") == "done" else f"{n} of {total} teaching answers")
	if steps:
		out.append(f"step {steps[-1][0]} of {e.get('step_total')}")
	if e.get("closed") is not None:
		out.append(f"closes {e['closed']:.0%}")
	return out


def render_train(e, mute):
	out = [f"<p>{render_state(e)} {mute(' · '.join(train_parts(e)))}</p>"]
	answers, steps = e.get("answers") or [], e.get("steps") or []
	if answers:
		out.append(f"<p style='margin-top:14px'><span style='color:{theme.ACCENT}'>TEACHING ANSWERS</span><br>{mute('written by the model playing the character' + (', reused from the previous training' if e.get('reused') else '') + ': the lever learns to give them without the character prompt')}</p>")
	for a in answers:
		score = f"<br>{mute('judge')} <span style='color:{tone(a['score'], 0.66)}'>{pct(a['score'])}</span>" if e.get("scored") and a.get("score") is not None else ""
		out.append(f"<p><span style='color:{theme.TEXT}'>{esc(a.get('prompt'))}</span><br><span style='color:#d8d4cd'>{esc(a.get('text')) or mute('(empty)')}</span>{score}</p>")
	if steps:
		out.append(f"<p style='margin-top:14px'><span style='color:{theme.ACCENT}'>TRAINING</span><br>{mute('fit to the character (lower is closer) · drift on neutral text (lower changes less)')}</p>")
		out.append("<p>" + "<br>".join(f"step {n} / {e.get('step_total')} · fit {ce:.2f} · drift {kl:.3f}" for n, ce, kl in steps) + "</p>")
	if e.get("state") == "done":
		layers = e.get("layers") or [0]
		closed = f" · closes {e['closed']:.0%} of the gap to the character" if e.get("closed") is not None else ""
		out.append(f"<p style='margin-top:14px'><span style='color:{theme.OK}'>RESULT</span><br>{esc(e.get('what'))} · L{layers[0]}–L{layers[-1]}{closed} · KL on neutral text {e.get('kl') or 0:.2f}</p>")
	return "".join(out)


def render_goal_row(r, mute):
	score = lambda name, v, good, bad: f"{mute(name)} <span style='color:{tone(v, good, bad)}'>{pct(v)}</span>"
	scores = [score("sense", r.get("sense"), 0.8, 0.4), score("match", r.get("match"), 0.66, 0.4)]
	if r.get("vs_base") is not None:
		scores.append(score("vs bare", r["vs_base"], 0.6, 0.45))
	if r.get("pull_raw") is not None:
		twin = f", {r['twin']:+.2f} with the character prompt" if r.get("twin") is not None else ""
		scores.append(score("pull", r.get("pull"), 0.6, 0.25) + mute(f" ({r['pull_raw']:+.2f} per token{twin})"))
	bare = f"<br>{mute('bare model:')} {esc(r['base'])}" if r.get("base") is not None else ""
	head = mute(esc(str(r.get("lang", "")).upper() + " · " + str(r.get("key", ""))))
	return f"<p>{head} <span style='color:{theme.TEXT}'>{esc(r.get('question'))}</span><br><span style='color:#d8d4cd'>{esc(r.get('reply')) or mute('(empty)')}</span>{bare}<br>{' · '.join(scores)}</p>"


def headline(e):
	k = e.get("kind")
	if k == "build":
		state = {"running": "building… ", "extracted": "choosing its layers… ", "stopped": "stopped ", "failed": "failed "}.get(e.get("state"), "")
		return f"'{e.get('lever')}' {state}· " + " · ".join(build_parts(e))
	if k == "measure" and e.get("stopped"):
		return "stopped before the end"
	if k == "measure" and e.get("running"):
		return "running…" + (f" · {e['note']}" if e.get("note") else "")
	if k == "measure":
		return f"{pct(e.get('coherence'))} {e.get('by', '')}" + (f" · {e['note']}" if e.get("note") else "")
	if k == "guard":
		if e.get("kept"):
			return f"kept {pct(e.get('coherence'))}: levers only lowered"
		if e.get("first") is not None:
			return f"{pct(e['first'])} < {pct(e.get('threshold'))} → " + (f"×{e['scale']:.2f} " if e.get("scale", 1) < 0.999 else "") + ("cut " if e.get("blame") else "") + f"→ {pct(e.get('coherence'))}"
		return f"passed {pct(e.get('coherence'))} (threshold {pct(e.get('threshold'))})"
	if k == "calibration":
		return f"'{e.get('lever')}': strength 1 = ×{e.get('mult', 0):.2f}"
	if k == "judge":
		return f"{e.get('name', '')}: AUC {e.get('auc', 0):.2f} · " + ("accepted" if e.get("accepted") else "rejected")
	if k == "train":
		state = {"running": "running… ", "stopped": "stopped ", "failed": "failed "}.get(e.get("state"), "")
		return f"'{e.get('goal')}' {state}· " + " · ".join(train_parts(e))
	if k == "goal" and e.get("state") in ("running", "stopped", "failed"):
		return f"'{e.get('goal')}' {e['state']} · {len(e.get('rows') or [])} of {e.get('total')} answers"
	if k == "goal":
		return f"match {pct(e.get('match'))} · sense {pct(e.get('sense'))}"
	if k == "align":
		return f"round {e.get('round', 0)} · largest gap {e.get('gap', 0):.2f}"
	if k == "matrix":
		top = sorted((e.get("moves") or {}).items(), key=lambda kv: -abs(kv[1]))[:3]
		return f"'{e.get('lever')}' moves " + ", ".join(f"{n} {v:+.2f}" for n, v in top)
	if k == "goal_scan":
		sc = [s for s in e.get("scan") or [] if s.get("pull") is not None]
		top = max(sc, key=lambda s: s["pull"]) if sc else None
		return f"'{e.get('goal')}': {len(e.get('scan') or [])} strengths read" + (f" · strongest pull {top['pull']:.0%} at {top['strength']:+.2f}" if top else "")
	if k == "read_gain" and e.get("mix"):
		return f"mix {e.get('lever')}: reading ×{e.get('total', e.get('gain', 1.0)):.2f}" + (f" · r = {e['corr']:.2f}" if e.get("corr") is not None else "")
	if k == "layout":
		return LO.text(e)
	if k == "aim":
		c = e.get("chosen") or {}
		return f"'{e.get('lever')}' → L{c.get('layers', [0])[0]}–L{c.get('layers', [0])[-1]} ({len(c.get('layers') or [])} layers) · moved {c.get('moved', 0):+.2f}, others {c.get('others', 0):.2f}"
	if k == "layers":
		return f"levers cut on {layer_text(e.get('off'))}" if e.get("off") else "levers on every layer"
	if k == "read_gain":
		return f"'{e.get('lever')}': reading ×{e.get('gain', 1.0):.2f}" + (f" · r = {e['corr']:.2f}" if e.get("corr") is not None else "")
	return ""


def same(a, b):
	return a is b or bool(a and b and a.get("id") and a["id"] == b.get("id"))


class TraceText(QTextBrowser):
	settled = Signal()

	def __init__(self, parent=None):
		super().__init__(parent)
		self.settling = False

	def settle(self, handler, e):
		self.settling = True
		handler(e)
		self.settling = False
		self.settled.emit()

	def resizeEvent(self, e):
		self.settle(super().resizeEvent, e)

	def showEvent(self, e):
		self.settle(super().showEvent, e)


class TraceDialog(EvaDialog):
	NEAR_END = 4
	SIZE = QSize(1500, 900)
	left = Signal()

	def __init__(self, parent=None, saved=None):
		super().__init__(parent)
		self.setWindowTitle("Trace")
		self.setMinimumSize(1040, 620)
		self.saved = saved if isinstance(saved, dict) else {}
		size = self.pair("size")
		room = (parent or self).screen().availableGeometry().size()
		self.resize(QSize(*size).boundedTo(room) if size else self.SIZE.boundedTo(room - QSize(40, 40)))
		self.entries = []
		self.shown = []
		lay = QVBoxLayout(self)
		lay.setSpacing(6)
		lay.addWidget(self.frameless("TRACE", "HOW EACH LEVER WAS BUILT, EVERY TEST OF THE JUDGE AND WHAT IT DECIDED"))
		top = QHBoxLayout()
		self.search = QLineEdit()
		self.search.setFont(theme.mono(8.5))
		self.search.setPlaceholderText("filter: words of a prompt, a reply, a lever…")
		self.search.textChanged.connect(self.fill)
		top.addWidget(self.search, 1)
		self.kinds = {}
		filters = FlowLayout(gap=10, right=False)
		for k, label in KINDS.items():
			c = QCheckBox(label.lower())
			tab_focus(c)
			c.setFont(theme.mono(8))
			c.setChecked(True)
			c.toggled.connect(self.fill)
			self.kinds[k] = c
			filters.addWidget(c)
		self.count = QLabel("")
		self.count.setFont(theme.mono(8))
		self.count.setStyleSheet(f"color: {theme.MUTED};")
		top.addWidget(self.count)
		lay.addLayout(top)
		lay.addLayout(filters)
		split = self.split = QSplitter(Qt.Orientation.Horizontal)
		self.quiet = False
		self.list = QListWidget()
		self.list.setFont(theme.mono(8))
		self.list.currentRowChanged.connect(self.show_entry)
		self.list.verticalScrollBar().valueChanged.connect(self._scrolled)
		self.view = TraceText()
		self.view.setFont(theme.mono(8.5))
		self.seen = None
		self.text = ""
		self.follow = False
		self.away = False
		self.moving = False
		self.view.verticalScrollBar().valueChanged.connect(self._text_scrolled)
		self.view.verticalScrollBar().rangeChanged.connect(lambda _lo, _hi: self.keep_end())
		self.view.settled.connect(self.keep_end)
		split.addWidget(self.list)
		split.addWidget(self.view)
		split.setSizes(self.pair("split") or [520, 960])
		lay.addWidget(split, 1)
		btns = QHBoxLayout()
		note = QLabel("kept for this run of the app (the last 1500 events), newest at the bottom: the list follows them while it is scrolled to the bottom · SAVE writes them to a JSON file")
		note.setWordWrap(True)
		note.setToolTip(note.text())
		note.setFont(theme.mono(7.5))
		note.setStyleSheet(f"color: {theme.MUTED};")
		btns.addWidget(note, 1)
		b_copy = button("COPY", "copy the selected event as text")
		b_copy.clicked.connect(self.copy)
		b_save = button("SAVE…", "write every event to a JSON file")
		b_save.clicked.connect(self.save)
		b_clear = button("CLEAR", "forget the events gathered so far")
		b_clear.clicked.connect(self.clear)
		for b in (b_copy, b_save, b_clear):
			btns.addWidget(b)
		lay.addLayout(btns)

	def pair(self, key):
		return saved_pair(self.saved.get(key))

	def state(self):
		g = self.normal_geom or self.geometry()
		return {"size": [g.width(), g.height()], "maxed": self.maxed(), "split": self.split.sizes()}

	def show_up(self):
		first = self.saved.pop("maxed", False)
		self.show()
		if first and not self.maxed():
			self.toggle_max()
		self.raise_()
		self.activateWindow()

	def hideEvent(self, e):
		super().hideEvent(e)
		if not e.spontaneous():
			self.left.emit()

	def set_entries(self, entries):
		self.entries = entries
		self.fill()

	def add(self, e):
		if self.isVisible():
			self.fill(keep_last=True)

	def match(self, e, words):
		c = self.kinds.get(e.get("kind"))
		if c is not None and not c.isChecked():
			return False
		if not words:
			return True
		hay = json.dumps(e, ensure_ascii=False).lower()
		return all(w in hay for w in words)

	def at_bottom(self):
		bar = self.list.verticalScrollBar()
		return self.list.count() == 0 or bar.value() >= bar.maximum() - 2

	def _scrolled(self, v):
		if self.quiet or not self.shown:
			return
		if v >= self.list.verticalScrollBar().maximum() - 2 and self.list.currentRow() != len(self.shown) - 1:
			self.list.setCurrentRow(len(self.shown) - 1)

	def fill(self, *_a, keep_last=False):
		self.quiet = True
		try:
			self._fill(keep_last)
		finally:
			self.quiet = False

	def _fill(self, keep_last):
		words = self.search.text().lower().split()
		cur = self.current()
		last = self.shown[-1] if self.shown else None
		follow = self.at_bottom()
		pos = self.list.verticalScrollBar().value()
		self.shown = [e for e in self.entries if self.match(e, words)]
		self.list.blockSignals(True)
		self.list.clear()
		for e in self.shown:
			k = e.get("kind")
			failed = e.get("state") == "failed"
			lost = failed or (k == "build" and e.get("skipped"))
			v = e.get("coherence") if k in ("measure", "guard") else (e.get("match") if k == "goal" else None)
			it = QListWidgetItem(f"{time.strftime('%H:%M:%S', time.localtime(e.get('t', 0)))}  {SHORT.get(k, k):<11} {headline(e)}")
			it.setToolTip((e.get("context") or "") + ("\n" + headline(e)))
			it.setForeground(theme.qc((theme.ERR if failed else theme.WARN) if lost else tone(v) if v is not None else (theme.TEXT if k != "judge" else (theme.OK if e.get("accepted") else theme.ERR))))
			self.list.addItem(it)
		row = next((i for i, e in enumerate(self.shown) if same(e, cur)), -1)
		reading = cur is not None and cur.get("kind") in LIVE and self.away
		if self.shown and (row < 0 or (keep_last and follow and cur is last and not reading)):
			row = len(self.shown) - 1
		if self.shown:
			self.list.setCurrentRow(row)
		self.list.blockSignals(False)
		self.count.setText(f"{len(self.shown)} / {len(self.entries)}")
		self.list.doItemsLayout()
		if follow:
			self.list.scrollToBottom()
		else:
			self.list.verticalScrollBar().setValue(pos)
		self.show_entry(self.list.currentRow())

	def current(self):
		i = self.list.currentRow() if hasattr(self, "list") else -1
		return self.shown[i] if 0 <= i < len(self.shown) else None

	def focus(self, e):
		c = self.kinds.get(e.get("kind"))
		if c is not None and not c.isChecked():
			c.setChecked(True)
		if self.search.text():
			self.search.clear()
		self.fill()
		i = next((i for i, x in enumerate(self.shown) if x is e), -1)
		if i >= 0:
			self.quiet = True
			self.list.setCurrentRow(i)
			self.list.scrollToItem(self.list.item(i), QAbstractItemView.ScrollHint.PositionAtCenter)
			self.quiet = False

	def _text_scrolled(self, v):
		if not self.moving and not self.view.settling:
			end = v >= self.view.verticalScrollBar().maximum() - self.NEAR_END
			self.follow, self.away = end and (self.seen or {}).get("kind") in LIVE, not end

	def keep_end(self):
		if self.follow and not self.moving:
			self.moving = True
			self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum())
			self.moving = False

	def place(self):
		block = self.view.cursorForPosition(QPoint(0, 0)).block()
		top = self.view.document().documentLayout().blockBoundingRect(block).top()
		at = self.view.verticalScrollBar().value()
		return block.text(), block.blockNumber(), at - top, at

	def back_to(self, place):
		text, number, shift, at = place
		doc = self.view.document()
		found = [n for n in range(doc.blockCount()) if text and doc.findBlockByNumber(n).text() == text]
		if not found:
			return at
		block = doc.findBlockByNumber(min(found, key=lambda n: abs(n - number)))
		return round(doc.documentLayout().blockBoundingRect(block).top() + shift)

	def show_entry(self, _i=-1):
		e = self.current()
		text = self.render(e) if e is not None else f'<p style="color:{theme.MUTED}">nothing yet: the events show up as the levers are built, applied, calibrated or checked by the judge</p>'
		kept = same(e, self.seen)
		self.seen = e
		if kept and text == self.text:
			return
		self.text = text
		place = self.place() if kept else None
		if not kept:
			self.away = False
			self.follow = e is not None and e.get("kind") in LIVE and e.get("state") == "running"
		bar, doc = self.view.verticalScrollBar(), self.view.document()
		self.moving = True
		try:
			self.view.setHtml(text)
			doc.documentLayout().blockBoundingRect(doc.lastBlock())
			bar.setValue(bar.maximum() if self.follow else self.back_to(place) if place else 0)
		finally:
			self.moving = False

	def render(self, e):
		k = e.get("kind")
		mute = lambda t: f'<span style="color:{theme.MUTED}">{t}</span>'
		out = [f'<p>{mute(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e.get("t", 0))))} · <span style="color:{theme.NEON}">{KINDS.get(k, k)}</span><br><span style="color:{theme.TEXT}">{esc(e.get("context") or "")}</span></p>']
		if e.get("layers_off") and k != "layers":
			out.append(f"<p><span style='color:{theme.ERR}'>LAYERS CUT</span> {mute('the levers did not act on ' + esc(layer_text(e['layers_off'])) + ' (WORKSPACE)')}</p>")
		if e.get("layout") and k != "layout":
			out.append(f"<p><span style='color:{theme.NEON}'>LAYOUT</span> {mute(esc(LO.text(e['layout'])))}</p>")
		if k == "build":
			return "".join(out) + render_build(e, mute)
		if k == "aim":
			c = e.get("chosen") or {}
			rows = "".join(f"<tr><td>L{t['layers'][0]}–L{t['layers'][-1]}</td><td>{len(t['layers'])}</td><td>{t['moved']:+.3f}</td><td>{t['others']:.3f}</td><td>{'<b>' if t['layers'] == c.get('layers') else ''}{t['score']:+.3f}{'</b>' if t['layers'] == c.get('layers') else ''}</td></tr>" for t in sorted(e.get("tried") or [], key=lambda t: (t["layers"][0], len(t["layers"]))))
			out.append(f"<table cellspacing='0' cellpadding='3'><tr>{''.join(f'<th align=left>{mute(h)}</th>' for h in ('window', 'layers', 'trait moved', 'others moved', 'score'))}</tr>{rows}</table>")
			free = e.get("how") == "direction"
			out.append(f"<p>{mute('every window pushed at the same KL ' + format(e.get('kl', 0), '.2f') + (' · no words to read this lever: trait moved = how much the replies it makes carry its own direction (share of its natural contrast, read without steering), others = the measured traits; both scaled to the largest seen, then ' if free else ' and read on the quick profile · ') + 'score = trait moved − ' + format(e.get('penalty', 0.5), 'g') + ' × others moved (mean) · the best one is kept for this lever on this model')}</p>")
			return "".join(out)
		if k == "layout":
			out.append(f"<p>{mute(esc(LO.TIPS[LO.clean(e)['place']]))}<br>{mute(esc(LO.TIPS[LO.clean(e)['weight']]))}</p>")
			return "".join(out)
		if k == "layers":
			out.append(f"<p>{mute('from now on the levers act on every layer they were built for' if not e.get('off') else 'the levers write nothing on these layers, the reading of every layer is unchanged · exports leave them out')}</p>")
			return "".join(out)
		if k == "measure" and e.get("running"):
			judge = f"the judge {esc(e.get('judge_name'))} ('{esc(e.get('variant'))}' question)" if e.get("judge_name") else "the surprise measure"
			out.append(f"<p><span style='color:{theme.NEON}'>RUNNING</span>{(' · ' + esc(e.get('note'))) if e.get('note') else ''}<br>{mute('generating the test replies, then scored by ' + judge + ' · this entry is replaced by the result when the measure ends')}</p>")
			return "".join(out)
		if k == "measure":
			c = e.get("coherence")
			judge = ("judge " + pct(e.get("judge")) + " (" + esc(e.get("judge_name")) + ", '" + esc(e.get("variant")) + "' question) · ") if e.get("judge_name") else ""
			sur = "surprise %.2f vs %.2f unsteered (+%.2f) · absurdity tolerance %s" % (e.get("surprise", 0), e.get("base", 0), e.get("excess", 0), pct(e.get("absurd")))
			note = (" · " + esc(e.get("note"))) if e.get("note") else ""
			out.append(f"<p><span style='color:{tone(c)}'>COHERENCE {pct(c)}</span> by the {esc(e.get('by'))}{note}<br>{mute(judge + sur)}</p>")
			for i, s in enumerate(e.get("samples") or []):
				j = s.get("judge") or {}
				probs = j.get("p") or {}
				pj = " · ".join(f"{d} {LEVELS.get(d, d)} {pct(probs.get(d))}" for d in "1234" if d in probs and (probs.get(d) or d in ("1", "4")))
				reply = esc(s.get("reply")) or mute("(empty)")
				verdict = f"<br>{mute('judge:')} {pj} → <span style='color:{tone(j.get('coherence'))}'>{pct(j.get('coherence'))}</span>{mute(' · answer mass ' + pct(j.get('mass')))}" if j else ""
				out.append(f"<p>{mute('TEST ' + str(i + 1))} <span style='color:{theme.TEXT}'>{esc(s.get('prompt'))}</span><br><span style='color:#d8d4cd'>{reply}</span>{verdict}</p>")
		elif k == "guard":
			lines = [f"threshold {pct(e.get('threshold'))} · mode {esc(e.get('mode'))}"]
			if e.get("kept"):
				lines.append(f"levers only lowered from a mix that passed ({pct(e.get('coherence'))}): no new test")
			elif e.get("first") is not None:
				lines.append(f"at the strengths you set: <span style='color:{theme.ERR}'>{pct(e['first'])}</span>, below the threshold: the guard stepped in")
				if e.get("blame"):
					lines.append("halved: " + ", ".join(f"{esc(n)} ×{f:.2f}" for n, f in e["blame"].items()))
				if e.get("scale", 1) < 0.999:
					lines.append(f"every guarded lever scaled ×{e['scale']:.2f}")
				lines.append(f"after: <span style='color:{tone(e.get('coherence'))}'>{pct(e.get('coherence'))}</span>")
			else:
				lines.append(f"<span style='color:{tone(e.get('coherence'))}'>passed at {pct(e.get('coherence'))}</span>: applied as set")
			out.append("<p>" + "<br>".join(lines) + "</p>")
		elif k == "calibration":
			why = "the strongest dose whose test replies stay above " + pct(e.get("target")) + " coherence (" + esc(e.get("by")) + "); its tests are listed just before"
			out.append(f"<p>lever <span style='color:{theme.TEXT}'>{esc(e.get('lever'))}</span>: strength 1 now = ×{e.get('mult', 0):.2f} of the old scale<br>{mute(why)}</p>")
		elif k == "judge":
			rep = e.get("report") or {}
			rows = "".join(f"<tr><td>{esc(n)}</td><td>{r.get('auc', 0):.2f}</td><td>{pct(r.get('good'))}</td><td>{pct(r.get('bad'))}</td></tr>" for n, r in rep.items() if isinstance(r, dict))
			out.append(f"<p>AUC {e.get('auc', 0):.2f} (minimum {e.get('minimum', 0):.2f}): <span style='color:{theme.OK if e.get('accepted') else theme.ERR}'>{'accepted' if e.get('accepted') else 'rejected'}</span> · question '{esc(e.get('variant'))}' · scale {(e.get('anchors') or [0, 1])[0]:.2f}→{(e.get('anchors') or [0, 1])[1]:.2f} · absurdity cap {pct(e.get('cap'))}" + (f" · word salad rated {pct(rep.get('salad_at_full_absurdity'))} at full absurdity" if 'salad_at_full_absurdity' in rep else "") + "</p>")
			if rows:
				out.append(f"<table cellspacing='0' cellpadding='3'><tr>{''.join(f'<th align=left>{mute(h)}</th>' for h in ('question', 'AUC', 'coherent rated', 'salad rated'))}</tr>{rows}</table>")
		elif k == "train":
			out.append(render_train(e, mute))
		elif k == "goal":
			if e.get("state") in ("running", "stopped", "failed"):
				out.append(f"<p>{render_state(e)} {mute(str(len(e.get('rows') or [])) + ' of ' + str(e.get('total')) + ' answers')}</p>")
			out.append(f"<p>match <span style='color:{tone(e.get('match'), 0.66)}'>{pct(e.get('match'))}</span> · sense {pct(e.get('sense'))}" + (f" · goal lever {e['strength']:+.2f}" if e.get("strength") is not None else "") + (f" · vs bare {pct(e['vs_base'])}" if e.get("vs_base") is not None else "") + (f" · pull {pct(e['pull'])}" if e.get("pull") is not None else "") + "</p>")
			for r in e.get("rows") or []:
				out.append(render_goal_row(r, mute))
		elif k == "align":
			rows = "".join(f"<tr><td>{esc(r.get('name'))}</td><td style='color:{theme.CYAN}'>{r.get('target', 0):+.2f}</td><td style='color:{tone(1.0 - abs(r.get('target', 0) - r.get('now', 0)) * 10, 0.5, 0.0)}'>{r.get('now', 0):+.2f}</td><td>{r.get('dose', 0):+.2f}</td><td>{r.get('applied', 0):+.2f}</td></tr>" for r in e.get("rows") or [])
			out.append(f"<p>largest gap between target and measure: {e.get('gap', 0):.2f}" + (" · reached" if e.get("gap", 1) <= 0.05 else "") + "</p>")
			out.append(f"<table cellspacing='0' cellpadding='3'><tr>{''.join(f'<th align=left>{mute(h)}</th>' for h in ('trait', 'target', 'measured', 'dose asked', 'dose applied'))}</tr>{rows}</table>")
			out.append(f"<p>{mute('the next round solves for the doses with the measured effects and the interactions, applies them under the coherence guard, measures again and corrects the effects')}</p>")
		elif k == "matrix":
			moves = sorted((e.get("moves") or {}).items(), key=lambda kv: -abs(kv[1]))
			out.append(f"<p>lever <span style='color:{theme.TEXT}'>{esc(e.get('lever'))}</span> alone at {e.get('dose', 0):+.2f}: change of each measured trait</p>")
			out.append("<p>" + "<br>".join(f"<span style='color:{theme.TEXT if abs(v) >= 0.03 else theme.MUTED}'>{esc(n)}</span> <span style='color:{theme.ACCENT2 if v >= 0 else theme.COOL2}'>{v:+.3f}</span>" for n, v in moves) + "</p>")
			out.append(f"<p>{mute('its own trait should move most; the others are the interactions the alignment accounts for · kept per model, measured again when the lever changes')}</p>")
		elif k == "goal_scan":
			out.append(f"<p>goal <span style='color:{theme.TEXT}'>{esc(e.get('goal'))}</span>: the model reads your target answers with the goal lever at each strength, in the order tried (nothing is written)</p>")
			rows = "".join(f"<tr><td>×{s.get('strength', 0):g}</td><td>{pct(s.get('pull'))}</td><td>{s.get('pull_raw', 0):+.3f}</td><td style='color:{theme.ERR if s.get('broken') else theme.TEXT}'>{'—' if s.get('drop') is None else format(s['drop'], '.2f') + (' broken' if s.get('broken') else '')}</td></tr>" for s in e.get("scan") or [])
			out.append(f"<table cellspacing='0' cellpadding='3'><tr>{''.join(f'<th align=left>{mute(h)}</th>' for h in ('strength', 'pull', 'log-prob per token', 'reading drop'))}</tr>{rows}</table>")
			out.append(f"<p>{mute('pull = how much more likely the targets are than with the bare model, as a share of what the character prompt does · reading drop = how much less likely the bare model replies become (the READ threshold of the guard marks them broken) · seek: from 1, doubled until the pull reaches REACH or the replies break, then halved between the last two')}</p>")
		elif k == "read_gain":
			wr, rd = e.get("written") or {}, e.get("read") or {}
			if e.get("mix"):
				out.append(f"<p>mix <span style='color:{theme.TEXT}'>{esc(e.get('lever'))}</span> (" + ", ".join(f"{esc(n)} {v:+.2f}" for n, v in (e.get("doses") or {}).items()) + f"): written once and compared with its reading · ×{e.get('gain', 1.0):.2f} now, ×{e.get('total', e.get('gain', 1.0)):.2f} on top of the levers' own scales" + (f" · agreement r = {e['corr']:.2f}" if e.get("corr") is not None else "") + "</p>")
			else:
				out.append(f"<p>lever <span style='color:{theme.TEXT}'>{esc(e.get('lever'))}</span> alone at {e.get('dose', 0):+.2f}: profile written once and read on the same prompts · reading scaled ×{e.get('gain', 1.0):.2f}" + (f" · agreement r = {e['corr']:.2f}" if e.get("corr") is not None else "") + "</p>")
			rows = "".join(f"<tr><td>{esc(n)}</td><td>{wr.get(n, 0):+.3f}</td><td>{rd.get(n, 0):+.3f}</td><td>{rd.get(n, 0) * e.get('gain', 1.0):+.3f}</td></tr>" for n in sorted(wr, key=lambda n: -abs(wr[n])))
			out.append(f"<table cellspacing='0' cellpadding='3'><tr>{''.join(f'<th align=left>{mute(h)}</th>' for h in ('trait', 'written', 'read', 'read × scale'))}</tr>{rows}</table>")
			out.append(f"<p>{mute('READ + WRITE: profiles with this lever are read and multiplied by this scale (a mix of levers uses their scales weighted by dose) · kept per model, measured again when the lever changes')}</p>")
		return "".join(out)

	def copy(self):
		e = self.current()
		if e is not None:
			QApplication.clipboard().setText(json.dumps(e, ensure_ascii=False, indent=1))

	def save(self):
		path, _f = QFileDialog.getSaveFileName(self, "Save the trace", os.path.join(config.DATA_DIR, time.strftime("trace_%Y%m%d_%H%M%S.json")), "JSON (*.json)")
		if path:
			with open(path, "w", encoding="utf-8") as f:
				json.dump(self.entries, f, ensure_ascii=False, indent=1)

	def clear(self):
		self.entries.clear()
		self.fill()
