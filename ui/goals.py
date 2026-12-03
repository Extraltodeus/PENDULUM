import os
import time

from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QPainter, QPen, QTextCursor
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu, QMessageBox, QPlainTextEdit, QSpinBox, QSplitter, QVBoxLayout, QWidget

from persona import goals as GO
from persona import optimize as OPT
from ui import eva, theme
from ui.widgets import EvaDialog, Panel, button, full_tip, guard_wheel

PLACEHOLDERS = {"who": "e.g. Bart, a grumpy old sailor who has sailed every sea", "want": "e.g. to find the treasure of his sunken ship", "me": "e.g. his cabin boy, whom he teases but protects"}
WEIGHTS = (("auto", "auto", "the fastest way that fits in the free VRAM, from the sizes of the model and estimated step times"), ("bf16", "bf16", "always a full bf16 copy: fastest steps, the most VRAM (gradient checkpointing or layers in RAM if needed)"), ("quant", "quantized", "the frozen weights stay quantized as in the GGUF and are unpacked on the fly: about 2.4 times slower steps, close to the GGUF size in VRAM"))
CARRIERS = (("vector", "vector", "one direction per layer: light, exported as a control vector"), ("lora", "LoRA", "small trained MLP weights: more precise for names and facts, exported as a LoRA adapter"), ("both", "vector + LoRA", "the two together"))
AS_LEVER_TIP = "make a regular lever from this goal's character (character ↔ default assistant), listed with the other levers (also in the right-click menu of a goal lever)\nthe persona direction the goal already has on this model moves to it; the goal itself is then active only through TRAIN or ALIGN"
TRAIN_CAP = "trains a goal lever on the character's answers · vector, LoRA or both (CARRIER) · a few minutes"
ALIGN_CAP = "a contrast lever (character ↔ default assistant), its strength found by reading and/or the judge (ALIGN BY)"
AS_LEVER_CAP = "a regular lever made from the character, listed with the others · built the first time you move it"
ALIGN_BY = (("read_judge", "READ + JUDGE", "the goal lever is read at many strengths (almost free: the model reads your target answers, nothing is written), then the judge checks only the best few strengths, with the coherence guard, and keeps the best one that still makes sense"), ("read", "READ", "the strength is picked by reading alone: the smallest one that reaches the REACH share of the strongest pull; then a normal CHECK (with the coherence guard, and the judge if there is one)\nworks without a judge and with models that refuse to write the targets: reading does not ask for their opinion"), ("judge", "JUDGE", "the former way: the model answers at 0 / 0.5 / 1 / 1.5 and the judge scores each answer (needs a judge)"))
JUDGE_TEXT = {"ready": "ready", "loading": "loading…", "rejected": "rejected by its self-test", "no_vram": "not enough free VRAM", "error": "error"}


class Rule(QWidget):
	def __init__(self, parent=None):
		super().__init__(parent)
		self.setFixedWidth(9)

	def paintEvent(self, _e):
		p = QPainter(self)
		x = self.width() / 2
		p.setPen(eva.pen(theme.ACCENT, 60, 1.0, Qt.PenStyle.DotLine) if eva.on() else QPen(theme.qc(theme.LINE2), 1))
		p.drawLine(QPointF(x, 3), QPointF(x, self.height() - 3))
		p.end()


def pct(v):
	return "—" if v is None else f"{v:.0%}"


def score_color(v, good=0.66, bad=0.4):
	if v is None:
		return theme.DIM
	if eva.on():
		return theme.PHOSPHOR if v >= good else (theme.AMBER if v >= bad else theme.ALARM)
	return theme.OK if v >= good else (theme.WARN if v >= bad else theme.ERR)


class QAEditor(QWidget):
	counted = Signal()
	NOTE = "one per line: question | expected answer · or blocks: @@ SYSTEM / @@ QUESTION / @@ ANSWER (any length, several lines)"
	HEIGHT = 300

	def __init__(self, parent=None):
		super().__init__(parent)
		self.data = []
		self.cur = -1
		self.filling = False
		lay = QVBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		lay.setSpacing(3)
		head = QHBoxLayout()
		title = QLabel("CUSTOM QUESTIONS   ·   asked as written, each with the answer you expect (and, if you want, its own system prompt)")
		theme.tag_font(title, 7.5)
		title.setStyleSheet(f"color: {theme.MUTED};")
		head.addWidget(title, 1)
		self.count = QLabel("")
		self.count.setFont(theme.mono(7.5))
		self.count.setStyleSheet(f"color: {theme.MUTED};")
		head.addWidget(self.count)
		b_add = button("+ QUESTION", "add a question and the answer you expect")
		b_add.clicked.connect(self.new_item)
		self.b_bulk = button("BULK…", "all the questions as text\nshort ones, one per line: question | expected answer\nlong ones, with several lines or a system prompt: blocks starting with @@ SYSTEM (optional), @@ QUESTION and @@ ANSWER\nopens with the current ones written in it: edit them all at once, copy them, or paste new ones (handy to have an LLM write them)")
		self.b_bulk.setCheckable(True)
		self.b_bulk.toggled.connect(self._bulk)
		head.addWidget(b_add)
		head.addWidget(self.b_bulk)
		lay.addLayout(head)
		self.split = QSplitter(Qt.Orientation.Horizontal)
		self.split.setChildrenCollapsible(False)
		self.split.setHandleWidth(7)
		self.list = QListWidget()
		self.list.setFont(theme.mono(8))
		self.list.setWordWrap(False)
		self.list.setTextElideMode(Qt.TextElideMode.ElideRight)
		self.list.setMinimumWidth(180)
		self.list.currentRowChanged.connect(self.pick)
		self.split.addWidget(self.list)
		ed = QWidget()
		el = QVBoxLayout(ed)
		el.setContentsMargins(4, 0, 0, 0)
		el.setSpacing(2)
		self.edits = {}
		for key, label, hint, stretch in (("system", "SYSTEM PROMPT (optional)", "the system prompt this question is asked with, e.g. a long set of rules\nempty: the dialogue's system prompt for CHECK, none for the readings", 1), ("q", "QUESTION", "the question, as long as you want", 2), ("target", "EXPECTED ANSWER", "the answer you expect, as long as you want (markdown, several lines…)", 3)):
			cap = QLabel(label)
			theme.tag_font(cap, 7.5)
			cap.setStyleSheet(f"color: {theme.MUTED};")
			el.addWidget(cap)
			e = QPlainTextEdit()
			e.setFont(theme.mono(8.5))
			e.setPlaceholderText(hint)
			e.textChanged.connect(lambda k=key: self.edited(k))
			el.addWidget(e, stretch)
			self.edits[key] = e
		row = QHBoxLayout()
		row.setSpacing(4)
		self.pos = QLabel("")
		self.pos.setFont(theme.mono(7.5))
		self.pos.setStyleSheet(f"color: {theme.MUTED};")
		row.addWidget(self.pos, 1)
		self.b_up = button("↑", "move this question up")
		self.b_down = button("↓", "move this question down")
		self.b_copy = button("DUPLICATE", "add a copy of this question right after it")
		self.b_drop = button("REMOVE", "remove this question")
		for b, fn in ((self.b_up, lambda: self.move(-1)), (self.b_down, lambda: self.move(1)), (self.b_copy, self.duplicate), (self.b_drop, self.remove)):
			b.clicked.connect(fn)
			row.addWidget(b)
		el.addLayout(row)
		self.editor = ed
		self.split.addWidget(ed)
		self.split.setStretchFactor(0, 2)
		self.split.setStretchFactor(1, 5)
		self.split.setSizes([260, 640])
		lay.addWidget(self.split, 1)
		self.bulk = QWidget()
		bl = QVBoxLayout(self.bulk)
		bl.setContentsMargins(0, 2, 0, 0)
		bl.setSpacing(3)
		self.text = QPlainTextEdit()
		self.text.setFont(theme.mono(8.5))
		self.text.setPlaceholderText("What is your ship called? | the Rusty Gull\nWhere were you born? | in Saint-Malo\n\nor, for long ones:\n@@ SYSTEM\n(optional) rules the question is asked with\n@@ QUESTION\nthe question, several lines if you want\n@@ ANSWER\nthe expected answer, several lines if you want")
		self.text.setMinimumHeight(160)
		bl.addWidget(self.text, 1)
		row = QHBoxLayout()
		self.note = QLabel(self.NOTE)
		self.note.setFont(theme.mono(7.5))
		self.note.setStyleSheet(f"color: {theme.MUTED};")
		self.note.setMinimumWidth(40)
		row.addWidget(self.note, 1)
		b_text = button("ROWS → TEXT", "write the current questions here again\nwhen the text box holds other lines, it asks first (and Ctrl+Z brings them back)")
		b_text.clicked.connect(self.to_text)
		b_copy = button("COPY", "copy the text to the clipboard")
		b_copy.clicked.connect(self.copy_text)
		b_rep = button("REPLACE ALL", "the questions become exactly these (the current ones are replaced)")
		b_rep.clicked.connect(self.replace_text)
		b_imp = button("ADD", "add these after the current questions (questions already there are skipped)", accent=True)
		b_imp.clicked.connect(self.import_text)
		for b in (b_text, b_copy, b_rep, b_imp):
			row.addWidget(b)
		bl.addLayout(row)
		self.bulk.setVisible(False)
		lay.addWidget(self.bulk, 1)
		self.show_item()

	def _bulk(self, on):
		if on and self.data and not self.text.toPlainText().strip():
			self.to_text()
		self.bulk.setVisible(on)
		self.split.setVisible(not on)
		self._fit()
		if on:
			self.text.setFocus()

	def _fit(self):
		n = len(self.data)
		self.count.setText(f"{n} question{'s' if n != 1 else ''}  " if n else "")
		self.counted.emit()

	def want_height(self):
		return self.HEIGHT

	def label(self, c):
		first = lambda s: (s or "").strip().splitlines()[0] if (s or "").strip() else ""
		q, a = first(c["q"]) or "(no question yet)", first(c["target"]) or "(no answer yet)"
		return ("⚙ " if c.get("system", "").strip() else "") + q + chr(10) + "   → " + a

	def tip(self, c):
		cut = lambda s, n=400: s if len(s) <= n else s[:n] + "…"
		return (f"SYSTEM: {cut(c['system'].strip(), 200)}" + chr(10) * 2 if c.get("system", "").strip() else "") + f"Q: {cut(c['q'].strip())}" + chr(10) * 2 + f"A: {cut(c['target'].strip())}"

	def refresh_row(self, i):
		it = self.list.item(i)
		if it is not None:
			it.setText(self.label(self.data[i]))
			it.setToolTip(self.tip(self.data[i]))
			bad = bool(self.data[i]["q"].strip()) != bool(self.data[i]["target"].strip())
			it.setForeground(theme.qc(theme.WARN if bad else theme.TEXT))

	def rebuild(self, keep=None):
		self.list.blockSignals(True)
		self.list.clear()
		for i, c in enumerate(self.data):
			self.list.addItem(QListWidgetItem(""))
			self.refresh_row(i)
		self.list.blockSignals(False)
		i = min(len(self.data) - 1, self.cur if keep is None else keep)
		self.cur = -1
		self.list.setCurrentRow(i)
		if i < 0:
			self.show_item()
		self._fit()

	def pick(self, i):
		self.cur = i
		self.show_item()

	def show_item(self):
		on = 0 <= self.cur < len(self.data)
		self.filling = True
		for k, e in self.edits.items():
			e.setPlainText(self.data[self.cur].get(k, "") if on else "")
			e.setEnabled(on)
		self.filling = False
		for b in (self.b_up, self.b_down, self.b_copy, self.b_drop):
			b.setEnabled(on)
		self.b_up.setEnabled(on and self.cur > 0)
		self.b_down.setEnabled(on and self.cur < len(self.data) - 1)
		self.pos.setText(f"question {self.cur + 1} of {len(self.data)}" if on else "no custom question yet · + QUESTION, or BULK… to paste many")

	def edited(self, key):
		if self.filling or not 0 <= self.cur < len(self.data):
			return
		self.data[self.cur][key] = self.edits[key].toPlainText()
		self.refresh_row(self.cur)

	def new_item(self):
		self.add_item({"q": "", "target": "", "system": ""})
		self.edits["q"].setFocus()

	def add_item(self, c, at=None):
		at = len(self.data) if at is None else at
		self.data.insert(at, {"q": c.get("q", ""), "target": c.get("target", ""), "system": c.get("system", "")})
		self.rebuild(at)

	def duplicate(self):
		if 0 <= self.cur < len(self.data):
			self.add_item(dict(self.data[self.cur]), self.cur + 1)

	def remove(self):
		if 0 <= self.cur < len(self.data):
			del self.data[self.cur]
			self.rebuild(min(self.cur, len(self.data) - 1))

	def move(self, step):
		i, j = self.cur, self.cur + step
		if 0 <= i < len(self.data) and 0 <= j < len(self.data):
			self.data[i], self.data[j] = self.data[j], self.data[i]
			self.rebuild(j)

	def set_items(self, items):
		self.data = [{"q": c.get("q", ""), "target": c.get("target", ""), "system": c.get("system", "")} for c in items or []]
		self.cur = 0 if self.data else -1
		self.rebuild(self.cur)

	def items(self):
		out = []
		for c in self.data:
			q, a, s = c["q"].strip(), c["target"].strip(), c.get("system", "").strip()
			if q and a:
				out.append({"q": q, "target": a, **({"system": s} if s else {})})
		return out

	def incomplete(self):
		return sum(1 for c in self.data if bool(c["q"].strip()) != bool(c["target"].strip()))

	def to_text(self):
		text = GO.custom_text({"custom": self.items()})
		now = self.text.toPlainText().strip()
		other = bool(now) and now != text.strip()
		if other:
			box = QMessageBox(QMessageBox.Icon.Question, "Rows → text", "The text box holds text that is not the current questions.\n\nReplace it with the current questions?\n(Ctrl+Z in the text box brings it back)", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, self)
			box.setStyleSheet(theme.STYLE)
			box.setDefaultButton(QMessageBox.StandardButton.Cancel)
			if box.exec() != QMessageBox.StandardButton.Yes:
				return
		cur = self.text.textCursor()
		cur.select(QTextCursor.SelectionType.Document)
		cur.insertText(text)
		self.say((f"{len(self.items())} questions written above · edit them, then REPLACE ALL" + (" · Ctrl+Z brings the previous text back" if other else "")) if self.items() else self.NOTE)

	def say(self, text, color=None):
		self.note.setText(text)
		self.note.setToolTip(text)
		self.note.setStyleSheet(f"color: {color or theme.MUTED};")

	def copy_text(self):
		text = self.text.toPlainText()
		QGuiApplication.clipboard().setText(text)
		self.say(f"{len(text)} characters copied", theme.OK)

	def parsed(self):
		text = self.text.toPlainText()
		items = GO.parse_custom(text)
		left = [] if GO.blocks(text) else [l for l in text.splitlines() if l.strip() and GO.split_qa(l) is None]
		return items, left

	def replace_text(self):
		items, left = self.parsed()
		seen, keep = set(), []
		for c in items:
			if c["q"].lower() not in seen:
				seen.add(c["q"].lower())
				keep.append(c)
		if not keep:
			self.say("nothing to use: write lines like question | expected answer, or @@ QUESTION / @@ ANSWER blocks", theme.WARN)
			return
		self.set_items(keep)
		self.text.setPlainText(chr(10).join(left))
		self.say(f"{len(keep)} questions" + (f" · {len(left)} line{'s' if len(left) != 1 else ''} without a | separator, left above" if left else ""), theme.WARN if left else theme.OK)

	def import_text(self):
		items, left = self.parsed()
		have = {c["q"].strip().lower() for c in self.data}
		added = dup = 0
		for c in items:
			if c["q"].lower() in have:
				dup += 1
				continue
			have.add(c["q"].lower())
			self.data.append({"q": c["q"], "target": c["target"], "system": c.get("system", "")})
			added += 1
		self.rebuild(len(self.data) - 1 if added else None)
		self.text.setPlainText(chr(10).join(left))
		self.say(f"{added} added" + (f" · {dup} already there" if dup else "") + (f" · {len(left)} line{'s' if len(left) != 1 else ''} without a | separator, left above" if left else ""), theme.WARN if left else theme.OK)


class GoalsDialog(EvaDialog):
	saved = Signal(object)
	compare_changed = Signal(bool)
	read_changed = Signal(object)
	check = Signal(object)
	align = Signal(object)
	optimize = Signal(object)
	reuse_wanted = Signal(object)
	reuse = Signal(str, str, object)
	delete = Signal(str)
	stop = Signal()
	as_lever = Signal(str)
	trace_wanted = Signal(str)

	def __init__(self, goals, parent=None):
		super().__init__(parent)
		self.setWindowTitle("Goals")
		self.setStyleSheet(theme.STYLE)
		self.setMinimumSize(860, 640)
		self.goals = list(goals)
		self.current = ""
		self.busy = False
		self.trials = []
		lay = QVBoxLayout(self)
		lay.setSpacing(6)
		lay.addWidget(self.frameless("GOALS", "WHO ARE YOU?  WHAT DO YOU WANT?  WHO AM I TO YOU?"))
		info = QLabel("Write who the model should be, then TRAIN: the model, prompted with your character, answers a few dozen questions (the judge keeps its best answers), then a goal lever is trained so that the bare model answers like it, and the judge checks the result. It takes a few minutes (a trainable copy of the model is loaded in torch meanwhile). CHECK only asks the questions with the active levers: the judge checks that each answer makes sense, then that it matches your target. ALIGN is the older, lighter way: a contrast lever whose strength is picked by reading your targets and/or from the judge's scores (ALIGN BY). PULL: how much the active levers make the model read your targets as likely, next to what your character prompt does.")
		info.setFont(theme.mono(7.5))
		info.setStyleSheet(f"color: {theme.MUTED};")
		info.setWordWrap(True)
		lay.addWidget(info)
		self.judge_label = QLabel("")
		self.judge_label.setFont(theme.mono(8))
		self.judge_label.setWordWrap(True)
		lay.addWidget(self.judge_label)
		row = QHBoxLayout()
		self.pick = guard_wheel(QComboBox())
		self.pick.setFont(theme.mono(8.5))
		self.pick.setMinimumWidth(220)
		self.pick.activated.connect(self._picked)
		b_new = button("NEW", "start a new goal")
		b_new.clicked.connect(self.new)
		self.b_dup = button("DUPLICATE", "save a copy of this goal under a new name (what is written below, unsaved edits included) and switch to it")
		self.b_dup.clicked.connect(self._duplicate)
		self.b_ren = button("RENAME…", "rename this goal (only its name: its lever and results stay)")
		self.b_ren.clicked.connect(self._rename)
		self.name = QLineEdit()
		self.name.setFont(theme.mono(8.5))
		self.name.setPlaceholderText("goal name, e.g. Captain Bart")
		for w, s in ((self._label("GOAL"), 0), (self.pick, 2), (b_new, 0), (self.b_dup, 0), (self.b_ren, 0), (self._label("NAME"), 0), (self.name, 3)):
			row.addWidget(w, s)
		lay.addLayout(row)
		self.fields = {}
		for key in GO.KEYS:
			lay.addWidget(self._label(GO.LABELS[key].upper()))
			e = QPlainTextEdit()
			e.setFont(theme.mono(8.5))
			e.setPlaceholderText(PLACEHOLDERS[key])
			e.setFixedHeight(46)
			lay.addWidget(e)
			self.fields[key] = e
		self.qa = QAEditor()
		self.split = QSplitter(Qt.Orientation.Vertical)
		self.split.setChildrenCollapsible(False)
		self.split.setHandleWidth(7)
		self.split.addWidget(self.qa)
		low = QWidget()
		lay_low = QVBoxLayout(low)
		lay_low.setContentsMargins(0, 2, 0, 0)
		lay_low.setSpacing(6)
		self.split.addWidget(low)
		self.split.setStretchFactor(1, 1)
		self.split.splitterMoved.connect(self._qa_moved)
		self.split.handle(1).setToolTip("drag to give the custom questions more or less room")
		self.qa_sized = False
		self.qa_bulk = False
		self.qa.counted.connect(lambda: QTimer.singleShot(0, self._qa_fit))
		lay.addWidget(self.split, 1)
		btns = QHBoxLayout()
		self.b_delete = button("DELETE", "delete this goal (its lever too)")
		self.b_delete.clicked.connect(self._delete)
		self.b_stop = button("STOP", "stop the check or the alignment (Esc in the main window)")
		self.b_stop.clicked.connect(self.stop.emit)
		self.b_save = button("SAVE", "save the goal (changing a target rebuilds its lever)")
		self.b_save.clicked.connect(self._save)
		self.b_check = button("CHECK", "ask the three questions with the active levers and let the judge score the answers")
		self.b_check.clicked.connect(lambda: self._run(self.check))
		self.b_align = button("ALIGN", "lighter: build a contrast lever (your character against the default assistant), try it at several strengths and keep the best one that still makes sense\nhow the strength is picked: ALIGN BY below (READ + JUDGE, READ or JUDGE)")
		self.b_align.clicked.connect(lambda: self._run(self.align))
		self.b_optimize = button("TRAIN", "train a goal lever so that the bare model answers like the model prompted with your character, then check it (a few minutes)", accent=True)
		self.b_optimize.clicked.connect(self._optimize)
		self.b_reuse = button("REUSE A TRAINING…", "use what TRAIN made for this goal on another model of the same architecture (same layers and width)\nits LoRA or vector is copied here as it is, then measured on the loaded model: it may work less well than there\nthe other model keeps its own")
		self.b_reuse.clicked.connect(self._reuse)
		self.b_as_lever = button("AS A LEVER", AS_LEVER_TIP)
		self.b_as_lever.clicked.connect(self._as_lever)
		self.twins = {}
		self.o_layers = guard_wheel(QComboBox())
		self.o_layers.addItems(list(OPT.LAYER_MODES))
		self.o_layers.setToolTip("layers the goal is trained on, for the vector and the LoRA alike:\nearly = the first 9 layers of the workspace band (best for a vector in the tests)\nband = the whole band (default for a LoRA: more room for names and facts, about the same training time)\nmiddle = 9 layers around its middle\nchanging the carrier picks its default until you choose the layers yourself")
		self.layers_auto = True
		self.o_layers.activated.connect(self._layers_picked)
		self.o_steps = guard_wheel(QSpinBox())
		self.o_steps.setRange(20, 1000)
		self.o_steps.setSingleStep(10)
		self.o_steps.setValue(OPT.DEFAULTS["steps"])
		self.o_steps.setToolTip("training steps (~2 s each on a 4B model)")
		self.o_lam = guard_wheel(QDoubleSpinBox())
		self.o_lam.setRange(0.0, 10.0)
		self.o_lam.setSingleStep(0.1)
		self.o_lam.setDecimals(2)
		self.o_lam.setValue(OPT.DEFAULTS["lam"])
		self.o_lam.setToolTip("PRESERVATION: how hard the training protects the model's normal behavior\nwhile the goal is learned, a neutral text that has nothing to do with the character must keep being predicted as before:\nthis number weighs that penalty (the drift on the neutral text, a KL divergence) against learning the character's answers\nhigher = the model stays itself outside the role (fewer side effects), but the goal sinks in less\nlower = the goal sinks in more, with more risk of odd or off-topic text\n1 = default · LoRA: used as set · vector: starting value, then adjusted during training to hold the drift near a fixed level")
		self.o_samples = guard_wheel(QSpinBox())
		self.o_samples.setRange(1, 6)
		self.o_samples.setValue(OPT.DEFAULTS["samples"])
		self.o_samples.setToolTip("answers of the character kept for each teaching prompt\nwith a judge, the identity questions get one more draw and the judge keeps the best ones")
		self.o_carrier = guard_wheel(QComboBox())
		for key, label, tip in CARRIERS:
			self.o_carrier.addItem(label, key)
			self.o_carrier.setItemData(self.o_carrier.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
		self.o_carrier.setCurrentIndex(max(0, self.o_carrier.findData(OPT.DEFAULTS["carrier"])))
		self.o_layers.setCurrentText(OPT.LAYER_DEFAULT[OPT.DEFAULTS["carrier"]])
		self.o_carrier.currentIndexChanged.connect(self._carrier_changed)
		self.o_carrier.setToolTip("what carries the goal:\nvector: one direction per layer, added to the model's thoughts (light, exported as a control vector)\nLoRA: small trained weights in the MLP of the same layers (more precise for names and facts, exported as a LoRA adapter)\nboth: the two together")
		self.o_weights = guard_wheel(QComboBox())
		for key, label, tip in WEIGHTS:
			self.o_weights.addItem(label, key)
			self.o_weights.setItemData(self.o_weights.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
		self.o_weights.setToolTip("how the trainable copy of the model holds its weights:\nauto = the fastest way that fits in the free VRAM (default)\nbf16 = full bf16 copy: fastest steps, needs the most VRAM\nquantized = frozen weights kept quantized as in the GGUF and unpacked on the fly: about 2.4 times slower steps, but close to the GGUF size in VRAM (the llama.cpp copy can often stay loaded)\nthe result is the same, only speed and memory change")
		self.o_source = guard_wheel(QComboBox())
		self.o_source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
		self.o_source.setMinimumContentsLength(14)
		self.o_source.addItem("this model", "")
		self.o_source.setToolTip("whose weights TRAIN works on: this model, or another one with the same architecture, layers and width\nthe answers to learn still come from the loaded model, and the result is measured on it\na safetensors model is converted to GGUF first (once)")
		full_tip(self.o_source)
		self.o_source.setEnabled(False)
		self.want_source = ""
		self.o_source.activated.connect(lambda _i: setattr(self, "want_source", self.o_source.currentData() or ""))
		for w in (self.o_layers, self.o_steps, self.o_lam, self.o_samples, self.o_carrier, self.o_weights, self.o_source):
			w.setFont(theme.mono(8))
		self.compare = QCheckBox("compare with the bare model")
		self.compare.setFont(theme.mono(8))
		self.compare.setToolTip("CHECK with active levers also asks the model without them, and the judge says which answer matches your target better (easier for small judges)")
		self.compare.toggled.connect(self.compare_changed.emit)
		self.r_pull = QCheckBox("PULL: read your targets")
		self.r_pull.setFont(theme.mono(8))
		self.r_pull.setChecked(GO.READ_DEFAULTS["pull"])
		self.r_pull.setToolTip("CHECK also reads each target answer with the active levers and the system prompt (almost free: nothing is written)\nPULL = how much more likely your target becomes than with the bare model, as a share of how much your character prompt makes it likely (100% = as much as the model prompted with the character)\nit shows the direction even when the answers do not say it yet, and a model that refuses to write something still reads it")
		self.r_align = guard_wheel(QComboBox())
		for key, label, tip in ALIGN_BY:
			self.r_align.addItem(label, key)
			self.r_align.setItemData(self.r_align.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
		self.r_align.setToolTip("how ALIGN picks the strength of the goal lever:\n" + "\n".join(f"{label}: {tip}" for _k, label, tip in ALIGN_BY))
		self.r_step = guard_wheel(QSpinBox())
		self.r_step.setRange(1, 8)
		self.r_step.setValue(GO.READ_DEFAULTS["halvings"])
		self.r_step.setToolTip("READ and READ + JUDGE seek the strength of the goal lever: it is read at 1, then doubled (2, 4, 8…) until it pulls REACH of the character's pull, pulls less than the step before, or the replies break (reading drop past the coherence guard's READ threshold)\nthe answer is then between the last two: this many more readings narrow it down (more = finer, ~1-2 s each)\nthe strength found is folded into the lever: dose 1 then means that strength")
		self.r_verify = guard_wheel(QSpinBox())
		self.r_verify.setRange(1, 6)
		self.r_verify.setValue(GO.READ_DEFAULTS["verify"])
		self.r_verify.setToolTip("READ + JUDGE: how many strengths the judge checks, from half the strength found by reading up to it")
		self.r_reach = guard_wheel(QSpinBox())
		self.r_reach.setRange(30, 100)
		self.r_reach.setSuffix(" %")
		self.r_reach.setValue(int(GO.READ_DEFAULTS["reach"] * 100))
		self.r_reach.setToolTip("how much the goal lever must pull, as a share of the pull of the model prompted with your character (100% = as much)\nthe seek keeps the smallest strength that reaches it; when the pull fades or the replies break first, the strength of the strongest pull\nlower = gentler levers, higher = closer to the target (the pull keeps rising even when the answers start to break: the reading drop, the judge and the guard watch that)")
		for w in (self.r_align, self.r_step, self.r_verify, self.r_reach):
			w.setFont(theme.mono(8))
		self.r_pull.toggled.connect(self._read_changed)
		self.r_align.currentIndexChanged.connect(self._read_changed)
		for w in (self.r_step, self.r_verify, self.r_reach):
			w.valueChanged.connect(self._read_changed)
		self.reading = False
		btns.addWidget(self.b_delete)
		btns.addSpacing(8)
		btns.addWidget(self.b_save)
		btns.addStretch(1)
		btns.addWidget(self.compare)
		btns.addSpacing(12)
		btns.addWidget(self.r_pull)
		btns.addSpacing(8)
		btns.addWidget(self.b_check)
		btns.addWidget(self.b_stop)
		lay_low.addLayout(btns)
		self.add_box = Panel("ADD LEVERS")
		self.add_box.set_info("three ways to turn this goal into a lever")
		trio = QHBoxLayout()
		trio.setSpacing(12)
		train = ((("CARRIER", self.o_carrier), ("STEPS", self.o_steps)), (("LAYERS", self.o_layers), ("ANSWERS", self.o_samples)), (("WEIGHTS", self.o_weights), ("PRESERVATION", self.o_lam)), (("TRAIN ON", self.o_source),))
		align = ((("ALIGN BY", self.r_align), ("REACH", self.r_reach)), (("HALVINGS", self.r_step), ("JUDGED", self.r_verify)))
		self.caps = {}
		for i, (b, text, rows, stretch) in enumerate(((self.b_optimize, TRAIN_CAP, train, 5), (self.b_align, ALIGN_CAP, align, 4), (self.b_as_lever, AS_LEVER_CAP, (), 3))):
			if i:
				trio.addWidget(Rule())
			col = QVBoxLayout()
			col.setSpacing(4)
			col.addWidget(b)
			cap = QLabel(text)
			cap.setFont(theme.mono(7.5))
			cap.setStyleSheet(f"color: {theme.MUTED};")
			cap.setWordWrap(True)
			col.addWidget(cap)
			col.addSpacing(4)
			self.caps[b] = cap
			form = QGridLayout()
			form.setHorizontalSpacing(6)
			form.setVerticalSpacing(4)
			for r, pairs in enumerate(rows):
				for k, (label, w) in enumerate(pairs):
					l = self._label(label)
					l.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
					form.addWidget(l, r, k * 2)
					form.addWidget(w, r, k * 2 + 1)
					if isinstance(w, QComboBox):
						w.setMinimumWidth(w.sizeHint().width())
			form.setColumnStretch(1, 3)
			form.setColumnStretch(3, 2)
			col.addLayout(form)
			if b is self.b_optimize:
				col.addWidget(self.b_reuse)
			col.addStretch(1)
			trio.addLayout(col, stretch)
		tall = max(b.sizeHint().height() for b in self.caps)
		for b in self.caps:
			b.setMinimumHeight(tall)
		self.add_box.body.addLayout(trio)
		lay_low.addWidget(self.add_box)
		self.scan = []
		self.status = QLabel("")
		self.status.setFont(theme.mono(8.5, True))
		self.status.setWordWrap(True)
		self.b_trace = button("TRACE", "what this goal wrote last, as it comes: its teaching answers, its training and the answers of its checks (Ctrl+T opens TRACE too)")
		self.b_trace.clicked.connect(lambda: self.trace_wanted.emit(self.current))
		line = QHBoxLayout()
		line.addWidget(self.status, 1)
		line.addWidget(self.b_trace, 0, Qt.AlignmentFlag.AlignTop)
		lay_low.addLayout(line)
		self.trials_label = QLabel("")
		self.trials_label.setFont(theme.mono(8))
		self.trials_label.setWordWrap(True)
		self.trials_label.setStyleSheet(f"color: {theme.MUTED};")
		lay_low.addWidget(self.trials_label)
		lay_low.addStretch(1)
		self.set_goals(self.goals)
		self.set_judge({"state": "off"}, "")
		self._enable()
		room = QGuiApplication.primaryScreen().availableGeometry().height() - 60
		self.resize(1080, max(640, min(900, room)))

	def _qa_moved(self, *_a):
		self.qa_sized = True

	def _qa_fit(self):
		total = sum(self.split.sizes())
		if total <= 0:
			return
		bulk = self.qa.b_bulk.isChecked()
		if self.qa_sized and bulk == self.qa_bulk:
			return
		self.qa_bulk = bulk
		top = max(self.qa.minimumSizeHint().height(), min(self.qa.want_height(), total - 220))
		self.split.setSizes([top, total - top])

	def showEvent(self, e):
		super().showEvent(e)
		QTimer.singleShot(0, self._qa_fit)

	def free_id(self, name, skip=""):
		base = GO.make(name, "", "", "")["id"]
		taken = {g["id"] for g in self.goals if g["id"] != skip}
		gid, k = base, 2
		while gid in taken:
			gid, k = f"{base}_{k}", k + 1
		return gid

	def _duplicate(self):
		v = self.values()
		if not v["name"]:
			self.set_status("give the goal a name first", theme.WARN)
			return
		names = {g["name"].strip().lower() for g in self.goals}
		name, k = f"{v['name']} copy", 2
		while name.strip().lower() in names:
			name, k = f"{v['name']} copy {k}", k + 1
		new = {**v, "name": name, "id": self.free_id(name)}
		if not self.valid(new):
			return
		self.current = new["id"]
		self.name.setText(name)
		self.saved.emit(new)
		self.trials = []
		self.trials_label.setText("")
		self.set_status(f"copy saved as {name}: the original stays as it was", theme.OK)

	def _rename(self):
		g = next((g for g in self.goals if g["id"] == self.current), None)
		if g is None:
			self.set_status("nothing to rename yet: save the goal first (its name is the NAME field)", theme.WARN)
			return
		dlg = QInputDialog(self)
		dlg.setWindowTitle("Rename goal")
		dlg.setLabelText(f"new name for the goal '{g['name']}'")
		dlg.setTextValue(g["name"])
		dlg.setStyleSheet(theme.STYLE)
		if not dlg.exec():
			return
		name = dlg.textValue().strip()
		if not name or name == g["name"]:
			return
		if any(x["name"].strip().lower() == name.lower() and x["id"] != g["id"] for x in self.goals):
			self.set_status(f"another goal is already called {name}", theme.WARN)
			return
		self.name.setText(name)
		self.saved.emit({**g, "name": name, "custom": list(g.get("custom") or [])})
		self.set_status(f"renamed to {name} (lever and results kept)", theme.OK)

	def _label(self, text):
		l = QLabel(text)
		theme.tag_font(l, 7.5)
		l.setStyleSheet(f"color: {theme.MUTED};")
		return l

	def restyle(self):
		self.setStyleSheet(theme.STYLE)
		theme.refont(self)
		self.fit_margins()
		self.update()

	def values(self):
		v = {"id": self.current, "name": self.name.text().strip(), **{k: e.toPlainText().strip() for k, e in self.fields.items()}, "custom": self.qa.items()}
		if not v["id"]:
			v["id"] = self.free_id(v["name"]) if v["name"] else ""
		return v

	def valid(self, v):
		if not v["name"]:
			self.set_status("give the goal a name", theme.WARN)
			return False
		if self.qa.incomplete():
			self.set_status(f"{self.qa.incomplete()} custom question(s) without their answer (or the reverse): fill them in or remove them", theme.WARN)
			return False
		if not any(v[k] for k in GO.KEYS) and not v["custom"]:
			self.set_status("write at least one target answer", theme.WARN)
			return False
		return True

	def dirty(self, v):
		g = next((g for g in self.goals if g["id"] == v["id"]), None)
		return g is None or any((g.get(k) or "") != v[k] for k in ("name",) + GO.KEYS) or (g.get("custom") or []) != v["custom"]

	def _save(self):
		v = self.values()
		if self.valid(v):
			self.current = v["id"]
			self.saved.emit(v)

	def _run(self, signal):
		v = self.values()
		if not self.valid(v):
			return
		if self.dirty(v):
			self.saved.emit(v)
		self.current = v["id"]
		self._select(self.current)
		self.trials = []
		self.scan = []
		self.trials_label.setText("")
		self.set_status("asking the model…", theme.ACCENT2)
		signal.emit(v)

	def read_options(self):
		return {"pull": self.r_pull.isChecked(), "align": self.r_align.currentData() or "read_judge", "halvings": int(self.r_step.value()), "verify": int(self.r_verify.value()), "reach": round(self.r_reach.value() / 100.0, 3)}

	def set_read_options(self, opts):
		r = {**GO.READ_DEFAULTS, **(opts or {})}
		self.reading = True
		self.r_pull.setChecked(bool(r["pull"]))
		self.r_align.setCurrentIndex(max(0, self.r_align.findData(r["align"])))
		self.r_step.setValue(int(r["halvings"]))
		self.r_verify.setValue(int(r["verify"]))
		self.r_reach.setValue(int(round(float(r["reach"]) * 100)))
		self.reading = False
		self._read_enable()

	def _read_enable(self):
		mode = self.r_align.currentData()
		self.r_step.setEnabled(mode != "judge")
		self.r_verify.setEnabled(mode == "read_judge")
		self.r_reach.setEnabled(mode != "judge")

	def _read_changed(self, *_a):
		self._read_enable()
		if not self.reading:
			self.read_changed.emit(self.read_options())

	def _layers_picked(self, _i=0):
		self.layers_auto = self.o_layers.currentText() == OPT.LAYER_DEFAULT.get(self.o_carrier.currentData() or "lora")

	def _carrier_changed(self, _i=0):
		if self.layers_auto:
			self.o_layers.setCurrentText(OPT.LAYER_DEFAULT.get(self.o_carrier.currentData() or "lora", "early"))

	def options(self):
		return {"source": self.o_source.currentData() or "", "layers": self.o_layers.currentText(), "layers_auto": self.layers_auto, "steps": int(self.o_steps.value()), "lam": round(float(self.o_lam.value()), 3), "samples": int(self.o_samples.value()), "draws": int(self.o_samples.value()) + 1, "carrier": self.o_carrier.currentData() or "vector", "weights": self.o_weights.currentData() or "auto"}

	def set_options(self, opts):
		if not opts:
			return
		self.layers_auto = bool(opts.get("layers_auto", opts.get("layers") in (None, "", "early")))
		if opts.get("carrier") in OPT.CARRIERS:
			self.o_carrier.setCurrentIndex(max(0, self.o_carrier.findData(opts["carrier"])))
		if self.o_weights.findData(opts.get("weights")) >= 0:
			self.o_weights.setCurrentIndex(self.o_weights.findData(opts["weights"]))
		if not self.layers_auto and opts.get("layers") in OPT.LAYER_MODES:
			self.o_layers.setCurrentText(opts["layers"])
		else:
			self._carrier_changed()
		self.want_source = opts.get("source") or ""
		self.o_source.setCurrentIndex(max(0, self.o_source.findData(self.want_source)))
		for key, w in (("steps", self.o_steps), ("lam", self.o_lam), ("samples", self.o_samples)):
			if opts.get(key) is not None:
				w.setValue(opts[key])

	def _optimize(self):
		v = self.values()
		if not self.valid(v):
			return
		if self.dirty(v):
			self.saved.emit(v)
		self.current = v["id"]
		self._select(self.current)
		self.trials = []
		self.trials_label.setText("")
		self._t_step = None
		self.set_status("the character answers the teaching prompts…", theme.ACCENT2)
		self.optimize.emit({**v, "options": self.options()})

	def _delete(self):
		g = next((g for g in self.goals if g["id"] == self.current), None)
		if g is None:
			self.new()
			return
		if QMessageBox.question(self, "Delete goal", f"Delete the goal '{g['name']}' and its lever?") != QMessageBox.StandardButton.Yes:
			return
		self.delete.emit(g["id"])
		self.new()

	def new(self):
		self.current = ""
		self.pick.setCurrentIndex(-1)
		self.name.clear()
		for e in self.fields.values():
			e.clear()
		self.qa.set_items([])
		self.status.setText("")
		self.trials_label.setText("")
		self._enable()

	def show_goal(self, gid):
		i = next((i for i, g in enumerate(self.goals) if g["id"] == gid), -1)
		if i < 0 or gid == self.current:
			return
		v = self.values()
		if (v["name"] or any(v[k] for k in GO.KEYS) or v["custom"]) and self.dirty(v):
			box = QMessageBox(QMessageBox.Icon.Question, "Open a goal", f"'{v['name'] or 'this goal'}' has unsaved edits.\n\nOpen '{self.goals[i]['name']}' and drop them?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, self)
			box.setStyleSheet(theme.STYLE)
			box.setDefaultButton(QMessageBox.StandardButton.Cancel)
			if box.exec() != QMessageBox.StandardButton.Yes:
				return
		self._select(gid)
		self._picked(i)

	def _select(self, gid):
		self.pick.blockSignals(True)
		self.pick.setCurrentIndex(next((i for i, g in enumerate(self.goals) if g["id"] == gid), -1))
		self.pick.blockSignals(False)

	def _picked(self, i):
		gid = self.pick.itemData(i)
		g = next((g for g in self.goals if g["id"] == gid), None)
		if g is None:
			return
		self.current = g["id"]
		self.name.setText(g["name"])
		for k, e in self.fields.items():
			e.setPlainText(g.get(k) or "")
		self.qa.set_items(g.get("custom") or [])
		self.status.setText("")
		self.trials_label.setText("")
		self._enable()

	def set_goals(self, goals):
		self.goals = list(goals)
		self.pick.blockSignals(True)
		self.pick.clear()
		for g in self.goals:
			self.pick.addItem(g["name"], g["id"])
			self.pick.setItemData(self.pick.count() - 1, "\n".join(f"{GO.LABELS[k]}  {g.get(k) or '—'}" for k in GO.KEYS), Qt.ItemDataRole.ToolTipRole)
		idx = next((i for i, g in enumerate(self.goals) if g["id"] == self.current), -1)
		self.pick.setCurrentIndex(idx)
		self.pick.blockSignals(False)
		if idx < 0 and self.current and not self.name.text():
			self.current = ""
		if idx >= 0 and not self.name.text():
			self._picked(idx)
		self._enable()

	def set_judge(self, state, configured=""):
		st = (state or {}).get("state", "off")
		name = (state or {}).get("name") or os.path.basename(configured or "")
		if st == "off" and not configured:
			text, col = "JUDGE  none — pick one in ⚙ settings · coherence. Without a judge, CHECK only shows the answers.", theme.WARN
		elif st == "off":
			text, col = f"JUDGE  {name} · not loaded yet (it loads on the first CHECK or lever change)", theme.MUTED
		else:
			parts = [f"JUDGE  {name}", JUDGE_TEXT.get(st, st)]
			if state.get("gpu") is not None and st in ("ready", "loading"):
				parts.insert(1, f"CUDA{state['gpu']}")
			if state.get("auc") is not None:
				parts.append(f"self-test AUC {state['auc']:.2f}")
			if state.get("size"):
				parts.append(f"{state['size'] / 2**30:.1f} GB")
			if state.get("error"):
				parts.append(str(state["error"])[:120])
			text, col = " · ".join(parts), {"ready": theme.OK, "loading": theme.ACCENT2}.get(st, theme.ERR if st in ("rejected", "error") else theme.WARN)
		self.judge_label.setText(text)
		self.judge_label.setStyleSheet(f"color: {col};")

	def set_busy(self, busy):
		self.busy = bool(busy)
		self._enable()

	def _enable(self):
		self.b_stop.setEnabled(self.busy)
		self.b_ren.setEnabled(any(g["id"] == self.current for g in self.goals))
		twin = self.twins.get(self.current) if self.current else None
		self.b_as_lever.setEnabled(not twin)
		self.b_as_lever.setToolTip(f"its lever is {twin} in LEVERS" if twin else AS_LEVER_TIP)
		self.caps[self.b_as_lever].setText(f"already a lever: {twin} in LEVERS" if twin else AS_LEVER_CAP)

	def set_sources(self, models):
		want = self.want_source
		self.o_source.clear()
		self.o_source.addItem("this model", "")
		for m in models:
			self.o_source.addItem((m.get("name") or m["file"] if m.get("convert") else m["file"]) + (" · safetensors" if m.get("convert") else ""), m["path"])
			self.o_source.setItemData(self.o_source.count() - 1, m["path"], Qt.ItemDataRole.ToolTipRole)
		self.o_source.setCurrentIndex(max(0, self.o_source.findData(want)))
		self.o_source.setEnabled(self.o_source.count() > 1)

	def _reuse(self):
		v = self.values()
		if not self.valid(v):
			return
		if self.dirty(v):
			self.saved.emit(v)
		self.current = v["id"]
		self._select(self.current)
		self.set_status("looking for trainings of this goal on other models…", theme.ACCENT2)
		self.reuse_wanted.emit(v)

	def show_offers(self, res):
		if res["goal"] != self.current:
			return
		if not res["offers"]:
			self.set_status("no training of this goal on another model with the same architecture, layers and width", theme.WARN)
			return
		self.set_status("")
		menu = QMenu(self)
		menu.setToolTipsVisible(True)
		for o in res["offers"]:
			act = menu.addAction(f"{o['model']}  ·  " + {"lora": f"LoRA rank {o['rank']}", "both": f"vector + LoRA rank {o['rank']}"}.get(o["carrier"], "vector") + (f"  ·  closes {o['closed']:.0%} there" if o.get("closed") is not None else "") + ("  ·  other goal text" if o["stale"] else ""))
			act.setEnabled(not o["stale"])
			act.setToolTip("made for another text of this goal: train it again there, or TRAIN it here" if o["stale"] else o["folder"])
			act.triggered.connect(lambda _c=False, o=o: self._use_offer(res, o))
		menu.popup(self.b_reuse.mapToGlobal(self.b_reuse.rect().bottomLeft()))

	def _use_offer(self, res, offer):
		if res["own"]:
			box = QMessageBox(QMessageBox.Icon.Question, "Reuse a training", f"This model already has a trained lever for '{res['name']}'.\n\nReplace it with the one of {offer['model']}? TRAIN can make it again (the answers it learns from are kept).", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, self)
			box.setStyleSheet(theme.STYLE)
			box.setDefaultButton(QMessageBox.StandardButton.Cancel)
			if box.exec() != QMessageBox.StandardButton.Yes:
				return
		self.set_status(f"reusing the training of {offer['model']}: measured on this model…", theme.ACCENT2)
		self.reuse.emit(res["goal"], res["name"], offer)

	def set_twins(self, twins):
		self.twins = dict(twins or {})
		self._enable()

	def _as_lever(self):
		v = self.values()
		if not self.valid(v):
			return
		if self.dirty(v):
			self.saved.emit(v)
		self.current = v["id"]
		self._select(self.current)
		self.as_lever.emit(v["id"])
		self.set_status(f"{v['name']}: made a regular lever (LEVERS), built the first time you move it", theme.OK)

	def set_status(self, text, color=None):
		self.status.setText(text)
		self.status.setStyleSheet(f"color: {color or theme.TEXT};")

	def add_trial(self, t):
		self.trials.append(t)
		self._trials_text()
		self.set_status(f"goal lever {t['strength']:+.2f}: match {pct(t.get('match'))} · sense {pct(t.get('sense'))}…", theme.ACCENT2)

	def set_scan(self, p):
		if p.get("goal") != self.current:
			return
		self.scan = list(p.get("scan") or [])
		self._trials_text()
		if not p.get("done") and self.scan:
			s = self.scan[-1]
			self.set_status(f"reading the targets: goal lever {s['strength']:+.2f} → pull {pct(s.get('pull'))}…", theme.ACCENT2)

	def _scan_text(self, chosen=None):
		if not self.scan:
			return ""
		top = max((s["pull"] for s in self.scan if s.get("pull") is not None), default=None)
		parts = []
		for s in self.scan:
			mark = "✓" if chosen is not None and abs(s["strength"] - chosen) < 1e-6 else ""
			parts.append(f"×{s['strength']:g} {pct(s.get('pull'))}" + (" broken" if s.get("broken") else "") + mark)
		return "READ  " + " · ".join(parts) + (f"   (strongest {pct(top)})" if top is not None else "")

	def _trials_text(self, chosen=None):
		parts = []
		for t in self.trials:
			mark = "  ✓" if chosen is not None and abs(t["strength"] - chosen) < 1e-6 else ""
			if t.get("sense") is not None and t["sense"] < GO.SENSE_MIN:
				parts.append(f"{t['strength']:+.2f} → nonsense{mark}")
			else:
				parts.append(f"{t['strength']:+.2f} → {pct(t.get('match'))}" + (f" (guard ×{t['scale']:.2f})" if t["strength"] and t.get("scale", 1) < 0.999 else "") + mark)
		lines = [x for x in (self._scan_text(chosen), ("TRIED  " + "   ·   ".join(parts)) if parts else "") if x]
		self.trials_label.setText("\n".join(lines))
		self._fit_trials()

	def _fit_trials(self):
		w = self.trials_label.width() if self.trials_label.width() > 50 else max(400, self.width() - 40)
		self.trials_label.setMinimumHeight(self.trials_label.heightForWidth(w) if self.trials_label.text() else 0)

	def resizeEvent(self, e):
		super().resizeEvent(e)
		if hasattr(self, "trials_label"):
			QTimer.singleShot(0, self._fit_trials)

	def set_result(self, res):
		if res.get("goal") != self.current:
			return
		if res.get("match") is None:
			self.set_status("answers only: no judge to score them", theme.WARN)
			return
		lever = f" · goal lever {res['strength']:+.2f}" + (f" (guard ×{res['scale']:.2f})" if res["strength"] and res.get("scale", 1) < 0.999 else "") if res.get("strength") else " · goal lever off"
		others = res.get("levers") or {}
		extra = f" · other levers: {', '.join(f'{k} {v:+.2f}' for k, v in others.items())}" if others else ""
		vs = (f"   VS BARE {pct(res['vs_base'])}" if res.get("vs_base") is not None else "") + (f"   PULL {pct(res['pull'])}" if res.get("pull") is not None else "")
		self.set_status((f"{res['model']}   " if res.get("model") else "") + f"MATCH {pct(res['match'])}   SENSE {pct(res['sense'])}" + vs + (f"   {res['nonsense']} nonsense answer(s)" if res.get("nonsense") else "") + lever + extra, score_color(res["match"]))

	def set_step(self, p):
		if p.get("goal") != self.current:
			return
		now = time.time()
		if p["step"] <= 1 or not getattr(self, "_t_step", None):
			self._t_step = (now, p["step"])
		t0, s0 = self._t_step
		left = (now - t0) / (p["step"] - s0) * (p["steps"] - p["step"]) if p["step"] > s0 else None
		eta = f" · about {left / 60:.0f} min left" if left is not None and left >= 90 else (f" · about {left:.0f} s left" if left is not None else "")
		self.set_status(f"training the goal lever: step {p['step']}/{p['steps']}{eta}", theme.ACCENT2)
		self.trials_label.setText(f"TRAINING  fit to the character {p['ce']:.2f}  ·  drift on neutral text {p['kl']:.3f}")
		self._fit_trials()

	def set_optimized(self, p):
		if p.get("goal") != self.current:
			return
		t = p.get("trained") or {}
		closed = p.get("closed")
		carrier = {"lora": f"LoRA rank {t.get('rank')}", "both": f"vector + LoRA rank {t.get('rank')}"}.get(t.get("carrier"), "vector")
		moved = p.get("transferred") or {}
		parts = [f"TRAINED  {carrier} on L{p['layers'][0]}–L{p['layers'][-1]}", f"{t.get('steps', '?')} steps in {t.get('seconds', 0):.0f} s"]
		if moved:
			parts.append(f"{moved['from']}: {moved['how']}" + (f", closed {moved['closed']:.0%} there" if moved.get("closed") is not None else ""))
		if t.get("teacher_match") is not None:
			parts.append(f"teaching answers {t['teacher_match']:.0%} on target")
		if closed is not None:
			parts.append(f"closes {closed:.0%} of the gap to the character")
		parts.append(f"KL on neutral text {p.get('kl', 0):.2f}")
		self.trials_label.setText("   ·   ".join(parts))
		self._fit_trials()
		self.set_status("goal lever set to +1.00: checking…", theme.ACCENT2)

	def set_aligned(self, p):
		if p.get("goal") != self.current:
			return
		if p.get("trials") and not self.trials:
			self.trials = p["trials"]
		if p.get("scan"):
			self.scan = p["scan"]
		self._trials_text(p.get("chosen", p.get("strength")) if p.get("found") else None)
		if p.get("fold"):
			self.set_status(f"goal lever ×{p['fold']:.2f} folded into the lever: its dose 1 is now that strength", theme.OK)
