import re
import sys
import threading
import time
import traceback

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QHBoxLayout, QPlainTextEdit, QVBoxLayout

from ui import theme
from ui.errtext import where
from ui.widgets import EvaDialog, button

QUIET = 30.0
WRAPPED = re.compile(r"(?:Error calling Python override of [^\s:]+(?:::[^\s:]+)*: ?)+")


class Catcher(QObject):
	caught = Signal(str, str)

	def __init__(self, parent=None):
		super().__init__(parent)
		self.seen = {}
		self.before = sys.excepthook
		self.before_thread = threading.excepthook

	def install(self):
		sys.excepthook = self.hook
		threading.excepthook = self.thread_hook

	def hook(self, kind, exc, tb):
		self.before(kind, exc, tb)
		self.report("interface", kind, exc, tb)

	def thread_hook(self, args):
		self.before_thread(args)
		self.report(f"thread {args.thread.name}" if args.thread else "thread", args.exc_type, args.exc_value, args.exc_traceback)

	def report(self, source, kind, exc, tb):
		if not issubclass(kind, Exception):
			return
		trace = WRAPPED.sub("", "".join(traceback.format_exception(kind, exc, tb)))
		now = time.monotonic()
		if now - self.seen.get(trace, -QUIET) < QUIET:
			return
		self.seen = {t: at for t, at in self.seen.items() if now - at < QUIET}
		self.seen[trace] = now
		try:
			self.caught.emit(f"{source}: {WRAPPED.sub('', str(exc))}", trace)
		except RuntimeError:
			pass


class ErrorDialog(EvaDialog):
	def __init__(self, parent=None):
		super().__init__(parent)
		self.setWindowTitle("Error")
		self.setMinimumSize(640, 360)
		self.resize(1000, 560)
		lay = QVBoxLayout(self)
		lay.setSpacing(6)
		lay.addWidget(self.frameless("ERROR", "WHAT FAILED AND WHERE"))
		self.view = QPlainTextEdit()
		self.view.setReadOnly(True)
		self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
		self.view.setFont(theme.mono(8.5))
		lay.addWidget(self.view, 1)
		row = QHBoxLayout()
		row.addStretch(1)
		b = button("COPY", "copy all of it, to paste it to Claude for instance")
		b.clicked.connect(lambda: QApplication.clipboard().setText(self.view.toPlainText()))
		row.addWidget(b)
		lay.addLayout(row)

	def open_error(self, e):
		stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["t"]))
		self.view.setPlainText(f"{stamp}\n{e['text']}\n{where(e['trace'])}\n\n{e['trace'].strip()}")
		self.show()
		self.raise_()
		self.activateWindow()
		self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum())
