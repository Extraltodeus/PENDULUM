from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMenu, QMessageBox, QSplitter, QVBoxLayout, QWidget, QWidgetAction

from ui import docktree as T
from ui import theme
from ui.frame import EDGE, EdgeFilter, Frameless, front_first
from ui.widgets import WindowButton, button, menu_title

TITLE = 25
EDGE_V = 0.3
EDGE_H = 0.2
FLOOR = 90
REST = -1
STACK_MIN = 30
OUTER = 16
STRIP = 24
ZONE = 34
WINDOW_ROWS = 3
WINDOW_SLOTS = (2, 3, 4)
ROW_WORDS = ("TOP", "MIDDLE", "BOTTOM")
COL_SHARE = 0.45


class StayMenu(QMenu):
	def __init__(self, parent=None, keep=False):
		super().__init__(parent)
		self.keep = keep
		self.then = None
		self.layouts = None
		self.in_layouts = False

	def redo(self, run, in_layouts=False):
		self.close()
		if not self.keep:
			QTimer.singleShot(0, run)
			return
		self.then, self.in_layouts = run, in_layouts

	def mouseReleaseEvent(self, e):
		pos = e.position().toPoint()
		a = self.actionAt(pos)
		if a is not None and a.isEnabled() and (a.isCheckable() or a.property("stay")):
			a.trigger()
			return
		if self.keep and self.rect().contains(pos) and (a is None or a.isSeparator() or not a.isEnabled() or isinstance(a, QWidgetAction)):
			return
		super().mouseReleaseEvent(e)


MARK_W = 22


def mark_icon(state):
	pm = QPixmap(MARK_W, 14)
	pm.fill(Qt.GlobalColor.transparent)
	p = QPainter(pm)
	p.setRenderHint(QPainter.RenderHint.Antialiasing)
	p.setPen(QPen(theme.qc(theme.DIM if state == "off" else (theme.ACCENT if state == "here" else theme.MUTED)), 1, Qt.PenStyle.DotLine if state == "parked" else Qt.PenStyle.SolidLine))
	x = MARK_W - 14
	p.drawRect(x + 1, 1, 11, 11)
	if state == "parked":
		p.setPen(QPen(theme.qc(theme.MUTED), 2))
		p.drawLine(QPoint(x + 4, 7), QPoint(x + 9, 7))
	elif state != "off":
		p.setPen(QPen(theme.qc(theme.ACCENT if state == "here" else theme.MUTED), 2))
		p.drawPolyline([QPoint(x + 3, 7), QPoint(x + 6, 10), QPoint(x + 11, 3)])
	p.end()
	return QIcon(pm)


class Marker(QWidget):
	def __init__(self, parent):
		super().__init__(parent)
		self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
		self.hide()

	def paintEvent(self, e):
		p = QPainter(self)
		p.fillRect(self.rect(), theme.qc(theme.ACCENT, 46))
		p.setPen(QPen(theme.qc(theme.ACCENT, 230), 2))
		p.drawRect(self.rect().adjusted(1, 1, -1, -1))
		p.end()


class FloatBar(QWidget):
	def __init__(self, win, label):
		super().__init__(win)
		self.win = win
		self.setFixedHeight(22)
		self.setCursor(Qt.CursorShape.SizeAllCursor)
		self.setToolTip("drag to move this window · drag it onto a panel or an empty row of the main window to dock it there")
		row = QHBoxLayout(self)
		row.setContentsMargins(6, 0, 0, 0)
		row.setSpacing(4)
		self.name = QLabel(f"{label} · WINDOW")
		theme.tag_font(self.name, 7.5)
		self.name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
		row.addWidget(self.name, 1)
		self.b_dock = button("DOCK", "put it back into the main window, where it was")
		self.b_dock.setFixedHeight(20)
		self.b_dock.setCursor(Qt.CursorShape.PointingHandCursor)
		self.b_dock.clicked.connect(lambda: win.dock.dock_in(win.key))
		row.addWidget(self.b_dock)
		self.b_close = WindowButton("close")
		self.b_close.setFixedSize(26, 20)
		self.b_close.setToolTip("hide it (PANELS brings it back)")
		self.b_close.clicked.connect(win.close)
		row.addWidget(self.b_close)
		self.restyle()

	def restyle(self):
		self.name.setStyleSheet(f"color: {theme.MUTED}; background: transparent;")

	def mousePressEvent(self, e):
		if e.button() == Qt.MouseButton.LeftButton:
			self.win.dock.drag_start(self.win.key, e.globalPosition().toPoint())

	def mouseMoveEvent(self, e):
		self.win.dock.drag_move(e.globalPosition().toPoint())

	def mouseReleaseEvent(self, e):
		if e.button() == Qt.MouseButton.LeftButton:
			self.win.dock.drag_end(e.globalPosition().toPoint())

	def contextMenuEvent(self, e):
		self.win.dock.menu(e.globalPos(), self.win.key)


class FloatWindow(Frameless, QWidget):
	def __init__(self, dock, key, label):
		super().__init__(dock.win, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
		self.dock = dock
		self.key = key
		self.setWindowTitle(f"Pendulum · {label}")
		self.setStyleSheet(theme.STYLE)
		self.edge_filter = EdgeFilter(self)
		QApplication.instance().installEventFilter(self.edge_filter)
		self.lay = QVBoxLayout(self)
		self.lay.setContentsMargins(EDGE, EDGE, EDGE, EDGE)
		self.lay.setSpacing(2)
		self.bar = FloatBar(self, label)
		self.lay.addWidget(self.bar)

	def hold(self, panel):
		self.lay.addWidget(panel, 1)
		panel.show()

	def release(self):
		QApplication.instance().removeEventFilter(self.edge_filter)
		self.edge_filter._set(None)
		self.hide()
		self.setParent(None)
		self.deleteLater()

	def restyle(self):
		self.setStyleSheet(theme.STYLE)
		theme.refont(self)
		self.update()

	def closeEvent(self, e):
		e.ignore()
		self.dock.set_shown(self.key, False)

	def keyPressEvent(self, e):
		if not self.dock.win.shortcut_key(e):
			super().keyPressEvent(e)

	def hideEvent(self, e):
		self.edge_filter._set(None)
		super().hideEvent(e)

	def paintEvent(self, e):
		p = QPainter(self)
		p.fillRect(self.rect(), theme.qc(theme.BG))
		p.setPen(QPen(theme.qc(theme.LINE2), 1))
		p.drawRect(self.rect().adjusted(0, 0, -1, -1))
		p.end()


class WindowBar(QWidget):
	def __init__(self, win, label):
		super().__init__(win)
		self.win = win
		self.setFixedHeight(24)
		self.setCursor(Qt.CursorShape.SizeAllCursor)
		self.setToolTip("drag to move this window · double-click: full screen or back\ndrag panel titles into it: onto a panel, or onto an edge where a row is empty")
		row = QHBoxLayout(self)
		row.setContentsMargins(6, 0, 0, 0)
		row.setSpacing(4)
		self.name = QLabel(label)
		theme.tag_font(self.name, 8, True)
		self.name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
		row.addWidget(self.name, 1)
		for kind, fn, hint in (("min", win.showMinimized, "minimize: this window has its own entry in the taskbar and in Alt+Tab"), ("max", win.toggle_max, "full screen or back (double-click the bar does the same)"), ("close", win.close, "hide this window with its panels, as they are: WINDOWS shows it again")):
			b = WindowButton(kind)
			b.setFixedSize(26, 20)
			b.setToolTip(hint)
			b.clicked.connect(fn)
			row.addWidget(b)
		self.restyle()

	def restyle(self):
		self.name.setStyleSheet(f"color: {theme.ACCENT2}; background: transparent;")

	def mousePressEvent(self, e):
		if e.button() == Qt.MouseButton.LeftButton:
			self.win.drag_from(e.globalPosition().toPoint())

	def mouseDoubleClickEvent(self, e):
		if e.button() == Qt.MouseButton.LeftButton:
			self.win.toggle_max()

	def contextMenuEvent(self, e):
		self.win.dock.menu(e.globalPos(), None, self.win.key)


class PanelWindow(Frameless, QWidget):
	def __init__(self, dock, key, number):
		super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowMinimizeButtonHint)
		self.dock = dock
		self.key = key
		self.number = number
		self.heights = None
		self.setWindowTitle(f"Pendulum · window {number}")
		self.setStyleSheet(theme.STYLE)
		self.setMinimumSize(320, 220)
		self.edge_filter = EdgeFilter(self)
		QApplication.instance().installEventFilter(self.edge_filter)
		lay = QVBoxLayout(self)
		lay.setContentsMargins(EDGE, EDGE, EDGE, EDGE)
		lay.setSpacing(2)
		self.label_name = ""
		self.bar = WindowBar(self, f"PENDULUM · WINDOW {number}")
		lay.addWidget(self.bar)
		self.body = QWidget()
		inner = QVBoxLayout(self.body)
		inner.setContentsMargins(0, 0, 0, 0)
		inner.setSpacing(0)
		self.empty = QLabel("drag panel titles here\n\nor right-click: tick the panels to show in this window")
		self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
		theme.tag_font(self.empty, 8.5)
		inner.addWidget(self.empty, 1)
		self.split = QSplitter(Qt.Orientation.Vertical)
		self.split.setHandleWidth(4)
		self.split.setChildrenCollapsible(False)
		inner.addWidget(self.split, 1)
		lay.addWidget(self.body, 1)
		self.rows = []
		for i in range(WINDOW_ROWS):
			box = QWidget()
			h = QHBoxLayout(box)
			h.setContentsMargins(2, 2, 2, 2)
			h.setSpacing(0)
			sp = QSplitter(Qt.Orientation.Horizontal)
			sp.setHandleWidth(6)
			sp.setChildrenCollapsible(False)
			h.addWidget(sp)
			self.split.addWidget(box)
			box.hide()
			self.rows.append((f"{key}:{i}", sp, box))
		self.split.hide()
		self.restyle()

	def restyle(self):
		self.setStyleSheet(theme.STYLE)
		theme.refont(self)
		self.empty.setStyleSheet(f"color: {theme.DIM};")
		for _n, sp, _b in self.rows:
			sp.setStyleSheet(f"QSplitter::handle {{ background: transparent; }} QSplitter::handle:hover {{ background: {theme.LINE2}; }}")
		self.update()

	def title(self):
		return self.label_name or f"WINDOW {self.number}"

	def set_name(self, name):
		self.label_name = " ".join(str(name or "").split())[:40]
		self.bar.name.setText(f"PENDULUM · {self.title().upper()}")
		self.setWindowTitle(f"Pendulum · {self.title()}")

	def refresh(self):
		on = any(not box.isHidden() for _n, _sp, box in self.rows)
		self.split.setVisible(on)
		self.empty.setVisible(not on)

	def release(self):
		QApplication.instance().removeEventFilter(self.edge_filter)
		self.edge_filter._set(None)
		self.hide()
		self.setParent(None)
		self.deleteLater()

	def closeEvent(self, e):
		e.ignore()
		QTimer.singleShot(0, lambda: self.dock.hide_window(self.key))

	def keyPressEvent(self, e):
		if not self.dock.win.shortcut_key(e):
			super().keyPressEvent(e)

	def contextMenuEvent(self, e):
		if not self.dock.over_panel(e.globalPos(), self.key):
			self.dock.menu(e.globalPos(), None, self.key)

	def hideEvent(self, e):
		self.edge_filter._set(None)
		super().hideEvent(e)

	def paintEvent(self, e):
		p = QPainter(self)
		p.fillRect(self.rect(), theme.qc(theme.BG))
		p.setPen(QPen(theme.qc(theme.LINE2), 1))
		p.drawRect(self.rect().adjusted(0, 0, -1, -1))
		p.end()


class Dock(QObject):
	def __init__(self, win, rows, panels, on_change=None, more=None, sizes=None, area=None, on_reset=None, cols=None, col_area=None, blank=None):
		super().__init__(win)
		self.win = win
		self.rows = {name: sp for name, sp, _box in rows}
		self.boxes = {name: box for name, _sp, box in rows}
		self.main_rows = list(self.rows)
		self.cols = [name for name, _sp, _box in cols or []]
		self.col_area = col_area
		for name, sp, box in cols or []:
			self.rows[name], self.boxes[name] = sp, box
		self.windows = {}
		self.window_names = {}
		self.defs = {d["key"]: d for d in panels}
		self.panels = {k: d["panel"] for k, d in self.defs.items()}
		self.labels = {k: d["label"] for k, d in self.defs.items()}
		self.stretch = {k: d.get("stretch", 1) for k, d in self.defs.items()}
		self.minw = {k: d.get("minw", 140) for k, d in self.defs.items()}
		self.slots = {name: [] for name in self.rows}
		self.on_change = on_change
		self.on_reset = on_reset
		self.area = area
		self.more = more
		self.press = None
		self.target = None
		self.stacks = {}
		self.nodes = {}
		self.stack_h = {}
		self.floats = {}
		self.float_geom = {}
		self.unplaced = set()
		self.home = {}
		self.grips = {}
		self.default_sizes = {name: list(v) for name, v in (sizes or {}).items()}
		self.sizes = {name: list(v) for name, v in self.default_sizes.items()}
		self.marker = Marker(win)
		self.markers = {"main": self.marker}
		for k, p in self.panels.items():
			p.installEventFilter(self)
			if self.defs[k].get("cue"):
				p.setMouseTracking(True)
		for sp in self.rows.values():
			sp.installEventFilter(self)
		self.blank = blank if blank is not None else (col_area if col_area is not None else area)
		if self.blank is not None:
			self.blank.installEventFilter(self)
		self.reset(False)

	def host_of(self, row):
		return next((k for k, w in self.windows.items() if any(row == n for n, _s, _b in w.rows)), "main")

	def host_win(self, host):
		return self.windows[host] if host in self.windows else self.win

	def host_rows(self, host):
		return [n for n, _s, _b in self.windows[host].rows] if host in self.windows else list(self.main_rows)

	def host_at(self, gpos):
		under = [(k, w) for k, w in self.windows.items() if w.isVisible() and not w.isMinimized() and w.frameGeometry().contains(gpos)]
		if self.win.frameGeometry().contains(gpos) and not self.win.isMinimized():
			under.append(("main", self.win))
		if not under:
			return None
		return under[0][0] if len(under) == 1 else front_first(under)

	def fit_screen(self, r):
		screen = QGuiApplication.screenAt(r.center()) or QGuiApplication.screenAt(r.topLeft()) or self.win.screen()
		avail = screen.availableGeometry()
		r.setSize(r.size().boundedTo(avail.size()))
		r.moveLeft(max(avail.left(), min(r.left(), avail.right() - r.width() + 1)))
		r.moveTop(max(avail.top(), min(r.top(), avail.bottom() - r.height() + 1)))
		return r

	def add_window(self, key=None, geom=None, maxed=False, shown=True):
		n = int(key[1:]) if key else next(i for i in range(2, 99) if f"w{i}" not in self.windows)
		key = f"w{n}"
		if key in self.windows:
			return self.windows[key]
		w = PanelWindow(self, key, n)
		w.set_name(self.window_names.get(key, ""))
		self.windows[key] = w
		self.markers[key] = Marker(w)
		for name, sp, box in w.rows:
			self.rows[name], self.boxes[name], self.slots[name] = sp, box, []
			sp.installEventFilter(self)
		if isinstance(geom, (list, tuple)) and len(geom) == 4:
			r = QRect(*[int(v) for v in geom])
		else:
			r = QRect(0, 0, 960, 620)
			r.moveCenter(self.win.frameGeometry().center() + QPoint(40 * (n - 1), 40 * (n - 1)))
		w.setGeometry(self.fit_screen(r))
		if shown:
			w.show()
		if maxed:
			w.toggle_max()
		self.changed()
		return w

	def close_window(self, key):
		w = self.windows.get(key)
		if w is None:
			return
		before = self.all_widths()
		for name, _sp, _box in w.rows:
			for slot in self.slots[name]:
				for k in T.leaves(slot):
					self.panels[k].hide()
					self.slots[self.defs[k]["row"]].append([k])
			self.slots[name] = []
		self.layout_all(before)
		self.windows.pop(key)
		for name, sp, _box in w.rows:
			sp.removeEventFilter(self)
			for d in (self.rows, self.boxes, self.slots, self.sizes):
				d.pop(name, None)
		self.markers.pop(key, None)
		w.release()
		self.sync_boxes()
		self.changed()

	def reset(self, notify=True):
		for key in list(self.windows):
			self.close_window(key)
		before = self.all_widths()
		for key in list(self.floats):
			self.take_in(key)
		self.slots = {name: [] for name in self.rows}
		for k, d in self.defs.items():
			self.slots[d["row"]].append([k])
		self.home = {}
		self.layout_all(before if notify else None)
		for k, d in self.defs.items():
			self.panels[k].setVisible(True)
			if d.get("float"):
				self.float_out(k, shown=not d.get("hidden"))
			elif d.get("hidden"):
				self.set_shown(k, False)
		self.sync_boxes()
		if notify:
			self.sizes = {name: list(v) for name, v in self.default_sizes.items()}
			self.restore_sizes()
			if self.on_reset is not None:
				self.on_reset()
			self.changed()

	def add_grip(self, widget, key, test):
		self.grips[widget] = (key, test)
		widget.installEventFilter(self)

	def key_of(self, obj):
		return next((k for k, p in self.panels.items() if p is obj), None)

	def where(self, key):
		for name, slots in self.slots.items():
			for i, s in enumerate(slots):
				if key in T.leaves(s):
					return name, i
		return None

	def slot_with(self, key):
		at = self.where(key)
		return self.slots[at[0]][at[1]] if at else None

	def is_shown(self, key):
		fw = self.floats.get(key)
		if fw is not None:
			return not fw.isHidden()
		w = self.panels[key].window()
		if isinstance(w, PanelWindow) and w.isHidden():
			return False
		return not self.panels[key].isHidden()

	def own_shown(self, key):
		fw = self.floats.get(key)
		return not (fw if fw is not None else self.panels[key]).isHidden()

	def window_stacks(self, w):
		return [k for k, c in self.stacks.items() if c.window() is w]

	def hide_window(self, key):
		w = self.windows.get(key)
		if w is None or w.isHidden():
			return
		if not w.isMinimized():
			for k in self.window_stacks(w):
				self.remember(k)
			w.heights = w.split.sizes()
			for name, sp, box in w.rows:
				if not box.isHidden() and sum(sp.sizes()) > 0:
					self.sizes[name] = sp.sizes()
		w.hide()
		self.changed()

	def show_window(self, key):
		w = self.windows.get(key)
		if w is None:
			self.add_window(key)
			return
		if w.isHidden():
			w.show()
			QTimer.singleShot(0, lambda: self.settle_window(key))
			self.changed()
		if w.isMinimized():
			w.showNormal()
		w.raise_()
		w.activateWindow()

	def covered(self, key):
		w = self.windows.get(key)
		if w is None or w.isHidden():
			return False
		if w.isMinimized():
			return True
		return w.frameGeometry().intersects(self.win.frameGeometry()) and front_first([(key, w), ("main", self.win)]) == "main"

	def toggle_window(self, key):
		w = self.windows.get(key)
		if w is None or w.isHidden() or self.covered(key):
			self.show_window(key)
		else:
			self.hide_window(key)

	def settle_window(self, key):
		w = self.windows.get(key)
		if w is None or w.isHidden():
			return
		h = w.heights
		if isinstance(h, list) and len(h) == w.split.count() and sum(h) > 0:
			w.split.setSizes([int(v) for v in h])
		self.restore_sizes([name for name, _sp, _box in w.rows])
		for k in sorted(self.window_stacks(w), key=len):
			want = self.saved_sizes(k)
			if want:
				QTimer.singleShot(0, lambda k=k, want=want: self.share(k, want))
		w.heights = None

	def ask_remove(self, key):
		w = self.windows.get(key)
		if w is None or not self.window_panels(key):
			return w is not None
		box = QMessageBox(QMessageBox.Icon.Question, "Remove the window", f"Remove {w.title()} for good?\n\nIts panels go back to the main window, hidden, and its arrangement is lost.\nTo keep it as it is, hide it instead: its ✕, or its button in WINDOWS.", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, w if not w.isHidden() else self.win)
		box.setStyleSheet(theme.STYLE)
		box.setDefaultButton(QMessageBox.StandardButton.Cancel)
		return box.exec() == QMessageBox.StandardButton.Yes

	def name_window(self, key, name):
		self.window_names[key] = " ".join(str(name or "").split())[:40]
		w = self.windows.get(key)
		if w is not None:
			w.set_name(self.window_names[key])
		self.changed()

	def slot_state(self):
		out = []
		for n in WINDOW_SLOTS:
			key = f"w{n}"
			w = self.windows.get(key)
			out.append({"key": key, "number": n, "name": self.window_names.get(key, ""), "exists": w is not None, "hidden": w is not None and w.isHidden(), "panels": len(self.window_panels(key)) if w is not None else 0})
		return out

	def window_panels(self, key):
		w = self.windows.get(key)
		if w is None:
			return []
		return [k for name, _sp, _box in w.rows for slot in self.slots.get(name, []) for k in T.leaves(slot)]

	def holder(self, slot):
		return self.panels[slot[0]] if len(slot) == 1 and isinstance(slot[0], str) else self.stacks.get(T.name(slot))

	def settled(self, name, slots):
		return T.settle_col(slots) if name in self.cols else T.settle(slots)

	def box_rect(self, name):
		b = self.boxes[name]
		return QRect(b.mapTo(self.host_win(self.host_of(name)), QPoint(0, 0)), b.size())

	def row_empty(self, name):
		return not any(self.own_shown(k) for s in self.slots[name] for k in T.leaves(s))

	def main_rect(self):
		a = self.col_area if self.col_area is not None else self.area
		r = QRect(a.mapTo(self.win, QPoint(0, 0)), a.size())
		if r.width() < 40 and self.blank is not None:
			b = QRect(self.blank.mapTo(self.win, QPoint(0, 0)), self.blank.size())
			r = QRect(b.left(), r.top(), b.width(), max(40, b.bottom() - r.top()))
		return r

	def col_zone(self, name):
		r = self.main_rect()
		return QRect(r.left(), r.top(), ZONE, r.height()) if self.cols.index(name) == 0 else QRect(r.right() - ZONE + 1, r.top(), ZONE, r.height())

	def along(self, name, w):
		return w.minimumHeight() if name in self.cols else w.minimumWidth()

	def row_zone(self, name):
		if name in self.cols:
			return self.col_zone(name)
		host = self.host_of(name)
		names = self.host_rows(host)
		i = names.index(name)
		seen = [(names.index(n), self.box_rect(n)) for n in names if self.boxes[n].isVisible()]
		above = [r for k, r in seen if k < i]
		below = [r for k, r in seen if k > i]
		if above and below:
			y = (above[-1].bottom() + below[0].top()) // 2
			return QRect(below[0].left(), y - ZONE // 2, below[0].width(), ZONE)
		if below:
			return QRect(below[0].left(), below[0].top(), below[0].width(), ZONE)
		if above:
			return QRect(above[-1].left(), above[-1].bottom() - ZONE + 1, above[-1].width(), ZONE)
		w = self.host_win(host)
		a = w.body if host in self.windows else self.area
		r = QRect(a.mapTo(w, QPoint(0, 0)), a.size()) if a is not None else w.rect()
		return self.main_rect() if host == "main" and r.width() < 40 else r

	def at(self, gpos):
		host = self.host_at(gpos)
		if host is None:
			return None
		pos = self.host_win(host).mapFromGlobal(gpos)
		rows = self.host_rows(host) + (self.cols if host == "main" else [])
		for name in (self.cols if host == "main" else []) + self.host_rows(host):
			if self.row_empty(name) and self.row_zone(name).contains(pos):
				return name, "row"
		for k, p in self.panels.items():
			if k in self.floats or not p.isVisible():
				continue
			here = self.where(k)
			if here is None or here[0] not in rows:
				continue
			pos = p.mapFromGlobal(gpos)
			if not p.rect().contains(pos):
				continue
			outer = self.outer_zone(k, here[0], gpos)
			if outer:
				return k, outer
			fx, fy = pos.x() / max(1, p.width()), pos.y() / max(1, p.height())
			if fy < EDGE_V:
				return k, "top"
			if fy > 1 - EDGE_V:
				return k, "bottom"
			if fx < EDGE_H:
				return k, "left"
			if fx > 1 - EDGE_H:
				return k, "right"
			return k, "center"
		return None

	def outer_zone(self, key, name, gpos):
		slot = self.slot_with(key)
		if len(T.leaves(slot)) < 2:
			return ""
		h = self.holder(slot)
		pos = h.mapFromGlobal(gpos)
		if name in self.cols:
			return "out-top" if pos.y() < OUTER else "out-bottom" if pos.y() >= h.height() - OUTER else ""
		if pos.x() < OUTER:
			return "out-left"
		if pos.x() >= h.width() - OUTER:
			return "out-right"
		if T.spot(slot, key)[0] is slot:
			return ""
		if pos.y() < OUTER:
			return "out-top"
		return "out-bottom" if pos.y() >= h.height() - OUTER else ""

	def main_only(self, key):
		return bool((self.defs.get(key) or {}).get("main_only"))

	def allowed(self, a, hit):
		if hit is None or hit[0] == a:
			return None
		b, zone = hit
		if self.main_only(a) and self.host_of(b if zone == "row" else (self.where(b) or ("",))[0]) != "main":
			return None
		if zone not in ("row", "center") and not self.fits(a, b, zone):
			return b, "center"
		return hit

	def fits(self, a, b, zone):
		name = self.where(b)[0]
		slot = self.slot_with(b)
		if name in self.cols or zone in ("out-left", "out-right") or len(T.leaves(slot)) < 2:
			return True
		new = T.copy(slot)
		T.pluck(new, a)
		T.place(new, a, b, zone)
		axis, new = T.tidy(new)
		need = T.extent(new, T.V, self.low, T.V if axis is None else axis)
		return need <= T.extent(slot, T.V, self.low) or self.tall_ok(name, need)

	def effect(self, a, b, zone):
		if zone == "center":
			return "swap"
		if zone.startswith("out-"):
			return "outer"
		src, dst = self.where(a), self.where(b)
		col = dst[0] in self.cols
		if col and zone in ("top", "bottom") and len(T.leaves(self.slot_with(b))) == 1:
			return "move" if src is not None and src[0] == dst[0] else "split"
		if src is None:
			return "split"
		sa, sb = self.slot_with(a), self.slot_with(b)
		axis = T.V if zone in ("top", "bottom") else T.H
		if not col and len(sb) == 1 and axis == T.H:
			return "move" if len(sa) == 1 and src[0] == dst[0] else "split"
		node, _i, side = T.spot(sb, b)
		return "move" if side == axis and a in node else "split"

	def drop_rect(self, a, b, zone):
		name = self.where(b)[0]
		kind = self.effect(a, b, zone)
		w = self.holder(self.slot_with(b)) if kind == "outer" else self.panels[b]
		r = QRect(w.mapTo(self.host_win(self.host_of(name)), QPoint(0, 0)), w.size())
		if kind == "swap":
			return r
		side = zone.replace("out-", "")
		full = r.width() if side in ("left", "right") else r.height()
		part = min(full, STRIP) if kind == "move" else full // 4 if kind == "outer" else full // 2
		if side == "left":
			r.setWidth(part)
		elif side == "right":
			r.setLeft(r.right() - part + 1)
		elif side == "top":
			r.setHeight(part)
		else:
			r.setTop(r.bottom() - part + 1)
		return r

	def low(self, key):
		p = self.panels[key]
		return max(p.minimumHeight(), p.minimumSizeHint().height())

	def tall_ok(self, name, need):
		host = self.host_of(name)
		win = self.host_win(host)
		split = self.windows[host].split if host in self.windows else self.area
		screen = win.screen()
		if split is None or screen is None:
			return True
		others = [self.boxes[n] for n in self.host_rows(host) if n != name and not self.boxes[n].isHidden()]
		room = split.height() + max(0, screen.availableGeometry().bottom() - win.frameGeometry().bottom())
		room -= sum(max(b.minimumHeight(), b.minimumSizeHint().height()) + split.handleWidth() for b in others)
		room -= max(0, self.boxes[name].height() - self.rows[name].height())
		return need <= room

	def eventFilter(self, obj, e):
		t = e.type()
		if t == QEvent.Type.Resize and isinstance(obj, QSplitter):
			name = next((n for n, sp in self.rows.items() if sp is obj), None)
			if name is not None:
				self.fit_mins(name)
			return False
		if t == QEvent.Type.ContextMenu and obj is self.blank:
			if self.over_panel(e.globalPos(), "main"):
				return False
			self.menu(e.globalPos(), None, "main")
			return True
		key = self.key_of(obj)
		test = None
		if key is None:
			grip = self.grips.get(obj)
			if grip is None:
				return False
			key, test = grip
		if t == QEvent.Type.MouseMove and self.press is None and test is None and self.defs[key].get("cue") and e.buttons() == Qt.MouseButton.NoButton:
			if e.position().y() < TITLE:
				obj.setCursor(Qt.CursorShape.SizeAllCursor)
			else:
				obj.unsetCursor()
			return False
		if t == QEvent.Type.ContextMenu:
			if test is not None and not test(e.pos()):
				return False
			if test is None and (not obj.rect().contains(e.pos()) or (self.defs[key].get("menu") == "title" and e.pos().y() >= TITLE)):
				return False
			self.menu(e.globalPos(), key)
			return True
		if t in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick) and e.button() == Qt.MouseButton.LeftButton:
			inside = test(e.position().toPoint()) if test is not None else e.position().y() < TITLE
			if not inside:
				return False
			self.drag_start(key, e.globalPosition().toPoint())
			return True
		if self.press is None:
			return False
		if t == QEvent.Type.MouseMove:
			self.drag_move(e.globalPosition().toPoint())
			return True
		if t == QEvent.Type.MouseButtonRelease and e.button() == Qt.MouseButton.LeftButton:
			self.drag_end(e.globalPosition().toPoint())
			return True
		return False

	def drag_start(self, key, g):
		self.press = {"key": key, "at": g, "drag": False, "grab": None}

	def drag_move(self, g):
		press = self.press
		if press is None:
			return
		key = press["key"]
		fw = self.floats.get(key)
		if not press["drag"] and (g - press["at"]).manhattanLength() >= QApplication.startDragDistance():
			press["drag"] = True
			press["grab"] = press["at"] - fw.frameGeometry().topLeft() if fw is not None else None
			QApplication.setOverrideCursor(Qt.CursorShape.ClosedHandCursor)
		if not press["drag"]:
			return
		hit = self.allowed(key, self.at(g))
		if fw is not None and press["grab"] is not None:
			fw.move(g - press["grab"])
			if hit is not None and hit[1] == "center":
				hit = (hit[0], "right") if self.fits(key, hit[0], "right") else None
			fw.setWindowOpacity(0.45 if hit is not None else 1.0)
		self.mark(hit)

	def drag_end(self, g):
		press, self.press = self.press, None
		if press is None or not press["drag"]:
			return
		QApplication.restoreOverrideCursor()
		key, target = press["key"], self.target
		self.mark(None)
		fw = self.floats.get(key)
		if fw is not None:
			fw.setWindowOpacity(1.0)
			if target is not None:
				self.dock_at(key, *target)
			return
		if target is not None:
			self.drop(key, *target)
		elif self.host_at(g) is None and not self.main_only(key):
			self.float_out(key, at=g)

	def dock_at(self, key, b, zone):
		if zone == "row":
			self.dock_in(key, b)
			return
		before = self.all_widths()
		self.take_in(key)
		self.drop(key, b, zone, before)

	def mark(self, hit, a=None):
		self.target = hit
		a = a or (self.press or {}).get("key")
		for m in self.markers.values():
			m.hide()
		if hit is None:
			return
		key, zone = hit
		host = self.host_of(key if zone == "row" else self.where(key)[0])
		marker = self.markers[host]
		if zone == "row":
			marker.setGeometry(self.row_zone(key))
			marker.raise_()
			marker.show()
			return
		r = self.drop_rect(a, key, zone)
		marker.setGeometry(r)
		marker.raise_()
		marker.show()

	def widths(self, name):
		sp = self.rows[name]
		sizes = sp.sizes()
		out = {}
		for n, s in enumerate(self.slots[name]):
			if n >= len(sizes):
				break
			h = self.holder(s)
			if h is None or sp.indexOf(h) < 0:
				continue
			w = sizes[sp.indexOf(h)]
			out[id(h)] = w
			for k in T.leaves(s):
				out[k] = w
		return out

	def all_widths(self):
		return {name: self.widths(name) for name in self.rows}

	def prune(self):
		for name in self.rows:
			self.slots[name] = self.settled(name, self.slots[name])

	def drop(self, a, b, zone, before=None):
		if zone == "row":
			self.move_to(a, b)
			return
		before = before if before is not None else self.all_widths()
		src, (row, _i) = self.where(a), self.where(b)
		kind = self.effect(a, b, zone)
		if kind == "swap" and src is None:
			return
		dims = self.all_dims()
		side = zone.replace("out-", "")
		along = T.V if side in ("top", "bottom") else T.H
		col = row in self.cols
		target = self.slot_with(b)
		alone = len(target) == 1
		old = self.holder(target)
		if kind == "swap":
			(na, ia, _x), (nb, ib, _y) = T.spot(self.slot_with(a), a), T.spot(target, b)
			na[ia], nb[ib] = b, a
			dims[a], dims[b] = dims.get(b, [0, 0]), dims.get(a, [0, 0])
		else:
			if kind == "split":
				dims[a] = list(dims.get(b, [0, 0]))
				dims[b] = list(dims[a])
				dims[a][along] = dims[b][along] = max(0, dims[a][along] - T.GAP) / 2
			elif kind == "outer":
				size = [old.height(), old.width()]
				for k in T.leaves(target):
					if k in dims:
						dims[k][along] *= 0.75
				dims[a] = list(size)
				dims[a][along] = size[along] / 4
			if src is not None:
				T.pluck(self.slot_with(a), a)
			if (col and (zone in ("out-top", "out-bottom") or (zone in ("top", "bottom") and len(T.leaves(target)) == 1))) or (not col and zone in ("out-left", "out-right")):
				slots = self.slots[row]
				i = next(i for i, s in enumerate(slots) if s is target)
				slots.insert(i + (side in ("bottom", "right")), [a])
			else:
				T.place(target, a, b, zone)
			if kind == "outer" or (kind == "split" and alone):
				for k in (id(old), id(self.panels[a])):
					before.setdefault(row, {}).pop(k, None)
				before[row][a] = dims[a][along]
			self.prune()
		self.layout_all(before, dims, a)
		self.sync_boxes()
		self.changed()

	def unstack(self, key):
		at = self.where(key)
		if at is None or len(T.leaves(self.slots[at[0]][at[1]])) < 2:
			return
		before = self.all_widths()
		slots = self.slots[at[0]]
		T.pluck(slots[at[1]], key)
		slots.insert(at[1] + 1, [key])
		self.prune()
		self.layout_all(before)
		self.changed()

	def move_to(self, key, row):
		if key in self.floats:
			self.dock_in(key, row)
			return
		at = self.where(key)
		if at is None or at[0] == row:
			return
		before = self.all_widths()
		T.pluck(self.slots[at[0]][at[1]], key)
		self.prune()
		self.slots[row].append([key])
		self.layout_all(before, None, key)
		self.sync_boxes()
		self.changed()

	def toggle_float(self, key):
		if key in self.floats:
			self.dock_in(key)
		else:
			self.float_out(key)

	def float_rect(self, key, size=None, at=None):
		g = self.float_geom.get(key)
		if at is not None:
			size = size or QSize(640, 420)
			r = QRect(at - QPoint(60, 12), size)
		elif isinstance(g, (list, tuple)) and len(g) == 4:
			r = QRect(*[int(v) for v in g])
		else:
			w, h = self.defs[key].get("size") or (max(360, (size or QSize(520, 380)).width()), max(260, (size or QSize(520, 380)).height()))
			r = QRect(0, 0, w, h)
			r.moveCenter(self.win.frameGeometry().center())
		screen = QGuiApplication.screenAt(r.center()) or QGuiApplication.screenAt(r.topLeft()) or self.win.screen()
		avail = screen.availableGeometry()
		r.setSize(r.size().boundedTo(avail.size()))
		r.moveLeft(max(avail.left(), min(r.left(), avail.right() - r.width() + 1)))
		r.moveTop(max(avail.top(), min(r.top(), avail.bottom() - r.height() + 1)))
		return r

	def float_out(self, key, at=None, shown=None):
		if key in self.floats or self.main_only(key):
			return
		p = self.panels[key]
		was = not p.isHidden() if shown is None else bool(shown)
		size = p.size() if p.isVisible() else None
		before = self.all_widths()
		src = self.where(key)
		if src is not None:
			self.home[key] = [src[0], src[1]]
			T.pluck(self.slots[src[0]][src[1]], key)
			self.prune()
		fw = FloatWindow(self, key, self.labels[key])
		fw.setMinimumSize(max(120, min(self.minw[key], 420)), 160)
		fw.hold(p)
		self.floats[key] = fw
		if at is None and key not in self.float_geom and not was:
			self.unplaced.add(key)
		fw.setGeometry(self.float_rect(key, size, at))
		self.layout_all(before)
		fw.setVisible(was)
		self.sync_boxes()
		self.changed()

	def take_in(self, key):
		fw = self.floats.pop(key, None)
		if fw is None:
			return None
		g = fw.geometry()
		if key not in self.unplaced:
			self.float_geom[key] = [g.x(), g.y(), g.width(), g.height()]
		self.unplaced.discard(key)
		shown = not fw.isHidden()
		p = self.panels[key]
		p.setParent(self.win)
		p.hide()
		fw.release()
		return shown

	def dock_in(self, key, row=None):
		if key not in self.floats:
			return
		before = self.all_widths()
		shown = self.take_in(key)
		home = self.home.get(key) or [self.defs[key]["row"], len(self.slots[self.defs[key]["row"]])]
		name = row or (home[0] if home[0] in self.rows else self.defs[key]["row"])
		i = home[1] if row is None or row == home[0] else len(self.slots[name])
		self.slots[name].insert(max(0, min(int(i), len(self.slots[name]))), [key])
		self.layout_all(before)
		self.panels[key].setVisible(bool(shown))
		self.sync_boxes()
		self.changed()

	def build(self, node, axis=T.V, root=True):
		if isinstance(node, str):
			return self.panels[node]
		k = T.name(node, axis, root)
		c = self.stacks.get(k)
		if c is None:
			c = QSplitter(Qt.Orientation.Vertical if axis == T.V else Qt.Orientation.Horizontal)
			c.setChildrenCollapsible(False)
			c.setHandleWidth(T.GAP)
			c.setStyleSheet(f"QSplitter::handle {{ background: transparent; }} QSplitter::handle:hover {{ background: {theme.LINE2}; }}")
			c.splitterMoved.connect(lambda *_a, k=k: self.keep_heights(k))
			self.stacks[k] = c
		self.nodes[k] = (T.copy(node), axis)
		for n, child in enumerate(node):
			c.insertWidget(n, self.build(child, 1 - axis, False))
		h = self.saved_sizes(k)
		c.setSizes([int(v) or 1000 for v in h.values()] if h else [1000] * len(node))
		return c

	def kids(self, k):
		node, axis = self.nodes[k]
		return {T.name(child, 1 - axis, False): child for child in node}

	def any_on(self, node):
		return any(not self.panels[k].isHidden() for k in T.leaves(node))

	def saved_sizes(self, k):
		h = self.stack_h.get(k)
		names = list(self.kids(k)) if k in self.nodes else []
		if not h or len(h) != len(names) or not any(v >= STACK_MIN for v in h):
			return None
		return dict(zip(names, h))

	def all_dims(self):
		return {k: [p.height(), p.width()] for k, p in self.panels.items() if k not in self.floats and p.isVisible()}

	def wanted(self, k, dims):
		axis = self.nodes[k][1]
		return {n: T.extent(child, axis, lambda key: dims.get(key, [0, 0])[axis], 1 - axis) for n, child in self.kids(k).items()}

	def floor_of(self, k, n):
		axis = self.nodes[k][1]
		kids = self.kids(k)
		if axis == T.V:
			return T.extent(kids[n], T.V, self.low, T.H)
		return self.stacks[k].widget(list(kids).index(n)).minimumWidth()

	def share(self, k, want, first=None):
		c = self.stacks.get(k)
		if c is None or not c.isVisible():
			return
		kids = self.kids(k)
		on = [n for n in kids if self.any_on(kids[n])]
		total = sum(c.sizes())
		if not on or total <= 0:
			return
		known = [want[n] for n in on if want.get(n, 0) >= STACK_MIN]
		each = sum(known) / len(known) if known else 1.0
		want = {n: want[n] if want.get(n, 0) >= STACK_MIN else each for n in on}
		out = {}
		if first in want and len(on) > 1 and known:
			out[first] = min(want.pop(first), total - sum(self.floor_of(k, n) for n in on if n != first))
			out[first] = max(self.floor_of(k, first), int(out[first]))
		room = total - sum(out.values())
		whole = sum(want.values())
		out.update({n: int(room * v / whole) for n, v in want.items()})
		out[next(n for n in reversed(on) if n in want)] += total - sum(out.values())
		c.setSizes([out.get(n, 0) for n in kids])
		self.remember(k)
		self.changed()

	def remember(self, k):
		c = self.stacks.get(k)
		if c is None or not c.isVisible():
			return
		kids = self.kids(k)
		last = self.saved_sizes(k) or {}
		now = dict(zip(kids, c.sizes()))
		on = [n for n in kids if self.any_on(kids[n])]
		if all(now[n] >= STACK_MIN for n in on):
			self.stack_h[k] = [now[n] if n in on else last.get(n, 0) for n in kids]

	def keep_heights(self, k):
		self.remember(k)
		self.changed()

	def show_nodes(self):
		for k, c in self.stacks.items():
			on = self.any_on(self.nodes[k][0])
			if on == c.isHidden():
				c.setVisible(on)

	def layout_all(self, before=None, dims=None, show=None):
		old = dict(self.stacks)
		dropped = dims is not None
		dims = dims if dropped else self.all_dims()
		placed = {}
		keys = [k for slots in self.slots.values() for slot in slots for k in T.leaves(slot)]
		shown = {k: k == show or not self.panels[k].isHidden() for k in keys}
		for name, sp in self.rows.items():
			holders = [self.build(slot[0]) if len(slot) == 1 and isinstance(slot[0], str) else self.build(slot[0], T.H, False) if len(slot) == 1 else self.build(slot) for slot in self.slots[name]]
			for n, h in enumerate(holders):
				sp.insertWidget(n, h)
			placed[name] = holders
		live = {k for slots in self.slots.values() for slot in slots for k, _n, _a in T.stacks(slot)}
		for k, c in old.items():
			if k in live:
				continue
			self.stacks.pop(k, None)
			self.nodes.pop(k, None)
			for p in self.panels.values():
				if p.parent() is c:
					p.setParent(self.win)
					p.hide()
			c.hide()
			c.setParent(None)
			c.deleteLater()
		for k, on in shown.items():
			if on == self.panels[k].isHidden():
				self.panels[k].setVisible(on)
		self.show_nodes()
		for name, sp in self.rows.items():
			for n, slot in enumerate(self.slots[name]):
				sp.setStretchFactor(n, max(self.stretch[k] for k in T.leaves(slot)))
			self.fit_mins(name)
			if before is not None:
				self.keep_widths(name, placed[name], before.get(name) or {}, dims)
		if before is None:
			return
		fresh = live - set(old)
		for k in sorted(live, key=lambda k: -len(k)):
			if k not in fresh and not (dropped and show in T.leaves(self.nodes[k][0])):
				continue
			want = self.wanted(k, dims) if dropped else self.saved_sizes(k) or self.wanted(k, dims)
			QTimer.singleShot(0, lambda k=k, want=want: self.share(k, want))

	def keep_widths(self, name, holders, before, dims):
		axis = T.V if name in self.cols else T.H
		sp = self.rows[name]
		sizes = sp.sizes()
		total = sum(sizes)
		if total <= 0 or len(sizes) != len(holders):
			return
		fresh = []
		for i, (slot, h) in enumerate(zip(self.slots[name], holders)):
			if h.isHidden():
				continue
			if id(h) not in before and not any(k in before for k in T.leaves(slot)):
				fresh.append(i)
			known = any(k in before for k in T.leaves(slot))
			w = before.get(id(h)) or (int(T.extent(slot, axis, lambda k: dims.get(k, [0, 0])[axis])) if known else 0)
			sizes[i] = max(self.along(name, h), w or sizes[i])
		diff = total - sum(sizes)
		if fresh and diff:
			for i in fresh:
				sizes[i] = max(self.along(name, holders[i]), sizes[i] + diff // len(fresh))
		sp.setSizes(sizes)

	def fit_mins(self, name):
		sp = self.rows[name]
		want = [(self.holder(s), self.span(s)) for s in self.slots[name]]
		want = [(h, m) for h, m in want if h is not None]
		shown = [(h, m) for h, m in want if not h.isHidden()]
		screen = self.host_win(self.host_of(name)).screen()
		wide = screen.availableGeometry().width() if screen is not None else 1920
		if name in self.cols:
			for h, m in want:
				v = min(m, int(wide * COL_SHARE))
				if h.minimumWidth() != v:
					h.setMinimumWidth(v)
			self.push_mins(name)
			return
		side = sum(max([min(self.span(s), int(wide * COL_SHARE)) for s in self.slots[c] if any(self.is_shown(k) for k in T.leaves(s))] + [0]) + 14 for c in self.cols if name in self.main_rows and not self.row_empty(c))
		room = wide - 2 * EDGE - 18 - side - sp.handleWidth() * max(0, len(shown) - 1)
		floor = min(FLOOR, max(40, room // max(1, len(shown))))
		out, free, k = {}, list(shown), 1.0
		while free and room > 200:
			total = sum(m for _h, m in free)
			k = min(1.0, room / total) if total > 0 else 1.0
			low = [(h, m) for h, m in free if m * k < min(floor, m)]
			if not low:
				break
			for h, m in low:
				out[id(h)] = min(floor, m)
				room -= out[id(h)]
			free = [x for x in free if x not in low]
		for h, m in want:
			v = out.get(id(h), max(min(floor, m), int(m * k)))
			if h.minimumWidth() != v:
				h.setMinimumWidth(v)
		self.push_mins(name)

	def span(self, node, axis=T.V):
		if isinstance(node, str):
			return self.minw[node]
		if axis == T.V:
			return max(self.span(child, T.H) for child in node)
		on = [child for child in node if self.any_on(child)] or node
		return sum(self.span(child, T.V) for child in on) + T.GAP * (len(on) - 1)

	def push_mins(self, name):
		for slot in self.slots[name]:
			h = self.holder(slot)
			if h is None:
				continue
			if len(slot) > 1:
				self.push_min(slot, h.minimumWidth())
			elif isinstance(slot[0], list):
				self.push_min(slot[0], h.minimumWidth(), T.H, False)

	def push_min(self, node, width, axis=T.V, root=True):
		c = self.stacks.get(T.name(node, axis, root))
		if c is None:
			return
		spans = [self.span(child, 1 - axis) for child in node]
		if axis == T.V:
			each = [min(v, width) for v in spans]
		else:
			on = [v for child, v in zip(node, spans) if self.any_on(child)] or spans
			k = min(1.0, max(1, width - T.GAP * (len(on) - 1)) / max(1, sum(on)))
			each = [max(1, int(v * k)) for v in spans]
		for n, (child, v) in enumerate(zip(node, each)):
			w = c.widget(n)
			if w.minimumWidth() != v:
				w.setMinimumWidth(v)
			if isinstance(child, list):
				self.push_min(child, v, 1 - axis, False)

	def sync_boxes(self):
		for name, box in self.boxes.items():
			on = any(self.own_shown(k) for s in self.slots[name] for k in T.leaves(s))
			if box is not None and on == box.isHidden():
				box.setVisible(on)
		for w in self.windows.values():
			w.refresh()
		for name in self.cols + [n for n in self.rows if n not in self.cols]:
			self.fit_mins(name)

	def entry_row(self, host, key):
		return self.windows[host].rows[0][0] if host in self.windows else self.defs[key]["row"]

	def host_label(self, host):
		return f"WINDOW {self.windows[host].number}" if host in self.windows else "THE MAIN WINDOW"

	def lives_in(self, key):
		here = self.where(key)
		return self.host_of(here[0]) if here is not None else None

	def bring(self, key, host):
		if self.main_only(key):
			host = "main"
		row = self.entry_row(host, key)
		if key in self.floats:
			self.dock_in(key, row)
			self.set_shown(key, True)
			return
		self.move_to(key, row)
		self.set_shown(key, True)

	def parked_in(self, key):
		if key in self.floats or not self.own_shown(key):
			return None
		w = self.windows.get(self.lives_in(key))
		return w if w is not None and w.isHidden() else None

	def state_in(self, key, host):
		if self.parked_in(key) is not None:
			return "parked"
		if not self.is_shown(key):
			return "off"
		return "here" if key not in self.floats and self.lives_in(key) == host else "away"

	def flip(self, key, host):
		state = self.state_in(key, host)
		if state == "parked":
			self.show_window(self.parked_in(key).key)
		elif state == "here":
			self.set_shown(key, False)
		elif key not in self.floats and self.lives_in(key) == host:
			self.set_shown(key, True)
		else:
			self.bring(key, host)

	def mark_items(self, items, host):
		here = "this window" if host in self.windows else "the main window"
		for a, k in items:
			state = self.state_in(k, host)
			where = "its own window" if k in self.floats else self.host_label(self.lives_in(k)).lower()
			a.setIcon(mark_icon(state))
			a.setToolTip({"here": f"shown in {here}: click hides it", "away": f"shown in {where}: click brings it into {here}", "off": f"hidden: click shows it in {here}", "parked": f"kept in {where}, which is hidden: click shows that window again, as it was"}[state])

	def ask_reset(self, parent=None):
		box = QMessageBox(QMessageBox.Icon.Question, "Reset the layout", "Put every panel back at its original place, shown, with its original size?\n\nExtra windows are closed and the current arrangement is lost (LAYOUTS → SAVE THIS LAYOUT keeps it).", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, parent or QApplication.activeWindow() or self.win)
		box.setStyleSheet(theme.STYLE)
		box.setDefaultButton(QMessageBox.StandardButton.Cancel)
		return box.exec() == QMessageBox.StandardButton.Yes

	def over_panel(self, gpos, host):
		return any(k not in self.floats and p.isVisible() and self.lives_in(k) == host and p.rect().contains(p.mapFromGlobal(gpos)) for k, p in self.panels.items())

	def menu(self, gpos, key=None, host=None, keep=False, in_layouts=False):
		if host is None:
			host = (self.lives_in(key) if key is not None else self.host_at(gpos)) or "main"
		m = StayMenu(self.host_win(host), keep)
		m.setFont(theme.ui(8))
		m.setStyleSheet(f"QMenu {{ icon-size: {MARK_W}px; }}")
		menu_title(m, f"PANELS · WINDOW {self.windows[host].number}" if host in self.windows else "PANELS")
		items = []
		for k, label in sorted(self.labels.items(), key=lambda kv: kv[1].lower()):
			a = m.addAction(label)
			a.setProperty("stay", True)
			a.triggered.connect(lambda _c=False, k=k: (self.flip(k, host), self.mark_items(items, host)))
			items.append((a, k))
		self.mark_items(items, host)
		if self.more is not None:
			m.addSeparator()
			self.more(m)
		if key is not None:
			m.addSeparator()
			name = self.labels[key]
			at = self.where(key)
			own = self.host_of(at[0]) if at is not None else host
			if key in self.floats:
				a = m.addAction(f"DOCK {name}")
				a.setToolTip("put it back where it was before it got its own window")
				a.triggered.connect(lambda _c=False, k=key: (m.close(), self.dock_in(k)))
			elif not self.main_only(key):
				a = m.addAction(f"FLOAT {name}")
				a.setToolTip("give it its own window, to put anywhere (another screen for instance)\n(dragging its title out of the window does it too)")
				a.triggered.connect(lambda _c=False, k=key: (m.close(), self.float_out(k)))
			for n, row in enumerate(self.host_rows(own)):
				if at is not None and at[0] == row:
					continue
				a = m.addAction(f"MOVE {name} TO THE {ROW_WORDS[min(n, 2)]} ROW")
				a.setToolTip(f"at the right end of that row of {self.host_label(own).lower()} · dragging its title does it too: onto another panel to place it precisely\n(edges: next to it or stacked with it · middle: swap), or onto the edge of the window where an empty row would be")
				a.triggered.connect(lambda _c=False, k=key, r=row: (m.close(), self.dock_in(k, r) if k in self.floats else self.move_to(k, r)))
			for n, col in enumerate(self.cols if own == "main" else []):
				if at is not None and at[0] == col:
					continue
				a = m.addAction(f"MOVE {name} TO THE {'LEFT' if n == 0 else 'RIGHT'} COLUMN")
				a.setToolTip("a column takes the whole height of the main window, next to the rows: handy for a long list of levers\ndragging its title onto the left or right edge of the window does it too")
				a.triggered.connect(lambda _c=False, k=key, r=col: (m.close(), self.dock_in(k, r) if k in self.floats else self.move_to(k, r)))
			for h in ["main"] + ([] if self.main_only(key) else list(self.windows)):
				if h == own and key not in self.floats:
					continue
				if h == "main" and key in self.floats:
					continue
				a = m.addAction(f"MOVE {name} TO {self.host_label(h)}")
				a.setToolTip("into that window (dragging its title there does it too)")
				a.triggered.connect(lambda _c=False, k=key, h=h: (m.close(), self.bring(k, h)))
			if not self.main_only(key):
				a = m.addAction(f"MOVE {name} TO A NEW WINDOW")
				a.setToolTip("opens an extra window and puts this panel in it")
				a.triggered.connect(lambda _c=False, k=key: (m.close(), self.bring(k, self.add_window().key)))
			if at is not None and len(T.leaves(self.slots[at[0]][at[1]])) > 1:
				u = m.addAction(f"UNSTACK {name}")
				u.setToolTip("put it back in its own place, right of the stack\n(dragging its title onto the left or right edge of a panel does it too)")
				u.triggered.connect(lambda _c=False, k=key: (m.close(), self.unstack(k)))
		m.addSeparator()
		n = m.addAction("NEW WINDOW")
		n.setToolTip("an empty extra window with its own rows, to lay panels out on another screen or behind the main one (it has its own entry in the taskbar and in Alt+Tab): drag their titles into it, or right-click in it\nits ✕ hides it with its panels as they are, WINDOWS shows it again")
		n.triggered.connect(lambda _c=False: m.redo(self.add_window))
		if host in self.windows:
			c = m.addAction(f"HIDE WINDOW {self.windows[host].number}")
			c.setToolTip("the window goes away with its panels, as they are: its button in WINDOWS shows it again")
			c.triggered.connect(lambda _c=False, h=host: (m.close(), self.hide_window(h)))
			c = m.addAction(f"REMOVE WINDOW {self.windows[host].number}")
			c.setToolTip("deletes this window: its panels go back to the main window, hidden, and its arrangement is lost")
			c.triggered.connect(lambda _c=False, h=host: (m.close(), QTimer.singleShot(0, lambda: self.ask_remove(h) and self.close_window(h))))
		r = m.addAction("RESET THE LAYOUT")
		r.setToolTip("every panel back to its original place in the main window, shown, with its original size (extra windows are closed)")
		r.triggered.connect(lambda _c=False: m.redo(lambda: self.ask_reset() and self.reset()))
		m.setToolTipsVisible(True)
		if in_layouts and m.layouts is not None:
			QTimer.singleShot(0, lambda: m.setActiveAction(m.layouts.menuAction()))
		m.exec(gpos)
		then, back = m.then, m.in_layouts
		m.deleteLater()
		if then is None:
			return
		then()
		QTimer.singleShot(0, lambda: self.menu(gpos, key, host, keep, back))

	def set_shown(self, key, on):
		on = bool(on)
		w = self.panels[key].window() if key not in self.floats else None
		if on and isinstance(w, PanelWindow) and w.isHidden():
			self.show_window(w.key)
		if on == self.is_shown(key):
			if on and key in self.floats:
				self.floats[key].raise_()
			return
		fw = self.floats.get(key)
		if fw is not None:
			if on and key in self.unplaced:
				self.unplaced.discard(key)
				fw.setGeometry(self.float_rect(key))
			fw.setVisible(on)
			if on:
				fw.raise_()
			self.changed()
			return
		p = self.panels[key]
		name, i = self.where(key)
		slot = self.slots[name][i]
		if len(T.leaves(slot)) > 1:
			c = self.stacks[T.name(slot)]
			was = not c.isHidden()
			steps = [s for s in T.chain(slot, key) if s[0] != s[1]]
			want = {}
			for k, _child in steps:
				self.remember(k)
				want[k] = self.saved_sizes(k) or {}
			p.setVisible(on)
			now = self.any_on(slot)
			if now != was:
				p.setVisible(True)
				self.place(name, c, now)
				p.setVisible(on)
			self.show_nodes()
			for k, child in steps:
				QTimer.singleShot(0, lambda k=k, child=child: self.share(k, want[k], child if on else None))
		else:
			self.place(name, p, on)
		self.sync_boxes()
		self.fit_mins(name)
		self.changed()

	def place(self, name, w, on):
		sp = self.rows[name]
		sizes = sp.sizes()
		i = sp.indexOf(w)
		if i < 0:
			w.setVisible(on)
			return
		if on:
			give = max(self.along(name, w), w.property("dock_w") or self.along(name, w))
			w.show()
			others = self.shown_at(sp, i)
			if others:
				n = max(others, key=lambda k: sizes[k])
				sizes[n] = max(self.along(name, sp.widget(n)), sizes[n] - give)
			sizes[i] = give
		else:
			w.setProperty("dock_w", w.height() if name in self.cols else w.width())
			w.hide()
			near = sorted(self.shown_at(sp, i), key=lambda k: (abs(k - i), k < i))
			if near:
				sizes[near[0]] += sizes[i]
			sizes[i] = 0
		sp.setSizes(sizes)

	def shown_at(self, sp, i):
		return [k for k in range(sp.count()) if k != i and not sp.widget(k).isHidden()]

	def changed(self):
		if self.on_change is not None:
			QTimer.singleShot(0, self.on_change)

	def dump(self):
		for k in self.stacks:
			self.remember(k)
		geom = dict(self.float_geom)
		for k, fw in self.floats.items():
			if k in self.unplaced:
				continue
			g = fw.geometry()
			geom[k] = [g.x(), g.y(), g.width(), g.height()]
		away = {name for w in self.windows.values() if w.isHidden() or w.isMinimized() for name, _sp, _box in w.rows}
		sizes = {name: sp.sizes() for name, sp in self.rows.items() if name not in away and sum(sp.sizes()) > 0 and not self.boxes[name].isHidden()}
		wins = []
		for k, w in self.windows.items():
			g = w.normal_geom or (w.normalGeometry() if w.isMinimized() and w.normalGeometry().isValid() else w.geometry())
			wins.append({"key": k, "geom": [g.x(), g.y(), g.width(), g.height()], "maxed": w.maxed(), "hidden": w.isHidden(), "name": w.label_name, "heights": w.heights if w.heights and (w.isHidden() or w.isMinimized()) else w.split.sizes()})
		return {"v": 2, "windows": wins, "window_names": {k: v for k, v in self.window_names.items() if v}, "rows": {name: [T.leaves(s) for s in slots] for name, slots in self.slots.items()}, "trees": {name: T.copy(slots) for name, slots in self.slots.items()}, "hidden": [k for k in self.panels if not self.own_shown(k)], "floating": sorted(self.floats), "geom": geom, "home": dict(self.home), "stacks": {k: v for k, v in self.stack_h.items() if k in self.stacks}, "sizes": {**self.sizes, **sizes}}

	def load(self, d):
		if not isinstance(d, dict) or not isinstance(d.get("rows"), dict):
			return
		for key in list(self.windows):
			self.close_window(key)
		for key in list(self.floats):
			self.take_in(key)
		heights = {}
		names = d.get("window_names") if isinstance(d.get("window_names"), dict) else {}
		self.window_names = {str(k): str(v) for k, v in names.items() if v}
		hide = []
		for wd in d.get("windows") or []:
			key = str((wd or {}).get("key") or "")
			if key[:1] == "w" and key[1:].isdigit():
				if wd.get("name"):
					self.window_names[key] = str(wd["name"])
				self.add_window(key, wd.get("geom"), bool(wd.get("maxed")), not wd.get("hidden"))
				heights[key] = wd.get("heights")
				if wd.get("hidden"):
					hide.append(key)
		floating = [k for k in d.get("floating") or [] if k in self.panels]
		seen = set(floating)
		rows = {name: [] for name in self.rows}
		for name in self.rows:
			flat = d["rows"].get(name) or []
			tree = (d.get("trees") if isinstance(d.get("trees"), dict) else {}).get(name)
			tree = T.clean(tree, {k for s in flat if isinstance(s, list) for k in s if isinstance(k, str)}, set()) if isinstance(tree, list) else None
			same = tree is not None and [T.leaves(s) for s in tree] == flat
			for s in tree if same else flat:
				s = T.clean(s, self.panels, seen) if isinstance(s, list) else []
				if s:
					rows[name].append(s)
		rows = {name: self.settled(name, slots) for name, slots in rows.items()}
		fresh = [k for k in self.panels if k not in seen]
		grown = {}
		for k in fresh:
			if self.defs[k].get("float"):
				floating.append(k)
			else:
				rows[self.defs[k]["row"]].append([k])
				grown.setdefault(self.defs[k]["row"], []).append(0 if self.defs[k].get("hidden") else self.minw[k])
		self.slots = rows
		self.stack_h = {k: v for k, v in (d.get("stacks") or {}).items() if isinstance(v, list)}
		self.float_geom = {k: v for k, v in (d.get("geom") or {}).items() if k in self.panels and isinstance(v, list) and len(v) == 4}
		self.home = {k: v for k, v in (d.get("home") or {}).items() if k in self.panels and isinstance(v, list) and len(v) == 2 and v[0] in self.rows}
		self.sizes = {name: list(v) + grown.get(name, []) for name, v in (d.get("sizes") or {}).items() if name in self.rows and isinstance(v, list)}
		for name, v in self.default_sizes.items():
			self.sizes.setdefault(name, list(v))
		hidden = set(d.get("hidden") or []) | {k for k in fresh if self.defs[k].get("hidden")}
		for key in hide:
			inside = {k for name, _sp, _box in self.windows[key].rows for s in rows.get(name, []) for k in T.leaves(s)}
			if inside and inside <= hidden:
				hidden -= inside
		self.layout_all()
		for k, p in self.panels.items():
			if k not in floating:
				p.setVisible(k not in hidden)
		self.show_nodes()
		for name in self.rows:
			self.fit_mins(name)
		for k in floating:
			self.float_out(k, shown=k not in hidden)
		self.sync_boxes()
		for key, h in heights.items():
			w = self.windows.get(key)
			if w is not None and isinstance(h, list) and len(h) == w.split.count() and sum(h) > 0:
				w.heights = [int(v) for v in h]
				if key not in hide:
					w.split.setSizes(w.heights)
					QTimer.singleShot(0, lambda key=key: self.settle_window(key))
		self.restore_sizes()
		self.changed()

	def restore_sizes(self, only=None):
		for name, sp in self.rows.items():
			if only is not None and name not in only:
				continue
			want = self.sizes.get(name)
			if not want or len(want) != sp.count():
				continue
			total = (sp.height() if name in self.cols else sp.width()) - sp.handleWidth() * max(0, sum(1 for i in range(sp.count()) if not sp.widget(i).isHidden()) - 1)
			sizes = [0 if sp.widget(i).isHidden() else int(v) for i, v in enumerate(want)]
			rest = [i for i, v in enumerate(sizes) if v == REST]
			if rest:
				left = max(0, total - sum(v for v in sizes if v > 0))
				for i in rest:
					sizes[i] = max(self.along(name, sp.widget(i)), left // len(rest))
			if sum(sizes) > 0:
				sp.setSizes(sizes)
		self.changed()
