from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMenu, QSplitter, QVBoxLayout, QWidget

from ui import theme
from ui.frame import EDGE, EdgeFilter, Frameless
from ui.widgets import WindowButton, button, menu_title

TITLE = 25
EDGE_V = 0.3
EDGE_H = 0.2
FLOOR = 90
REST = -1


class StayMenu(QMenu):
	def mouseReleaseEvent(self, e):
		a = self.actionAt(e.position().toPoint())
		if a is not None and a.isCheckable() and a.isEnabled():
			a.trigger()
			return
		super().mouseReleaseEvent(e)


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
		self.setToolTip("drag to move this window · double-click: back into the main window")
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
			self.win.drag_from(e.globalPosition().toPoint())

	def mouseDoubleClickEvent(self, e):
		if e.button() == Qt.MouseButton.LeftButton:
			self.win.dock.dock_in(self.win.key)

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
	def __init__(self, win, rows, panels, on_change=None, more=None, sizes=None):
		super().__init__(win)
		self.win = win
		self.rows = {name: sp for name, sp, _box in rows}
		self.boxes = {name: box for name, _sp, box in rows}
		self.row_names = {name: name.upper() for name in self.rows}
		self.defs = {d["key"]: d for d in panels}
		self.panels = {k: d["panel"] for k, d in self.defs.items()}
		self.labels = {k: d["label"] for k, d in self.defs.items()}
		self.stretch = {k: d.get("stretch", 1) for k, d in self.defs.items()}
		self.minw = {k: d.get("minw", 140) for k, d in self.defs.items()}
		self.slots = {name: [] for name in self.rows}
		self.on_change = on_change
		self.more = more
		self.press = None
		self.target = None
		self.stacks = {}
		self.stack_h = {}
		self.floats = {}
		self.float_geom = {}
		self.unplaced = set()
		self.home = {}
		self.grips = {}
		self.default_sizes = {name: list(v) for name, v in (sizes or {}).items()}
		self.sizes = {name: list(v) for name, v in self.default_sizes.items()}
		self.marker = Marker(win)
		for p in self.panels.values():
			p.installEventFilter(self)
		for sp in self.rows.values():
			sp.installEventFilter(self)
		self.reset(False)

	def reset(self, notify=True):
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
			self.changed()

	def add_grip(self, widget, key, test):
		self.grips[widget] = (key, test)
		widget.installEventFilter(self)

	def key_of(self, obj):
		return next((k for k, p in self.panels.items() if p is obj), None)

	def where(self, key):
		for name, slots in self.slots.items():
			for i, s in enumerate(slots):
				if key in s:
					return name, i
		return None

	def slot_with(self, key):
		at = self.where(key)
		return self.slots[at[0]][at[1]] if at else None

	def is_shown(self, key):
		fw = self.floats.get(key)
		return not (fw.isHidden() if fw is not None else self.panels[key].isHidden())

	def holder(self, slot):
		return self.panels[slot[0]] if len(slot) == 1 else self.stacks.get(tuple(slot))

	def at(self, gpos):
		for k, p in self.panels.items():
			if k in self.floats or not p.isVisible():
				continue
			pos = p.mapFromGlobal(gpos)
			if not p.rect().contains(pos):
				continue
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

	def allowed(self, a, hit):
		if hit is None or hit[0] == a:
			return None
		b, zone = hit
		if zone in ("top", "bottom"):
			slot = self.slot_with(b)
			if len(slot) == 2 and a not in slot:
				return b, "center"
		return hit

	def eventFilter(self, obj, e):
		t = e.type()
		if t == QEvent.Type.Resize and isinstance(obj, QSplitter):
			name = next((n for n, sp in self.rows.items() if sp is obj), None)
			if name is not None:
				self.fit_mins(name)
			return False
		key = self.key_of(obj)
		test = None
		if key is None:
			grip = self.grips.get(obj)
			if grip is None:
				return False
			key, test = grip
		if t == QEvent.Type.ContextMenu:
			if test is not None and not test(e.pos()):
				return False
			if test is None and self.defs[key].get("menu") == "title" and e.pos().y() >= TITLE:
				return False
			self.menu(e.globalPos(), key)
			return True
		if t in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick) and e.button() == Qt.MouseButton.LeftButton:
			inside = test(e.position().toPoint()) if test is not None else e.position().y() < TITLE
			if not inside:
				return False
			if t == QEvent.Type.MouseButtonDblClick:
				self.press = None
				QTimer.singleShot(0, lambda k=key: self.toggle_float(k))
				return True
			self.press = {"key": key, "at": e.globalPosition().toPoint(), "drag": False}
			return True
		if self.press is None:
			return False
		if t == QEvent.Type.MouseMove:
			g = e.globalPosition().toPoint()
			if not self.press["drag"] and (g - self.press["at"]).manhattanLength() >= QApplication.startDragDistance():
				fw = self.floats.get(self.press["key"])
				if fw is not None:
					self.press = None
					fw.drag_from(g)
					return True
				self.press["drag"] = True
				QApplication.setOverrideCursor(Qt.CursorShape.ClosedHandCursor)
			if self.press["drag"]:
				self.mark(self.allowed(self.press["key"], self.at(g)))
			return True
		if t == QEvent.Type.MouseButtonRelease and e.button() == Qt.MouseButton.LeftButton:
			press, self.press = self.press, None
			if press["drag"]:
				QApplication.restoreOverrideCursor()
				target = self.target
				self.mark(None)
				g = e.globalPosition().toPoint()
				if target is not None:
					self.drop(press["key"], *target)
				elif not self.win.frameGeometry().contains(g):
					self.float_out(press["key"], at=g)
			return True
		return False

	def mark(self, hit):
		self.target = hit
		if hit is None:
			self.marker.hide()
			return
		key, zone = hit
		p = self.panels[key]
		r = QRect(p.mapTo(self.win, p.rect().topLeft()), p.size())
		if zone == "top":
			r.setHeight(r.height() // 2)
		elif zone == "bottom":
			r.setTop(r.top() + r.height() // 2)
		elif zone == "left":
			r.setWidth(max(24, r.width() // 4))
		elif zone == "right":
			r.setLeft(r.right() - max(24, r.width() // 4))
		self.marker.setGeometry(r)
		self.marker.raise_()
		self.marker.show()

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
			for k in s:
				out[k] = w
		return out

	def all_widths(self):
		return {name: self.widths(name) for name in self.rows}

	def prune(self):
		for name in self.rows:
			self.slots[name] = [s for s in self.slots[name] if s]

	def drop(self, a, b, zone):
		before = self.all_widths()
		src = self.where(a)
		if zone == "center":
			if src is None:
				return
			sa, sb = self.slot_with(a), self.slot_with(b)
			sa[sa.index(a)], sb[sb.index(b)] = b, a
		else:
			if src is not None:
				self.slot_with(a).remove(a)
			if zone in ("top", "bottom"):
				slot = self.slot_with(b)
				slot.insert(slot.index(b) + (zone == "bottom"), a)
			else:
				row, _i = self.where(b)
				slots = self.slots[row]
				i = next(i for i, s in enumerate(slots) if b in s)
				slots.insert(i + (zone == "right"), [a])
			self.prune()
		self.layout_all(before)
		self.panels[a].show()
		self.sync_boxes()
		self.changed()

	def unstack(self, key):
		at = self.where(key)
		if at is None or len(self.slots[at[0]][at[1]]) < 2:
			return
		before = self.all_widths()
		self.slots[at[0]][at[1]].remove(key)
		self.slots[at[0]].insert(at[1] + 1, [key])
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
		self.slots[at[0]][at[1]].remove(key)
		self.prune()
		self.slots[row].append([key])
		self.layout_all(before)
		self.panels[key].show()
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
		if key in self.floats:
			return
		p = self.panels[key]
		was = not p.isHidden() if shown is None else bool(shown)
		size = p.size() if p.isVisible() else None
		before = self.all_widths()
		src = self.where(key)
		if src is not None:
			self.home[key] = [src[0], src[1]]
			self.slots[src[0]][src[1]].remove(key)
			self.prune()
		fw = FloatWindow(self, key, self.labels[key])
		fw.setMinimumSize(max(240, min(self.minw[key], 420)), 160)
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

	def stack_for(self, slot):
		k = tuple(slot)
		c = self.stacks.get(k)
		if c is None:
			c = QSplitter(Qt.Orientation.Vertical)
			c.setChildrenCollapsible(False)
			c.setHandleWidth(6)
			c.setStyleSheet(f"QSplitter::handle {{ background: transparent; }} QSplitter::handle:hover {{ background: {theme.LINE2}; }}")
			c.splitterMoved.connect(lambda *_a, k=k: self.keep_heights(k))
			self.stacks[k] = c
		for n, key in enumerate(slot):
			c.insertWidget(n, self.panels[key])
		h = self.stack_h.get("+".join(slot))
		if h and len(h) == 2 and min(h) > 40:
			c.setSizes(h)
		else:
			c.setSizes([1000, 1000])
		return c

	def keep_heights(self, k):
		c = self.stacks.get(k)
		if c is not None:
			self.stack_h["+".join(k)] = c.sizes()
			self.changed()

	def layout_all(self, before=None):
		old = dict(self.stacks)
		placed = {}
		for name, sp in self.rows.items():
			holders = [self.panels[s[0]] if len(s) == 1 else self.stack_for(s) for s in self.slots[name]]
			for n, h in enumerate(holders):
				sp.insertWidget(n, h)
			placed[name] = holders
		live = {tuple(s) for slots in self.slots.values() for s in slots if len(s) == 2}
		for k, c in old.items():
			if k in live:
				continue
			self.stacks.pop(k, None)
			for p in self.panels.values():
				if p.parent() is c:
					p.setParent(self.win)
					p.hide()
			c.hide()
			c.setParent(None)
			c.deleteLater()
		for name, sp in self.rows.items():
			for n, (slot, h) in enumerate(zip(self.slots[name], placed[name])):
				sp.setStretchFactor(n, max(self.stretch[k] for k in slot))
				if len(slot) == 2:
					h.setVisible(any(not self.panels[k].isHidden() for k in slot))
			self.fit_mins(name)
			if before is not None:
				self.keep_widths(name, placed[name], before.get(name) or {})

	def keep_widths(self, name, holders, before):
		sp = self.rows[name]
		sizes = sp.sizes()
		total = sum(sizes)
		if total <= 0 or len(sizes) != len(holders):
			return
		fresh = []
		for i, (slot, h) in enumerate(zip(self.slots[name], holders)):
			if h.isHidden():
				continue
			if id(h) not in before and not any(k in before for k in slot):
				fresh.append(i)
			w = before.get(id(h)) or max([before.get(k) or 0 for k in slot] + [0])
			sizes[i] = max(h.minimumWidth(), w or sizes[i])
		diff = total - sum(sizes)
		if fresh and diff:
			for i in fresh:
				sizes[i] = max(holders[i].minimumWidth(), sizes[i] + diff // len(fresh))
		sp.setSizes(sizes)

	def fit_mins(self, name):
		sp = self.rows[name]
		want = [(self.holder(s), max(self.minw[k] for k in s)) for s in self.slots[name]]
		want = [(h, m) for h, m in want if h is not None]
		shown = [(h, m) for h, m in want if not h.isHidden()]
		need = sum(m for _h, m in shown) + sp.handleWidth() * max(0, len(shown) - 1)
		screen = self.win.screen()
		room = max(sp.width(), (screen.availableGeometry().width() if screen is not None else 0) - 4 * EDGE - 12)
		k = min(1.0, room / need) if need > 0 and room > 200 else 1.0
		for h, m in want:
			v = max(min(FLOOR, m), int(m * k))
			if h.minimumWidth() != v:
				h.setMinimumWidth(v)

	def sync_boxes(self):
		for name, box in self.boxes.items():
			on = any(self.is_shown(k) for s in self.slots[name] for k in s)
			if box is not None and on == box.isHidden():
				box.setVisible(on)

	def menu(self, gpos, key=None):
		m = StayMenu(self.win)
		m.setFont(theme.ui(8))
		menu_title(m, "PANELS")
		for k, label in self.labels.items():
			a = m.addAction(label + (" · WINDOW" if k in self.floats else ""))
			a.setCheckable(True)
			a.setChecked(self.is_shown(k))
			a.setToolTip("shown or hidden" + (" (it lives in its own window)" if k in self.floats else ""))
			a.toggled.connect(lambda on, k=k: self.set_shown(k, on))
		if self.more is not None:
			m.addSeparator()
			self.more(m)
		if key is not None:
			m.addSeparator()
			name = self.labels[key]
			if key in self.floats:
				a = m.addAction(f"DOCK {name}")
				a.setToolTip("put it back into the main window, where it was\n(double-clicking its title does it too)")
				a.triggered.connect(lambda _c=False, k=key: (m.close(), self.dock_in(k)))
			else:
				a = m.addAction(f"FLOAT {name}")
				a.setToolTip("give it its own window, to put anywhere (another screen for instance)\n(double-clicking its title, or dragging it out of the window, does it too)")
				a.triggered.connect(lambda _c=False, k=key: (m.close(), self.float_out(k)))
			at = self.where(key)
			for row in self.rows:
				if at is not None and at[0] == row:
					continue
				a = m.addAction(f"MOVE {name} TO THE {self.row_names[row]} ROW")
				a.setToolTip("at the right end of that row: drag its title onto another panel to place it precisely\n(edges: next to it or stacked with it · middle: swap)")
				a.triggered.connect(lambda _c=False, k=key, r=row: (m.close(), self.move_to(k, r)))
			if at is not None and len(self.slots[at[0]][at[1]]) == 2:
				u = m.addAction(f"UNSTACK {name}")
				u.setToolTip("put it back in its own place, right of the other one\n(dragging its title onto the left or right edge of a panel does it too)")
				u.triggered.connect(lambda _c=False, k=key: (m.close(), self.unstack(k)))
		m.addSeparator()
		r = m.addAction("RESET THE LAYOUT")
		r.setToolTip("every panel back to its original place, shown, with its original size")
		r.triggered.connect(lambda _c=False: (m.close(), self.reset()))
		m.setToolTipsVisible(True)
		m.exec(gpos)
		m.deleteLater()

	def set_shown(self, key, on):
		on = bool(on)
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
		if len(slot) == 2:
			c = self.stacks[tuple(slot)]
			was = not c.isHidden()
			p.setVisible(on)
			now = any(not self.panels[k].isHidden() for k in slot)
			if on and min(c.sizes()) < 40:
				c.setSizes([1000, 1000])
			if now != was:
				p.setVisible(True)
				self.place(name, c, now)
				p.setVisible(on)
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
			give = max(w.minimumWidth(), w.property("dock_w") or w.minimumWidth())
			w.show()
			others = self.shown_at(sp, i)
			if others:
				n = max(others, key=lambda k: sizes[k])
				sizes[n] = max(sp.widget(n).minimumWidth(), sizes[n] - give)
			sizes[i] = give
		else:
			w.setProperty("dock_w", w.width())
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
		for k, c in self.stacks.items():
			if c.isVisible() and min(c.sizes()) > 40:
				self.stack_h["+".join(k)] = c.sizes()
		geom = dict(self.float_geom)
		for k, fw in self.floats.items():
			if k in self.unplaced:
				continue
			g = fw.geometry()
			geom[k] = [g.x(), g.y(), g.width(), g.height()]
		sizes = {name: sp.sizes() for name, sp in self.rows.items() if sum(sp.sizes()) > 0 and not self.boxes[name].isHidden()}
		return {"v": 2, "rows": {name: [list(s) for s in slots] for name, slots in self.slots.items()}, "hidden": [k for k in self.panels if not self.is_shown(k)], "floating": sorted(self.floats), "geom": geom, "home": dict(self.home), "stacks": {k: v for k, v in self.stack_h.items() if tuple(k.split("+")) in self.stacks}, "sizes": {**self.sizes, **sizes}}

	def load(self, d):
		if not isinstance(d, dict) or not isinstance(d.get("rows"), dict):
			return
		for key in list(self.floats):
			self.take_in(key)
		floating = [k for k in d.get("floating") or [] if k in self.panels]
		seen = set(floating)
		rows = {name: [] for name in self.rows}
		for name in self.rows:
			for s in d["rows"].get(name) or []:
				s = [k for k in (s if isinstance(s, list) else []) if k in self.panels and k not in seen][:2]
				seen.update(s)
				if s:
					rows[name].append(s)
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
		hidden = set(d.get("hidden") or []) | {k for k in fresh if self.defs[k].get("hidden")}
		self.layout_all()
		for k, p in self.panels.items():
			if k not in floating:
				p.setVisible(k not in hidden)
		for name in self.rows:
			for slot in self.slots[name]:
				if len(slot) == 2:
					self.stacks[tuple(slot)].setVisible(any(k not in hidden for k in slot))
		for k in floating:
			self.float_out(k, shown=k not in hidden)
		self.sync_boxes()
		self.restore_sizes()
		self.changed()

	def restore_sizes(self):
		for name, sp in self.rows.items():
			want = self.sizes.get(name)
			if not want or len(want) != sp.count():
				continue
			total = sp.width() - sp.handleWidth() * max(0, sum(1 for i in range(sp.count()) if not sp.widget(i).isHidden()) - 1)
			sizes = [0 if sp.widget(i).isHidden() else int(v) for i, v in enumerate(want)]
			rest = [i for i, v in enumerate(sizes) if v == REST]
			if rest:
				left = max(0, total - sum(v for v in sizes if v > 0))
				for i in rest:
					sizes[i] = max(sp.widget(i).minimumWidth(), left // len(rest))
			if sum(sizes) > 0:
				sp.setSizes(sizes)
		self.changed()
