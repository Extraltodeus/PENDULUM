import os

from PySide6.QtCore import QMimeData, QPoint, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QDrag, QFontMetrics, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QApplication, QFileDialog, QListWidget, QListWidgetItem, QSizePolicy, QStyledItemDelegate

from engine.images import EXT as IMAGE_EXT, ImageError, load_rgb
from persona import imagepairs as IP
from ui import theme

PATH_ROLE = Qt.ItemDataRole.UserRole
POLE_ROLE = Qt.ItemDataRole.UserRole + 1
BAD_ROLE = Qt.ItemDataRole.UserRole + 2
MISSING = "the file is missing"


class ImageDelegate(QStyledItemDelegate):
	def tag(self, p, r, text, color, top=False):
		f = theme.mono(6.5, True)
		fm = QFontMetrics(f)
		h = fm.height() + 1
		box = QRectF(r.left(), r.top() if top else r.bottom() - h, fm.horizontalAdvance(text) + 8, h)
		p.fillRect(box, QColor(color))
		p.setFont(f)
		p.setPen(QColor(theme.ON_ACCENT))
		p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

	def state(self, index):
		lst = self.parent()
		if index.data(PATH_ROLE) is None:
			return "", theme.MUTED
		bad = index.data(BAD_ROLE)
		if bad:
			return ("MISSING" if bad == MISSING else "UNREADABLE"), theme.ERR
		if lst.board.on and not lst.board.mate(lst.side, index.row()):
			return "NO PAIR", theme.WARN
		return ("POLE", theme.ACCENT) if index.data(POLE_ROLE) else ("", None)

	def paint(self, p, opt, index):
		super().paint(p, opt, index)
		lst, row = self.parent(), index.row()
		text, color = self.state(index)
		r = QRectF(opt.rect).adjusted(1.5, 1.5, -1.5, -1.5)
		p.save()
		p.setBrush(Qt.BrushStyle.NoBrush)
		if color:
			p.setPen(QPen(QColor(color), 2 if text else 1, Qt.PenStyle.SolidLine if text else Qt.PenStyle.DashLine))
			p.drawRect(r)
		if row == lst.mate:
			p.fillRect(r, theme.qc(theme.CYAN, 46))
			p.setPen(QPen(QColor(theme.CYAN), 4))
			p.drawRect(r.adjusted(1, 1, -1, -1))
		if text:
			self.tag(p, r, text, color)
		if lst.board.on:
			self.tag(p, r, str(row + 1), theme.CYAN if row == lst.mate else theme.MUTED, True)
		p.restore()


class ImageList(QListWidget):
	changed = Signal()
	hovered = Signal(int)
	THUMB = 84
	MIME = "application/x-pendulum-image"
	EDGE = 0.25

	def __init__(self, parent=None, board=None, side="plus"):
		super().__init__(parent)
		self.board = board if board is not None else IP.Board()
		self.side = side
		self.marked = set()
		self.thumbs = {}
		self.mate = -1
		self.dragged = []
		self.target = None
		self.drag_pos = QPoint()
		self.setViewMode(QListWidget.ViewMode.IconMode)
		self.setIconSize(QSize(self.THUMB, self.THUMB))
		self.setGridSize(QSize(self.THUMB + 10, self.THUMB + 10))
		self.setResizeMode(QListWidget.ResizeMode.Adjust)
		self.setMovement(QListWidget.Movement.Static)
		self.setMinimumHeight(self.THUMB + 26)
		self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
		self.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
		self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
		self.setDragEnabled(True)
		self.setAcceptDrops(True)
		self.setDropIndicatorShown(False)
		self.setMouseTracking(True)
		self.setItemDelegate(ImageDelegate(self))
		self.setToolTip("drop images here, or double-click an empty spot to pick some\nclick an image: POLE or not · Delete removes the selected ones\ndrag an image onto another one: swap them · between two: move it there")
		self.itemClicked.connect(self.clicked_item)
		self.scroller = QTimer(self)
		self.scroller.setInterval(40)
		self.scroller.timeout.connect(self.auto_scroll)

	def paths(self):
		return self.board.paths(self.side)

	def poles(self):
		return [p for p in self.paths() if IP.same_path(p) in self.marked]

	def bad(self):
		return [p for p in self.paths() if self.look(p)[1]]

	def load(self, poles=()):
		self.marked |= {IP.same_path(p) for p in poles}
		self.refresh()

	def look(self, path):
		if path not in self.thumbs:
			pm, bad = self.thumb(path)
			icon = QIcon() if pm.isNull() else QIcon(pm.scaled(self.THUMB, self.THUMB, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
			self.thumbs[path] = (icon, bad)
		return self.thumbs[path]

	def blank(self):
		pm = QPixmap(self.THUMB, self.THUMB)
		pm.fill(QColor(0, 0, 0, 0))
		return pm

	def thumb(self, path):
		if not os.path.isfile(path):
			return self.blank(), MISSING
		pm, bad = QPixmap(path), ""
		if pm.isNull():
			try:
				w, h, rgb = load_rgb(path)
				pm = QPixmap.fromImage(QImage(rgb, w, h, 3 * w, QImage.Format.Format_RGB888).copy())
			except ImageError as exc:
				pm, bad = self.blank(), str(exc)
		return pm, bad

	def tip(self, it):
		path, row = it.data(PATH_ROLE), self.row(it)
		facing = self.board.cols[IP.other(self.side)][row] if self.board.on else None
		if path is None:
			it.setToolTip(f"no image here for pair {row + 1}: drop one on it\nwaiting for its pair: {facing}")
			return
		bad = it.data(BAD_ROLE)
		lines = [path] + ([f"{'MISSING' if bad == MISSING else 'UNREADABLE'}, skipped" + (" with its pair" if facing else "") + f": {bad}"] if bad else [])
		if it.data(POLE_ROLE):
			lines.append("POLE: the lever leans on it most")
		if self.board.on:
			lines.append(f"pair {row + 1} with: {facing}" if facing else "NO PAIR: it is ignored")
		it.setToolTip("\n".join(lines))

	def refresh(self):
		bar = self.verticalScrollBar()
		at = bar.value()
		picked = {it.data(PATH_ROLE) for it in self.selectedItems()}
		self.mate = -1
		self.blockSignals(True)
		self.clear()
		empty = QIcon(self.blank())
		for path in self.board.cols[self.side]:
			icon, bad = self.look(path) if path is not None else (empty, "")
			it = QListWidgetItem(icon, "")
			it.setData(PATH_ROLE, path)
			it.setData(POLE_ROLE, path is not None and IP.same_path(path) in self.marked)
			it.setData(BAD_ROLE, bad)
			if path is None:
				it.setFlags(Qt.ItemFlag.ItemIsEnabled)
			self.addItem(it)
			self.tip(it)
			it.setSelected(path is not None and path in picked)
		self.blockSignals(False)
		self.doItemsLayout()
		bar.setValue(at)
		self.viewport().update()

	def edited(self):
		self.refresh()
		self.changed.emit()

	def clicked_item(self, it):
		if it.data(PATH_ROLE) is not None and QApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier:
			self.toggle_pole(it)

	def toggle_pole(self, it):
		self.marked ^= {IP.same_path(it.data(PATH_ROLE))}
		it.setData(POLE_ROLE, not it.data(POLE_ROLE))
		self.tip(it)
		QTimer.singleShot(0, self.changed.emit)

	def add(self, paths, poles=()):
		self.marked |= {IP.same_path(p) for p in poles}
		good = [os.path.normpath(p) for p in paths if p.lower().endswith(IMAGE_EXT) and os.path.isfile(p)]
		for p in good:
			if self.thumbs.get(p, ("", ""))[1]:
				self.thumbs.pop(p)
		if self.board.add(self.side, good):
			self.edited()

	def wipe(self):
		if self.board.remove(self.side, self.paths()):
			self.edited()

	def browse(self):
		files, _f = QFileDialog.getOpenFileNames(self, "Images", "", "Images (" + " ".join(f"*{e}" for e in IMAGE_EXT) + ")")
		self.add(files)

	def set_mate(self, row, follow):
		if row == self.mate:
			return
		self.mate = row
		if follow and 0 <= row < self.count():
			self.scrollToItem(self.item(row), QAbstractItemView.ScrollHint.EnsureVisible)
		self.viewport().update()

	def mouseMoveEvent(self, e):
		super().mouseMoveEvent(e)
		it = self.itemAt(e.position().toPoint())
		self.hovered.emit(self.row(it) if it is not None else -1)

	def leaveEvent(self, e):
		super().leaveEvent(e)
		self.hovered.emit(-1)

	def startDrag(self, _actions):
		self.dragged = sorted(self.row(it) for it in self.selectedItems() if it.data(PATH_ROLE) is not None)
		if not self.dragged:
			return
		mime = QMimeData()
		mime.setData(self.MIME, b"1")
		drag = QDrag(self)
		drag.setMimeData(mime)
		drag.setPixmap(self.item(self.dragged[0]).icon().pixmap(self.THUMB // 2, self.THUMB // 2))
		drag.exec(Qt.DropAction.MoveAction)
		self.dragged = []
		self.end_drag()

	def end_drag(self):
		self.scroller.stop()
		self.target = None
		self.hovered.emit(-1)
		self.viewport().update()

	def mine(self, e):
		return e.source() is self and e.mimeData().hasFormat(self.MIME) and bool(self.dragged)

	def spot(self, pos):
		if not self.count():
			return "insert", 0
		rects = [self.visualItemRect(self.item(i)) for i in range(self.count())]
		if pos.y() > rects[-1].bottom():
			return "insert", self.count()
		away = lambda r: (max(r.top() - pos.y(), 0, pos.y() - r.bottom()), max(r.left() - pos.x(), 0, pos.x() - r.right()))
		i = min(range(len(rects)), key=lambda k: away(rects[k]))
		part = (pos.x() - rects[i].left()) / max(1, rects[i].width())
		if 0 <= part <= 1 and len(self.dragged) == 1 and (self.item(i).data(PATH_ROLE) is None or self.EDGE <= part <= 1 - self.EDGE):
			return "swap", i
		return "insert", i + (part > 0.5)

	def auto_scroll(self):
		bar, y = self.verticalScrollBar(), self.drag_pos.y()
		step = -14 if y < 26 else 14 if y > self.viewport().height() - 26 else 0
		if step:
			bar.setValue(bar.value() + step)
			self.aim()

	def aim(self):
		self.target = self.spot(self.drag_pos)
		self.hovered.emit(self.target[1])
		self.viewport().update()

	def dragEnterEvent(self, e):
		if self.mine(e):
			self.scroller.start()
			e.acceptProposedAction()
		elif e.mimeData().hasUrls():
			e.acceptProposedAction()
		else:
			e.ignore()

	def dragMoveEvent(self, e):
		if self.mine(e):
			self.drag_pos = e.position().toPoint()
			self.aim()
			e.acceptProposedAction()
		elif e.mimeData().hasUrls():
			e.acceptProposedAction()
		else:
			e.ignore()

	def dragLeaveEvent(self, _e):
		self.end_drag()

	def dropEvent(self, e):
		if not self.mine(e):
			if e.mimeData().hasUrls():
				self.add([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])
				e.acceptProposedAction()
			return
		kind, at = self.spot(e.position().toPoint())
		rows = list(self.dragged)
		e.acceptProposedAction()
		self.end_drag()
		if self.board.swap(self.side, rows[0], at) if kind == "swap" else self.board.move(self.side, rows, at):
			self.edited()

	def paintEvent(self, e):
		super().paintEvent(e)
		if self.target is None or not self.count():
			return
		kind, i = self.target
		p = QPainter(self.viewport())
		p.setPen(QPen(QColor(theme.ACCENT), 3))
		if kind == "swap":
			p.drawRect(self.visualItemRect(self.item(i)).adjusted(2, 2, -2, -2))
		else:
			r = self.visualItemRect(self.item(min(i, self.count() - 1)))
			x = r.left() + 1 if i < self.count() else r.right()
			p.fillRect(QRect(x - 2, r.top(), 4, r.height()), QColor(theme.ACCENT))
		p.end()

	def mouseDoubleClickEvent(self, e):
		if self.itemAt(e.position().toPoint()) is None:
			self.browse()
			return
		super().mouseDoubleClickEvent(e)

	def keyPressEvent(self, e):
		key, mods = e.key(), e.modifiers()
		if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
			if self.board.remove(self.side, [it.data(PATH_ROLE) for it in self.selectedItems()]):
				self.edited()
			return
		if key == Qt.Key.Key_Z and mods & Qt.KeyboardModifier.ControlModifier:
			if self.board.undo():
				self.edited()
			return
		if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and mods & Qt.KeyboardModifier.AltModifier:
			rows = [self.row(it) for it in self.selectedItems()]
			if len(rows) == 1 and self.board.swap(self.side, rows[0], rows[0] + (1 if key == Qt.Key.Key_Right else -1)):
				self.edited()
				picked = self.selectedItems()
				if picked:
					self.setCurrentItem(picked[0])
			return
		super().keyPressEvent(e)
