import copy
import ctypes
import json
import math
import os
import re
import sys
import time

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, Qt, QTimer, QUrl
from PySide6.QtGui import QCursor, QDesktopServices, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QCheckBox, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QMainWindow, QMenu, QMessageBox, QScrollArea, QSplitter, QToolTip, QVBoxLayout, QWidget

import config
from lens.match import choose, family, file_entry, lens_vram, own_lens, rank, relatives, shared_lens
from hypno.layerset import layer_text
from persona import layout as LO
from persona import goals as GO
from ui import evahud, icon, theme
from ui.goals import GoalsDialog
from ui.history import HistoryDialog
from ui.active import ActiveLeversDialog
from ui.frame import EDGE, EdgeFilter, Frameless
from ui.dock import Dock
from ui.lensgrid import LensGridBox
from ui.card import CardBox
from ui.errors import Catcher, ErrorDialog
from ui.tokens import TokenBox
from ui import scope as SC
from ui.space import SpaceBox
from ui.windows import WindowsBox
from ui.shutdown import DELAYS, Shutdown
from ui.layoutstore import LayoutStore
from ui.snap import Snapper
from ui.status import StatusBox
from ui.models import ModelsWindow
from ui.mults import MultBar, clean as mult_clean, summary as mult_summary
from ui.mixview import LABELS as MIX_LABELS, MODES as MIX_MODES, MixDialog
from ui.plan import CHAT, INFO, INSTANT, Eta, Plan
from ui.presets import PresetsDialog
from ui.sfx import SFX
from ui.todo import TodoPanel
from ui.trace import TraceDialog
from ui.sync import SyncBand, SyncGroup, SyncView
from ui.iris import IrisView, demo_state
from ui.wizard import Wizard
from ui.widgets import PREF_DEFAULTS, kind_label, menu_title, Breath, ChatPanel, FlowLayout, ConceptList, ExportDialog, HeaderBar, LensHeat, LensPicker, LeverTable, LogView, ModeSwitch, Panel, SettingsDialog, TrainDialog, TraitDialog, WorkspaceChart, button, set_tooltip_delay, tab_focus, toggle
from lens.fit import Fitter
from ui.worker import Planner, Relay, Worker

UI_PATH = os.path.join(config.DATA_DIR, "ui.json")
ROW_H = {"top": 550, "middle": 156, "bottom": 290}
SYNC_PANELS = (("sync_ratio", "SYNCHRO RATIO", "info", 0), ("sync_waves", "SYNC WAVES", "sine", 3), ("sync_graph", "SYNC GRAPH", "graph", 2))
TRACE_LINKS = (
	("build", ("build",), re.compile(r"^extracting the '", re.I)),
	("guard", ("guard",), re.compile(r"checking coherence|^coherence \d|levers only lowered|^blame:|^worst lever:|^INDIVIDUAL: (checking|coherence)|^scaling the levers|coherence guard cut|^JUDGE: (checking|coherence)", re.I)),
	("calibration", ("calibration",), re.compile(r"^calibrating '|strength 1 = ", re.I)),
	("judge", ("judge",), re.compile(r"^judge (ready|rejected)|rates word salad", re.I)),
	("train", ("train",), re.compile(r"^goal '.*': (the character answers|the kept teaching|reusing the|training the|training on)", re.I)),
	("goal", ("goal",), re.compile(r"^goal '.*': (match|goal lever)|^goal '.*: (asking|trying the goal lever|the judge checks)", re.I)),
	("align", ("align",), re.compile(r"^aligning|^round \d+:|^targets (partly )?reached|closest result was round", re.I)),
	("matrix", ("matrix",), re.compile(r"^measuring what '", re.I)),
)
UNDO_MAX = 60
PROFILE_TIP = "measure the personality\nwith levers set: a quick measure of the steered model (6 prompts, informative: a chat sent meanwhile goes first)\nwithout levers: the full baseline profile\nShift+click: the full profile of the steered model · right-click: every choice"
SKIP_JUDGE = ("levers", "judge", "exempt", "apply_settings", "active", "mix", "layers", "layout")
STAGE_OF = {"build": "LEVERS", "mix": "LEVERS", "layers": "LEVERS", "layout": "LEVERS", "levers_as_set": "LEVERS", "align": "LEVERS", "load": "MODEL", "unload": "MODEL", "map": "WORKSPACE", "profile": "PROFILE", "measure": "PROFILE", "read_scale": "PROFILE", "levers": "LEVERS", "calibrate": "LEVERS", "add_trait": "LEVERS", "chat": "DIALOGUE", "goal_check": "PROFILE", "goal_align": "LEVERS", "goal_optimize": "LEVERS", "goal_reuse": "LEVERS", "goal_save": "LEVERS", "goal_delete": "LEVERS", "recalibrate": "LEVERS", "trait_edit": "LEVERS", "load_options": "MODEL", "exempt": "LEVERS", "goal_as_lever": "LEVERS", "active": "LEVERS", "judge": "LEVERS"}
JOB_LABELS = {"space_map": "draw the word map of the embedding space", "build": "build the new lever","mix": "change how the levers are mixed", "layers": "choose the layers the levers act on", "layout": "change where and how the levers act", "levers_as_set": "apply the levers as set (judgement skipped)", "judge": "judge the changed levers", "rebuild": "rebuild the lever list", "drop": "drop an outdated goal lever", "apply_settings": "apply the new settings to the levers", "load": "load a model", "unload": "unload the model", "catalog": "scan models and lenses", "catalog_refresh": "scan the model folders again", "plan": "plan the VRAM placement", "map": "re-map the workspace band", "profile": "full personality profile", "measure": "measure the steered model (quick profile)", "read_scale": "measure the reading scale of new levers (READ + WRITE)", "levers": "apply the lever settings", "calibrate": "calibrate levers", "recalibrate": "recalibrate levers", "add_trait": "build a new lever", "trait_edit": "save a lever", "load_options": "save the load options", "system": "set the system prompt", "chat": "reply in the dialogue", "export": "export", "goal_optimize": "TRAIN a goal", "goal_check": "check a goal", "goal_align": "align on a goal", "goal_reuse": "reuse a training on a goal", "goal_save": "save a goal", "goal_delete": "delete a goal", "prefs": "save a setting", "settings": "apply the settings", "reset_chat": "clear the dialogue", "image_words": "read images for lever words", "rewind_chat": "take back the last message", "chat_pick": "use the reply shown in the dialogue", "align": "align the levers on the targets", "preset_save": "save a preset", "preset_load": "load a preset", "exempt": "change a guard exemption", "goal_as_lever": "make a lever from a goal", "active": "set the active levers", "shot": "screenshot"}
READY_AFTER = {"build": "LEVER READY", "mix": "LEVERS MIXED", "layers": "LEVERS APPLIED", "layout": "LEVERS PLACED", "levers_as_set": "LEVERS APPLIED", "judge": "LEVERS JUDGED", "align": "TARGETS ALIGNED", "load": "MODEL LOADED", "levers": "LEVERS APPLIED", "calibrate": "LEVERS CALIBRATED", "recalibrate": "LEVERS CALIBRATED", "exempt": "LEVERS APPLIED", "profile": "PROFILE MEASURED", "map": "WORKSPACE MAPPED", "settings": "SETTINGS APPLIED", "add_trait": "NEW LEVER BUILT", "trait_edit": "LEVERS UPDATED", "goal_align": "GOAL ALIGNED", "goal_optimize": "GOAL TRAINED", "goal_reuse": "GOAL REUSED", "active": "ACTIVE LEVERS SET", "apply_settings": "LEVERS APPLIED"}
TITLES = {"space_map": "DRAWING THE WORD MAP", "build": "BUILDING THE LEVER","mix": "MIXING THE LEVERS", "layers": "CUTTING LAYERS", "layout": "PLACING THE LEVERS", "levers_as_set": "APPLYING LEVERS AS SET", "judge": "JUDGING THE LEVERS", "guard": "CHECKING COHERENCE", "rebuild": "REBUILDING THE LEVER LIST", "drop": "DROPPING A GOAL LEVER", "apply_settings": "APPLYING THE SETTINGS", "load": "LOADING", "convert": "CONVERTING TO GGUF", "lens download": "DOWNLOADING THE LENS", "workspace": "MAPPING THE WORKSPACE", "profile": "PROFILING THE PERSONALITY", "map": "MAPPING THE WORKSPACE", "measure": "MEASURING THE STEERED MODEL", "read_scale": "SCALING THE READING", "levers": "APPLYING LEVERS", "calibrate": "CALIBRATING LEVERS", "add_trait": "BUILDING THE NEW LEVER", "chat": "GENERATING", "plan": "PLANNING", "catalog": "SCANNING MODELS AND LENSES", "catalog_refresh": "SCANNING THE MODEL FOLDERS", "export": "EXPORTING", "unload": "UNLOADING", "reset_chat": "CLEARING THE DIALOGUE", "image_words": "READING THE IMAGES", "rewind_chat": "TAKING BACK THE LAST MESSAGE", "chat_pick": "KEEPING THE REPLY SHOWN", "align": "ALIGNING ON THE TARGETS", "preset_save": "SAVING THE PRESET", "preset_load": "LOADING THE PRESET", "system": "SETTING THE SYSTEM PROMPT", "fit": "TRAINING A LENS", "goal_check": "CHECKING THE GOAL", "goal_align": "ALIGNING ON THE GOAL", "goal_optimize": "TRAINING THE GOAL LEVER", "goal_reuse": "MEASURING THE REUSED LEVER", "goal_save": "SAVING THE GOAL", "goal_delete": "DELETING THE GOAL", "recalibrate": "RECALIBRATING LEVERS", "trait_edit": "EDITING LEVERS", "prefs": "SAVING SETTINGS", "settings": "APPLYING THE SETTINGS", "load_options": "SAVING LOAD OPTIONS", "exempt": "APPLYING LEVERS", "goal_as_lever": "MAKING A LEVER FROM THE GOAL", "active": "SETTING THE ACTIVE LEVERS"}


def dark_title(hwnd):
	if not sys.platform.startswith("win"):
		return
	on = ctypes.c_int(1)
	for attr in (20, 19):
		if ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), attr, ctypes.byref(on), ctypes.sizeof(on)) == 0:
			return


class DarkFrames(QObject):
	def __init__(self, parent=None):
		super().__init__(parent)
		self.seen = set()

	def eventFilter(self, obj, ev):
		if ev.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow() and obj.windowType() in (Qt.WindowType.Window, Qt.WindowType.Dialog) and not obj.windowFlags() & Qt.WindowType.FramelessWindowHint:
			hwnd = int(obj.winId())
			if hwnd not in self.seen:
				self.seen.add(hwnd)
				try:
					dark_title(hwnd)
				except Exception:
					pass
		return False


def order_rows(rows, order):
	if not order:
		return rows
	rank = {tid: k for k, tid in enumerate(order)}
	blocks = []
	for r in rows:
		if r.get("sub") and blocks:
			blocks[-1].append(r)
		else:
			blocks.append([r])
	keyed = sorted(enumerate(blocks), key=lambda kb: rank.get(kb[1][0]["id"], len(rank) + kb[0]))
	return [r for _, b in keyed for r in b]


def _load_ui():
	try:
		with open(UI_PATH, encoding="utf-8") as f:
			return json.load(f)
	except Exception:
		return {}


def _nvml():
	try:
		import pynvml

		pynvml.nvmlInit()
		return pynvml
	except Exception:
		return None


class MainWindow(Frameless, QMainWindow):
	def __init__(self, args, stage=None):
		super().__init__()
		self.args = args
		self._stage = stage or (lambda key: None)
		self.setWindowTitle("Pendulum")
		self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window)
		self.ui = _load_ui()
		self.prefs = {**PREF_DEFAULTS, **(self.ui.get("prefs") or {})}
		if "scope_style" not in (self.ui.get("prefs") or {}) and self.ui.get("scope"):
			self.prefs.update(SC.legacy(self.ui.get("scope")))
		if "sync_strip" not in (self.ui.get("prefs") or {}):
			self.prefs["sync_strip"] = self.prefs.get("sync_place") == "levers"
		if "auto_measure" not in (self.ui.get("prefs") or {}):
			self.prefs["auto_measure"] = bool(self.ui.get("auto_measure", False))
		set_tooltip_delay(self.prefs.get("tooltip_ms", 700))
		theme.apply_accent(self.prefs.get("accent", "ember"))
		self.setStyleSheet(theme.STYLE)
		self.edge_filter = EdgeFilter(self)
		QApplication.instance().installEventFilter(self.edge_filter)
		self.dark_frames = DarkFrames(self)
		QToolTip.setFont(theme.mono(8))
		QApplication.instance().installEventFilter(self.dark_frames)
		self.normal_geom = None
		self.persist_ui = not (args.shot or args.quit or os.environ.get("PENDULUM_NO_UI_SAVE"))
		self.snap = {"loaded": False}
		self.summaries = {}
		self.levers = {}
		self.inactive = set(config.load_settings().get("inactive_levers") or [])
		self.strengths = {}
		self.applied = {}
		self.apply_pending = set()
		self.calib_pending = set()
		self.fresh = {}
		self.fresh_shown = set()
		self.reply_n = 0
		self.type_n = 0
		self.superseded = set()
		self.requeue = {}
		self.carry = None
		self.previewed = []
		self.ref_odds = None
		self.catalog = []
		self.lens_index = []
		self.lens_best = {}
		self.llama_dir = ""
		self.margin = 900
		self.loaded_plan = None
		self.plan_key = None
		self.gpus = []
		self.busy = None
		self.last_ok = None
		self.script = []
		self.profiling = None
		self.tps = []
		self.nv = _nvml()
		self.activity = {"name": None}
		self.goal_defs = GO.load()
		self.goal_scores = {}
		self.judge_state = {"state": "off"}
		self.goals_dlg = None
		self.notice_box = None
		self.todo_plan = Plan(Eta(os.path.join(config.DATA_DIR, "eta.json")))
		self.todo_plan.auto = bool(self.prefs.get("todo_auto", False))
		self._build()
		if config.DATA_DIR_ERROR:
			self.log.add(config.DATA_DIR_ERROR, "error")
		elif not config.DATA_ENV and not config.same_dir(config.DATA_DIR, config.DEFAULT_DATA_DIR):
			self.log.add(f"working folder: {config.DATA_DIR}" + (f" · brought along from the previous one: {', '.join(config.CARRIED)}" if config.CARRIED else ""))
		self.worker = Worker()
		self.worker.event.connect(self.on_event)
		self.planner = Planner()
		self.planner.planned.connect(self.on_planned)
		self.fit_relay = Relay()
		self.fit_relay.fired.connect(self.on_fit_state)
		self.fitter = Fitter(self.fit_relay.fired.emit)
		self.fit_state = {"state": "idle"}
		self.pending_fit = None
		self.train_dlg = None
		self.hold_timer = QTimer(self)
		self.hold_timer.setSingleShot(True)
		self.hold_timer.timeout.connect(self.plan_dispatch)
		self.gpu_timer = QTimer(self)
		self.gpu_timer.timeout.connect(self.poll_gpus)
		self.gpu_timer.start(1500)
		self._stage("gpus")
		self.poll_gpus()
		self._stage("settings")
		self.apply_prefs()
		self.refresh_iris()
		self.update_hud()
		self._stage("geometry")
		self._restore_geometry()
		QTimer.singleShot(700, lambda: SFX.play("start"))

	def _build(self):
		theme.apply_style(self.prefs.get("style", "nerv"))
		self.setStyleSheet(theme.STYLE)
		root = QWidget()
		self.setCentralWidget(root)
		self.setContentsMargins(EDGE, EDGE, EDGE, EDGE)
		v = QVBoxLayout(root)
		v.setContentsMargins(0, 0, 0, 0)
		v.setSpacing(0)
		self.header = HeaderBar()
		for key, text, tip in (("models", "MODELS", "the models: pick one, its VRAM plan and load options, LOAD or plan it (Ctrl+M)"), ("todo", "TO DO", "show / hide the TO DO list: every operation that computes waits there for APPLY, or runs at once with AUTO (Ctrl+J)"), ("profile", "PROFILE", PROFILE_TIP), ("calibrate", "CALIBRATE", "extract and calibrate every lever in the background (~10-40 s per lever)"), ("map", "REMAP", "re-map the workspace band"), ("goals", "GOALS", "identity goals: who are you? what do you want? who am I to you? (answers scored by the judge, goal levers)"), ("export", "EXPORT", "export the active levers as a llama.cpp control vector"), ("assets", "ASSETS", "the files written in the working folder: model states, exports, lenses, conversions, cache… with their size, what is in use, SHOW IN FOLDER and MOVE TO TRASH (Ctrl+Shift+A)"), ("panels", "PANELS", "show, hide, float or move the panels, the SYNC band included · RESET THE LAYOUT is there too\nright-clicking a panel title opens the same menu · drag a title onto another panel to move it, out of the window to float it"), ("settings", "⚙", "settings (Ctrl+,)")):
			if key == "settings":
				self.header.add_glyph("exports", "folder", "open the exports folder\n" + config.EXPORTS_DIR.replace("\\", "/"))
				self.header.add_glyph("sound", "sound", "")
			self.header.add_button(key, text, tip)
		self.header.add_window_controls(self)
		v.addWidget(self.header)
		self.split = QSplitter(Qt.Orientation.Vertical)
		self.split.setHandleWidth(4)
		self.split.setChildrenCollapsible(False)
		self.csplit = QSplitter(Qt.Orientation.Horizontal)
		self.csplit.setHandleWidth(4)
		self.csplit.setChildrenCollapsible(False)
		self.col_boxes = {}
		self.col_splits = {}
		for name, margins in (("left", (6, 6, 0, 6)), ("right", (0, 6, 6, 6))):
			box = QWidget()
			lay = QVBoxLayout(box)
			lay.setContentsMargins(*margins)
			lay.setSpacing(0)
			sp = QSplitter(Qt.Orientation.Vertical)
			sp.setHandleWidth(6)
			sp.setChildrenCollapsible(False)
			sp.setStyleSheet(f"QSplitter::handle {{ background: transparent; }} QSplitter::handle:hover {{ background: {theme.LINE2}; }}")
			lay.addWidget(sp)
			box.hide()
			self.col_boxes[name], self.col_splits[name] = box, sp
		self.csplit.addWidget(self.col_boxes["left"])
		self.csplit.addWidget(self.split)
		self.csplit.addWidget(self.col_boxes["right"])
		for i, s in enumerate((0, 1, 0)):
			self.csplit.setStretchFactor(i, s)
		v.addWidget(self.csplit, 1)
		top = QWidget()
		th = QHBoxLayout(top)
		th.setContentsMargins(6, 6, 6, 3)
		th.setSpacing(0)
		self.hsplit = QSplitter(Qt.Orientation.Horizontal)
		self.hsplit.setHandleWidth(6)
		self.hsplit.setChildrenCollapsible(False)
		self.hsplit.setStyleSheet(f"QSplitter::handle {{ background: transparent; }} QSplitter::handle:hover {{ background: {theme.LINE2}; }}")
		th.addWidget(self.hsplit)
		self.top_box = top
		self.todo_panel = Panel("TO DO")
		self.todo = TodoPanel()
		self.todo_panel.body.addWidget(self.todo)
		self.todo_panel.setMinimumWidth(210)
		self.hsplit.addWidget(self.todo_panel)
		self.models_win = ModelsWindow(self)
		self.drawer = self.models_win.drawer
		self.iris = IrisView()
		iris_frame = Panel("PERSONA IRIS")
		iris_frame.body.addWidget(self.iris)
		iris_frame.setMinimumWidth(360)
		self.iris_panel = iris_frame
		self.iris_layout()
		self.hsplit.addWidget(iris_frame)
		self.chat_panel = Panel("DIALOGUE")
		self.chat_panel.setMinimumWidth(300)
		self.chat = ChatPanel()
		self.chat_panel.body.addWidget(self.chat)
		self.chat_panel.set_corner(self.chat.head)
		self.hsplit.addWidget(self.chat_panel)
		for i, s in enumerate((0, 1, 0)):
			self.hsplit.setStretchFactor(i, s)
		self.split.addWidget(top)
		self._stage("top")
		self.sync_box = QWidget()
		sb = QHBoxLayout(self.sync_box)
		sb.setContentsMargins(6, 3, 6, 3)
		sb.setSpacing(0)
		self.msplit = QSplitter(Qt.Orientation.Horizontal)
		self.msplit.setHandleWidth(6)
		self.msplit.setChildrenCollapsible(False)
		self.msplit.setStyleSheet(f"QSplitter::handle {{ background: transparent; }} QSplitter::handle:hover {{ background: {theme.LINE2}; }}")
		sb.addWidget(self.msplit)
		self.sync_parts = {name: SyncBand(part=name) for name in ("info", "sine", "graph")}
		for w in self.sync_parts.values():
			self.msplit.addWidget(w)
		self.sync_band = SyncGroup(self.sync_parts)
		self.sync_band.set_names(("INTENT", "APPLIED", "MEASURED"))
		self.sync_band.set_source(self.eva_status)
		self.split.addWidget(self.sync_box)
		self.split.splitterMoved.connect(self.on_rows_moved)
		self.row_h = dict(ROW_H)
		self.rows_seen = None
		self.sync_save = QTimer(self)
		self.sync_save.setSingleShot(True)
		self.sync_save.timeout.connect(self.save_sync_prefs)
		bottom = QWidget()
		self.bottom_box = bottom
		outer = QHBoxLayout(bottom)
		outer.setContentsMargins(6, 3, 6, 6)
		outer.setSpacing(0)
		self.bsplit = QSplitter(Qt.Orientation.Horizontal)
		self.bsplit.setHandleWidth(6)
		self.bsplit.setChildrenCollapsible(False)
		self.bsplit.setStyleSheet(f"QSplitter::handle {{ background: transparent; }} QSplitter::handle:hover {{ background: {theme.LINE2}; }}")
		outer.addWidget(self.bsplit)
		bh = self.bsplit
		self.levers_panel = Panel("LEVERS")
		self.sync_view = SyncView(mode=self.prefs.get("sync_mode", "sine"))
		self.sync_view.set_names(("INTENT", "APPLIED", "MEASURED"))
		self.sync_view.setFixedHeight(max(26, int(self.prefs.get("strip_height", 96))))
		self.sync_view.mode_changed.connect(self.set_sync_mode)
		self.levers_panel.body.addWidget(self.sync_view)
		self.lever_table = LeverTable()
		self.lever_table.exempt = set(config.load_settings().get("guard_exempt") or [])
		self.lever_table.set_range(config.load_settings().get("dose_max") or 1.5)
		self.lever_scroll = QScrollArea()
		self.lever_scroll.setWidget(self.lever_table)
		self.lever_scroll.setWidgetResizable(True)
		self.lever_scroll.setFrameShape(QFrame.Shape.NoFrame)
		self.lever_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
		self.lever_scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
		mrow = QHBoxLayout()
		mrow.setContentsMargins(0, 0, 0, 0)
		self.mode_switch = ModeSwitch()
		mrow.addWidget(self.mode_switch)
		self.mode_hint = QLabel("")
		theme.tag_font(self.mode_hint, 7.5)
		self.mode_hint.setStyleSheet(f"color: {theme.MUTED};")
		self.mode_hint.setMinimumWidth(40)
		mrow.addWidget(self.mode_hint, 1)
		self.mix_mode = config.load_settings().get("lever_mix") or "decoupled"
		self.mix_dlg = None
		self.layer_cut = []
		self.layer_saved = []
		self.layer_on = bool(config.load_settings().get("layer_mask", True))
		self.layer_applied = []
		self.ws_push_by = {}
		self.layout_saved = dict(LO.DEFAULT)
		self.b_mix = button("MIX", "")
		self.b_mix.clicked.connect(lambda: self.mix_menu(self.b_mix.mapToGlobal(QPoint(0, self.b_mix.height()))))
		mrow.addWidget(self.b_mix)
		self.update_mix()
		self.b_align = button("ALIGN", "run the alignment again on the current targets (another round or two can get closer)")
		mrow.addWidget(self.b_align)
		self.levers_panel.body.addLayout(mrow)
		self.mult_bar = MultBar(config.load_settings().get("lever_mult"))
		self.mult_bar.changed.connect(self.set_lever_mult)
		self.mult_bar.changed.connect(lambda v: SFX.play("lever", round(float(v.get("all", 1.0)) * 10) / 20))
		self.levers_panel.body.addWidget(self.mult_bar)
		self.levers_panel.body.addWidget(self.lever_scroll, 1)
		self.targets = {}
		self.align_info = {}
		self.lever_mode = "dose"
		row = FlowLayout(4)
		row.spacer()
		self.b_active = button("ACTIVE LEVERS", "choose the levers taken into account: the unchecked ones are hidden here and left out of every operation (dose 0, no alignment)\nfor every model · saved with presets")
		self.b_presets = button("PRESETS", "save the lever settings, their goals and the system prompt, or load them back (applied at once or planned in TO DO)")
		self.b_add = button("+ LEVER", "create a custom lever from your own words")
		self.b_zero = button("ZERO", "set every lever back to 0 and STRENGTH × back to 1\nin TARGET it also drops every target (to keep the doses found, switch back to DOSE)")
		self.undo_stack, self.redo_stack = [], []
		self.b_undo = button("UNDO", "undo the last lever change (Ctrl+Z)")
		self.b_redo = button("REDO", "redo (Ctrl+Y or Ctrl+Shift+Z)")
		self.b_undo.clicked.connect(self.undo)
		self.b_redo.clicked.connect(self.redo)
		for b in (self.b_active, self.b_presets, self.b_add, self.b_undo, self.b_redo, self.b_zero):
			row.addWidget(b)
		self.update_undo()
		self.levers_panel.body.addLayout(row)
		self.presets_dlg = None
		bh.addWidget(self.levers_panel)
		self.ws_panel = Panel("WORKSPACE")
		self.ws_chart = WorkspaceChart()
		self.ws_chart.cut.connect(self.cut_layers)
		ws_row = FlowLayout(6, right=False)
		self.place_switch = ModeSwitch(modes=tuple((k, LO.LABELS[k], LO.TIPS[k]) for k in LO.PLACES), width=196, tip="per model · the change goes through TO DO: levers placed there for the first time are extracted again (BAND) or calibrated, once")
		self.weight_switch = ModeSwitch(modes=tuple((k, LO.LABELS[k], LO.TIPS[k]) for k in LO.WEIGHTS), width=124, tip="per model · the change goes through TO DO: each lever is calibrated once for it, then kept")
		self.place_switch.changed.connect(lambda k: self.plan_layout(k, self.layout_wanted()["weight"]))
		self.weight_switch.changed.connect(lambda k: self.plan_layout(self.layout_wanted()["place"], k))
		ws_row.addWidget(self.place_switch)
		ws_row.addWidget(self.weight_switch)
		self.b_ws_on = button("ALL ON", "every layer back on: the levers act on all the layers they are placed on")
		self.b_ws_inv = button("INVERT", "within the layers a lever can reach (the workspace band and the two layers before it): the cut ones come back, the others are cut")
		for b in (self.b_ws_on, self.b_ws_inv):
			b.setProperty("compact", True)
			b.setFixedHeight(22)
			ws_row.addWidget(b)
		self.b_ws_on.clicked.connect(lambda: self.ws_chart.use_off(set()))
		self.b_ws_inv.clicked.connect(lambda: self.ws_chart.use_off(self.ws_chart.inverted()))
		self.ws_panel.body.addLayout(ws_row)
		self.ws_panel.body.addWidget(self.ws_chart, 1)
		bh.addWidget(self.ws_panel)
		self.lens_panel = Panel("LIVE LENS")
		self.heat = LensHeat()
		self.heat.cell = float(self.ui.get("lens_cell", 7.0))
		self.heat.zoomed.connect(self.on_heat_zoom)
		self.lens_panel.body.addWidget(self.heat, 1)
		bh.addWidget(self.lens_panel)
		self.grid_panel = Panel("LENS GRID")
		self.grid_box = LensGridBox()
		self.grid = self.grid_box.grid
		self.grid.set_cell(int(self.ui.get("grid_cell") or 66))
		self.grid_box.b_band.setChecked(bool(self.ui.get("grid_band", False)))
		self.grid_box.picked.connect(self.save_grid_pick)
		self.grid_model = None
		self.grid_panel.body.addWidget(self.grid_box)
		self.grid.changed.connect(lambda: self.grid_panel.set_info(self.grid.status()))
		self.tokens_panel = Panel("TOKEN EXPLORER")
		self.tokens = TokenBox()
		self.tokens.load_state(self.ui.get("tokens"))
		self.tokens.asked.connect(self.ask_tokens)
		self.tokens.follow.connect(self.follow_token)
		self.tokens.changed.connect(self.keep_tokens)
		self.tokens_panel.body.addWidget(self.tokens)
		self.followed = None
		self.tokens_key = None
		self.pin_sync = False
		self.grid.changed.connect(self.on_grid_pin)
		self.chat.marks_changed.connect(self.tokens.set_hits)
		self.tokens.card_changed.connect(self.on_token_card)
		self.tokens.peek_wanted.connect(lambda row: self.snap.get("loaded") and self.worker.light("token_peek", lambda s, i=int(row["id"]): s.token_info([i]), "reading a token"))
		self.space_panel = Panel("EMBEDDING SPACE")
		self.space = SpaceBox()
		self.space.load_state(self.ui.get("space"))
		self.space.follow.connect(self.follow_token)
		self.space.compare_wanted.connect(self.ask_space_compare)
		self.space.near_wanted.connect(lambda v, sc: self.snap.get("loaded") and self.worker.light("space_near", lambda s, v=list(v), sc=list(sc): s.space_near(v, sc), "embedding space: close words"))
		self.space.changed.connect(self.keep_space)
		self.space.map_wanted.connect(self.ask_space_map)
		self.space_panel.body.addWidget(self.space)
		self.scope_panel = Panel("LEVER SCOPE")
		self.scope = SC.ScopeView()
		self.scope.load_state(SC.opts_from(self.prefs))
		self.scope.changed.connect(self.keep_scope)
		self.scope_panel.body.addWidget(self.scope)
		self.windows_panel = Panel("WINDOWS")
		self.windows_box = WindowsBox()
		self.windows_box.shown.connect(lambda k, on: self.dock.show_window(k) if on else self.dock.toggle_window(k))
		self.windows_box.added.connect(lambda k: self.dock.show_window(k))
		self.windows_box.named.connect(lambda k, name: self.dock.name_window(k, name))
		self.windows_panel.body.addWidget(self.windows_box)
		self.space_key = None
		self.status_panel = Panel("STATUS")
		self.status_box = StatusBox()
		self.status_panel.body.addWidget(self.status_box)
		self.card_panel = Panel("IRIS CARD")
		self.card_box = CardBox()
		self.card_panel.body.addWidget(self.card_box)
		self.card_panel.set_corner(self.card_box.b_close)
		self.concept_panel = Panel("CONCEPTS")
		self.concepts = ConceptList()
		self.concept_panel.body.addWidget(self.concepts)
		bh.addWidget(self.concept_panel)
		self.log_panel = Panel("RUN LOG")
		self.log = LogView()
		self.log.trace_requested.connect(self.open_trace_at)
		self.log.error_requested.connect(self.open_error)
		self.error_dlg = None
		self.catcher = Catcher(self)
		self.catcher.caught.connect(self.show_caught)
		self.catcher.install()
		self.log_panel.body.addWidget(self.log)
		self.b_trace = button("TRACE", "every test of the judge in detail: the test prompts, the steered replies, the judge's answers and scores, what the guard and the calibrations decided (Ctrl+T)")
		self.b_trace.clicked.connect(self.open_trace)
		self.log.set_corner(self.b_trace)
		self.traces = []
		self.trace_dlg = None
		bh.addWidget(self.log_panel)
		self.judge_panel = Panel("JUDGE")
		from ui.judge import JudgeBox
		self.judge_box = JudgeBox(self.lever_name)
		self.judge_panel.body.addWidget(self.judge_box)
		self.judge_panel.set_corner(self.judge_box.tabs)
		bh.addWidget(self.judge_panel)
		for i, (s, mw) in enumerate(((5, 548), (3, 160), (3, 180), (2, 140), (3, 160), (3, 280))):
			self.bsplit.setStretchFactor(i, s)
			self.bsplit.widget(i).setMinimumWidth(mw)
		self.split.addWidget(bottom)
		for i, s in enumerate((5, 0, 2)):
			self.split.setStretchFactor(i, s)
		self.header.buttons["models"].clicked.connect(self.open_models)
		self.models_breath = Breath(self.header.buttons["models"])
		self.models_seen = False
		QTimer.singleShot(600, self.update_models_breath)
		self.header.buttons["todo"].clicked.connect(self.toggle_todo)
		self.todo.set_plan(self.todo_plan)
		self.todo.apply.connect(self.plan_apply)
		self.todo.pause.connect(self.plan_pause)
		self.todo.auto_changed.connect(self.plan_auto)
		self.todo.show_done_changed.connect(self.plan_show_done)
		self.todo.moved.connect(self.plan_move)
		self.todo.set_show_done(self.prefs.get("todo_done", True))
		self.todo.clear_pending.connect(self.plan_clear)
		self.todo.remove.connect(self.plan_remove)
		self.todo.stop.connect(self.plan_stop)
		self.header.buttons["profile"].clicked.connect(self.profile_clicked)
		self.header.buttons["profile"].setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
		self.header.buttons["profile"].customContextMenuRequested.connect(lambda pos: self.profile_menu(self.header.buttons["profile"].mapToGlobal(pos)))
		self.header.buttons["map"].clicked.connect(self.remap)
		self.header.buttons["calibrate"].clicked.connect(lambda: self.calibrate_all())
		self.lever_table.extract_requested.connect(lambda tid: self.calibrate_all([tid]))
		self.lever_table.extract_again_requested.connect(self.extract_again)
		self.header.buttons["export"].clicked.connect(self.export)
		self.header.buttons["assets"].clicked.connect(self.open_assets)
		self.apply_keys = [QShortcut(QKeySequence(k), self, self.apply_key) for k in ("Ctrl+Return", "Ctrl+Enter")]
		self.retry_keys = [QShortcut(QKeySequence(k), self, self.chat._retry) for k in ("Ctrl+R", "F5")]
		self.assets_dlg = None
		self.header.buttons["exports"].clicked.connect(self.open_exports)
		self.header.buttons["sound"].clicked.connect(self.toggle_sound)
		self.header.buttons["goals"].clicked.connect(lambda: self.open_goals())
		self.header.buttons["settings"].clicked.connect(self.open_settings)
		self.header.status_clicked.connect(lambda _pos: self.show_todo())
		self.sync_parts["info"].queue_clicked.connect(lambda _pos: self.show_todo())
		self.drawer.selected.connect(self.plan_model)
		self.drawer.pick_lens.connect(self.open_lens_picker)
		self.drawer.ctx_changed.connect(lambda _v: self.request_plan())
		self.drawer.load.connect(self.load_model)
		self.drawer.keep.setCurrentIndex(max(0, self.drawer.keep.findData(self.prefs.get("load_levers", "model"))))
		self.drawer.keep_changed.connect(self.set_load_levers)
		self.drawer.cancel.connect(self.cancel)
		self.drawer.unload.connect(self.unload_model)
		self.drawer.add_folder.connect(self.add_folder)
		self.drawer.refresh_requested.connect(self.refresh_models)
		self.drawer.options_changed.connect(self.save_load_options)
		self.chat.send.connect(self.send_chat)
		self.chat.retry.connect(self.retry_chat)
		self.chat.stop.connect(self.cancel)
		self.chat.clear.connect(lambda: self.plan_add("reset_chat", "clear the dialogue", lambda s: s.reset_chat()))
		self.chat.rewind.connect(self.rewind_chat)
		self.chat.b_seed.blockSignals(True)
		self.chat.b_seed.setChecked(bool(config.load_settings().get("chat_seed_lock")))
		self.chat.b_seed.blockSignals(False)
		self.chat.seed_lock_changed.connect(lambda on: self.worker.light("prefs", lambda s, on=bool(on): s.set_setting("chat_seed_lock", on)))
		self.chat.system_changed.connect(self.system_edited)
		self.applied_system = ""
		self.chat.config_restore.connect(self.restore_config)
		self.chat.reply_chosen.connect(lambda text: self.plan_add("chat_pick", "use the reply shown in the dialogue", lambda s, t=text: s.choose_reply(t)))
		self.chat.history_requested.connect(self.open_history)
		self.chat.apply_requested.connect(self.apply_key)
		self.history_dlg = None
		self.lever_table.committed.connect(self.set_lever)
		self.lever_table.target_committed.connect(self.set_target)
		self.mode_switch.changed.connect(self.set_lever_mode)
		self.b_align.clicked.connect(self.run_align)
		self.set_lever_mode(self.prefs.get("lever_mode", "dose"), False)
		self.lever_table.hovered.connect(self.on_lever_hover)
		self.lever_table.peek.connect(self.iris.set_peek)
		self.pinned_card = None
		self.pin_src = None
		self.lever_table.card_pin.connect(self.pin_lever_card)
		self.iris.cardUnpinned.connect(self.card_unpinned)
		self.iris.cardChanged.connect(self.card_box.set_card)
		self.card_box.closed.connect(self.iris.unpin_all)
		self.card_box.token_closed.connect(lambda: self.follow_token(None))
		self.lever_table.edit_requested.connect(self.edit_trait)
		self.lever_table.duplicate_requested.connect(self.duplicate_trait)
		self.lever_table.delete_requested.connect(self.delete_trait)
		self.lever_table.restore_requested.connect(self.restore_trait)
		self.lever_table.recalibrate_requested.connect(self.recalibrate)
		self.lever_table.goals_requested.connect(self.open_goals)
		self.lever_table.as_lever_requested.connect(self.goal_as_lever)
		self.lever_table.order_changed.connect(self.set_lever_order)
		self.lever_table.exempt_requested.connect(lambda tid, on: self.plan_add("exempt", f"{'exempt' if on else 'guard again'} {self.lever_name(tid)}", lambda s, t=tid, o=on: s.set_exempt(t, o)))
		self.drawer.base_requested.connect(self.ask_base)
		self.drawer.shards_set.connect(lambda path, files: self.worker.light("catalog_refresh", lambda s, p=path, f=list(files): s.set_shards(p, f), f"extra files of {os.path.basename(path)}"))
		self.drawer.vision_set.connect(lambda path, choice: self.worker.light("catalog_refresh", lambda s, p=path, c=choice: s.set_mmproj(p, c), f"vision of {os.path.basename(path)}"))
		self.concepts.hovered.connect(self.iris.set_chover)
		self.concepts.clicked.connect(lambda i: self.iris.pin_concept(-1 if self.iris.cpinned == i else i))
		self.concepts.overflowed.connect(lambda shown, total: self.concept_panel.set_info(f"{shown} of {total} shown" if shown < total else (f"{total}" if total else "")))
		self.iris.conceptsModeChanged.connect(self.on_cmode)
		self.iris.traitHovered.connect(self.on_iris_hover)
		self.iris.conceptHovered.connect(self.on_concept_hover)
		self.iris.rotateToggled.connect(self.on_rotate)
		self.iris.traitPinned.connect(lambda k: self.on_pin("iris", k >= 0))
		self.iris.conceptPinned.connect(lambda ci: self.on_pin("concept", ci >= 0))
		self.b_zero.clicked.connect(self.zero_levers)
		self.b_presets.clicked.connect(self.open_presets)
		self.b_active.clicked.connect(self.open_active)
		self.judge_box.judge_now.connect(self.judge_now)
		self.judge_box.skip_judge.connect(self.skip_judge)
		self.judge_box.changed.connect(self.judge_settings)
		self.b_add.clicked.connect(self.add_trait)
		self.snapper = Snapper(self, None, {"top": self.hsplit, "middle": self.msplit, "bottom": self.bsplit})
		self.snapper.load(self.ui.get("snap"))
		spots = [("todo", "TO DO", self.todo_panel, "top", 0, 210, "title"), ("iris", "PERSONA IRIS", self.iris_panel, "top", 1, 360, "title"), ("chat", "DIALOGUE", self.chat_panel, "top", 0, 300, "title"), ("levers", "LEVERS", self.levers_panel, "bottom", 5, 548, "title"), ("workspace", "WORKSPACE", self.ws_panel, "bottom", 3, 160, ""), ("lens", "LIVE LENS", self.lens_panel, "bottom", 3, 180, ""), ("concepts", "CONCEPTS", self.concept_panel, "bottom", 2, 140, ""), ("log", "RUN LOG", self.log_panel, "bottom", 3, 160, ""), ("judge", "JUDGE", self.judge_panel, "bottom", 3, 280, "")]
		panels = [{"key": k, "label": label, "panel": p, "row": row, "stretch": s, "minw": mw, "menu": menu} for k, label, p, row, s, mw, menu in spots]
		panels.insert(2, {"key": "tokens", "label": "TOKEN EXPLORER", "panel": self.tokens_panel, "row": "top", "stretch": 1, "minw": 260, "menu": "", "hidden": True})
		panels.append({"key": "status", "label": "STATUS", "panel": self.status_panel, "row": "top", "stretch": 1, "minw": 220, "menu": "", "hidden": True})
		panels.append({"key": "card", "label": "IRIS CARD", "panel": self.card_panel, "row": "top", "stretch": 1, "minw": 130, "menu": "", "hidden": True})
		panels.append({"key": "space", "label": "EMBEDDING SPACE", "panel": self.space_panel, "row": "top", "stretch": 1, "minw": 260, "menu": "", "hidden": True})
		panels.append({"key": "scope", "label": "LEVER SCOPE", "panel": self.scope_panel, "row": "top", "stretch": 1, "minw": 160, "menu": "", "hidden": True})
		panels.append({"key": "windows", "label": "WINDOWS", "panel": self.windows_panel, "row": "bottom", "stretch": 1, "minw": 200, "menu": "", "main_only": True})
		panels.append({"key": "grid", "label": "LENS GRID", "panel": self.grid_panel, "row": "bottom", "stretch": 4, "minw": 260, "menu": "", "float": True, "hidden": True, "size": (1100, 700)})
		for key, label, part, stretch in SYNC_PANELS:
			panels.append({"key": key, "label": label, "panel": self.sync_parts[part], "row": "middle", "stretch": stretch, "minw": self.sync_parts[part].minimumWidth(), "menu": "", "cue": True})
		self._stage("layout")
		self.dock = Dock(self, [("top", self.hsplit, self.top_box), ("middle", self.msplit, self.sync_box), ("bottom", self.bsplit, self.bottom_box)], panels, on_change=self.on_dock_change, more=self.layout_menu, sizes={"top": [260, -1, 420, 430], "middle": [270, -1, 620], "bottom": [500, 300, 300, 200, 300, 430]}, area=self.split, on_reset=self.rows_reset, cols=[(name, self.col_splits[name], self.col_boxes[name]) for name in ("left", "right")], col_area=self.csplit, blank=self.centralWidget())
		self.dock.add_grip(self.iris, "iris", self.iris_grip)
		saved = self.renamed_dock(self.legacy_dock())
		self.dock.load(saved)
		QTimer.singleShot(0, self.layouts)
		if self.prefs.get("sync_place", "band") != "band" and not any(key in str(saved.get("rows")) + str(saved.get("floating")) for key, _l, _p, _s in SYNC_PANELS):
			for key, _l, _p, _s in SYNC_PANELS:
				self.dock.set_shown(key, False)
		self.header.buttons["panels"].clicked.connect(lambda: self.dock.menu(QCursor.pos(), None, "main", True))
		self.panels_breath = Breath(self.header.buttons["panels"])
		self.shutdown = Shutdown(self, self.list_idle, int(self.ui.get("shutdown_min") or 15), log=self.log.add, sfx=SFX.play, force=bool(self.ui.get("shutdown_force")))
		self.shutdown.changed.connect(self.show_shutdown)
		self.todo.b_off.toggled.connect(self.shutdown.set_armed)
		self.todo.b_off.customContextMenuRequested.connect(lambda pos: self.shutdown_menu(self.todo.b_off.mapToGlobal(pos)))
		self.show_shutdown()

	def _restore_geometry(self):
		g = self.ui.get("geom")
		avail = QGuiApplication.primaryScreen().availableGeometry()
		rect = QRect(*g) if g and len(g) == 4 else QRect(0, 0, min(1720, avail.width()), min(1000, avail.height()))
		if not g or not QGuiApplication.screenAt(rect.center()):
			rect.moveCenter(avail.center())
		self.setGeometry(rect)
		if self.args.size:
			w, h = (int(x) for x in self.args.size.lower().split("x"))
			self.resize(w, h)
		elif self.ui.get("maxed"):
			self.toggle_max()
		rh = self.ui.get("rows_h")
		if not isinstance(rh, dict):
			s = self.ui.get("split") if isinstance(self.ui.get("split"), list) and len(self.ui.get("split")) == 2 else [700, 280]
			band = int(self.prefs.get("sync_height", 150)) + 6
			rh = {"top": max(200, int(s[0]) - band), "middle": band, "bottom": int(s[1])}
		self.row_h = {k: max(60, int(rh.get(k) or v)) for k, v in ROW_H.items()}
		self.apply_rows()
		cw = self.ui.get("cols_w")
		if isinstance(cw, list) and len(cw) == 3 and sum(cw) > 0:
			self.csplit.setSizes([int(v) for v in cw])
		self.dock.restore_sizes()
		QTimer.singleShot(0, self.settle_layout)

	def settle_layout(self):
		self.rows_seen = None
		self.dock.restore_sizes()
		self.on_dock_change()
		self.fit_screen()
		QTimer.singleShot(250, self.fit_screen)

	def fit_screen(self):
		if not self.maxed():
			return
		g = self.geometry()
		screen = QGuiApplication.screenAt((self.normal_geom or g).center()) or self.screen()
		a = screen.availableGeometry()
		if g != a:
			self.setGeometry(a)

	def iris_layout(self):
		nerv = theme.STYLE_NAME == "nerv"
		self.iris_panel.body.setContentsMargins(1, 1 if nerv else 27, 1, 1)
		self.iris.plate = "PERSONA IRIS" if nerv else ""
		self.iris.ov_dirty = True

	def renamed_dock(self, d):
		if not isinstance(d, dict) or '"cloud"' not in json.dumps(d):
			return d
		return json.loads(re.sub(r"\bcloud\b", "tokens", json.dumps(d)))

	def legacy_dock(self):
		d = self.ui.get("dock")
		if isinstance(d, dict) and d.get("v") == 2:
			return d
		d = d if isinstance(d, dict) else {}
		slots = d.get("slots") if isinstance(d.get("slots"), list) else [[k] for k in d.get("order") or []]
		rest = [[k] for k in ("workspace", "lens", "concepts", "log", "judge") if not any(k in s for s in slots)]
		sizes = {"top": [int(self.ui.get("todo_w") or 260), -1, int(self.ui.get("chat_w") or 430)]}
		bs = self.ui.get("bsplit")
		if isinstance(bs, list) and len(bs) == 1 + len(slots) + len(rest):
			sizes["bottom"] = bs
		return {"v": 2, "rows": {"top": [["todo"], ["iris"], ["chat"]], "bottom": [["levers"]] + slots + rest}, "hidden": list(d.get("hidden") or []) + ([] if self.ui.get("todo", True) else ["todo"]), "stacks": d.get("stacks") or {}, "sizes": sizes}

	def row_boxes(self):
		return (("top", self.top_box), ("middle", self.sync_box), ("bottom", self.bottom_box))

	def on_dock_change(self):
		self.windows_box.set_state(self.dock.slot_state())
		seen = tuple(not b.isHidden() for _n, b in self.row_boxes())
		if seen != self.rows_seen and self.apply_rows():
			self.rows_seen = seen
		self.iris.set_card_out(self.dock.is_shown("card"))
		self.tokens.set_elsewhere(self.dock.is_shown("card"))
		self.sync_band.lead()
		self.snapper.apply()
		if getattr(self, "panels_breath", None) is not None:
			self.panels_breath.set_on(not any(self.dock.is_shown(k) for k in self.dock.panels))
		self.sync_layer_mask()
		self.want_space()

	def want_space(self):
		if not self.snap.get("loaded") or not self.dock.is_shown("space"):
			return
		key = (self.model_path(), tuple(t["id"] for t in self.snap.get("traits") or []), int(self.prefs.get("space_points", 2400)), int(self.prefs.get("space_regions", 16)))
		if key != self.space_key:
			self.space_key = key
			self.worker.light("space_cloud", lambda s, n=int(self.prefs.get("space_points", 2400)), k=int(self.prefs.get("space_regions", 16)): s.space_cloud(n, k), "embedding space")
		self.worker.light("space_model", lambda s: s.space_model(), "embedding space: where the model sits")

	def keep_scope(self):
		self.prefs.update(SC.prefs_from(self.scope.state()))
		self.save_sync_prefs()

	def feed_scope(self):
		if not self.snap.get("loaded"):
			self.scope.set_data([], False, 0)
			return
		L = int((self.snap.get("info") or {}).get("n_layer") or 0)
		names = {r["id"]: r["name"] for r in self.lever_rows(everything=True)}
		base = self.summaries.get("baseline")
		cur = self.summaries.get("current") if any(self.applied.values()) else None
		ref = self.summaries.get("baseline_quick") if self.summaries.get("baseline_quick") and ((cur and cur.get("quick")) or self.lever_mode == "target") else base
		cols, auto = SC.plan(L, self.applied, self.ws_push_by, names, base, cur, ref)
		self.scope.set_data(cols, auto, L)

	def keep_space(self):
		self.ui["space"] = self.space.state()
		self.save_ui()

	def ask_space_map(self):
		if not self.snap.get("loaded"):
			self.space.map_failed("no model loaded")
			return
		if self.worker.has("space_map"):
			return
		self.submit("space_map", lambda s: s.space_map())

	def ask_space_compare(self, k, tids):
		if not self.snap.get("loaded"):
			self.space.set_compare(None, "could not read it again: no model loaded")
			return
		self.submit("space_compare", lambda s, t=list(tids), i=int(k): s.space_compare(t, i), "embedding space: one token read again with and without levers")

	def apply_rows(self):
		boxes = self.row_boxes()
		vis = [n for n, b in boxes if not b.isHidden()]
		total = sum(self.split.sizes())
		if total <= 0 or not vis:
			return False
		want = {n: max(60, int(self.row_h.get(n) or ROW_H[n])) for n in vis}
		flex = [n for n in vis if n != "middle"] or vis
		fixed = sum(want[n] for n in vis if n not in flex)
		if fixed:
			fixed = max(60, min(fixed, total - 160 * len(flex)))
		share = sum(want[n] for n in flex)
		self.split.setSizes([0 if n not in vis else (fixed if n not in flex else int((total - fixed) * want[n] / share)) for n, _b in boxes])
		return True

	def keep_rows(self):
		if self.rows_seen is None:
			return
		sizes = self.split.sizes()
		vis = [n for (n, b), s in zip(self.row_boxes(), sizes) if not b.isHidden() and s > 0]
		for (n, _b), s in zip(self.row_boxes(), sizes):
			if n in vis and (n != "middle" or len(vis) > 1):
				self.row_h[n] = int(s)

	def on_rows_moved(self, pos, index):
		self.keep_rows()
		self.sync_save.start(700)

	def rows_reset(self):
		self.row_h = dict(ROW_H)
		self.snapper.links = {}
		self.rows_seen = None
		self.apply_rows()
		QTimer.singleShot(0, self.settle_layout)

	def reset_layout(self):
		if not self.dock.ask_reset():
			return
		self.dock.reset()
		self.log.add("layout reset: every panel is back at its place, shown, with its original size")

	def layouts(self):
		store = getattr(self, "layout_store", None)
		if store is None:
			store = self.layout_store = LayoutStore(config.LAYOUTS_DIR)
			old = self.ui.get("layouts")
			if isinstance(old, dict) and old and not self.ui.get("layouts_moved"):
				try:
					store.migrate(old)
					self.ui["layouts_moved"] = True
					self.save_ui()
					self.log.add(f"saved layouts are now one .json each in {config.LAYOUTS_DIR.replace(os.sep, '/')} (the copy in ui.json is kept for older versions)")
				except OSError as exc:
					self.log.add(f"saved layouts not moved to {config.LAYOUTS_DIR}: {exc} (they stay usable from ui.json)", "warn")
					return dict.fromkeys(sorted(old, key=str.lower))
		return dict.fromkeys(store.names())

	def layout_data(self, name):
		store = getattr(self, "layout_store", None)
		d = store.get(name) if store is not None else None
		if d is None and isinstance(self.ui.get("layouts"), dict) and not self.ui.get("layouts_moved"):
			d = self.ui["layouts"].get(name)
		return copy.deepcopy(d) if isinstance(d, dict) else None

	def layout_menu(self, m):
		sub = m.layouts = m.addMenu("LAYOUTS")
		sub.setFont(theme.ui(8))
		sub.setToolTipsVisible(True)
		a = sub.addAction("SAVE THIS LAYOUT…")
		a.setToolTip("keep the current arrangement under a name: panels, rows, columns, extra windows, sizes\nloading it later puts everything back like this")
		a.triggered.connect(lambda _c=False: m.redo(self.save_layout, True))
		ex = sub.addMenu("EXPORT TO A FILE")
		ex.setFont(theme.ui(8))
		ex.setToolTipsVisible(True)
		a = ex.addAction("THE CURRENT LAYOUT")
		a.setToolTip("write the arrangement on screen now to a .json file")
		a.triggered.connect(lambda _c=False: m.redo(lambda: self.export_layout(None), True))
		saved = self.layouts()
		for name in sorted(saved, key=str.lower):
			a = ex.addAction(name)
			a.setToolTip(f"write the saved layout '{name}' to a .json file")
			a.triggered.connect(lambda _c=False, n=name: m.redo(lambda: self.export_layout(n), True))
		a = sub.addAction("IMPORT FROM A FILE…")
		a.setToolTip("read a layout .json written by EXPORT TO A FILE (here or in another working folder): it is added to the saved layouts and put on screen")
		a.triggered.connect(lambda _c=False: m.redo(self.import_layout, True))
		a = sub.addAction("OPEN THE LAYOUTS FOLDER")
		a.setToolTip(f"{config.LAYOUTS_DIR.replace(os.sep, '/')}\none .json per saved layout, its file name is its name here: rename, copy or remove them there")
		a.triggered.connect(lambda _c=False: (m.close(), os.makedirs(config.LAYOUTS_DIR, exist_ok=True), QDesktopServices.openUrl(QUrl.fromLocalFile(config.LAYOUTS_DIR))))
		if not saved:
			return
		sub.addSeparator()
		for name in sorted(saved, key=str.lower):
			a = sub.addAction(name)
			a.setToolTip(f"put the panels back as they were saved under '{name}'")
			a.triggered.connect(lambda _c=False, n=name: m.redo(lambda: self.load_layout(n), True))
		drop = sub.addMenu("DELETE")
		drop.setFont(theme.ui(8))
		for name in sorted(saved, key=str.lower):
			a = drop.addAction(name)
			a.triggered.connect(lambda _c=False, n=name: m.redo(lambda: self.delete_layout(n), True))

	def save_layout(self):
		saved = self.layouts()
		name, ok = QInputDialog.getText(self, "Save this layout", "name:", text=f"layout {len(saved) + 1}")
		name = (name or "").strip()
		if not ok or not name:
			return
		if name in saved and QMessageBox.question(self, "Save this layout", f"Replace the layout '{name}'?") != QMessageBox.StandardButton.Yes:
			return
		try:
			name = self.layout_store.save(name, self.current_layout())
		except OSError as exc:
			self.log.add(f"layout not saved: {exc}", "warn")
			return
		self.log.add(f"layout saved: {name} (PANELS → LAYOUTS loads it)")

	def load_layout(self, name):
		d = self.layout_data(name)
		if not isinstance(d, dict) or not isinstance(d.get("dock"), dict):
			self.log.add(f"layout not loaded: {name} cannot be read", "warn")
			return
		self.dock.load(self.renamed_dock(copy.deepcopy(d["dock"])))
		rh = d.get("rows_h") if isinstance(d.get("rows_h"), dict) else {}
		self.row_h = {k: max(60, int(rh.get(k) or v)) for k, v in ROW_H.items()}
		self.rows_seen = None
		self.apply_rows()
		cw = d.get("cols_w")
		if isinstance(cw, list) and len(cw) == 3 and sum(cw) > 0:
			self.csplit.setSizes([int(v) for v in cw])
		QTimer.singleShot(0, self.settle_layout)
		self.save_ui()
		self.log.add(f"layout loaded: {name}")

	def current_layout(self):
		return copy.deepcopy({"dock": self.dock.dump(), "rows_h": self.saved_rows(), "cols_w": self.saved_cols()})

	def export_layout(self, name):
		d = self.current_layout() if name is None else self.layout_data(name)
		if not isinstance(d, dict):
			return
		label = name or "current"
		path, _f = QFileDialog.getSaveFileName(self, "Export a layout", os.path.join(config.DATA_DIR, f"layout_{re.sub(r'[^0-9A-Za-z_-]+', '_', label)}.json"), "JSON (*.json)")
		if not path:
			return
		try:
			with open(path, "w", encoding="utf-8") as f:
				json.dump({"pendulum_layout": 1, "name": label if name else "", **d}, f, ensure_ascii=False, indent=1)
		except OSError as exc:
			self.log.add(f"layout not exported: {exc}", "warn")
			return
		self.log.add(f"layout exported → {path}", "ok")

	def import_layout(self):
		path, _f = QFileDialog.getOpenFileName(self, "Import a layout", config.DATA_DIR, "JSON (*.json)")
		if not path:
			return
		try:
			with open(path, encoding="utf-8") as f:
				d = json.load(f)
		except (OSError, ValueError) as exc:
			self.log.add(f"layout not imported: {exc}", "warn")
			return
		if not isinstance(d, dict) or not isinstance(d.get("dock"), dict):
			self.log.add(f"layout not imported: {os.path.basename(path)} is not a layout exported by Pendulum", "warn")
			return
		self.layouts()
		base = (d.get("name") or os.path.splitext(os.path.basename(path))[0].removeprefix("layout_")).strip() or "imported"
		try:
			name = self.layout_store.save(self.layout_store.free_name(base), {"dock": d["dock"], "rows_h": d.get("rows_h") or {}, "cols_w": d.get("cols_w")})
		except OSError as exc:
			self.log.add(f"layout not imported: {exc}", "warn")
			return
		self.log.add(f"layout imported as '{name}'", "ok")
		self.load_layout(name)

	def delete_layout(self, name):
		if name not in self.layouts() or QMessageBox.question(self, "Delete a layout", f"Delete the saved layout '{name}'?\n(its file in {config.LAYOUTS_DIR.replace(os.sep, '/')} is removed)") != QMessageBox.StandardButton.Yes:
			return
		try:
			self.layout_store.delete(name)
		except OSError as exc:
			self.log.add(f"layout not deleted: {exc}", "warn")
			return
		self.log.add(f"layout deleted: {name}")

	def iris_grip(self, pos):
		r = evahud.plate_rect(self.iris)
		return r is not None and time.perf_counter() - self.iris.moved_t > 0.4 and r.adjusted(-4, -4, 4, 4).contains(QPointF(pos))

	def pin_lever_card(self, tid):
		self.pinned_card = None if tid == self.pinned_card else tid
		self.show_pinned_card()
		self.on_pin("card", self.pinned_card is not None)

	def show_pinned_card(self):
		i = next((k for k, t in enumerate(self.lever_table.traits) if t["id"] == self.pinned_card), -1) if self.pinned_card else -1
		if i < 0:
			self.pinned_card = None
		self.lever_table.card_pinned = self.pinned_card
		self.iris.set_card_pin(self.lever_table.peek_card(i, "setting") if i >= 0 else None)

	def card_unpinned(self):
		self.pinned_card = None
		self.lever_table.card_pinned = None
		self.on_pin("card", False)

	def on_pin(self, src, on):
		if on:
			self.pin_src = src
		self.refocus()

	def pinned_tid(self):
		traits = self.iris_traits()
		at = lambda i: traits[i].get("id") if 0 <= i < len(traits) else None
		found = {"iris": at(self.iris.pinned), "card": self.pinned_card, "concept": self.concept_tid(self.iris.cpinned)}
		return found.get(self.pin_src) or next((t for t in found.values() if t), None)

	def hovered_tid(self):
		rows = self.lever_table.traits
		i = self.lever_table.hover_row
		if 0 <= i < len(rows):
			return rows[i]["id"]
		traits = self.iris_traits()
		i = self.iris.hover
		if 0 <= i < len(traits):
			return traits[i].get("id")
		return self.concept_tid(self.iris.chover)

	def concept_tid(self, ci):
		concepts = self.iris.state.get("concepts") or []
		traits = self.iris.state.get("traits") or []
		k = self.iris.axis_of(concepts[ci]) if 0 <= ci < len(concepts) else -1
		return traits[k].get("id") if 0 <= k < len(traits) else None

	def refocus(self):
		tid = self.hovered_tid() or self.pinned_tid()
		self.lever_table.highlight = next((k for k, t in enumerate(self.lever_table.traits) if t["id"] == tid), -1)
		self.lever_table.update()
		self.highlight_layers(tid)
		self.grid_box.set_lever(tid)

	def sync_grid_model(self):
		info = (self.snap.get("info") or {}) if self.snap.get("loaded") else {}
		band = self.snap.get("band") if self.snap.get("loaded") else None
		key = (os.path.basename(info.get("path", "")), int(info.get("n_layer") or 0))
		if key == self.grid_model:
			self.grid_box.set_band(band)
			return
		self.grid_model = key
		saved = (self.ui.get("grid_pick") or {}).get(key[0]) if key[0] else None
		self.grid_box.set_model(key[1], band, saved)

	def save_grid_pick(self):
		self.ui["grid_band"] = self.grid_box.b_band.isChecked()
		name, pick = (self.grid_model or ("", 0))[0], self.grid_box.pick()
		if name and pick is not None:
			self.ui["grid_pick"] = dict(self.ui.get("grid_pick") or {}, **{name: pick})
		self.save_ui()

	def save_ui(self):
		if not self.persist_ui:
			return
		g = self.normal_geom or self.geometry()
		if getattr(self, "trace_dlg", None) is not None:
			self.ui["trace_win"] = self.trace_dlg.state()
		self.ui.update({"geom": [g.x(), g.y(), g.width(), g.height()], "maxed": self.maxed(), "rows_h": self.saved_rows(), "cols_w": self.saved_cols(), "lens_cell": self.heat.cell, "grid_cell": self.grid.cell, "snap": self.snapper.dump(), "dock": self.dock.dump()})
		self.ui.pop("geometry", None)
		os.makedirs(config.DATA_DIR, exist_ok=True)
		tmp = UI_PATH + ".tmp"
		with open(tmp, "w", encoding="utf-8") as f:
			json.dump(self.ui, f)
		try:
			config.swap(tmp, UI_PATH)
		except OSError as err:
			if hasattr(self, "log"):
				self.log.add(f"layout not saved: {err}", "warn")

	def saved_rows(self):
		self.keep_rows()
		return dict(self.row_h)

	def saved_cols(self):
		sizes = self.csplit.sizes()
		old = self.ui.get("cols_w") if isinstance(self.ui.get("cols_w"), list) and len(self.ui.get("cols_w")) == 3 else [560, 1200, 560]
		return [s if s > 0 else int(o) for s, o in zip(sizes, old)]

	def closeEvent(self, e):
		self.closing = True
		if self.fitter.running():
			self.fitter.stop()
		self.edge_filter._set(None)
		self.save_ui()
		self.hide()
		for w in self.dock.windows.values():
			w.hide()
		QApplication.processEvents()
		self.planner.shutdown()
		self.worker.shutdown()
		SFX.close()
		super().closeEvent(e)
		QApplication.exit(0)

	def apply_sound(self):
		SFX.configure(self.prefs)
		on = bool(self.prefs.get("sound", True))
		self.header.buttons["sound"].set_glyph("sound" if on else "muted", "sound on: click to mute (Ctrl+Shift+M)\nvolume, groups and a demo in ⚙ → SOUND" if on else "sound muted: click to turn it back on (Ctrl+Shift+M)")

	def toggle_sound(self):
		self.prefs["sound"] = not self.prefs.get("sound", True)
		self.save_sync_prefs()
		self.apply_sound()
		SFX.play("click")
		self.log.add("sound on" if self.prefs["sound"] else "sound muted (the header speaker or Ctrl+Shift+M turns it back on)")

	def apply_prefs(self):
		old = theme.ACCENT
		old_style = theme.STYLE_NAME
		self.apply_sound()
		theme.apply_style(self.prefs.get("style", "nerv"))
		theme.apply_accent(self.prefs.get("accent", "ember"))
		if getattr(self, "_icon_accent", None) != theme.ACCENT:
			self._icon_accent = theme.ACCENT
			QApplication.setWindowIcon(icon.app_icon(icon.colors(theme.ACCENT, theme.ACCENT2, theme.PHOSPHOR)))
		self.apply_sync_prefs()
		self.iris.spin = math.radians(float(self.prefs.get("spin", 2.0)))
		self.iris.set_rotate(self.prefs.get("rotate", True))
		self.iris.set_cmode(self.prefs.get("concepts_mode", "auto"))
		self.iris.set_buttons(self.prefs.get("orbit_button", "left"), self.prefs.get("pan_button", "right"))
		self.iris.set_clicks(self.prefs.get("center_click", "none"), self.prefs.get("reset_click", "none"))
		self.space.view.set_controls(self.prefs.get("orbit_button", "left"), self.prefs.get("pan_button", "right"), self.prefs.get("center_click", "none"), self.prefs.get("reset_click", "none"), self.iris.spin)
		self.iris.set_spread(self.prefs.get("concepts_spread", True))
		self.iris.set_order(self.prefs.get("arm_order", "profile"))
		self.concepts.set_fade(self.prefs.get("concepts_fade", False))
		self.sync_view.set_mode(self.prefs.get("sync_mode", "sine"))
		set_tooltip_delay(self.prefs.get("tooltip_ms", 700))
		self.iris.max_concepts = int(self.prefs.get("concepts", 6))
		self.iris.ov_dirty = True
		self.iris.set_fps(int(self.prefs.get("fps_busy", 30)) if self.busy else int(self.prefs.get("fps_idle", 60)))
		self.space.view.set_fps(int(self.prefs.get("fps_busy", 30)) if self.busy else int(self.prefs.get("fps_idle", 60)))
		if theme.ACCENT != old or theme.STYLE_NAME != old_style:
			self.restyle(old)
		elif self.prefs.get("concept_count", 120) != getattr(self, "_concept_count", None):
			self.refresh_iris()
		self._concept_count = self.prefs.get("concept_count", 120)
		if hasattr(self, "space_key"):
			self.want_space()

	def apply_sync_prefs(self):
		self.sync_view.setVisible(bool(self.prefs.get("sync_strip")))
		self.sync_view.setFixedHeight(max(26, int(self.prefs.get("strip_height", 96))))
		self.sync_band.set_options(self.prefs.get("sync_warn", True), self.prefs.get("scanlines", True), self.prefs.get("sync_ready", True))
		on = {k: bool(self.prefs.get("sync_theme_" + k, self.prefs.get("sync_theme", False))) for k in ("info", "sine", "graph")}
		self.sync_parts["info"].set_theme(waves=on["info"])
		self.sync_parts["sine"].set_theme(waves=on["sine"])
		self.sync_parts["graph"].set_theme(waves=on["graph"], graph=on["graph"])
		self.sync_view.set_theme(waves=on["sine"], graph=on["graph"])
		fps = (min(30, int(self.prefs.get("fps_busy", 30))), min(10, int(self.prefs.get("fps_idle", 60))))
		self.sync_view.set_fps(*fps)
		self.sync_band.set_fps(*fps)
		self.scope.set_fps(*fps)
		if SC.opts_from(self.prefs) != self.scope.state():
			self.scope.load_state(SC.opts_from(self.prefs))

	def save_sync_prefs(self):
		self.ui["prefs"] = dict(self.prefs)
		self.save_ui()

	def eva_status(self):
		h = self.iris.hud or {}
		return {"busy": bool(h.get("busy")), "title": h.get("title"), "detail": h.get("detail"), "progress": h.get("progress"), "tokens": self.activity.get("tokens", 0) if self.activity.get("name") else 0, "queued": len(self.todo_plan.pending()), "job": self.header.job}

	def eva_goal_step(self, p):
		self.sync_band.set_goal(p)

	def eva_goal_optimized(self, p):
		self.sync_band.set_goal(None)
		cl = p.get("closed")
		self.sync_band.set_flash("GOAL REUSED" if self.busy == "goal_reuse" else "GOAL TRAINED", f"CLOSES {cl:.0%} OF THE GAP" if cl is not None else "", theme.PHOSPHOR)
		SFX.play("done")

	def goal_pattern(self):
		best = None
		for lid, sc in self.goal_scores.items():
			m = sc.get("now")
			if m is not None and m >= 0.5 and abs(self.applied.get(lid, 0.0)) > 1e-6:
				best = m if best is None else max(best, m)
		return best

	def set_sync_mode(self, mode):
		self.prefs["sync_mode"] = mode
		self.save_sync_prefs()

	def update_sync(self):
		g = self.snap.get("guard") or {}
		scale = float(g.get("scale", 1.0) or 1.0)
		factors = g.get("factors") or {}
		free = set(g.get("free") or [])
		ids = sorted(t for t in set(self.strengths) | set(self.applied) if self.strengths.get(t) or self.applied.get(t))
		energy = {"chat": 0.4, "load": 0.6, "plan": 0.2, "catalog": 0.1, "prefs": 0.1, "system": 0.1}.get(self.busy, 0.9) if self.busy else 0.0
		label = TITLES.get(self.busy, (self.busy or "").upper()) if self.busy else ("STEERING" if ids else "NO LEVER")
		views = (self.sync_view, self.sync_band)
		live = any(abs(v) > 1e-6 for v in self.applied.values())
		if self.sync_band.set_guard(g.get("coherence") if live else None, g.get("threshold", 0.65) if live else None, scale if live and set(t for t, v in self.applied.items() if v) - free else 1.0, g.get("first") if live else None, bool(factors) and live):
			SFX.play("warning")
		self.sync_band.set_ready(bool(self.snap.get("loaded")) and not self.busy and self.todo_plan.next_item() is None)
		if self.sync_band.set_pattern(self.goal_pattern()):
			SFX.play("pattern")
		if self.busy != "goal_optimize":
			self.sync_band.set_goal(None)
		cur = self.summaries.get("current") or {}
		base = self.summaries.get("baseline_quick") if cur.get("quick") and self.summaries.get("baseline_quick") else self.summaries.get("baseline")
		now_v = {t["id"]: t.get("value", 0.0) for t in cur.get("traits") or []}
		base_v = {t["id"]: t.get("value", 0.0) for t in (base or {}).get("traits") or []}
		if self.lever_mode == "target" and self.targets:
			tids = sorted(self.targets)
			I = [max(-1.0, min(1.0, 2.0 * (self.targets[t] - base_v.get(t, 0.0)))) for t in tids]
			M = [max(-1.0, min(1.0, 2.0 * (now_v.get(t, base_v.get(t, 0.0)) - base_v.get(t, 0.0)))) for t in tids]
			offs = self.sync_offsets(I, M, M)
			worst = max(abs(self.targets[t] - now_v.get(t, base_v.get(t, 0.0))) for t in tids)
			x = max(0.0, min(1.0, 1.0 - (worst - self.lever_table.TOL) / 0.42))
			for view in views:
				view.set_state(offsets=offs, energy=energy, label=TITLES.get(self.busy, (self.busy or "").upper()) if self.busy else "TARGETS", fusion=x * x * (3 - 2 * x))
			return
		if not ids:
			for view in views:
				view.set_state(offsets=(0.0, 0.0, 0.0), energy=energy, label=label)
			return
		measured = bool(now_v) and all(abs((cur.get("strengths") or {}).get(t, 0.0) - self.applied.get(t, 0.0)) < 1e-6 for t in ids)
		I = [self.strengths.get(t, 0.0) / 1.5 for t in ids]
		A = [self.applied.get(t, 0.0) * (1.0 if t in free else scale) * float(factors.get(t, 1.0)) / 1.5 for t in ids]
		M = [max(-1.0, min(1.0, 2.0 * (now_v.get(t, 0.0) - base_v.get(t, 0.0)))) if measured and t in now_v else a for t, a in zip(ids, A)]
		offs = self.sync_offsets(I, A, M)
		for view in views:
			view.set_state(offsets=offs, energy=energy, label=label)

	def sync_offsets(self, I, A, M):
		ref = [(i + a + m) / 3.0 for i, a, m in zip(I, A, M)]
		norm = max(math.sqrt(sum(i * i for i in I)), 0.25)

		def off(x):
			d = [xi - r for xi, r in zip(x, ref)]
			sign = 1.0 if sum(di * ii for di, ii in zip(d, I)) >= 0 else -1.0
			return max(-1.0, min(1.0, sign * math.sqrt(sum(di * di for di in d)) / norm))

		return (off(I), off(A), off(M))

	def restyle(self, old):
		self.setStyleSheet(theme.STYLE)
		theme.refont(self)
		self.drawer.progress.setStyleSheet(f"color: {theme.ACCENT};")
		self.iris_layout()
		for sp in (self.bsplit, self.hsplit, self.msplit, self.col_splits["left"], self.col_splits["right"]):
			sp.setStyleSheet(f"QSplitter::handle {{ background: transparent; }} QSplitter::handle:hover {{ background: {theme.LINE2}; }}")
		label, color = self.header.status
		if color == old:
			self.header.status = (label, theme.ACCENT)
		if not self.chat.streaming:
			self.chat.render()
		everything = self.findChildren(QWidget) + [w for pw in self.dock.windows.values() for w in [pw] + pw.findChildren(QWidget)]
		for w in everything:
			if callable(getattr(w, "restyle", None)):
				w.restyle()
		self.iris.dirty = True
		self.refresh_iris()
		for w in everything:
			w.update()

	def on_heat_zoom(self, cell):
		self.lens_panel.set_info(self.heat.span_text())

	def on_cmode(self, mode):
		self.prefs["concepts_mode"] = mode
		self.ui["prefs"] = dict(self.prefs)
		self.save_ui()

	def on_rotate(self, on):
		self.prefs["rotate"] = bool(on)
		self.ui["prefs"] = dict(self.prefs)
		self.save_ui()

	def preview_prefs(self, prefs):
		self.prefs = {**self.prefs, **prefs}
		self.apply_prefs()

	def open_settings(self):
		before = dict(self.prefs)
		dlg = SettingsDialog(config.load_settings(), self.prefs, self, self.catalog, self.gpus)
		dlg.refresh_lenses.connect(lambda: self.worker.light("catalog", lambda s: s.catalog(refresh_lenses=True)))
		dlg.preview.connect(self.preview_prefs)
		dlg.reset_layout.connect(self.reset_layout)
		if not dlg.exec():
			if self.prefs != before:
				self.prefs = before
				self.apply_prefs()
			if dlg.wizard_wanted:
				self.open_wizard()
			return
		values, prefs = dlg.values()
		self.prefs = prefs
		self.ui["prefs"] = prefs
		self.save_ui()
		self.apply_prefs()
		self.margin = int(values["vram_reserve_mb"])
		self.drawer.ctx.setValue(int(values["n_ctx"]))
		self.drawer.roots = list(values.get("model_dirs") or [])
		wd = dlg.workdir_choice()
		if wd is not None:
			self.set_workdir(*wd)

		self.worker.light("settings", lambda s, v=values: s.update_settings(v, light=True))

	def open_wizard(self):
		settings = config.load_settings()
		dlg = Wizard(settings, self, first=False)
		if not dlg.exec():
			return
		v = dlg.values()
		if not config.DATA_ENV and not config.same_dir(v["workdir"], config.load_workdir()):
			self.set_workdir(v["workdir"], True)
		values = {"llama_dir": v["llama_dir"], "model_dirs": v["model_dirs"], "coherence": {**settings["coherence"], "judge": v["judge"]}, "wizard_done": True}
		self.drawer.roots = list(v["model_dirs"])
		self.worker.light("settings", lambda s, x=values: s.update_settings(x, light=True))

	def set_workdir(self, path, carry):
		now = config.DATA_DIR.replace("\\", "/")
		new = (path or config.DEFAULT_DATA_DIR).replace("\\", "/")
		try:
			config.save_workdir(path, config.DATA_DIR if carry else "")
		except OSError as exc:
			self.log.add(f"working folder not saved: {exc}", "error")
			return
		if config.same_dir(path, config.DATA_DIR):
			self.log.add(f"working folder: {new} (the one in use)", "ok")
			return
		self.log.add(f"working folder → {new} after a restart · existing data stays in {now} (not moved)", "warn")
		text = f"New working folder:\n{new}\n\nIt applies after a restart: until then Pendulum keeps using\n{now}\n\nExisting data is not moved: profiles, levers, exports, trained lenses and caches stay where they are. Copy them into the new folder yourself if you want to keep using them."
		if carry:
			text += "\n\nAt the next start, your settings, window layout, goals and custom levers are copied there (only the files it does not have yet)."
		self.notice("Working folder", text)

	def notice(self, title, text):
		box = QMessageBox(QMessageBox.Icon.Information, title, text, QMessageBox.StandardButton.Ok, self)
		box.setStyleSheet(theme.STYLE)
		box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
		box.open()
		self.notice_box = box

	def keyPressEvent(self, e):
		if not self.shortcut_key(e):
			super().keyPressEvent(e)

	def shortcut_key(self, e):
		ctrl = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
		if self.sender_window(e) and ((ctrl and e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)) or (ctrl and e.key() == Qt.Key.Key_R) or e.key() == Qt.Key.Key_F5):
			(self.apply_key if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) else self.chat._retry)()
			return True
		if e.key() == Qt.Key.Key_Comma and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
			self.open_settings()
		elif e.key() == Qt.Key.Key_M and e.modifiers() & Qt.KeyboardModifier.ControlModifier and e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
			self.toggle_sound()
		elif e.key() == Qt.Key.Key_M and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
			self.open_models()
		elif e.key() == Qt.Key.Key_J and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
			self.toggle_todo()
		elif e.key() == Qt.Key.Key_A and e.modifiers() & Qt.KeyboardModifier.ControlModifier and e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
			self.open_assets()
		elif e.key() == Qt.Key.Key_T and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
			self.open_trace()
		elif e.key() == Qt.Key.Key_H and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
			self.open_history()
		elif e.key() == Qt.Key.Key_Z and e.modifiers() & Qt.KeyboardModifier.ControlModifier and e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
			self.redo()
		elif e.key() == Qt.Key.Key_Z and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
			self.undo()
		elif e.key() == Qt.Key.Key_Y and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
			self.redo()
		elif e.key() == Qt.Key.Key_Escape and e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
			self.stop_all()
		elif e.key() == Qt.Key.Key_Escape:
			self.cancel()
		else:
			return False
		return True

	def sender_window(self, e):
		w = QApplication.focusWidget()
		return w is not None and w.window() is not self

	def submit(self, name, fn, label="", key=None, front=False, soft=False, on_drop=None):
		jid = self.worker.submit(name, fn, label or JOB_LABELS.get(name, name), key, front, soft, on_drop)
		self.update_hud()
		return jid

	def model_path(self):
		return (self.snap.get("info") or {}).get("path", "")

	def plan_add(self, kind, label, run, params=None, units=1.0, at=None, on_drop=None, go=False, model=None, on_start=None):
		it = self.todo_plan.add(kind, label or JOB_LABELS.get(kind, kind), run, params, model=self.model_path() if model is None else model, units=units, at=at, on_drop=on_drop)
		it["on_start"] = on_start
		if go and not (self.todo_plan.auto or self.todo_plan.going):
			self.todo_plan.until = it["id"]
		self.plan_changed()
		return it

	def list_idle(self):
		p = self.todo_plan
		return p.current is None and p.next_item() is None and self.worker.current is None and not self.worker.pending() and self.fit_state.get("state") not in ("running", "stopping")

	def show_shutdown(self):
		sd = self.shutdown
		b = self.todo.b_off
		b.blockSignals(True)
		b.setChecked(sd.armed)
		b.blockSignals(False)
		b.setToolTip(("SHUTDOWN ARMED: when the TO DO list is finished (and no lens is training), a " if sd.armed else "shut the computer down when the TO DO list is finished: a ") + f"{sd.minutes} min countdown first, ABORT or Esc cancels it" + (" · FORCED: the other apps are closed without saving" if sd.force else "") + "\nright click: countdown length · never kept after a restart")
		b.update()
		self.ui["shutdown_min"] = sd.minutes
		self.ui["shutdown_force"] = sd.force

	def shutdown_menu(self, gpos):
		menu = QMenu(self)
		menu.setFont(theme.ui(8))
		menu_title(menu, "COUNTDOWN BEFORE SHUTDOWN")
		for m in DELAYS:
			a = menu.addAction(f"{m} min")
			a.setCheckable(True)
			a.setChecked(m == self.shutdown.minutes)
			a.triggered.connect(lambda _c=False, m=m: self.set_shutdown_minutes(m))
		menu.addSeparator()
		menu.setToolTipsVisible(True)
		f = menu.addAction("FORCED (/f)")
		f.setCheckable(True)
		f.setChecked(self.shutdown.force)
		f.setToolTip("checked: at 0 the other apps are closed without asking, unsaved work in them is lost\nunchecked: an app with unsaved work can hold the shutdown (the computer may then stay on)")
		f.toggled.connect(self.set_shutdown_force)
		menu.addSeparator()
		t = menu.addAction("TEST THE COUNTDOWN (20 s, no shutdown)")
		t.triggered.connect(lambda: self.shutdown.test())
		menu.exec(gpos)
		menu.deleteLater()

	def set_shutdown_minutes(self, m):
		self.shutdown.set_minutes(m)
		self.save_ui()

	def set_shutdown_force(self, on):
		self.shutdown.set_force(on)
		self.save_ui()

	def plan_changed(self):
		self.plan_dispatch()
		self.update_mix()
		self.update_models_breath()
		places = self.planned_places()
		fresh = self.fresh_ids()
		if places != self.lever_table.planned or fresh != self.fresh_shown:
			self.lever_table.planned = places
			self.fresh_shown = fresh
			self.fresh = {k: r for k, r in self.fresh.items() if k in fresh}
			self.refresh_iris()
		self.todo.refresh()
		self.header.queued = len(self.todo_plan.pending())
		self.header.update()
		self.update_hud()

	def plan_dispatch(self):
		p = self.todo_plan
		if p.current is not None or self.worker.current is not None or self.worker.pending():
			return
		it = p.next_item()
		if it is not None and self.held_back(it):
			return
		if it is None:
			it = self.idle_item()
			if it is None or it["state"] != "pending":
				return
		p.start(it)
		sd = getattr(self, "shutdown", None)
		if sd is not None:
			sd.note_work()
		try:
			if it.get("on_start") is not None:
				it["on_start"](it)
			run = (lambda s, r=it["run"]: s.deferred(r)) if it["instant"] else it["run"]
			it["job"] = self.worker.submit(it["kind"], run, it["label"], soft=it["kind"] in ("levers", "measure", "align", "read_scale"))
		except Exception as exc:
			p.finish(it, "failed", str(exc))
			self.log.add(f"{it['label']}: could not start ({exc})", "error")
			QTimer.singleShot(0, self.plan_changed)

	def held_back(self, it):
		wait = float(it.get("hold_until") or 0.0) - time.monotonic()
		if it["kind"] != "levers" or wait <= 0:
			return False
		pend = self.todo_plan.pending()
		after = pend[pend.index(it) + 1:] if it in pend else []
		if any(not x["info"] for x in after):
			return False
		self.hold_timer.start(int(wait * 1000) + 20)
		return True

	def apply_delay(self):
		st = config.load_settings()
		cs = {**config.DEFAULTS["coherence"], **(st.get("coherence") or {})}
		if not cs["guard"] or not cs.get("guard_auto"):
			return 0.0
		return max(0.0, min(10.0, float(st.get("apply_delay", 3.0) or 0.0)))

	def idle_item(self):
		ids = sorted(getattr(self, "read_missing", set()))
		if not ids or self.todo_plan.pending() or not self.snap.get("loaded"):
			return None
		self.read_missing = set()
		names = ", ".join(self.lever_name(k) for k in ids)
		return self.plan_add("read_scale", f"reading scale of {names} (READ + WRITE, while nothing else runs)", lambda s, ids=ids: s.measure_read_gains(ids, self.worker.stop), {"ids": ids}, units=len(ids))

	def plan_item_of(self, job_id):
		return next((i for i in self.todo_plan.items if i.get("job") == job_id and i["state"] == "running"), None)

	def planned_places(self):
		out = {}
		for i in self.todo_plan.items:
			if i["state"] in ("pending", "running") and i["kind"] in ("goal_optimize", "goal_align", "goal_reuse") and (i.get("params") or {}).get("goal"):
				out["goal_" + i["params"]["goal"]] = i["params"].get("carrier") or "vector"
		return out

	def place_default(self, t):
		b = GO.base_id(t)
		if b in self.levers or b not in self.lever_table.planned:
			return 0.0
		return 1.0 if t == b or self.lever_table.planned[b] == "both" else 0.0

	def planned(self, kind):
		return any(i["kind"] == kind and i["state"] in ("pending", "running") for i in self.todo_plan.items)

	def fresh_ids(self):
		return {i["params"].get("tid") for i in self.todo_plan.items if i["kind"] == "add_trait" and i["state"] in ("pending", "running") and i["params"].get("tid") in self.fresh}

	def build_planned(self, tid):
		return any(i["kind"] == "build" and i["state"] in ("pending", "running") and tid in (i["params"].get("ids") or []) for i in self.todo_plan.items)

	def update_skip(self):
		it = self.todo_plan.running()
		self.judge_box.set_judging(it is not None and it["kind"] in SKIP_JUDGE and self.judge_box.view.judging())

	def skip_judge(self):
		it = self.todo_plan.running()
		cur = self.worker.current
		if it is None or cur is None or it["kind"] not in SKIP_JUDGE:
			return
		want = dict((it.get("params") or {}).get("strengths") or self.strengths)
		self.superseded.add(cur["id"])
		self.worker.interrupt()
		self.plan_add("levers_as_set", "apply the levers as set (judgement skipped)", lambda s, st=want: s.set_strengths(st, self.worker.stop), {"strengths": want})
		self.judge_box.set_judging(False)
		self.log.add("judgement skipped: the levers are applied as you set them, not judged (JUDGE NOW checks them later)", "warn")
		SFX.play("abort")

	def plan_finished(self, kind, p):
		plan = self.todo_plan
		it = self.plan_item_of(p.get("id"))
		if it is None:
			return
		p["params"] = it["params"]
		if kind == "error":
			plan.finish(it, "failed", p.get("text", ""))
			if it["kind"] == "load":
				plan.going = False
				plan.until = None
			self.hold_again(it)
		elif p.get("stopped"):
			chat = plan.get(self.requeue.pop(it["id"], None))
			if chat is not None and chat["state"] == "pending":
				plan.requeue(it)
				plan.items.remove(it)
				plan.items.insert(plan.index(chat) + 1, it)
				p["requeued"] = True
			elif p.get("id") in self.superseded:
				plan.finish(it, "replaced")
			else:
				plan.finish(it, "stopped")
				self.hold_again(it)
		else:
			self.requeue.pop(it["id"], None)
			plan.finish(it, "done")
		self.update_skip()
		self.show_wanted(it["kind"])
		QTimer.singleShot(0, self.plan_changed)

	def show_wanted(self, kind):
		if kind == "layout":
			self.show_layout()
		elif kind == "mix":
			self.update_mix()
		elif kind == "layers":
			self.show_layers()

	def hold_again(self, it):
		if it["kind"] not in ("levers", "align", "system", "active"):
			return
		plan = self.todo_plan
		if any(i["kind"] == it["kind"] for i in plan.pending()):
			return
		first = next((i for i in plan.pending() if not i["instant"]), None)
		again = plan.add(it["kind"], it["label"], it["run"], it["params"], model=it["model"], units=it["units"], at=plan.index(first) if first is not None else None, on_drop=it.get("on_drop"))
		again["held"] = True
		plan.going = False
		plan.until = None
		self.log.add(f"not applied ({it['state']}): {it['label']} · it waits in TO DO with your settings kept (APPLY tries again, ✕ drops it)", "warn")

	def plan_apply(self):
		for i in self.todo_plan.pending():
			i.pop("hold_until", None)
		self.todo_plan.going = bool(self.todo_plan.pending())
		self.todo_plan.until = None
		SFX.play("click")
		self.plan_changed()

	def apply_key(self):
		if self.todo_plan.auto or not self.todo_plan.pending():
			return
		self.plan_apply()

	def plan_pause(self):
		self.todo_plan.going = False
		self.todo_plan.until = None
		self.log.add("TO DO paused: the running operation finishes, the others wait for APPLY", "warn")
		self.plan_changed()

	def plan_auto(self, on):
		self.todo_plan.auto = bool(on)
		self.prefs["todo_auto"] = bool(on)
		self.save_sync_prefs()
		self.log.add("TO DO: AUTO, every operation runs as soon as it is added" if on else "TO DO: operations wait for APPLY (a chat message or a LOAD with nothing else waiting still starts at once)")
		self.plan_changed()

	def plan_remove(self, iid):
		it = self.todo_plan.remove(iid)
		if it is None:
			return
		if it.get("on_drop") is not None:
			it["on_drop"]()
		self.plan_dropped(it)
		self.plan_changed()

	def plan_dropped(self, it):
		self.show_wanted(it["kind"])
		if it["kind"] in ("levers", "align", "system", "active"):
			self.reconcile_levers()
		if it["kind"] in ("calibrate", "recalibrate", "build"):
			self.uncalib(it["params"].get("ids") or [])

	def plan_clear(self):
		gone = list(self.todo_plan.pending())
		for it in gone:
			self.todo_plan.remove(it["id"])
			if it.get("on_drop") is not None:
				it["on_drop"]()
		for it in gone:
			self.plan_dropped(it)
		if gone:
			self.log.add(f"TO DO: CANCEL ALL removed {len(gone)} waiting operation{'s' if len(gone) > 1 else ''}" + (" · the running one goes on (✕ or Esc stops it)" if self.todo_plan.running() is not None else ""), "warn")
		self.plan_changed()

	def plan_show_done(self, on):
		self.prefs["todo_done"] = bool(on)
		self.save_sync_prefs()

	def plan_move(self, iid, before):
		if self.todo_plan.move(iid, before):
			SFX.play("click")
			self.plan_changed()

	def plan_stop(self, iid):
		it = self.todo_plan.running()
		if it is None or it["id"] != iid:
			return
		self.cancel()

	def show_todo(self):
		self.dock.set_shown("todo", True)

	def stop_all(self):
		self.todo_plan.going = False
		self.todo_plan.until = None
		running = self.todo_plan.running() is not None
		self.worker.interrupt()
		self.log.add("stop requested" + (": the running operation stops" if running else "") + " · TO DO paused (APPLY resumes it)", "warn")
		SFX.play("abort")
		self.plan_changed()

	def on_queue(self, snap):
		self.header.queued = len(self.todo_plan.pending())
		self.header.update()
		self.update_hud()

	def toggle_todo(self):
		self.dock.set_shown("todo", not self.dock.is_shown("todo"))

	def refresh_models(self):
		self.worker.light("catalog_refresh", lambda s: s.catalog())

	def open_models(self):
		if not self.models_win.isVisible():
			self.refresh_models()
		self.models_seen = True
		self.update_models_breath()
		self.models_win.present()

	def update_models_breath(self):
		if getattr(self, "models_breath", None) is None:
			return
		self.models_breath.set_on(not self.models_seen and not self.snap.get("loaded") and not self.planned("load"))

	def poll_gpus(self):
		if self.nv is None:
			return
		out = []
		try:
			visible = os.environ.get("CUDA_VISIBLE_DEVICES")
			order = [int(x) for x in visible.split(",") if x.strip().isdigit()] if visible else list(range(self.nv.nvmlDeviceGetCount()))
			for i, dev in enumerate(order):
				h = self.nv.nvmlDeviceGetHandleByIndex(dev)
				m = self.nv.nvmlDeviceGetMemoryInfo(h)
				name = self.nv.nvmlDeviceGetName(h)
				name = name.decode() if isinstance(name, bytes) else name
				out.append({"name": f"CUDA{i} " + name.replace("NVIDIA GeForce ", ""), "free": m.free, "total": m.total})
		except Exception:
			return
		self.gpus = out
		self.drawer.options.set_gpus(out)
		self.header.gpus = out
		self.header.update()

	def set_status(self, text, color):
		self.header.status = (text, color)
		self.header.update()

	def update_header(self):
		info = self.snap.get("info") or {}
		stats = []
		if self.snap.get("loaded"):
			stats.append(("MODEL", f"{info.get('name', '')[:34]} · {info.get('quant', '')}", None))
			stats.append(("ARCH", f"{info.get('arch', '')} · {info.get('n_layer')}L · d{info.get('n_embd')}", None))
			band = self.snap.get("band")
			stats.append(("BAND", f"L{band[0]}–L{band[1]}" if band else "…", theme.ACCENT2))
			lens = self.snap.get("lens") or {}
			stats.append(("LENS", ("logit" if lens.get("identity") else f"J·{lens.get('n_prompts')}"), None))
			g = self.snap.get("guard") or {}
			if any(self.applied.values()):
				scaled = f" ×{g.get('scale', 1):.2f}" if g.get("scale", 1) < 0.999 else ""
				if g.get("coherence") is not None:
					c, t = g["coherence"], g.get("threshold", 0.65)
					stats.append(("COHERENCE", f"{c:.0%}{' judge' if g.get('by') == 'judge' else ''}{scaled}", theme.OK if c >= t else (theme.WARN if c >= t - 0.2 else theme.ERR)))
				else:
					stats.append(("COHERENCE", f"KL {g.get('kl', 0):.2f}{scaled}", theme.WARN if scaled else theme.OK))
			j = self.judge_state or {}
			if j.get("state", "off") != "off":
				name = os.path.splitext(j.get("name") or "")[0]
				name = name if len(name) <= 24 else name[:23] + "…"
				mark = {"ready": "✓", "loading": "…", "rejected": "✗ rejected", "no_vram": "✗ no VRAM", "error": "✗ error"}.get(j["state"], j["state"])
				stats.append(("JUDGE", f"{name} {mark}", {"ready": theme.OK, "loading": theme.ACCENT2}.get(j["state"], theme.ERR)))
			if self.tps:
				stats.append(("TOK/S", f"{self.tps[-1]:.0f}", None))
		else:
			stats.append(("MODEL", "none · open MODELS", theme.MUTED))
		self.header.stats = stats
		self.header.setToolTip(chr(10).join(f"{label}: {value}" for label, value, _c in stats) + (chr(10) + info.get("path", "") if info else ""))
		self.header.update()

	def lens_choice_for(self, m):
		saved = (self.ui.get("lens_choice") or {}).get(m["path"])
		if saved == "logit":
			return "logit", None
		if saved and saved.startswith("file:") and os.path.isfile(saved[5:]):
			return "entry", file_entry(saved[5:])
		if saved:
			e = next((x for x in self.lens_index if x.get("key") == saved), None)
			if e is not None:
				return "entry", e
		return "auto", self.lens_best.get(m["path"])

	def plan_model(self, path):
		m = self.drawer.current_model()
		if not m or m["path"] != path:
			return
		mode, entry = self.lens_choice_for(m)
		self.drawer.lens.set_choice(mode, entry)
		st = config.load_settings()
		self.drawer.options.set_options(self.load_opts(path, st), os.path.basename(path) in (st.get("load_models") or {}))
		self.request_plan()

	def plan_gpus(self):
		gpus = [dict(g) for g in self.gpus]
		lp = self.loaded_plan
		if self.snap.get("loaded") and lp:
			est = lp.get("estimate") or {}
			for i, g in enumerate(gpus):
				e = est.get(f"CUDA{i}", {})
				g["free"] += e.get("model", 0) + e.get("context", 0) + e.get("compute", 0) + (lp.get("lens_bytes", 0) if lp.get("lens_device") == f"cuda:{i}" else 0)
				g["free"] = min(g["free"], g["total"])
		return gpus

	def plan_job(self, m, ctx, lens, gpus, st=None):
		st = st if st is not None else config.load_settings()
		opts = self.load_opts(m["path"], st)
		mmproj = st.get("mmproj")
		shards = st.get("shards")
		key = (m["path"], json.dumps((shards or {}).get(m["path"])), ctx, (lens or {}).get("key"), tuple(int(g["free"] / 2**30) for g in gpus), json.dumps(opts, sort_keys=True), json.dumps(mmproj, sort_keys=True), self.margin)
		llama_dir, margin, loaded = self.llama_dir, self.margin, bool(self.snap.get("loaded"))

		def job():
			from engine.gpus import plan_load
			from engine.mtmd import pick_mmproj, vision_bytes
			from engine.shards import pick as pick_shards

			lb = lens_vram(m, lens)
			plan = plan_load(llama_dir, m["path"], gpus, ctx, m["n_layer"], lens_bytes=lb, base_margin_mib=margin, options=opts, vision_bytes=vision_bytes(pick_mmproj(m["path"], mmproj)), shards=pick_shards(m["path"], shards))
			if loaded:
				plan.setdefault("notes", []).append("the current model is unloaded first")
			return {"plan": plan, "lens_bytes": lb, "loaded": loaded, "path": m["path"], "n_ctx": ctx}

		return key, job

	def request_plan(self):
		m = self.drawer.current_model()
		if not m:
			return
		if m.get("convert"):
			self.drawer.plan.set_pending("safetensors: converted to GGUF at the first LOAD, once (" + ("16-bit" if (config.load_settings().get("convert_outtype") or "auto") == "auto" else "Q8_0") + ", kept in the working folder), then planned like any GGUF" + (f" · config and tokenizer from {m['ref']}" if m.get("kind") == "file" and m.get("ref") else (" · right-click → BASE MODEL… to name the original model" if m.get("kind") == "file" else "")))
			return
		lens = None if self.drawer.lens.mode == "logit" else self.drawer.lens.entry
		ctx = self.drawer.ctx.value()
		gpus = self.plan_gpus()
		if not gpus or not self.llama_dir:
			self.drawer.plan.set_pending("planning placement…")
			self.worker.light("plan", lambda s, p=m["path"], c=ctx, e=lens: s.plan_for(p, c, e))
			return
		key, job = self.plan_job(m, ctx, lens, gpus)
		self.plan_key = key
		self.drawer.plan.set_pending("planning placement on " + " + ".join(g["name"].split(" ", 1)[-1] for g in gpus) + "…")
		self.planner.request(key, job)

	def prefetch_plans(self):
		gpus = self.plan_gpus()
		if not gpus or not self.llama_dir:
			return
		ctx = self.drawer.ctx.value()
		st = config.load_settings()
		items = []
		for m in self.catalog:
			if m.get("error") or not m.get("n_layer") or m.get("convert"):
				continue
			mode, entry = self.lens_choice_for(m)
			items.append(self.plan_job(m, ctx, None if mode == "logit" else entry, gpus, st))
		self.planner.prefetch(items)

	def on_planned(self, p):
		if p.get("key") != self.plan_key:
			return
		if p.get("error"):
			self.drawer.plan.set_pending("")
			self.log.add(f"planning failed: {p['error']}", "warn", trace=p.get("trace") or "")
			return
		self.drawer.set_plan(p["result"], self.plan_gpus())

	def open_lens_picker(self):
		m = self.drawer.current_model()
		if not m:
			return
		cur = self.drawer.lens.entry if self.drawer.lens.mode == "entry" else None
		kin = relatives(m, self.catalog)
		now = shared_lens(self.lens_index, m, config.load_settings().get("lens_family"))
		dlg = LensPicker(m, rank(self.lens_index, m), cur, self, self.ui.get("lens_dir") or "", kin=kin, shared=now)
		dlg.train.connect(lambda: QTimer.singleShot(0, self.open_trainer))
		if not dlg.exec() or not dlg.choice:
			return
		kind, val = dlg.choice
		if kind == "folder":
			self.ui["lens_dir"] = val
			self.save_ui()
			self.add_lens_folder(val)
			return
		if kind == "file":
			self.ui["lens_dir"] = os.path.dirname(val).replace("\\", "/")
		choices = self.ui.setdefault("lens_choice", {})
		if dlg.whole_family() and kind in ("auto", "entry", "file"):
			self.share_lens(m, kin, "" if kind == "auto" else val["key"] if kind == "entry" else "file:" + val)
			return
		if kind == "auto":
			choices.pop(m["path"], None)
		elif kind == "logit":
			choices[m["path"]] = "logit"
		elif kind == "entry":
			choices[m["path"]] = val["key"]
		else:
			choices[m["path"]] = "file:" + val
		self.save_ui()
		self.plan_model(m["path"])

	def share_lens(self, m, kin, key):
		fam, choices = family(m), self.ui.setdefault("lens_choice", {})
		links = {k: v for k, v in (config.load_settings().get("lens_family") or {}).items() if k != fam}
		if key:
			links[fam] = key
		self.keep_setting("lens_family", links)
		self.worker.light("prefs", lambda s, v=links: s.set_setting("lens_family", v))
		choices.pop(m["path"], None)
		self.save_ui()
		self.set_lens_index(self.lens_index)
		self.plan_model(m["path"])
		if not key:
			self.log.add(f"no lens is shared by the {fam.replace(':', ' · ')} family any more: each model uses its best match again", "ok")
			return
		self.log.add(f"lens shared by the {fam.replace(':', ' · ')} family, used at the next load of: " + (", ".join(x["file"] for x in [m] + kin if self.lens_choice_for(x)[0] == "auto" and (self.lens_choice_for(x)[1] or {}).get("shared")) or "none"), "ok")
		apart = [x["file"] + (" (the one you chose for it)" if choices.get(x["path"]) else " (its own lens)") for x in [m] + kin if choices.get(x["path"]) or any(own_lens(e, x) for e in self.lens_index)]
		if apart:
			self.log.add("these keep another lens: " + ", ".join(apart))

	def open_trainer(self):
		m = self.drawer.current_model()
		if self.snap.get("loaded"):
			path = (self.snap.get("info") or {}).get("path")
			m = next((x for x in self.catalog if x.get("path") == path), m)
		if not m:
			self.log.add("select a model in MODELS first", "warn")
			return
		if self.train_dlg is not None:
			self.train_dlg.close()
		same = self.snap.get("loaded") and (self.snap.get("info") or {}).get("path") == m.get("path")
		self.train_dlg = TrainDialog(dict(m, label=m.get("label") or m.get("file")), self.gpus, self.fit_state, bool(self.snap.get("loaded")), self, band=self.snap.get("band") if same else None, others=relatives(m, self.catalog))
		self.train_dlg.start.connect(self.start_fit)
		self.train_dlg.stop.connect(self.fitter.stop)
		self.train_dlg.show()

	def start_fit(self, params, unload):
		if unload and self.snap.get("loaded"):
			self.pending_fit = params
			self.log.add("unloading the model to free VRAM for the lens fit")
			self.plan_add("unload", "unload the model for the lens fit", lambda s: s.unload(), at=self.todo_plan.front_slot(), go=True)
			return
		self.launch_fit(params)

	def launch_fit(self, params):
		try:
			params = dict(params, llama_dir=self.llama_dir)
			self.fitter.start(params)
			self.log.add(f"lens fit started: {params['name']} · {params['n_prompts']} prompts · {params['dtype']} · {', '.join(params['devices'])}")
		except Exception as exc:
			self.log.add(f"lens fit: {exc}", "error")

	def on_fit_state(self, st):
		prev = self.fit_state.get("state")
		self.fit_state = st
		if self.train_dlg is not None:
			self.train_dlg.set_state(st)
		state = st.get("state")
		if state != prev:
			if state == "done":
				self.log.add(f"lens trained → {st.get('lens_path')}", "ok")
				self.keep_borrowed_lens(st)
				self.worker.light("catalog", lambda s: s.catalog())
			elif state == "error":
				self.log.add(f"lens fit failed: {st.get('error')}", "error")
			elif state == "stopped":
				self.log.add("lens fit stopped (checkpoints kept: START with the same name resumes)", "warn")
		self.update_hud()

	def keep_borrowed_lens(self, st):
		p = st.get("params") or {}
		path, target = st.get("lens_path"), p.get("model_path")
		if not p.get("borrowed") or not path or not target:
			return
		name, choices = os.path.basename(target), self.ui.setdefault("lens_choice", {})
		if choices.get(target):
			self.log.add(f"{name} keeps the lens you chose for it (the new one is in its LENS list)")
			return
		choices[target] = "file:" + path.replace("\\", "/")
		self.save_ui()
		self.log.add(f"{name} uses it from its next load: it was fitted on {p.get('model_id')}, so it reads {name} less exactly than its own lens would", "warn")

	def set_lens_index(self, entries):
		self.lens_index = entries or []
		links = config.load_settings().get("lens_family")
		self.lens_best = {m["path"]: choose(self.lens_index, m, links) for m in self.catalog if not m.get("error")}
		self.drawer.set_models(self.catalog, {k: v for k, v in self.lens_best.items() if v})

	def ask_base(self, m):
		path = m.get("source") or m.get("path")
		if not path:
			return
		text, ok = QInputDialog.getText(self, "Base model", "Hugging Face repo of the original model: its config.json and tokenizer\ncomplete this file (e.g. Qwen/Qwen3-4B) · empty = automatic guess", text=m.get("ref") or "")
		if not ok:
			return
		self.worker.light("catalog", lambda s, p=path, r=text.strip(): s.set_st_ref(p, r), f"base model of {os.path.basename(path)}")

	def set_load_levers(self, mode):
		self.prefs["load_levers"] = mode
		self.save_sync_prefs()

	def apply_carry(self, carry):
		want = {t: 0.0 for t in set(self.strengths) | set(self.applied)}
		want.update(carry["strengths"])
		p = self.todo_plan
		at = p.front_slot()
		if carry["system"] != self.applied_system:
			self.chat.system.setText(carry["system"])
			at = p.index(self.set_system(carry["system"], go=True, at=at)) + 1
		measured = {t["id"] for t in self.snap.get("traits") or []}
		self.targets = {t: v for t, v in carry["targets"].items() if t in measured and t not in self.inactive}
		self.lever_table.targets = dict(self.targets)
		lv = self.submit_levers(want, go=True, at=at)
		if lv:
			at = p.index(lv) + 1
		if self.lever_mode == "target" and self.targets:
			self.run_align(go=True, at=at)
		self.log.add("lever settings carried over from the previous model: " + (", ".join(f"{self.lever_name(t)} {v:+.2f}" for t, v in sorted(carry["strengths"].items())[:6]) or "every lever at 0") + (f" · {len(self.targets)} target(s)" if self.targets else "") + (" · system prompt" if carry["system"] else ""), "ok")

	def ready_plan(self, path, lens, n_ctx):
		cur = self.drawer.current_model()
		m = cur if cur and cur.get("path") == path else next((x for x in self.catalog if x.get("path") == path), None)
		gpus = self.plan_gpus()
		if self.snap.get("loaded") or not m or not m.get("n_layer") or m.get("convert") or not gpus or not self.llama_dir:
			return None
		key, _job = self.plan_job(m, n_ctx, lens, gpus)
		res = self.planner.cache.get(key)
		return copy.deepcopy(res) if res and res.get("plan") and not res.get("loaded") else None

	def load_model(self, path, entry, n_ctx):
		keep = self.drawer.keep.currentData()
		lens = entry if entry else None
		source = path.lower().endswith(".safetensors") or os.path.isdir(path)
		size = next((m.get("size") or 0 for m in self.catalog if m.get("path") == path), 0) or (os.path.getsize(path) if os.path.isfile(path) else 0)

		ready = self.ready_plan(path, lens, n_ctx)

		def job(s, p=path, e=lens, c=n_ctx, r=ready):
			s.load(p, e, c, on_progress=lambda v: s.emit("progress", {"task": "load", "value": v}), cancel=self.worker.cancel, keep=self.carry is None, ready=r)
			s.ensure_band(self.worker.stop)
			if "baseline" not in s.summaries:
				s.profile("baseline", quick=False, stop=self.worker.stop)
			return "converted" if source else "loaded"

		def start(it, keep=keep):
			self.carry = {"strengths": {t: v for t, v in self.strengths.items() if v}, "targets": dict(self.targets), "system": self.system_intent()} if keep == "current" and self.snap.get("loaded") else None

		now = not self.snap.get("loaded") or not self.todo_plan.pending()
		self.plan_add("load", f"load {os.path.basename(path)}", job, {"path": path}, units=max(0.2, size / 2**30), go=now, model=path, on_start=start)
		self.log.add(f"load {'starts' if now or self.todo_plan.auto or self.todo_plan.going else 'planned in TO DO (APPLY to run it)'}: {os.path.basename(path)}")

	def unload_model(self):
		now = not self.todo_plan.pending()
		self.plan_add("unload", "unload the model", lambda s: s.unload(), go=now)
		if not now and not (self.todo_plan.auto or self.todo_plan.going):
			self.log.add("unload planned in TO DO (APPLY to run it)")

	def cancel(self):
		it = self.todo_plan.running()
		self.worker.interrupt()
		left = len(self.todo_plan.pending())
		self.log.add("stop requested" + (f": {it['label']}" if it else "") + (f" · {left} operation{'s' if left > 1 else ''} still in TO DO (Shift+Esc also pauses it)" if left else ""), "warn")
		SFX.play("abort")

	def add_folder(self, d):
		def job(s, d=d):
			s.change_settings(lambda st: {"model_dirs": list(dict.fromkeys(list(st.get("model_dirs") or []) + [d]))})
			return s.catalog()

		self.worker.light("catalog", job)

	def mix_wanted(self):
		last = next((i for i in reversed(self.todo_plan.items) if i["kind"] == "mix" and i["state"] in ("pending", "running")), None)
		return last["params"]["mode"] if last is not None else self.mix_mode

	def update_mix(self):
		want = self.mix_wanted()
		moving = want != self.mix_mode
		self.b_mix.setText(f"MIX · {MIX_LABELS.get(self.mix_mode, '?')}" + (f" → {MIX_LABELS.get(want, '?')}" if moving else ""))
		self.b_mix.setStyleSheet(f"color: {theme.WARN};" if moving else "")
		tip = next((t for k, _l, t in MIX_MODES if k == self.mix_mode), "")
		self.b_mix.setToolTip(f"how several levers are put together · now {MIX_LABELS.get(self.mix_mode, '?')}:\n{tip}" + (f"\n\n{MIX_LABELS.get(want, '?')} is planned in TO DO" if moving else "") + "\n\nclick to change it: the change goes through TO DO like a lever move, so exports can be planned between two modes")

	def mix_menu(self, gpos):
		menu = QMenu(self)
		menu.setFont(theme.ui(8))
		menu_title(menu, "SEVERAL LEVERS AT ONCE")
		want = self.mix_wanted()
		for key, label, tip in MIX_MODES:
			a = menu.addAction(label)
			a.setCheckable(True)
			a.setChecked(key == want)
			a.setToolTip(tip + "\na lever alone is the same in every mode")
			a.triggered.connect(lambda _c=False, k=key: self.set_mix(k))
		menu.addSeparator()
		a = menu.addAction("WHAT THE LEVERS SHARE…")
		a.setToolTip("how much the levers overlap, and what is left of each one once the shared part is removed")
		a.setEnabled(bool(self.snap.get("loaded")))
		a.triggered.connect(self.open_mix)
		menu.setToolTipsVisible(True)
		menu.exec(gpos)
		menu.deleteLater()

	def set_mix(self, mode):
		if mode == self.mix_wanted():
			return
		label = f"mix the levers: {MIX_LABELS[mode]}"
		run = lambda s, m=mode: s.set_mix(m)
		it = self.todo_plan.mergeable("mix")
		if it is not None and mode == self.mix_mode:
			self.plan_remove(it["id"])
		elif it is not None:
			it.update(label=label, run=run, params={"mode": mode})
			it.pop("held", None)
			self.plan_changed()
		else:
			self.plan_add("mix", label, run, {"mode": mode})
		self.update_mix()

	def open_mix(self):
		if self.mix_dlg is None:
			self.mix_dlg = MixDialog(self)
			self.mix_dlg.refresh.connect(self.open_mix)
		self.mix_dlg.set_busy("reading the levers…")
		self.mix_dlg.show()
		self.mix_dlg.raise_()
		self.worker.light("mix_report", lambda s: s.mix_report(), "what the levers share")

	def mask_on(self):
		return self.dock.is_shown("workspace") if getattr(self, "dock", None) is not None else self.layer_on

	def layers_wanted(self):
		last = next((i for i in reversed(self.todo_plan.items) if i["kind"] == "layers" and i["state"] in ("pending", "running")), None)
		return (list(last["params"]["off"]), bool(last["params"]["on"])) if last is not None else (list(self.layer_saved), self.layer_on)

	def sync_layer_mask(self):
		if getattr(self, "worker", None) is None or getattr(self, "closing", False):
			return
		on = self.mask_on()
		off, was = self.layers_wanted()
		if on == was:
			return
		if self.snap.get("loaded") and off:
			self.plan_layers(off, on)
			return
		self.layer_on = on
		self.worker.light("prefs", lambda s, v=on: s.set_setting("layer_mask", v))

	def cut_layers(self, off):
		self.layer_cut = sorted(int(l) for l in off)
		if self.snap.get("loaded"):
			self.plan_layers(self.layer_cut, True)
		self.show_layers()

	def plan_layers(self, off, on):
		off = sorted(int(l) for l in off)
		eff = off if on else []
		label = ("cut the levers on " + layer_text(eff)) if eff else "levers on every layer"
		run = lambda s, o=list(off), v=bool(on): s.set_layers(o, v)
		if (off, bool(on)) == self.layers_wanted():
			self.show_layers()
			return None
		it = self.todo_plan.mergeable("layers")
		if it is not None and off == self.layer_saved and bool(on) == self.layer_on:
			self.plan_remove(it["id"])
			self.show_layers()
			return None
		self.drop_auto_measures()
		if it is not None:
			it.update(label=label, run=run, params={"off": off, "on": bool(on)})
			it.pop("held", None)
			self.plan_changed()
		else:
			it = self.plan_add("layers", label, run, {"off": off, "on": bool(on)})
		if self.prefs.get("auto_measure", False) and any(self.strengths.values()) and self.todo_plan.after(it, "measure", ("chat",)) is None:
			self.measure(at=self.todo_plan.past_chats(it), auto=True)
		self.show_layers()
		return it

	def show_layers(self):
		off, on = self.layers_wanted()
		self.ws_chart.set_live(bool(self.snap.get("loaded")))
		self.b_ws_on.setEnabled(bool(self.snap.get("loaded")) and bool(off))
		self.b_ws_inv.setEnabled(bool(self.snap.get("loaded")))
		if self.ws_chart.paint is None:
			self.layer_cut = off
			self.ws_chart.set_off(self.layer_cut, self.layer_applied)
		else:
			self.ws_chart.applied = set(self.layer_applied)
		eff = off if on else []
		moving = eff != self.layer_applied
		lay = self.layout_wanted()
		placing = lay != self.layout_saved
		text = (f"levers cut on {layer_text(eff)}" if eff else ("every layer on" if self.layer_applied else "")) + (" · planned" if moving else "")
		text = " · ".join(t for t in (text, f"→ {LO.text(lay)} planned" if placing else "") if t)
		self.ws_panel.set_info(text, theme.WARN if moving or placing else (theme.ERR if eff else theme.MUTED))

	def layout_wanted(self):
		last = next((i for i in reversed(self.todo_plan.items) if i["kind"] == "layout" and i["state"] in ("pending", "running")), None)
		return dict(last["params"]) if last is not None else dict(self.layout_saved)

	def plan_layout(self, place, weight):
		want = LO.clean({"place": place, "weight": weight})
		if not self.snap.get("loaded") or want == self.layout_wanted():
			self.show_layout()
			return None
		label = f"lever layout: {LO.text(want)}"
		run = lambda s, w=dict(want): s.set_lever_layout(w["place"], w["weight"], self.worker.stop)
		it = self.todo_plan.mergeable("layout")
		if it is not None and want == self.layout_saved:
			self.plan_remove(it["id"])
			self.show_layout()
			return None
		self.drop_auto_measures()
		if it is not None:
			it.update(label=label, run=run, params=dict(want))
			it.pop("held", None)
			self.plan_changed()
		else:
			it = self.plan_add("layout", label, run, dict(want))
		if self.prefs.get("auto_measure", False) and any(self.strengths.values()) and self.todo_plan.after(it, "measure", ("chat",)) is None:
			self.measure(at=self.todo_plan.past_chats(it), auto=True)
		self.show_layout()
		return it

	def show_layout(self):
		want = self.layout_wanted()
		self.place_switch.set_mode(want["place"])
		self.weight_switch.set_mode(want["weight"])
		moving = want != self.layout_saved
		for sw in (self.place_switch, self.weight_switch):
			sw.setToolTip(sw.toolTip().split("\n\nnow ")[0] + (f"\n\nnow {LO.text(self.layout_saved)} · {LO.text(want)} is planned in TO DO" if moving else ""))
		self.show_layers()

	def use_layout_state(self, layout, model=None):
		here = os.path.basename((self.snap.get("info") or {}).get("path", ""))
		want = LO.clean(layout)
		if model and here and model != here:
			return [f"lever layout left as it is (made with {model})"] if want != self.layout_wanted() else []
		if want == self.layout_wanted():
			return []
		self.plan_layout(want["place"], want["weight"])
		return [f"lever layout {LO.text(want)}"]

	def use_layer_state(self, off, model=None):
		off = sorted(int(l) for l in off or ())
		here = os.path.basename((self.snap.get("info") or {}).get("path", ""))
		if model and here and model != here:
			return [f"layers left as they are (made with {model})"] if off else []
		want, on = self.layers_wanted()
		if not off and not self.mask_on():
			return []
		notes = []
		if off and not self.mask_on():
			self.dock.set_shown("workspace", True)
			notes.append("WORKSPACE shown")
		if off == want and on:
			return notes
		self.layer_cut = off
		self.plan_layers(off, True)
		return notes + [f"levers cut on {layer_text(off)}" if off else "levers on every layer"]

	def use_mix_state(self, mix, mult):
		notes = []
		if mix in MIX_LABELS and mix != self.mix_wanted():
			self.set_mix(mix)
			notes.append(f"mixing {MIX_LABELS[mix]}")
		if mult is None:
			return notes
		v = mult_clean({"all": mult})
		if abs(v["all"] - self.mult_bar.values()["all"]) < 1e-6:
			return notes
		self.mult_bar.set_values(v)
		self.set_lever_mult(self.mult_bar.values())
		notes.append(f"strength ×{v['all']:.2f}")
		return notes

	def keep_setting(self, key, value):
		try:
			config.change_settings({key: value})
		except (OSError, ValueError) as exc:
			self.log.add(f"setting '{key}' not saved: settings.json cannot be read or written ({exc})", "error")

	def set_lever_mult(self, values):
		self.keep_setting("lever_mult", dict(values))
		self.worker.light("settings", lambda s, v=dict(values): s.update_settings({"lever_mult": v}, light=True))
		self.levers_info()

	def levers_info(self):
		n_active = sum(1 for t, v in self.strengths.items() if v and not t.endswith(GO.LORA))
		mult = mult_summary(config.load_settings().get("lever_mult"))
		mix = (self.snap.get("guard") or {}).get("mix") or {}
		share = float(mix.get("share") or 1.0)
		text = (f"{n_active} steering" if n_active else "drag to steer") + (f" · {MIX_LABELS.get(mix.get('mode'), '').lower()} ×{share:.2f}" if n_active > 1 and mix.get("mode") in ("capped", "sum_clamped", "dec_clamped") and share < 0.995 else "") + (f" · {mult}" if mult else "")
		self.levers_panel.set_info(text, theme.WARN if mult else (theme.ACCENT if n_active else theme.MUTED))

	def add_lens_folder(self, d):
		def job(s, d=d):
			s.change_settings(lambda st: {"lens_dirs": list(dict.fromkeys(list(st.get("lens_dirs") or []) + [d]))})
			return s.catalog()

		self.reopen_lens = True
		self.log.add(f"lens folder remembered: {d} · reading its lenses…")
		self.worker.light("catalog_refresh", job)

	def show_kept(self, tid, value):
		if tid in self.strengths:
			return
		staged = next((i for i in reversed(self.todo_plan.pending()) if i["kind"] == "levers"), None)
		self.strengths[tid] = float((staged["params"]["strengths"] if staged else {}).get(tid, value))
		if abs(self.strengths[tid] - self.applied.get(tid, 0.0)) > 1e-6:
			self.apply_pending.add(tid)
		self.sync_pending()
		self.refresh_iris()

	def calibrate_all(self, only=None, now=False, values=None):
		gen = config.load_settings()["coherence"]["calibrate"]
		todo = [t["id"] for t in list(self.snap.get("traits") or []) + list(self.snap.get("extra_levers") or []) if t["id"] not in self.inactive and (only is None or t["id"] in only) and (t["id"] not in self.levers or (gen and self.levers[t["id"]].get("gen_mult") is None))]
		if only is not None and not todo:
			return
		if not todo:
			self.recalibrate("*")
			return
		self.calib_pending |= set(todo)
		self.sync_pending()

		def job(s, ids=todo):
			s.calibrate_all(ids, self.worker.stop, values)
			return len(ids)

		names = ", ".join(self.lever_name(t) for t in todo[:4]) + ("…" if len(todo) > 4 else "")
		if now:
			self.plan_add("build", f"build the lever {names}", job, {"ids": todo}, units=len(todo))
			return
		self.plan_add("calibrate", f"calibrate {len(todo)} lever{'s' if len(todo) > 1 else ''}: " + names, job, {"ids": todo}, units=len(todo))

	def extract_again(self, tid):
		self.calib_pending.add(tid)
		self.sync_pending()

		def job(s, t=tid):
			s.extract_again(t, self.worker.stop)
			return 1

		self.plan_add("build", f"extract the lever {self.lever_name(tid)} again", job, {"ids": [tid]}, units=1)

	def uncalib(self, ids):
		self.calib_pending.difference_update(ids)
		self.sync_pending()

	def lever_name(self, tid):
		if tid.endswith(GO.LORA):
			return self.lever_name(GO.base_id(tid)) + " · LoRA"
		return next((t["name"] for t in self.lever_rows() if t["id"] == tid), tid)

	def set_lever_mode(self, mode, save=True):
		self.lever_mode = mode if mode in ("dose", "target") else "dose"
		self.mode_switch.set_mode(self.lever_mode)
		self.lever_table.set_mode(self.lever_mode)
		self.lever_table.targets = dict(self.targets)
		self.b_align.setVisible(self.lever_mode == "target")
		self.update_mode_hint()
		self.refresh_iris()
		self.update_sync()
		if save:
			SFX.play("toggle", self.lever_mode)
			self.prefs["lever_mode"] = self.lever_mode
			self.save_sync_prefs()
			self.log.add("levers: TARGET mode, set the measured value you want and the doses are found for you" if self.lever_mode == "target" else "levers: DOSE mode, each slider sets its lever's strength")

	def update_mode_hint(self):
		if self.lever_mode != "target":
			self.mode_hint.setText("  each slider = how hard its lever pushes")
			self.mode_hint.setToolTip("each slider = how hard its lever pushes\nDOSE mode: each slider sets its lever's strength · switch to TARGET to set the result instead")
			self.mode_hint.setStyleSheet(f"color: {theme.MUTED};")
			return
		n = len(self.targets)
		a = self.align_info or {}
		if self.planned("align"):
			st = a.get("step") or {}
			text, col = "  aligning" + (f" · round {st.get('round', 0) + 1} · largest gap {st['gap']:.2f}" if st.get("gap") is not None else "…"), theme.NEON
		elif not n:
			text, col = "  drag a slider to set the result you want", theme.MUTED
		elif a.get("report"):
			miss = [x for x in a["report"] if not x.get("ok")]
			text, col = (f"  {n} target{'s' if n != 1 else ''} reached" if not miss else f"  {len(a['report']) - len(miss)}/{len(a['report'])} reached · " + ", ".join(x["name"] for x in miss[:2]) + " out of reach"), (theme.OK if not miss else theme.WARN)
		else:
			text, col = f"  {n} target{'s' if n != 1 else ''}", theme.MUTED
		self.mode_hint.setText(text)
		self.mode_hint.setStyleSheet(f"color: {col};")
		rep = "\n".join(f"{x['name']}: target {x['target']:+.2f} · now {x['now']:+.2f} · dose {x['dose']:+.2f}" + ("" if x.get("ok") else (" · dose limit" if x.get("capped") else (" · held back by the coherence guard" if x.get("guarded") else " · out of reach"))) for x in a.get("report") or [])
		self.mode_hint.setToolTip(text.strip() + "\n\nTARGET mode: each slider sets the measured value you want (◆ target, ● measured now)\nthe alignment measures what each lever moves, solves for the doses with the interactions, applies them under the coherence guard, measures again and corrects (up to 4 rounds)" + (f"\n\n{rep}" if rep else ""))

	def set_target(self, tid, value):
		self.remember()
		if value is None:
			self.targets.pop(tid, None)
			SFX.play("click")
		else:
			self.targets[tid] = float(value)
			SFX.play("target", round(float(value) * 20) / 20)
		self.lever_table.targets = dict(self.targets)
		self.run_align()

	def judge_settings(self, coh, top):
		st = config.load_settings()
		values = dict(top)
		if coh:
			values["coherence"] = {**st["coherence"], **coh}
		if values:
			self.worker.light("judge_settings", lambda s, v=values: s.update_settings(v, light=True))

	def judge_now(self):
		names = [self.lever_name(t) for t in (self.snap.get("guard") or {}).get("unjudged") or []]
		label = ("judge the changed levers: " + ", ".join(names[:4]) + ("…" if len(names) > 4 else "")) if names else "judge the levers (the ones changed since the last check, else all)"
		it = self.todo_plan.mergeable("judge")
		if it is not None:
			it["label"] = label
			self.plan_changed()
			return
		self.plan_add("judge", label, lambda s: s.judge_levers(self.worker.stop))

	def update_judge(self):
		g = self.snap.get("guard") or {}
		names = [self.lever_name(t) for t in g.get("unjudged") or []] if self.snap.get("loaded") else []
		self.judge_box.set_unjudged(names)

	def align_verdict(self, p):
		miss = [x for x in p.get("report") or [] if not x.get("ok")]
		if not miss:
			return ""
		out = []
		for x in miss:
			if x.get("capped"):
				why = f"out of reach at the max dose {x['dose']:+.2f}"
			elif x.get("guarded"):
				why = f"held back by the coherence guard ({x['dose']:+.2f} → {x['applied']:+.2f})"
			else:
				why = f"not reached yet at {x['dose']:+.2f}: ALIGN again can get closer"
			out.append(f"{x['name']} {x['now']:+.2f} for {x['target']:+.2f}, {why}")
		return ("nothing to change · " if not p.get("rounds") else "") + " · ".join(out)

	def job_part(self, a, sub):
		j = a.get("job")
		if not j or sub is None:
			return sub
		return min(1.0, (float(j.get("done", 0.0)) + float(j.get("w", 0.0)) * max(0.0, min(1.0, float(sub)))) / max(float(j.get("total", 1.0)), 1e-6))

	def run_align(self, go=False, at=None):
		n = len(self.targets)
		self.align_info = {}
		self.lever_table.aligning = bool(n)
		self.lever_table.update()
		label = (f"align the levers on {n} target{'s' if n != 1 else ''}: " + ", ".join(f"{self.lever_name(k)} {v:+.2f}" for k, v in sorted(self.targets.items())[:3]) if n else "drop the targets")
		run = lambda s, t=dict(self.targets): s.align_targets(t, self.worker.stop)
		it = self.todo_plan.mergeable("align") if at is None else None
		if it is not None:
			it.update(label=label, run=run, params={"targets": dict(self.targets)})
			it.pop("held", None)
			if go and not (self.todo_plan.auto or self.todo_plan.going):
				self.todo_plan.until = it["id"]
			self.plan_changed()
		else:
			it = self.plan_add("align", label, run, {"targets": dict(self.targets)}, units=max(1, n), go=go, at=at, on_drop=self.align_dropped)
		self.supersede_for(it, ("align", "levers", "measure"))
		self.update_mode_hint()

	def supersede_for(self, it, names):
		cur = self.todo_plan.running()
		if cur is None or cur["kind"] not in names or self.todo_plan.next_item() is not it:
			return
		sup = self.worker.supersede(names)
		if sup:
			self.superseded.add(sup)

	def align_dropped(self):
		if not any(i["kind"] == "align" for i in self.todo_plan.pending()) and not ((self.todo_plan.running() or {}).get("kind") == "align"):
			self.lever_table.aligning = False
			self.lever_table.update()
			self.update_mode_hint()

	def remap(self):
		self.plan_add("map", "re-map the workspace band", lambda s: s.analyze_workspace(self.worker.stop))

	def profile_clicked(self):
		steered = any(self.strengths.values())
		if steered and QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
			self.run_profile(full=True)
		elif steered:
			self.measure()
		else:
			self.run_profile(full=True)

	def profile_menu(self, gpos):
		steered = any(self.strengths.values())
		menu = QMenu(self)
		menu.setFont(theme.ui(8))
		menu.setToolTipsVisible(True)
		menu_title(menu, "PROFILE")
		quick = menu.addAction("QUICK MEASURE OF THE STEERED MODEL")
		quick.setToolTip("6 prompts with the levers as applied (informative: a chat sent meanwhile goes first)")
		quick.setEnabled(steered)
		quick.triggered.connect(lambda: self.measure())
		full = menu.addAction("FULL PROFILE OF THE STEERED MODEL")
		full.setToolTip("every prompt of the battery with the levers as applied")
		full.setEnabled(steered)
		full.triggered.connect(lambda: self.run_profile(full=True))
		base = menu.addAction("BASELINE AGAIN (LEVERS OFF)")
		base.setToolTip("the full profile of the bare model, the reference the levers are measured against")
		base.triggered.connect(self.reprofile)
		menu.exec(gpos)

	def run_profile(self, full=True):
		self.plan_add("profile", "full personality profile" if full else "quick personality profile", lambda s: s.profile("current" if any(s.strengths.values()) else "baseline", quick=not full and any(s.strengths.values()), stop=self.worker.stop))

	def reprofile(self):
		self.plan_add("profile", "profile the model again (baseline, levers off)", lambda s: s.profile("baseline", quick=False, stop=self.worker.stop))
		if any(self.applied.values()):
			self.measure()

	def measure(self, at=None, auto=False):
		return self.plan_add("measure", "measure the steered model (quick, informative)", lambda s: s.profile("current", quick=True, stop=self.worker.stop) if any(s.strengths.values()) else None, {"auto": True} if auto else None, at=at)

	def drop_auto_measures(self):
		plan = self.todo_plan
		for i in [i for i in plan.pending() if i["kind"] == "measure" and i["params"].get("auto")]:
			plan.remove(i["id"])
		cur = plan.running()
		if cur is None or cur["kind"] != "measure" or not cur["params"].get("auto"):
			return
		sup = self.worker.supersede(("measure",))
		if sup:
			self.superseded.add(sup)

	def sync_pending(self):
		self.lever_table.pending = self.apply_pending | self.calib_pending
		self.lever_table.update()
		self.update_sync()

	def submit_levers(self, strengths, go=False, at=None):
		skip = sorted(t for t, v in strengths.items() if v and GO.is_goal(t) and GO.base_id(t) not in self.levers and GO.base_id(t) not in self.lever_table.planned)
		if skip:
			strengths = {t: (0.0 if t in skip else v) for t, v in strengths.items()}
			self.log.add("not placed on this model: " + ", ".join(dict.fromkeys(self.lever_name(GO.base_id(t)) for t in skip)) + " · TRAIN or ALIGN it in GOALS first (kept at 0 here)", "warn")
		changed = {t: float(v) for t, v in strengths.items() if abs(self.strengths.get(t, self.place_default(t)) - float(v)) > 1e-6}
		for t, v in changed.items():
			self.lever_table.values[t] = v
		if not changed:
			self.lever_table.update()
			return False
		self.strengths.update(changed)
		self.apply_pending = {t for t in set(self.strengths) | set(self.applied) if abs(self.strengths.get(t, 0.0) - self.applied.get(t, 0.0)) > 1e-6}
		self.sync_pending()
		return self.plan_levers(go, at)

	def plan_levers(self, go=False, at=None):
		snap = {t: float(v) for t, v in self.strengths.items()}
		todo = sorted(self.apply_pending, key=lambda t: self.lever_name(t))
		label = "apply levers: " + ", ".join(f"{self.lever_name(t)} {snap.get(t, 0.0):+.2f}" for t in todo[:4]) + ("…" if len(todo) > 4 else "") if todo else "apply the lever settings"
		run = lambda s, st=dict(snap): s.set_strengths(st, self.worker.stop)
		self.drop_auto_measures()
		it = self.todo_plan.mergeable("levers") if at is None else None
		if it is not None:
			it.update(label=label, run=run, params={"strengths": snap})
			it.pop("held", None)
		else:
			it = self.todo_plan.add("levers", label, run, {"strengths": snap}, model=self.model_path(), at=at)
		delay = 0.0 if go else self.apply_delay()
		it["hold_until"] = time.monotonic() + delay if delay > 0 else 0.0
		if go and not (self.todo_plan.auto or self.todo_plan.going):
			self.todo_plan.until = it["id"]
		if self.prefs.get("auto_measure", False) and any(snap.values()) and self.todo_plan.after(it, "measure", ("chat",)) is None:
			self.measure(at=self.todo_plan.past_chats(it), auto=True)
		self.supersede_for(it, ("levers", "measure"))
		self.plan_changed()
		return it

	def open_active(self):
		dlg = ActiveLeversDialog(self.lever_rows(everything=True, all_goals=True), self.inactive, self.strengths, self)
		if not dlg.exec():
			return
		self.set_active(dlg.inactive())

	def set_active(self, off, go=False):
		if set(off) == self.inactive:
			return
		if not self.snap.get("loaded") and not self.planned("load"):
			self.worker.light("active", lambda s, o=list(off): s.set_active(o), f"set the active levers ({len(off)} inactive)")
			return
		self.plan_add("active", f"set the active levers ({len(off)} inactive)", lambda s, o=list(off): s.set_active(o), {"inactive": sorted(off)}, go=go)

	def open_presets(self):
		if self.presets_dlg is None:
			self.presets_dlg = PresetsDialog(self.lever_name, self)
			self.presets_dlg.save_requested.connect(self.save_preset)
			self.presets_dlg.use_requested.connect(self.load_preset)
		self.presets_dlg.reload()
		self.presets_dlg.set_model(os.path.basename((self.snap.get("info") or {}).get("path", "")))
		self.presets_dlg.show()
		self.presets_dlg.raise_()
		self.presets_dlg.activateWindow()

	def save_preset(self, name):
		self.worker.light("preset_save", lambda s, n=name, st=dict(self.strengths), sp=self.chat.system.text(), tg=dict(self.targets) if self.lever_mode == "target" else {}, m=self.lever_mode: s.save_preset(n, st, sp, tg, m), f"save the preset {name}")

	def load_preset(self, data, apply):
		self.plan_add("preset_load", f"{'apply' if apply else 'plan'} the preset {data.get('name', '')}".strip(), lambda s, d=dict(data), a=bool(apply): dict(s.prepare_preset(d), apply=a))

	def use_preset(self, res):
		self.remember()
		want = {t: 0.0 for t in set(self.strengths) | set(self.applied)}
		want.update(res.get("strengths") or {})
		go = bool(res.get("apply"))
		off = res.get("inactive")
		if off is not None:
			off = set(off)
			want = {t: (0.0 if GO.base_id(t) in off else v) for t, v in want.items()}
			if off != self.inactive:
				self.set_active(sorted(off), go=go)
		notes = ([f"levers recreated: {', '.join(res['added'])}"] if res.get("added") else []) + ([f"goals added: {', '.join(res['goals_added'])}"] if res.get("goals_added") else []) + ([f"goals kept as you have them (the preset's version differs): {', '.join(res['goals_kept'])}"] if res.get("goals_kept") else []) + ([f"unknown levers skipped: {', '.join(res['missing'])}"] if res.get("missing") else [])
		before = (self.lever_mode, dict(self.targets))
		mode = res.get("mode")
		if res.get("targets") is not None and mode != "dose":
			self.targets = dict(res.get("targets") or {})
			self.lever_table.targets = dict(self.targets)
		if mode and mode != self.lever_mode:
			self.set_lever_mode(mode)
		moved = self.targets != before[1]
		if res.get("system", "") != self.chat.system.text() or res.get("system", "") != self.applied_system:
			self.chat.system.setText(res.get("system", ""))
			self.set_system(res.get("system", ""), go=go)
		notes += self.use_mix_state(res.get("mix"), res.get("mult"))
		changed = self.submit_levers(want, go=go)
		if self.lever_mode == "target" and (moved or (self.targets and (changed or self.lever_mode != before[0]))):
			self.run_align(go=go)
		running = go or self.todo_plan.auto or self.todo_plan.going
		self.log.add(f"preset '{res.get('name')}' " + ("applied" if running else "planned in TO DO: adjust the sliders if you want, then APPLY") + ("" if changed or moved else " (the levers already matched)") + ("" if not notes else " · " + " · ".join(notes)), "warn" if res.get("missing") or res.get("goals_kept") else "ok")

	def reconcile_levers(self):
		p = self.todo_plan
		planned = [i for i in p.items if i["state"] in ("pending", "running") and i["kind"] == "levers"]
		want = dict(planned[-1]["params"]["strengths"]) if planned else {}
		keys = set(self.strengths) | set(self.applied) | set(want)
		reverted = sorted(t for t in keys if abs(self.strengths.get(t, 0.0) - want.get(t, self.applied.get(t, 0.0))) > 1e-6)
		for t in reverted:
			self.strengths[t] = want.get(t, self.applied.get(t, 0.0))
		if reverted and not planned:
			self.log.add("lever change not applied (stopped, removed or failed): " + ", ".join(self.lever_name(t) for t in reverted), "warn")
		self.apply_pending = {t for t in set(self.strengths) | set(self.applied) if abs(self.strengths.get(t, 0.0) - self.applied.get(t, 0.0)) > 1e-6}
		self.sync_pending()
		self.refresh_iris()

	def goal_as_lever(self, gid):
		name = next((g.get("name") for g in self.goal_defs if g.get("id") == gid), gid)
		self.worker.light("goal_as_lever", lambda s, g=gid: s.goal_lever_def(g), f"make a lever from the goal {name}")

	def set_lever(self, tid, value):
		SFX.play("lever", round(float(value) * 20) / 20)
		self.remember()
		self.submit_levers({tid: value})

	def lever_snapshot(self):
		return {"strengths": {k: round(float(v), 4) for k, v in self.strengths.items() if abs(float(v)) > 1e-9}, "targets": {k: round(float(v), 4) for k, v in self.targets.items()}}

	def lever_summary(self, st):
		parts = [f"{self.lever_name(k)} {v:+.2f}" for k, v in sorted(st["strengths"].items(), key=lambda kv: self.lever_name(kv[0]))]
		text = ", ".join(parts[:6]) + (f" and {len(parts) - 6} more" if len(parts) > 6 else "") if parts else "every lever at 0"
		if st["targets"]:
			text += " · targets: " + ", ".join(f"{self.lever_name(k)} {v:+.2f}" for k, v in sorted(st["targets"].items(), key=lambda kv: self.lever_name(kv[0])))
		return text

	def remember(self):
		now = self.lever_snapshot()
		if self.undo_stack and self.undo_stack[-1] == now:
			return
		self.undo_stack.append(now)
		del self.undo_stack[:-UNDO_MAX]
		self.redo_stack = []
		self.update_undo()

	def undo(self):
		self.step_lever(self.undo_stack, self.redo_stack)

	def redo(self):
		self.step_lever(self.redo_stack, self.undo_stack)

	def step_lever(self, take, put):
		now = self.lever_snapshot()
		while take and take[-1] == now:
			take.pop()
		if not take:
			self.update_undo()
			return
		st = take.pop()
		put.append(now)
		if st["targets"] != now["targets"]:
			self.targets = dict(st["targets"])
			self.lever_table.targets = dict(self.targets)
			self.run_align()
		self.submit_levers({k: st["strengths"].get(k, 0.0) for k in set(self.strengths) | set(self.applied) | set(st["strengths"])})
		SFX.play("click")
		self.update_undo()

	def update_undo(self):
		self.b_undo.setEnabled(bool(self.undo_stack))
		self.b_redo.setEnabled(bool(self.redo_stack))
		self.b_undo.setToolTip("undo the last lever change (Ctrl+Z)" + (f"\nback to: {self.lever_summary(self.undo_stack[-1])}" if self.undo_stack else "\nnothing to undo yet"))
		self.b_redo.setToolTip("redo (Ctrl+Y or Ctrl+Shift+Z)" + (f"\nforward to: {self.lever_summary(self.redo_stack[-1])}" if self.redo_stack else "\nnothing to redo"))

	def zero_levers(self):
		self.remember()
		if self.targets:
			self.targets = {}
			self.lever_table.targets = {}
			self.run_align()
		self.submit_levers({t: 0.0 for t in set(self.strengths) | set(self.applied)})
		if abs(self.mult_bar.values()["all"] - 1.0) > 1e-6:
			self.mult_bar.set_values({"all": 1.0})
			self.set_lever_mult(self.mult_bar.values())

	def trait_dialog(self, t=None, mode="new"):
		from engine.mtmd import pick_mmproj
		loaded = bool(self.snap.get("loaded"))
		mm = pick_mmproj(self.model_path(), config.load_settings().get("mmproj")) if loaded else ""
		why = "" if mm else ("load a model first: its mmproj*.gguf (next to it) lets it see images" if not loaded else "this model has no mmproj*.gguf next to it: it cannot see images")
		from persona.imagewords import PROMPT
		dlg = TraitDialog(self, t, mode, {"mmproj": os.path.basename(mm) if mm else "", "why": why, "prompt": PROMPT, "link": bool(self.ui.get("image_link", False))}, self.ui.get("trait_win"))
		self.trait_dlg = dlg
		try:
			done = dlg.exec()
			g = dlg.normalGeometry() if dlg.isMaximized() else dlg.geometry()
			if self.ui.get("trait_win") != [g.width(), g.height()]:
				self.ui["trait_win"] = [g.width(), g.height()]
				self.save_ui()
			if not done:
				return None
			if dlg.kind() in ("images", "both") and bool(self.ui.get("image_link", False)) != dlg.img_link.isChecked():
				self.ui["image_link"] = dlg.img_link.isChecked()
				self.save_ui()
			return dlg
		finally:
			self.trait_dlg = None

	def add_trait(self):
		dlg = self.trait_dialog()
		if dlg:
			v = dlg.data()
			from persona.traits import builtin_definitions, make_trait
			row = make_trait(v["name"], v["seeds_plus"], v["seeds_minus"], v["plus"], v["minus"], taken={d["id"] for d in builtin_definitions()})
			tid = row["id"]
			self.fresh[tid] = dict(row, custom=True, lever_only=True, fresh=True, lexicon={}, images_plus=v.get("images_plus") or [], images_minus=v.get("images_minus") or [], image_mix=v.get("image_mix"), image_pairs=v.get("image_pairs"))
			it = self.plan_add("add_trait", f"create the lever {v['name']}", lambda s, v=v: s.add_trait(v["name"], v["seeds_plus"], v["seeds_minus"], v["plus"], v["minus"], v["desc_plus"], v["desc_minus"], v.get("images_plus"), v.get("images_minus"), v.get("poles_plus"), v.get("poles_minus"), v.get("image_prompt"), v.get("image_link", False), v.get("image_mix"), v.get("image_pairs")), {"build": True, "tid": tid})
			if self.snap.get("loaded") and tid not in self.inactive:
				self.plan_add("build", f"build the lever {v['name']}", lambda s, i=tid: (s.calibrate_all([i], self.worker.stop), 1)[1], {"ids": [tid]}, at=self.todo_plan.index(it) + 1)

	def trait_row(self, tid):
		return next((t for t in list(self.snap.get("traits") or []) + list(self.snap.get("extra_levers") or []) if t["id"] == tid), None)

	def edit_trait(self, tid):
		t = self.trait_row(tid)
		if t is None:
			return
		dlg = self.trait_dialog(t, "edit")
		if dlg:
			self.plan_add("trait_edit", f"save the lever {t['name']}", lambda s, i=tid, v=dlg.data(): s.update_trait(i, v), {"build": True})

	def duplicate_trait(self, tid):
		t = self.trait_row(tid)
		if t is None:
			return
		dlg = self.trait_dialog(t, "duplicate")
		if dlg:
			self.plan_add("trait_edit", f"duplicate the lever {t['name']}", lambda s, i=tid, v=dlg.data(): s.duplicate_trait(i, v), {"build": True})

	def delete_trait(self, tid):
		t = self.trait_row(tid)
		if t is None:
			return
		if t.get("custom"):
			box = QMessageBox(QMessageBox.Icon.Question, "Delete lever", f"Delete the custom lever '{t['name']}'?\n\nIts definition is removed from your custom levers (custom_traits.json) and its calibration is dropped." + ("\nThe goal it was made from stays in GOALS (ADD AS A LEVER makes it again)." if t.get("from_goal") else ""), QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, self)
		else:
			box = QMessageBox(QMessageBox.Icon.Question, "Remove lever", f"Remove the default lever '{t['name']}'?\n\nIt leaves the LEVERS list and its calibration is dropped. Right-click any lever → RESTORE A REMOVED LEVER brings it back.\nThe model is profiled again afterwards (the set of levers changed).", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, self)
		box.setStyleSheet(theme.STYLE)
		box.setDefaultButton(QMessageBox.StandardButton.Cancel)
		if box.exec() == QMessageBox.StandardButton.Yes:
			self.plan_add("trait_edit", f"delete the lever {t['name']}", lambda s, i=tid: s.delete_trait(i))

	def restore_trait(self, tid):
		name = next((h["name"] for h in self.snap.get("hidden") or [] if h["id"] == tid), None) or self.lever_name(tid)
		self.plan_add("trait_edit", f"restore the lever {name}", lambda s, i=tid: s.restore_trait(i))

	def recalibrate(self, tid):
		ids = None if tid == "*" else [tid]
		todo = [t for t in (ids or list(self.levers)) if (self.levers.get(t) or {}).get("kind") != "optimized"]
		self.calib_pending |= set(todo)
		self.sync_pending()

		def job(s, ids=ids):
			s.recalibrate_levers(ids, self.worker.stop)
			return len(todo)

		self.plan_add("recalibrate", "recalibrate every lever" if ids is None else f"recalibrate {self.lever_name(tid)}", job, {"ids": todo}, units=max(1, len(todo)))

	def load_opts(self, path, st=None):
		st = st if st is not None else config.load_settings()
		return {**(st.get("load") or {}), **((st.get("load_models") or {}).get(os.path.basename(path)) or {})}

	def save_load_options(self, path, opts, per):
		self.log.add(f"load options for {'this model' if per else 'every model'}: split {opts['split_mode']} · main CUDA{opts['main_gpu']} · flash {opts['flash_attn']} · KV {opts['kv_type']}" + (" · applies at the next load" if self.snap.get("loaded") and (self.snap.get("info") or {}).get("path") == path else ""))
		self.worker.light("load_options", lambda s, p=path, o=dict(opts), per=per: (s.set_load_options(p, o, per), "load_options")[1])

	def chat_config(self, cfg):
		if not cfg:
			return None
		self.reply_n += 1
		return {**cfg, "n": self.reply_n, "summary": self.config_text(cfg, f"REPLY {self.reply_n} · CONFIGURATION")}

	def config_text(self, cfg, title):
		g = cfg.get("guard") or {}
		scale = float(g.get("scale", 1.0) or 1.0)
		factors = g.get("factors") or {}
		free = set(g.get("free") or [])
		kinds = cfg.get("kinds") or {}
		rows = [title, f"model: {cfg.get('model') or '?'}"]
		levers = []
		for t, v in sorted((cfg.get("strengths") or {}).items(), key=lambda kv: self.lever_name(kv[0])):
			eff = v * (1.0 if t in free else scale) * float(factors.get(t, 1.0))
			kind = kinds.get(t) or {}
			extra = " (trained " + ({"lora": "LoRA", "both": "vector + LoRA"}.get(kind.get("carrier"), "vector")) + ")" if kind.get("kind") == "optimized" else ""
			levers.append(f"  {self.lever_name(t)} {v:+.2f}" + (f" → applied {eff:+.2f}" if abs(eff - v) > 1e-3 else "") + extra + (" · outside the guard" if t in free else ""))
		rows += ["levers:"] + levers if levers else ["levers: none (bare model)"]
		if cfg.get("mix") or cfg.get("mult") is not None:
			rows.append(f"mixing: {MIX_LABELS.get(cfg.get('mix'), '?')} · strength ×{float(cfg.get('mult', 1.0)):.2f}")
		if cfg.get("layers_off"):
			rows.append(f"levers cut on {layer_text(cfg['layers_off'])} (WORKSPACE)")
		rows.append(f"lever layout: {LO.text(cfg.get('layout'))}")
		if levers:
			coh = g.get("coherence")
			rows.append("coherence guard: " + (f"×{scale:.2f}" if scale < 0.999 else "no scaling") + (f" · coherence {coh:.0%} ({g.get('by', '?')})" if coh is not None else f" · KL {g.get('kl', 0):.2f}"))
		sysp = cfg.get("system") or ""
		rows.append("system prompt: " + (f"«{sysp if len(sysp) <= 160 else sysp[:159] + '…'}»" if sysp else "none"))
		if cfg.get("targets"):
			rows.append("targets: " + ", ".join(f"{self.lever_name(t)} {v:+.2f}" for t, v in sorted(cfg["targets"].items())))
		sm = cfg.get("sampling") or {}
		rows.append("sampling: " + " · ".join(f"{k} {sm[k]}" for k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "max_tokens") if k in sm) + f" · seed {cfg.get('seed')}")
		return "\n".join(rows)

	def open_history(self):
		if self.history_dlg is None:
			self.history_dlg = HistoryDialog(self.config_text, self)
			self.history_dlg.restore.connect(self.restore_config)
		self.history_dlg.set_model((self.snap.get("info") or {}).get("path") and os.path.basename(self.snap["info"]["path"]) or "")
		self.history_dlg.reload()
		self.history_dlg.show()
		self.history_dlg.raise_()
		self.history_dlg.activateWindow()

	def restore_config(self, cfg):
		known = {t["id"] for t in self.lever_rows()}
		saved = {t: float(v) for t, v in (cfg.get("strengths") or {}).items()}
		missing = [t for t in saved if t not in known]
		want = {t: 0.0 for t in set(self.strengths) | set(self.applied)}
		want.update({t: v for t, v in saved.items() if t in known})
		sysp = cfg.get("system") or ""
		if sysp != self.system_intent():
			self.chat.system.setText(sysp)
			self.set_system(sysp)
		notes = self.use_mix_state(cfg.get("mix"), cfg.get("mult"))
		notes += self.use_layer_state(cfg.get("layers_off"), cfg.get("model"))
		notes += self.use_layout_state(cfg.get("layout"), cfg.get("model"))
		changed = self.submit_levers(want)
		self.log.add(f"configuration of reply {cfg.get('n', '?')} " + ("restored" if self.todo_plan.auto or self.todo_plan.going else "planned in TO DO (APPLY to use it)") + ("" if changed else " (the levers already matched)") + "".join(f" · {n}" for n in notes) + (f" · these levers no longer exist: {', '.join(missing)}" if missing else ""), "warn" if missing else "ok")
		self.chat.add_note(f"configuration of reply {cfg.get('n', '?')} restored")

	def system_intent(self):
		planned = [i for i in self.todo_plan.items if i["state"] in ("pending", "running") and i["kind"] == "system"]
		return planned[-1]["params"]["text"] if planned else self.applied_system

	def set_system(self, text, go=False, at=None):
		short = " ".join(text.split())
		label = "system prompt: " + (f"«{short if len(short) <= 40 else short[:39] + '…'}»" if short else "none")
		run = lambda s, t=text: setattr(s, "system_prompt", t)
		it = self.todo_plan.mergeable("system") if at is None else None
		if it is not None:
			it.update(label=label, run=run, params={"text": text})
			it.pop("held", None)
			if go and not (self.todo_plan.auto or self.todo_plan.going):
				self.todo_plan.until = it["id"]
			self.plan_changed()
			return it
		return self.plan_add("system", label, run, {"text": text}, go=go, at=at, on_drop=lambda: self.chat.system.setText(self.system_intent()))

	def system_edited(self, text):
		if text != self.system_intent():
			self.set_system(text)

	def live_wanted(self):
		lens = self.dock.is_shown("lens") or self.dock.is_shown("grid")
		tokens = self.dock.is_shown("tokens")
		parts = {"lens": lens, "band": tokens and self.tokens.mode == "live", "watch": self.followed is not None and (tokens or self.dock.is_shown("card")), "space": self.dock.is_shown("space")}
		return parts if any(parts.values()) else False

	def nothing_waits(self):
		return not any(not i["info"] for i in self.todo_plan.pending())

	def send_chat(self, text, now=None):
		now = self.nothing_waits() if now is None else now
		short = " ".join(text.split())
		label = "reply: " + (short if len(short) <= 48 else short[:47] + "…")
		it = self.plan_add("chat", label, lambda s, t=text: s.chat(t, stop=self.worker.stop, live=self.live_wanted(), pick=self.grid_box.pick()), {"text": text}, at=self.todo_plan.chat_slot(), go=now, on_drop=lambda: self.chat.add_note("not sent: removed from TO DO"))
		self.preempt_info(it)
		if not now and not (self.todo_plan.auto or self.todo_plan.going):
			self.chat.add_note("waits in TO DO after what is planned before it (APPLY runs it): " + label)

	def retry_chat(self, now=None):
		planned = any(i["kind"] == "chat" and i["params"].get("text") and i["state"] in ("pending", "running") for i in self.todo_plan.items)
		if not planned and not ((self.snap.get("loaded") or self.previewed) and any(m[0] == "user" for m in self.chat.msgs)):
			self.chat.add_note("nothing to retry yet: send a message first")
			return
		now = self.nothing_waits() if now is None else now
		label = "another try of the last reply"
		it = self.plan_add("chat", label, lambda s: s.retry(stop=self.worker.stop, live=self.live_wanted(), pick=self.grid_box.pick()), {"text": None}, at=self.todo_plan.chat_slot(), go=now)
		self.preempt_info(it)

	def rewind_chat(self):
		cur = self.todo_plan.running()
		if cur is not None and cur["kind"] == "chat":
			self.log.add("a reply is being written: REWIND once it is done (or STOP it first)", "warn")
			return
		if self.chat.take_back():
			self.plan_add("rewind_chat", "take back the last message", lambda s: s.rewind_chat())

	def preempt_info(self, it):
		cur = self.todo_plan.running()
		if cur is None or not cur["info"] or self.todo_plan.next_item() is not it:
			return
		self.requeue[cur["id"]] = it["id"]
		self.worker.interrupt()

	def export(self):
		waits = bool(self.apply_pending) or bool(self.lever_table.planned)
		use = dict(self.strengths) if waits else self.applied
		for b, carrier in self.lever_table.planned.items():
			if b not in self.levers:
				for k in (b, GO.lora_key(b)) if carrier == "both" else (b,):
					use.setdefault(k, 1.0)
		if not any(use.values()):
			self.log.add("move at least one lever before exporting", "warn")
			return
		from hypno.export import bakeable, export, model_tag
		from hypno.lorakeys import arch_ok

		g = self.snap.get("guard") or {}
		scale = float(g.get("scale", 1.0) or 1.0)
		factors = g.get("factors") or {}
		free = set(g.get("free") or [])
		names = {t["id"]: t["name"] for t in self.lever_rows()}
		rows = [{"name": names.get(t, t) if not t.endswith(GO.LORA) else names.get(GO.base_id(t), t) + " · LoRA", "setting": v, "applied": v * (1.0 if t in free else scale) * float(factors.get(t, 1.0)), "optimized": (self.levers.get(GO.base_id(t)) or {}).get("kind") == "optimized" or GO.base_id(t) in self.lever_table.planned} for t, v in use.items() if v]
		info = self.snap.get("info") or {}
		arch = info.get("arch", "")
		dlg = ExportDialog(rows, model_tag(info), bakeable(arch), "_".join(r["name"].lower().replace(" ", "-") for r in rows[:3]), self, arch_ok(arch, info.get("n_expert", 0)))
		if not dlg.exec():
			return
		name, dose, kind, style, prefix, split = dlg.values()
		self.plan_add("export", f"export {name or 'the levers'}" + (" as a LoRA" if kind == "lora" else "") + (", one file per lever" if split else "") + f" · mix {MIX_LABELS.get(self.mix_wanted(), '?')}", lambda s, n=name, d=dose, k=kind, st=style, px=prefix, sp=split: export(s, n, d, k, on_progress=lambda v: s.emit("progress", {"task": "export", "value": v}), style=st, prefix=px, split=sp, tag=True))

	def lmstudio_note(self, res):
		if res.get("lmstudio"):
			self.log.add("LM Studio override written to lmstudio_override.txt in the export folder: copy its ```json block, then use the llama.cpp override import button when loading the model in LM Studio · folder or files moved or renamed later: run lmstudio_refresh.bat in that folder, it rewrites the paths", "ok")

	def open_exports(self):
		try:
			os.makedirs(config.EXPORTS_DIR, exist_ok=True)
		except OSError as exc:
			self.log.add(f"exports folder unavailable: {exc}", "error")
			return
		QDesktopServices.openUrl(QUrl.fromLocalFile(config.EXPORTS_DIR))

	def wake_goal(self, gid):
		lid = GO.lever_id({"id": gid})
		if lid in self.inactive:
			self.set_active(sorted(self.inactive - {lid}))

	def align_goal(self, v):
		self.wake_goal(v["id"])
		self.plan_add("goal_align", f"align on the goal {v.get('name') or v['id']}", lambda s, g=v["id"]: s.align_goal(g, self.worker.stop), {"goal": v["id"]})

	def optimize_goal(self, v):
		opts = dict(v.get("options") or {})
		self.wake_goal(v["id"])
		self.keep_setting("optimize", opts)
		self.plan_add("goal_optimize", f"TRAIN the goal {v.get('name') or v['id']}", lambda s, g=v["id"], o=opts: s.optimize_goal(g, o, self.worker.stop), {"goal": v["id"], "carrier": opts.get("carrier") or "vector"}, units=max(0.1, int(opts.get("steps") or 100) / 100))

	def goal_sources(self):
		path = (self.snap.get("info") or {}).get("path") if self.snap.get("loaded") else ""
		m = next((x for x in self.catalog if path and x.get("path") == path), None)
		return relatives(m, self.catalog) if m else []

	def find_reuse(self, v):
		self.worker.light("goal_offers", lambda s, g=v["id"]: s.goal_offers(g), "looking for trainings of this goal on other models")

	def offer_reuse(self, res):
		if self.goals_dlg is not None and self.goals_dlg.isVisible():
			self.goals_dlg.show_offers(res)

	def reuse_goal(self, gid, name, offer):
		self.wake_goal(gid)
		self.plan_add("goal_reuse", f"reuse the training of {offer['model']} for the goal {name}", lambda s, g=gid, f=offer["folder"]: s.reuse_goal(g, f, self.worker.stop), {"goal": gid, "carrier": offer.get("carrier") or "vector"})

	def save_goal(self, v):
		self.worker.light("goal_save", lambda s, v=dict(v): s.store_goal(v), f"save the goal {v.get('name') or ''}".strip())

	def delete_goal(self, gid):
		self.worker.light("goal_delete", lambda s, g=gid: s.forget_goal(g))

	def on_light(self, p):
		name, res = p.get("name"), p.get("result")
		if p.get("error"):
			self.log.add(f"{name}: {p['error']}", "error", trace=p.get("trace") or "")
			return
		if name == "goal_offers":
			self.offer_reuse(res)
			return
		if name in ("catalog", "catalog_refresh") and isinstance(res, dict):
			self.use_catalog(res, name == "catalog")
			if getattr(self, "reopen_lens", False):
				self.reopen_lens = False
				QTimer.singleShot(0, self.open_lens_picker)
		elif name == "defs" and isinstance(res, dict):
			if not res.get("loaded") and not self.snap.get("loaded"):
				self.use_unloaded(res)
				self.refresh_iris()
		elif name == "plan" and isinstance(res, dict):
			self.drawer.set_plan(res, self.plan_gpus())
		elif name == "preset_save" and isinstance(res, dict):
			if self.presets_dlg is not None:
				self.presets_dlg.reload(res.get("path", ""))
		elif name == "judge_settings" and isinstance(res, dict):
			self.lever_table.set_range(config.load_settings().get("dose_max") or 1.5)
			if res.get("stale"):
				self.plan_add("apply_settings", "unload the previous judge", lambda s: s.apply_settings())
		elif name == "token_rows" and isinstance(res, dict):
			self.tokens.set_rows(res)
		elif name == "token_follow":
			self.on_token_info(res)
		elif name == "token_peek":
			self.tokens.set_peek(res)
		elif name == "space_cloud":
			self.space.set_cloud(res)
		elif name == "space_near":
			self.space.add_near(res)
		elif name == "space_model":
			self.space.set_model(res)
		elif name == "mix_report" and isinstance(res, dict):
			if self.mix_dlg is not None:
				self.mix_dlg.set_report(res)
		elif name == "settings" and isinstance(res, dict):
			self.mix_mode = config.load_settings().get("lever_mix") or "decoupled"
			self.update_mix()
			self.judge_box.load(config.load_settings())
			self.mult_bar.set_values(config.load_settings().get("lever_mult"))
			self.levers_info()
			self.lever_table.set_range(config.load_settings().get("dose_max") or 1.5)
			if res.get("rescan") or res.get("relens"):
				self.worker.light("catalog", lambda s, r=bool(res.get("relens")): s.catalog(refresh_lenses=r))
			if (res.get("coherence") and self.snap.get("loaded") and any(self.applied.values())) or res.get("stale"):
				self.plan_add("apply_settings", "apply the new settings to the levers (judge, coherence guard)" if self.snap.get("loaded") else "unload the previous judge", lambda s: s.apply_settings())
			self.request_plan()
		elif name == "load_options":
			self.request_plan()
		elif name == "goal_as_lever" and isinstance(res, dict):
			self.snap["extra_levers"] = res["extra_levers"]
			self.refresh_iris()
			if res.get("move"):
				self.plan_add("goal_as_lever", f"move the persona direction of the goal {res.get('name')} to its new lever", lambda s, g=res["goal"]: s.goal_lever_move(g))
		elif name in ("goal_save", "goal_delete") and isinstance(res, dict) and res.get("drop"):
			self.plan_add("drop", "drop the outdated lever of the goal " + (res.get("name") or ""), lambda s, t=res["drop"]: s.drop_lever(t))

	def use_catalog(self, res, initial=True):
		self.catalog = res["models"]
		self.judge_box.set_models(self.catalog, config.load_settings()["coherence"].get("judge", ""))
		self.drawer.roots = list(config.load_settings().get("model_dirs") or [])
		self.llama_dir = res.get("llama_dir") or ""
		self.margin = int(res.get("margin") or 900)
		self.set_lens_index(res.get("lenses"))
		n_lens = sum(1 for v in self.lens_best.values() if v)
		self.log.add(f"{len([m for m in self.catalog if not m.get('error')])} models found" + (f" ({sum(1 for m in self.catalog if m.get('format') == 'safetensors')} safetensors)" if any(m.get("format") == "safetensors" for m in self.catalog) else "") + f" · {len(self.lens_index)} lenses indexed · {n_lens} models with a matching lens")
		last = (self.args.load or (config.load_settings().get("last_model") or "")) if initial else ""
		if last:
			self.drawer.select_path(last)
		if initial and self.args.load and not self.script:
			self.start_script()
		else:
			self.prefetch_plans()

	def set_goal_compare(self, on):
		self.keep_setting("goal_compare", bool(on))
		self.worker.light("prefs", lambda s, on=bool(on): s.set_setting("goal_compare", on))

	def set_goal_read(self, opts):
		self.keep_setting("goal_read", dict(opts))
		self.worker.light("prefs", lambda s, o=dict(opts): s.set_setting("goal_read", o))

	def open_goals(self, gid=""):
		if self.goals_dlg is None:
			self.goals_dlg = GoalsDialog(self.goal_defs, self)
			self.goals_dlg.saved.connect(self.save_goal)
			self.goals_dlg.check.connect(lambda v: self.plan_add("goal_check", f"check the goal {v.get('name') or v['id']}", lambda s, g=v["id"]: s.check_goal(g, self.worker.stop), {"goal": v["id"]}))
			self.goals_dlg.align.connect(self.align_goal)
			self.goals_dlg.optimize.connect(self.optimize_goal)
			self.goals_dlg.reuse_wanted.connect(self.find_reuse)
			self.goals_dlg.reuse.connect(self.reuse_goal)
			self.goals_dlg.compare_changed.connect(self.set_goal_compare)
			st = config.load_settings()
			self.goals_dlg.compare.setChecked(bool(st.get("goal_compare", False)))
			self.goals_dlg.set_read_options(st.get("goal_read") or {})
			self.goals_dlg.read_changed.connect(self.set_goal_read)
			self.goals_dlg.set_options(st.get("optimize") or {})
			self.goals_dlg.delete.connect(self.delete_goal)
			self.goals_dlg.stop.connect(self.cancel)
			self.goals_dlg.as_lever.connect(self.goal_as_lever)
			self.goals_dlg.trace_wanted.connect(self.open_goal_trace)
		self.goals_dlg.set_judge(self.judge_state, config.load_settings()["coherence"].get("judge", ""))
		self.goals_dlg.set_busy(str(self.busy or "").startswith("goal_"))
		self.goals_dlg.set_sources(self.goal_sources())
		self.goals_dlg.set_twins(self.goal_twins())
		self.goals_dlg.show()
		self.goals_dlg.raise_()
		self.goals_dlg.activateWindow()
		if gid:
			self.goals_dlg.show_goal(gid)

	def lever_rows(self, everything=False, all_goals=False):
		keep = (lambda r: True) if everything else (lambda r: r["id"] not in self.inactive)
		every = list(self.snap.get("traits") or []) + list(self.snap.get("extra_levers") or [])
		have = {r["id"] for r in every}
		every += [r for k, r in self.fresh.items() if k not in have and k in self.fresh_shown]
		rows = [r for r in every if keep(r)]
		made = {r.get("from_goal") for r in rows if r.get("from_goal")}
		goals = [g for g in self.snap.get("goals") or [] if keep(g) and (all_goals or g.get("goal") not in made or g["id"] in self.levers or g["id"] in self.lever_table.planned)]
		plain = {r["name"].strip().lower() for r in rows}
		twins = {g["name"].strip().lower() for g in goals} & plain
		if twins:
			rows = [dict(r, name=r["name"] + " (lever)") if r["name"].strip().lower() in twins else r for r in rows]
		for g in goals:
			g = dict(g, name=g["name"] + " (goal)") if g["name"].strip().lower() in twins else g
			rows.append(g)
			if (self.levers.get(g["id"]) or {}).get("carrier") == "both" or (g["id"] not in self.levers and self.lever_table.planned.get(g["id"]) == "both"):
				rows.append({"id": GO.lora_key(g["id"]), "name": "LoRA", "goal": g.get("goal"), "sub": True, "parent": g["id"], "parent_name": g["name"], "plus": g.get("plus", ""), "minus": g.get("minus", ""), "custom": True, "lexicon": {}})
		return order_rows(rows, self.ui.get("lever_order") or [])

	def set_lever_order(self, ids):
		if ids:
			shown = set(ids)
			ids = list(ids) + [t for t in self.ui.get("lever_order") or [] if t not in shown]
		self.ui["lever_order"] = ids
		self.lever_table.custom_order = bool(ids)
		self.space.set_order([r["id"] for r in order_rows(list(self.snap.get("traits") or []), ids or [])])
		if not ids:
			self.lever_table.set_traits(self.lever_rows())
		self.save_ui()

	def on_lever_hover(self, i):
		rows = self.lever_table.traits
		tid = rows[i]["id"] if 0 <= i < len(rows) else None
		self.iris.hover = next((k for k, t in enumerate(self.iris_traits()) if t.get("id") == tid), -1)
		self.iris.lines_dirty = self.iris.ov_dirty = True
		self.refocus()

	def on_iris_hover(self, i):
		self.refocus()

	def ask_tokens(self, args):
		if not self.snap.get("loaded"):
			self.tokens.set_rows(dict(args, items=[], why="load a model and run a profile"))
			return
		self.worker.light("token_rows", lambda s, a=dict(args): s.token_rows(**a), "listing tokens")

	def keep_tokens(self):
		self.ui["tokens"] = self.tokens.state()
		self.save_ui()

	def follow_token(self, row):
		if not row:
			self.followed = None
			self.tokens.set_follow("")
			self.pin_sync = True
			self.grid.set_pin(None)
			self.pin_sync = False
			self.chat.set_marks("")
			self.iris.set_token_mark(None)
			self.lever_table.set_follow(None)
			self.space.set_follow("")
			if self.snap.get("loaded"):
				self.worker.light("token_unfollow", lambda s: s.follow([]))
			return
		word = (row.get("str") or "").strip()
		if not word:
			return
		self.followed = {"id": row.get("id"), "str": word, "ids": [row["id"]] if row.get("id") is not None else []}
		self.tokens.set_follow(word)
		if row.get("id") is not None:
			self.pin_sync = True
			self.grid.set_pin({"tid": int(row["id"]), "s": row.get("str") or word})
			self.pin_sync = False
		self.tokens.set_hits(self.chat.set_marks(word))
		self.ask_follow()

	def ask_follow(self):
		f = self.followed
		if f is None or not self.snap.get("loaded"):
			return
		if f.get("id") is not None:
			self.worker.light("token_follow", lambda s, i=int(f["id"]): s.token_follow(i), "following a token")
		else:
			self.worker.light("token_follow", lambda s, w=f["str"]: s.token_follow(word=w), "following a token")

	def on_token_info(self, res):
		f = self.followed
		if not res or f is None or (res.get("str") or "").strip().lower() != f["str"].lower():
			return
		f["ids"] = list(res.get("ids") or [])
		if f.get("id") is None and f["ids"]:
			f["id"] = f["ids"][0]
			self.pin_sync = True
			self.grid.set_pin({"tid": f["id"], "s": res.get("str") or f["str"]})
			self.pin_sync = False
		self.tokens.set_follow(f["str"], res)
		self.space.set_follow(f["str"], res)
		cl = res.get("closest") or {}
		tv = float(cl.get("tv") or 0.0)
		tid = cl.get("tid") if abs(tv) >= 0.005 else None
		self.iris.set_token_mark(tid, tv, f["str"])
		self.lever_table.set_follow(tid, tv)

	def on_token_card(self, card):
		self.card_box.set_token(card if self.dock.is_shown("card") else None)

	def on_grid_pin(self):
		if self.pin_sync:
			return
		pin = self.grid.pin
		ids = (self.followed or {}).get("ids") or []
		if pin is not None and pin["tid"] not in ids:
			self.follow_token({"id": pin["tid"], "str": pin["s"]})
		elif pin is None and self.followed is not None and self.followed.get("id") is not None:
			self.follow_token(None)

	def tokens_moved(self):
		key = json.dumps([[tag, s.get("at"), s.get("quick")] for tag, s in sorted(self.summaries.items())] + [sorted((k, round(v, 3)) for k, v in self.applied.items() if v), sorted(self.inactive)])
		if key == self.tokens_key:
			return
		self.tokens_key = key
		self.tokens.want_rows()
		self.ask_follow()

	def on_concept_hover(self, ci):
		concepts = self.iris.state.get("concepts") or []
		traits = self.iris.state.get("traits") or []
		c = concepts[ci] if 0 <= ci < len(concepts) else None
		k = self.iris.axis_of(c) if c is not None else -1
		i = self.lever_table.set_concept(traits[k].get("id") if 0 <= k < len(traits) else None, float(c.get("tv", 0.0) or 0.0) if c is not None else 0.0)
		if i >= 0:
			y = self.lever_table.top + i * self.lever_table.row_h
			self.lever_scroll.ensureVisible(0, y + self.lever_table.row_h // 2, 0, self.lever_table.row_h)
		self.refocus()

	def use_layer_info(self, p):
		if "push" in p or "layer_off" in p:
			self.ws_push_by = dict(p.get("push_by") or {})
			self.ws_chart.set_push(p.get("push"))
			self.feed_scope()
			self.refocus()
		if p.get("lever_layout"):
			self.layout_saved = LO.clean(p["lever_layout"])
			self.show_layout()
		if "layer_off" not in p:
			return
		self.layer_saved = sorted(int(l) for l in p.get("layer_off") or [])
		self.layer_on = bool(p.get("layer_mask", True))
		self.layer_applied = sorted(int(l) for l in p.get("layers_off") or [])
		self.show_layers()
		QTimer.singleShot(0, self.sync_layer_mask)

	def highlight_layers(self, tid):
		lv = self.levers.get(tid) if tid else None
		if not lv:
			self.ws_chart.set_lever(None)
			return
		by = self.ws_push_by.get(tid)
		push, at = (by, "as applied") if by else (lv.get("shape") or {}, "at +1, not applied")
		row = next((r for r in self.lever_rows(everything=True) if r["id"] == tid), {"id": tid})
		later = bool(lv.get("layout")) and lv.get("layout") != LO.key(self.layout_saved) and not LO.fixed(lv)
		self.ws_chart.set_lever({"name": self.lever_name(tid), "kind": kind_label(row), "later": later, "push": push, "at": at, "sep": lv.get("sep") or {}, "layers": lv.get("layers") or []} if push or lv.get("sep") else None)

	def use_unloaded(self, p):
		p = p or {}
		self.snap = dict(p, loaded=False)
		self.inactive = set(p.get("inactive") or [])
		self.goal_defs = p.get("goal_defs") or self.goal_defs
		self.judge_state = p.get("judge") or self.judge_state

	def refresh_iris(self):
		self.feed_scope()
		self.grid.set_ref(self.ref_odds if self.snap.get("loaded") else None)
		self.grid.set_band(self.snap.get("band") if self.snap.get("loaded") else None)
		self.sync_grid_model()
		if not self.snap.get("loaded"):
			self.iris.set_state(demo_state())
			self.tokens.set_levers({})
			self.tokens_key = None
			self.space_key = None
			self.space.set_levers({}, [], {})
			self.space.clear_cloud()
			self.space.set_model(None)
			self.fill_levers(None, None)
			return
		every = self.snap.get("traits") or []
		keep = self.iris_keep(every)
		traits = [every[k] for k in keep]
		info = self.snap["info"]
		base = self.summaries.get("baseline")
		cur = self.summaries.get("current") if any(self.applied.values()) else None
		main = cur or base
		ref = self.summaries.get("baseline_quick") if self.summaries.get("baseline_quick") and ((cur and cur.get("quick")) or self.lever_mode == "target") else base
		values = {t["id"]: t["value"] for t in main["traits"]} if main else {}
		basev = {t["id"]: t["value"] for t in ref["traits"]} if ref and cur else {}
		base_all = {t["id"]: t["value"] for t in ref["traits"]} if ref else {}
		cur_all = {t["id"]: t["value"] for t in cur["traits"]} if cur else {}
		act = self.iris_rows(main["delta"], keep, len(every)) if main and main.get("delta") else None
		order_act = self.iris_rows(base["delta"], keep, len(every)) if base and base.get("delta") else None
		scale = float((self.snap.get("guard") or {}).get("scale", 1.0)) if any(self.applied.values()) else 1.0
		slot = {t["id"]: k for k, t in enumerate(traits)}
		moved = {old: new for new, old in enumerate(keep)}
		concepts = [dict(c, trait=slot.get(c["tid"], -1)) if "tid" in c else dict(c, trait=moved.get(int(c.get("trait", -1)), -1)) if "trait" in c else c for c in (main or {}).get("concepts", [])]
		n_concepts = int(self.prefs.get("concept_count", 120))
		cards = []
		for k, t in enumerate(traits):
			lv = self.levers.get(t["id"]) or {}
			lex = t.get("lexicon") or {}
			row = act[k] if act is not None and k < len(act) else None
			peaks = sorted(int(l) for l in np.argsort(-np.abs(row))[:3]) if row is not None and len(row) else []
			cards.append({"id": t["id"], "name": t["name"], "plus": t["plus"], "minus": t["minus"], "value": values.get(t["id"], 0.0), "base": basev.get(t["id"]), "lever": self.strengths.get(t["id"]) or None, "words_plus": lv.get("words_plus"), "words_minus": lv.get("words_minus"), "reads": lv.get("reads_as"), "reads_minus": lv.get("reads_as_minus"), "layers": lv.get("layers"), "gain": lv.get("gain"), "setting": self.strengths.get(t["id"], 0.0), "applied": self.applied.get(t["id"], 0.0) * scale, "v_base": base_all.get(t["id"]), "v_now": cur_all.get(t["id"]), "peaks": peaks, "lex_plus": lex.get("plus", [])[:24], "lex_minus": lex.get("minus", [])[:24], "concepts": [c["str"].strip() + (f"·{c['en']}" if c.get("en") else "") for c in concepts if c.get("trait") == k and abs(c.get("tv") or 0.0) >= 0.005][:14], "kind": kind_label(t), "range": self.lever_table.range})
		st = {
			"L": info["n_layer"],
			"band": self.snap.get("band") or [int(info["n_layer"] * 0.33), int(info["n_layer"] * 0.88)],
			"traits": cards,
			"act": act.tolist() if act is not None else None,
			"order_act": order_act.tolist() if order_act is not None else None,
			"concepts": [dict(c) for c in concepts[:n_concepts]],
			"ws": {"autocorr": (self.snap.get("workspace") or {}).get("autocorr"), "agree_top5": (self.snap.get("workspace") or {}).get("agree_top5")},
		}
		self.iris.set_state(st)
		self.tokens.set_levers({t["id"]: t["name"] for t in every}, [t["id"] for t in every if t["id"] not in self.inactive])
		self.space.set_levers({t["id"]: t["name"] for t in every}, [t["id"] for t in every if t["id"] not in self.inactive], {t: self.applied.get(t, 0.0) * scale for t in self.applied}, [r["id"] for r in order_rows(list(every), self.ui.get("lever_order") or [])])
		self.want_space()
		self.tokens.set_band(st["band"])
		self.tokens_moved()
		self.fill_levers(ref, cur)
		self.concepts.set_items(concepts[:n_concepts], [t["name"] for t in traits])
		self.heat.band = self.snap.get("band")
		self.ws_chart.set_data(self.snap.get("workspace"), self.snap.get("band"))
		self.update_header()

	def show_saved_chat(self, history):
		before, self.previewed = self.previewed, []
		talk = lambda h: [(m.get("role"), m.get("content")) for m in h]
		if self.chat.streaming or (before and talk(before) == talk(history)):
			return
		if before:
			self.log.add("the dialogue that came back with the model is not the one shown while it loaded: it is shown now", "warn")
		if before or history:
			self.chat.show_history(history)

	def use_preview(self, p):
		if self.snap.get("loaded") or not isinstance(p, dict):
			return
		self.previewed = list(p.get("history") or [])
		if self.previewed and not self.chat.streaming:
			self.chat.show_history(self.previewed)
		if not p.get("keep", True):
			return
		self.applied_system = p.get("system_prompt") or ""
		self.chat.system.setText(self.system_intent())
		saved = dict(p.get("strengths") or {})
		self.strengths, self.applied = dict(saved), dict(saved)
		self.apply_pending = set()
		if p.get("targets"):
			self.targets = dict(p["targets"])
		self.sync_pending()
		self.refresh_iris()
		if saved:
			self.log.add(f"while {os.path.basename(p.get('path', ''))} loads: its saved lever settings are shown ({len(saved)}), they come back with it · a slider moved now is applied right after the load", "ok")

	def iris_keep(self, every):
		keep = [k for k, t in enumerate(every) if t["id"] not in self.inactive]
		if keep:
			return keep
		return [k for k, t in enumerate(every) if not t.get("custom")] or list(range(len(every)))

	def iris_rows(self, delta, keep, n):
		a = np.asarray(delta, dtype=np.float32)
		if a.ndim != 2 or a.shape[0] != n:
			return a
		return a[keep]

	def iris_traits(self):
		return self.iris.state.get("traits") or []

	def goal_twins(self):
		return {r["from_goal"]: r["name"] for r in list(self.snap.get("traits") or []) + list(self.snap.get("extra_levers") or []) if r.get("from_goal")}

	def fill_levers(self, ref, cur):
		rows = self.lever_rows()
		self.grid.set_names(rows)
		if self.goals_dlg is not None:
			self.goals_dlg.set_twins(self.goal_twins())
		self.lever_table.custom_order = bool(self.ui.get("lever_order"))
		held = self.lever_table.held()
		self.lever_table.set_traits(rows)
		self.lever_table.values = {t["id"]: self.strengths[t["id"]] if t["id"] in self.strengths else self.strengths.get(t["parent"], 0.0) if t.get("sub") and t["parent"] in self.levers else self.place_default(t["id"]) for t in rows}
		self.lever_table.targets = dict(self.targets)
		self.lever_table.hold(held)
		self.lever_table.info = self.levers
		self.lever_table.base = {t["id"]: t["value"] for t in ref["traits"]} if ref else {}
		self.lever_table.current = {t["id"]: t["value"] for t in cur["traits"]} if cur else {}
		for lid, sc in self.goal_scores.items():
			if sc.get("base") is not None:
				self.lever_table.base[lid] = sc["base"]
			if sc.get("now") is not None:
				self.lever_table.current[lid] = sc["now"]
		self.lever_table.scale = float((self.snap.get("guard") or {}).get("scale", 1.0)) if any(self.applied.values()) else 1.0
		self.lever_table.update()
		self.levers_info()
		if getattr(self, "pinned_card", None):
			self.show_pinned_card()

	def on_event(self, kind, p):
		if kind == "state_preview":
			self.use_preview(p)
			return
		if kind == "judge_live":
			self.judge_box.view.live(p)
			self.update_skip()
			return
		if kind == "read_missing":
			self.read_missing = set(p.get("ids") or [])
			QTimer.singleShot(0, self.plan_dispatch)
			return
		if kind in ("loaded", "profile", "lever", "levers", "workspace", "goals", "goal_result", "goal_trial", "goal_aligned", "goal_optimized", "goal_step", "goal_scan"):
			p = copy.deepcopy(p)
		self.track(kind, p)
		it = self.todo_plan.running()
		if it is not None and kind in ("progress", "job_progress", "align_step", "profile_prompt", "profile_response", "text", "log", "goal_step") and self.activity.get("name"):
			it["progress"] = self.activity.get("progress")
			it["pt0"] = self.activity.get("pt0")
			it["detail"] = self.activity.get("detail", "")
		self.dispatch(kind, p)
		self.update_hud()

	def track(self, kind, p):
		a = self.activity
		if kind == "busy":
			name = p.get("name")
			if name:
				now = time.time()
				self.activity = {"name": name, "t0": now, "pt0": now, "stage": STAGE_OF.get(name), "detail": "", "progress": None, "tokens": 0}
			else:
				a["name"] = None
		elif not a.get("name"):
			return
		elif kind == "log":
			a["detail"] = p.get("text", "")
		elif kind == "job_progress":
			a["job"] = dict(p)
			a["progress"] = min(1.0, float(p.get("done", 0.0)) / max(float(p.get("total", 1.0)), 1e-6))
		elif kind == "align_step":
			a["detail"] = f"round {p.get('round', 0) + 1} · largest gap {p.get('gap', 0):.2f}"
			if not a.get("job"):
				a["progress"] = min(1.0, p.get("round", 0) / max(p.get("rounds", 1), 1))
		elif kind == "progress":
			task = p.get("task", "")
			if task != a.get("task") and not a.get("job"):
				a["pt0"] = time.time()
			a["progress"] = self.job_part(a, p.get("value"))
			a["stage"] = "WORKSPACE" if task == "workspace" else ("LEVERS" if task.startswith("lever") or task == "guard" else ("MODEL" if task in ("load", "lens download", "plan", "convert") else a.get("stage")))
			a["task"] = task
			if p.get("text"):
				a["detail"] = p["text"]
			if task == "lens download":
				a["detail"] = f"downloading the lens · {p.get('value', 0) * 100:.0f}%"
			elif task == "convert":
				a["detail"] = f"safetensors → GGUF · {p.get('value', 0) * 100:.0f}%"
		elif kind == "profile_prompt":
			a["stage"], a["task"] = "PROFILE", "profile"
			a["progress"] = self.job_part(a, p["index"] / max(p.get("total") or 1, 1))
			a["detail"] = f"probe {p['index'] + 1}/{p.get('total', '?')} · {p['prompt']}"
		elif kind == "profile_response":
			a["progress"] = self.job_part(a, (p["index"] + 1) / max((self.profiling or {}).get("total") or 1, 1))
		elif kind == "chat_start":
			a["stage"], a["task"], a["progress"], a["tokens"] = "DIALOGUE", "chat", None, 0
			a["detail"] = f"prompt {p.get('prompt_tokens', 0)} tokens"
		elif kind in ("text", "frame") and a.get("task") == "chat":
			if kind == "text":
				a["tokens"] = a.get("tokens", 0) + 1
				dt = max(time.time() - a["t0"], 1e-3)
				a["detail"] = f"{a['tokens']} tokens · {a['tokens'] / dt:.0f} tok/s"

	def hud_state(self):
		loaded = bool(self.snap.get("loaded"))
		a = self.activity
		busy = a.get("name")
		stage = a.get("stage") if busy else None
		info = self.snap.get("info") or {}
		lens = self.snap.get("lens") or {}
		band = self.snap.get("band")
		n_active = sum(1 for v in self.applied.values() if v)
		coh = (self.snap.get("guard") or {}).get("coherence")

		def st(label, done):
			return "active" if stage == label else ("done" if done else "idle")

		stages = [
			("MODEL", st("MODEL", loaded), (f"{info.get('quant', '')} · " + ("logit lens" if lens.get("identity") else f"J·{lens.get('n_prompts') or '?'}")) if loaded else ""),
			("WORKSPACE", st("WORKSPACE", bool(band)), f"L{band[0]}–L{band[1]}" if band else ""),
			("PROFILE", st("PROFILE", "baseline" in self.summaries), ("baseline + now" if "current" in self.summaries and n_active else "baseline") if "baseline" in self.summaries else ""),
			("LEVERS", st("LEVERS", n_active > 0), (f"{n_active} steering · coherence {coh:.0%}" if n_active and coh is not None else f"{n_active} steering · {len(self.levers)} ready") if self.levers else ""),
			("DIALOGUE", st("DIALOGUE", bool(self.chat.msgs)), f"{self.tps[-1]:.0f} tok/s" if self.tps else ""),
		]
		hud = {"stages": stages}
		if busy:
			task = a.get("task") or ""
			title = TITLES.get(task if busy == "load" and task else busy, busy.upper())
			if task.startswith("lever:"):
				tid = task.split(":", 1)[1]
				title = "EXTRACTING LEVER · " + next((t["name"] for t in self.snap.get("traits") or [] if t["id"] == tid), tid).upper()
			hud.update(busy=True, title=title, detail=a.get("detail", ""), progress=a.get("progress"), t0=a.get("t0"), queued=len(self.todo_plan.pending()))
		elif not loaded:
			hud.update(title="NO MODEL", detail="open MODELS (Ctrl+M), pick a GGUF and LOAD")
		else:
			hud.update(title="READY", detail="drag a lever · talk to the model · MEASURE to profile the steered model")
		fs = self.fit_state
		if fs.get("state") in ("running", "stopping"):
			eta = fs.get("eta")
			hud["side"] = {"title": "LENS FIT", "detail": f"{fs.get('name', '')} · {fs.get('phase', '')} · {fs.get('done', 0)}/{fs.get('total', 0)} prompts" + (f" · ETA {int(eta // 3600)}h{int(eta % 3600 // 60):02d}" if eta else ""), "progress": fs.get("done", 0) / max(fs.get("total", 1), 1)}
		return hud

	def update_hud(self):
		self.iris.hud = self.hud_state()
		self.status_box.set_state(self.iris.hud)

	def add_trace(self, e):
		if e.get("kind") == "guard" and e.get("first") is None and not e.get("kept") and (e.get("coherence") or 0) >= (e.get("threshold") or 0) and self.busy != "align":
			SFX.play("magi")
		i = next((i for i in range(len(self.traces) - 1, max(-1, len(self.traces) - 50), -1) if e.get("id") and self.traces[i].get("id") == e["id"]), -1)
		if i >= 0:
			self.traces[i] = e
		else:
			self.traces.append(e)
		if len(self.traces) > 1500:
			del self.traces[:len(self.traces) - 1500]
		if self.trace_dlg is not None:
			self.trace_dlg.add(e)
		self.judge_box.view.trace(e)
		self.update_skip()

	def assets_context(self):
		return {"models": [m for m in self.catalog or [] if m.get("path")], "loaded": (self.snap.get("info") or {}).get("path", "") if self.snap.get("loaded") else "", "lens": (self.snap.get("lens") or {}).get("name", "") if self.snap.get("loaded") else "", "fitting": self.fitter.running()}

	def open_assets(self):
		if self.assets_dlg is None:
			from ui.assets import AssetsDialog
			self.assets_dlg = AssetsDialog(self.assets_context, self.log.add, self, lambda: self.llama_dir)
		else:
			self.assets_dlg.reload()
		self.assets_dlg.show()
		self.assets_dlg.raise_()
		self.assets_dlg.activateWindow()

	def open_trace(self):
		if self.trace_dlg is None:
			self.trace_dlg = TraceDialog(self, self.ui.get("trace_win"))
			self.trace_dlg.left.connect(self.keep_trace_win)
		self.trace_dlg.set_entries(self.traces)
		self.trace_dlg.show_up()

	def keep_trace_win(self):
		if not getattr(self, "closing", False):
			self.save_ui()

	def open_error(self, e):
		if self.error_dlg is None:
			self.error_dlg = ErrorDialog(self)
		self.error_dlg.open_error(e)

	def show_caught(self, text, trace):
		self.log.add(text, "error", trace=trace)
		self.log_panel.set_info(str(self.log.count))

	def open_trace_at(self, family, t):
		kinds = next((k for f, k, _rx in TRACE_LINKS if f == family), ())
		mine = [e for e in self.traces if e.get("kind") in kinds]
		within = [e for e in mine if e.get("start") and e["start"] - 1.0 <= t and (e.get("state") == "running" or t <= e.get("t", 0) + 1.0)]
		after = [max(within, key=lambda e: e["start"])] if within else [e for e in mine if t - 1.0 <= e.get("t", 0) <= t + 1800]
		if not after:
			self.log.add("not in TRACE yet: the check is still running (TRACE keeps the events of this run only)", "warn")
			return
		self.open_trace()
		self.trace_dlg.focus(min(after, key=lambda e: e.get("t", 0)))

	def open_goal_trace(self, gid):
		e = next((e for e in reversed(self.traces) if gid and e.get("goal_id") == gid), None)
		if e is None:
			self.goals_dlg.set_status("nothing in TRACE for this goal yet (it keeps what happens while the app is open)", theme.MUTED)
			return
		self.open_trace()
		self.trace_dlg.focus(e)

	def dispatch(self, kind, p):
		if kind == "trace":
			self.add_trace(p)
			return
		if kind == "ready":
			self.log.add("session ready")
			st = p.get("settings") or {}
			self.drawer.ctx.setValue(int(st.get("n_ctx", 8192)))
			self.margin = int(st.get("vram_reserve_mb", 900))
			self.worker.light("catalog", lambda s: s.catalog())
			self.worker.light("defs", lambda s: s.snapshot())
			return
		if kind == "log":
			text = p["text"].strip()
			self.log.add(p["text"], p.get("level", "info"), p.get("t"), next((f for f, _k, rx in TRACE_LINKS if rx.search(text)), ""), p.get("trace") or "")
			self.log_panel.set_info(str(self.log.count))
			return
		if kind == "light":
			self.on_light(p)
			return
		if kind == "busy":
			prev = self.busy
			self.busy = p.get("name")
			self.update_sync()
			idle = not self.busy and self.todo_plan.current is None and self.todo_plan.next_item() is None
			if idle and self.snap.get("loaded") and prev in READY_AFTER and self.last_ok == prev:
				sub = READY_AFTER[prev]
				rep = (self.align_info or {}).get("report") if prev == "align" else None
				if rep:
					ok = sum(1 for x in rep if x.get("ok"))
					sub = "TARGETS REACHED" if ok == len(rep) else f"{ok}/{len(rep)} TARGETS REACHED"
				self.sync_band.flash_ready(sub)
				SFX.play("boot" if prev == "load" else ("sync" if sub == "TARGETS REACHED" else "ready"))
			self.planner.pause(self.busy == "load")
			self.iris.set_fps(int(self.prefs.get("fps_busy", 30)) if self.busy else int(self.prefs.get("fps_idle", 60)))
			self.space.view.set_fps(int(self.prefs.get("fps_busy", 30)) if self.busy else int(self.prefs.get("fps_idle", 60)))
			if self.goals_dlg is not None:
				self.goals_dlg.set_busy(str(self.busy or "").startswith("goal_"))
			label = {"build": "BUILDING", "mix": "MIXING", "layers": "APPLYING", "layout": "PLACING", "judge": "JUDGING", "align": "ALIGNING", "calibrate": "CALIBRATING", "load": "LOADING", "unload": "UNLOADING", "chat": "LIVE", "profile": "PROFILING", "measure": "MEASURING", "levers": "APPLYING", "map": "MAPPING", "export": "EXPORTING", "goal_check": "CHECKING", "goal_align": "ALIGNING", "goal_optimize": "TRAINING", "goal_reuse": "MEASURING", "recalibrate": "CALIBRATING", "trait_edit": "SAVING", "add_trait": "BUILDING", "apply_settings": "APPLYING", "system": "APPLYING", "active": "APPLYING", "exempt": "APPLYING", "rebuild": "REBUILDING", "drop": "APPLYING"}.get(self.busy, (self.busy or "").upper())
			self.header.job = p.get("label") or ""
			if self.busy:
				self.set_status(label, theme.ACCENT)
			else:
				self.set_status("READY" if self.snap.get("loaded") else "IDLE", theme.OK if self.snap.get("loaded") else theme.MUTED)
				self.drawer.progress.setText("")
				self.plan_dispatch()
				if idle:
					self.next_script()
			return
		if kind == "queue":
			self.on_queue(p)
			return
		if kind in ("done", "error"):
			self.plan_finished(kind, p)
			self.last_ok = p.get("name") if kind == "done" and not p.get("stopped") else None
			if p.get("name") == "align" and not self.planned("align"):
				self.lever_table.aligning = False
				self.lever_table.update()
				self.update_mode_hint()
		if kind in ("done", "error") and p.get("name") in ("levers", "build") and not self.planned("levers"):
			self.reconcile_levers()
		if kind in ("done", "error") and p.get("name") in ("calibrate", "recalibrate", "levers", "build") and not (self.planned("calibrate") or self.planned("recalibrate") or self.planned("build")):
			self.calib_pending.clear()
			self.sync_pending()
		if kind == "done" and p.get("stopped") and p.get("name") == "space_compare":
			self.space.set_compare(None, "could not read it again: stopped")
		if kind == "done" and p.get("stopped") and p.get("name") == "space_map":
			self.space.map_failed("stopped")
		if kind == "done" and p.get("stopped") and p.get("id") in self.superseded:
			self.superseded.discard(p.get("id"))
			self.log.add(f"replaced by a newer change: {JOB_LABELS.get(p.get('name'), p.get('name'))} (what it had half done is dropped)")
			return
		if kind == "done" and p.get("stopped"):
			if p.get("requeued"):
				self.log.add("the measure waits: a chat goes first (it runs again right after)")
				return
			self.log.add(f"stopped: {JOB_LABELS.get(p.get('name'), p.get('name'))}" + (" · nothing half-done was kept" if p.get("name") in ("measure", "profile", "map", "levers", "calibrate", "recalibrate") else ""), "warn")
			return
		if kind == "done":
			name, res = p["name"], p.get("result")
			if name == "system":
				self.applied_system = (p.get("params") or {}).get("text", self.applied_system)
			elif name == "mix":
				self.mix_mode = res if isinstance(res, str) else self.mix_mode
				self.update_mix()
				self.levers_info()
			elif name == "preset_load" and isinstance(res, dict):
				self.use_preset(res)
			elif name == "load" and res == "converted":
				self.worker.light("catalog", lambda s: s.catalog())
			elif name == "shot":
				QTimer.singleShot(1500, self._shot)
			elif name == "export" and isinstance(res, dict) and res.get("split"):
				sp = res["split"]
				files = [c["file"] for c in sp["control_vectors"]] + [lo["gguf"] for lo in sp["loras"]]
				self.log.add(f"exported → {res['dir']} · one file per lever ({len(files)}): " + ", ".join(files[:6]) + ("…" if len(files) > 6 else "") + (" · corrected against each other (DECOUPLED)" if sp["mix"] == "decoupled" else " · as they are (SUM): stacking them pushes what they share once per file"), "ok")
				self.lmstudio_note(res)
				SFX.play("done")
			elif name == "export" and isinstance(res, dict) and res.get("lora"):
				lo = res["lora"]
				fid = (lo.get("report") or {}).get("fidelity") or {}
				deep = [v for k, v in fid.items() if k.startswith("L") and isinstance(v, dict)]
				self.log.add(f"LoRA exported → {res['dir']} · {lo['gguf']} + {lo['safetensors']} · rank {lo['rank']} on L{lo['layers'][0]}–L{lo['layers'][-1]}" + (f" · approximation: reproduces {deep[-1]['reproduced']:.0%} of the steering at the last layer, {fid['gap_closed']:.0%} of the next-token gap" if deep and "gap_closed" in fid else ""), "ok")
				self.lmstudio_note(res)
				SFX.play("done")
			elif name == "export" and isinstance(res, dict):
				self.log.add(f"exported → {res['baked'] or res['cvec'] or res['dir']}" + (f" · dose {res['manifest']['dose']:g}" if res.get("manifest") else ""), "ok")
				self.lmstudio_note(res)
				SFX.play("done")
			elif name in ("add_trait", "trait_edit") and self.snap.get("loaded"):
				if isinstance(res, dict) and res.get("id") and (p.get("params") or {}).get("build") and res["id"] not in self.inactive and not self.build_planned(res["id"]):
					self.log.add(f"'{res.get('name', res['id'])}': built right away, its slider is ready as soon as this is done")
					kept = {res["id"]: res["kept"]} if res.get("kept") else None
					self.calibrate_all([res["id"]], now=True, values=kept)
					if kept and self.build_planned(res["id"]):
						self.show_kept(res["id"], res["kept"])
				if "baseline" not in self.summaries and not self.planned("profile"):
					self.log.add("the set of levers changed: profiling the model again")
					self.reprofile()
			elif name == "exempt":
				self.lever_table.exempt = set(res or [])
				self.lever_table.update()
			elif name == "space_compare":
				self.space.set_compare(res if isinstance(res, dict) else None)
			elif name == "space_map":
				self.space_key = None
				self.want_space()
			return
		if kind == "error":
			if p.get("name") == "space_compare":
				self.space.set_compare(None, f"could not read it again: {p.get('text', '')}")
			if p.get("name") == "space_map":
				self.space.map_failed(p.get("text", ""))
			if p.get("name") == "load":
				self.carry, self.previewed = None, []
			self.log.add(f"{p.get('name') or ''}: {p['text']}", "error", trace=p.get("trace") or "")
			self.set_status("ERROR", theme.ERR)
			SFX.play("error")
			if self.goals_dlg is not None and str(p.get("name") or "").startswith("goal_"):
				self.goals_dlg.set_status(f"stopped by an error: {p['text']}", theme.ERR)
			return
		if kind == "progress":
			task, v = p["task"], p["value"]
			self.drawer.progress.setText(f"{task} {v * 100:.0f}%" + (f" · {p['text']}" if p.get("text") else ""))
			return
		if kind == "plan":
			self.loaded_plan = dict(p.get("plan") or {}, lens_bytes=p.get("lens_bytes", 0))
			return
		if kind == "lens_index":
			self.set_lens_index(p.get("lenses"))
			return
		if kind in ("goals", "lever_dropped", "judge") or kind.startswith("goal_"):
			self.on_goal_event(kind, p)
			return
		if kind in ("loaded", "unloaded"):
			self.calib_pending.clear()
			if kind == "unloaded":
				self.previewed = []
				if self.pending_fit:
					QTimer.singleShot(500, lambda f=self.pending_fit: self.launch_fit(f))
					self.pending_fit = None
				self.apply_pending.clear()
				self.use_unloaded(p)
				self.summaries, self.levers, self.strengths, self.applied, self.ref_odds = {}, {}, {}, {}, None
				self.loaded_plan = None
				self.chat.msgs = []
				self.chat.view.clear()
				self.heat.clear()
				self.grid.clear()
				self.goal_scores = {}
				self.layer_saved, self.layer_applied, self.layer_cut = [], [], []
				self.ws_push_by = {}
				self.ws_chart.set_push({})
				self.ws_chart.set_lever(None)
				self.show_layers()
			elif not p.get("loaded"):
				self.use_unloaded(p)
			else:
				self.snap = p
				self.goal_defs = p.get("goal_defs") or self.goal_defs
				self.judge_state = p.get("judge") or self.judge_state
				self.summaries = dict(p.get("summaries") or {})
				self.levers = dict(p.get("levers") or {})
				self.inactive = set(p.get("inactive") or [])
				self.applied = dict(p.get("strengths") or {})
				self.use_layer_info(p)
				self.targets = dict(p.get("targets") or {})
				self.align_info = {}
				self.update_mode_hint()
				busy_levers = self.planned("levers")
				wanted = {t: self.strengths[t] for t in self.apply_pending if t in self.strengths} if busy_levers else {}
				if not busy_levers:
					self.apply_pending.clear()
				self.strengths = {**self.applied, **wanted}
				self.ref_odds = p.get("ref_odds")
				g = p.get("guard") or {}
				self.lever_table.set_factors(g.get("factors"), g.get("free") or [])
				self.lever_table.set_range(g.get("dose_max") or 1.5)
				self.lever_table.exempt = set(config.load_settings().get("guard_exempt") or [])
				self.lever_table.hidden = list(p.get("hidden") or [])
				self.applied_system = p.get("system_prompt") or ""
				self.chat.system.setText(self.system_intent())
				self.show_saved_chat(p.get("history") or [])
				word = self.followed["str"] if self.followed else (self.ui.get("tokens") or {}).get("follow")
				if word:
					self.follow_token({"str": word})
				if self.carry is not None and (self.todo_plan.running() or {}).get("kind") == "load":
					carry, self.carry = self.carry, None
					QTimer.singleShot(0, lambda c=carry: self.apply_carry(c))
			self.refresh_iris()
			self.update_judge()
			if self.goals_dlg is not None:
				self.goals_dlg.set_goals(self.goal_defs)
				self.goals_dlg.set_judge(self.judge_state, config.load_settings()["coherence"].get("judge", ""))
			return
		if kind == "targets":
			self.targets = dict(p.get("targets") or {})
			self.lever_table.targets = dict(self.targets)
			self.lever_table.update()
			return
		if kind == "align_step":
			self.align_info = dict(self.align_info, step=p)
			self.update_mode_hint()
			self.update_sync()
			SFX.play("tick")
			return
		if kind == "aligned":
			self.align_info = dict(p)
			it = self.todo_plan.running()
			if it is not None and it["kind"] == "align":
				it["verdict"] = self.align_verdict(p)
			self.lever_table.aligning = False
			self.lever_table.update()
			self.update_mode_hint()
			self.update_sync()
			return
		if kind == "workspace":
			self.snap["workspace"] = p["workspace"]
			self.snap["band"] = p["band"]
			self.refresh_iris()
			return
		if kind == "profile_prompt":
			self.profiling = p
			return
		if kind == "profile_text":
			self.iris.pulse()
			return
		if kind == "profile_response":
			self.log.add(f"probe {p['index'] + 1}: {p['text'][:140].replace(chr(10), ' ')}")
			return
		if kind == "profile":
			self.summaries[p["tag"]] = p["summary"]
			if p.get("ref_odds") is not None:
				self.ref_odds = p["ref_odds"]
			self.refresh_iris()
			self.update_sync()
			return
		if kind == "lever":
			self.levers[p["id"]] = p
			self.calib_pending.discard(p["id"])
			self.sync_pending()
			self.refresh_iris()
			return
		if kind == "levers":
			if p.get("by") == "align":
				self.strengths.update(p["strengths"])
				for t in [t for t in self.strengths if t not in p["strengths"]]:
					self.strengths[t] = 0.0
			self.applied = dict(p["strengths"])
			self.use_layer_info(p)
			self.snap["guard"] = p["guard"]
			self.lever_table.set_factors(p["guard"].get("factors"), p["guard"].get("free") or [])
			self.lever_table.set_range(p["guard"].get("dose_max") or 1.5)
			self.update_judge()
			self.apply_pending = {t for t in self.apply_pending if abs(self.applied.get(t, 0.0) - self.strengths.get(t, 0.0)) > 1e-6}
			self.sync_pending()
			self.refresh_iris()
			return
		if kind == "chat_start":
			self.heat.clear()
			self.grid.clear()
			self.tokens.live_start()
			self.scope.set_busy(True)
			if not p.get("retry") and p.get("text") is not None:
				self.chat.add_user(p["text"])
			self.chat.start_assistant(any(self.applied.values()), self.chat_config(p.get("config")), bool(p.get("retry")))
			return
		if kind == "text":
			self.chat.append_text(p["text"])
			if p["text"].strip():
				self.type_n = (getattr(self, "type_n", 0) + 1) % 7
				SFX.play("type", self.type_n % 4)
			return
		if kind == "frame":
			self.heat.add(p)
			self.grid.add(p)
			self.tokens.add_frame(p.get("tokens"))
			self.space.add_frame(p)
			if p["i"] % 10 == 0:
				self.lens_panel.set_info(self.heat.span_text())
			if self.ref_odds is not None:
				odds = np.asarray(p["odds"], dtype=np.float32)
				ref = np.asarray(self.ref_odds, dtype=np.float32)
				if odds.shape == ref.shape:
					self.iris.set_live(odds - ref)
			else:
				self.iris.pulse()
			return
		if kind == "chat_done" and p.get("failed"):
			self.tokens.live_done()
			self.scope.set_busy(False)
			self.chat.drop_failed()
			return
		if kind == "chat_done":
			self.tokens.live_done()
			self.scope.set_busy(False)
			self.chat.end_assistant(p.get("stats"))
			SFX.play("eot")
			if self.history_dlg is not None and self.history_dlg.isVisible():
				self.history_dlg.reload()
				self.history_dlg.select(p.get("id"))
			tps = (p.get("stats") or {}).get("tps")
			if tps:
				self.tps.append(tps)
			self.update_header()
			return
		if kind == "chat_reset":
			self.heat.clear()
			self.grid.clear()
			self.space.clear_trail()
			return
		if kind == "image_words":
			return

	def on_goal_event(self, kind, p):
		dlg = self.goals_dlg
		if kind == "judge":
			self.judge_state = p
			self.judge_box.view.set_info(state=dict(p))
			self.update_header()
			if dlg is not None:
				dlg.set_judge(p, config.load_settings()["coherence"].get("judge", ""))
			return
		if kind == "goals":
			self.goal_defs = p["goals"]
			if self.snap.get("loaded"):
				self.snap["goals"] = p["rows"]
				self.refresh_iris()
			if dlg is not None:
				dlg.set_goals(self.goal_defs)
			return
		if kind == "lever_dropped":
			for d in (self.levers, self.strengths, self.applied, self.goal_scores):
				d.pop(p["id"], None)
			self.refresh_iris()
			return
		lid = "goal_" + p.get("goal", "")
		if kind == "goal_scan":
			if dlg is not None:
				dlg.set_scan(p)
			return
		if kind == "goal_trial":
			if not p.get("strength"):
				self.goal_scores.setdefault(lid, {})["base"] = p.get("match")
			if dlg is not None and p["goal"] == dlg.current:
				dlg.add_trial(p)
			return
		if kind == "goal_result":
			sc = self.goal_scores.setdefault(lid, {})
			sc["now"] = p.get("match")
			if not p.get("strength") and p.get("match") is not None:
				sc["base"] = p["match"]
			self.refresh_iris()
			if dlg is not None:
				dlg.set_result(p)
			return
		if kind == "goal_step":
			self.eva_goal_step(p)
			if dlg is not None:
				dlg.set_step(p)
			return
		if kind == "goal_optimized":
			self.eva_goal_optimized(p)
			self.strengths[p["lever"]] = 1.0
			if (p.get("trained") or {}).get("carrier") == "both":
				self.strengths[GO.lora_key(p["lever"])] = 1.0
			self.keep_planned(p["lever"])
			self.refresh_iris()
			cl = p.get("closed")
			carrier = {"lora": "LoRA", "both": "vector + LoRA"}.get((p.get("trained") or {}).get("carrier"), "vector")
			moved = p.get("transferred") or {}
			self.log.add(f"goal {'reused from ' + moved['from'] if self.busy == 'goal_reuse' else 'trained' + (' on the weights of ' + moved['from'] if moved else '')} ({carrier}, L{p['layers'][0]}–L{p['layers'][-1]})" + (f", closes {cl:.0%} of the gap to the character" if cl is not None else ""), "ok")
			if dlg is not None:
				dlg.set_optimized(p)
			return
		if kind == "goal_aligned":
			self.strengths[p["lever"]] = p["strength"]
			self.keep_planned(p["lever"])
			self.refresh_iris()
			if dlg is not None:
				dlg.set_aligned(p)

	def keep_planned(self, lid):
		keys = (lid, GO.lora_key(lid))
		self.applied.update({k: self.strengths[k] for k in keys if k in self.strengths})
		later = [i for i in self.todo_plan.pending() if i["kind"] == "levers"]
		want = later[-1]["params"]["strengths"] if later else {}
		for k in keys:
			if k in want:
				self.strengths[k] = float(want[k])
		self.apply_pending = {t for t in set(self.strengths) | set(self.applied) if abs(self.strengths.get(t, 0.0) - self.applied.get(t, 0.0)) > 1e-6}
		self.sync_pending()

	def start_script(self):
		a = self.args
		self.script = ["started"]
		self.load_model(a.load, "auto" if not a.no_lens else None, a.ctx)
		levers = {}
		for item in (a.lever or "").split(","):
			if "=" in item:
				tid, val = item.split("=", 1)
				levers[tid.strip()] = float(val)
		if levers:
			self.submit_levers(levers)
			if a.measure:
				self.plan_add("measure", "measure the steered model (quick, informative)", lambda s: s.profile("current", quick=True, stop=self.worker.stop))
		if a.chat:
			self.send_chat(a.chat, now=False)
		if a.shot:
			self.plan_add("shot", "screenshot", lambda s: "shot")
		self.plan_apply()

	def next_script(self):
		return

	def _shot(self):
		path = self.args.shot
		self.grab().save(path)
		with open(os.path.splitext(path)[0] + "_log.txt", "w", encoding="utf-8") as f:
			f.write(self.log.toPlainText())
		self.log.add(f"screenshot → {path}")
		if self.args.quit:
			QTimer.singleShot(300, self.close)
