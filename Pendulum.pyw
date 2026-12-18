import argparse
import ctypes
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def streams():
	for name in ("stdout", "stderr"):
		if getattr(sys, name) is None:
			setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def parse():
	parser = argparse.ArgumentParser(description="Pendulum: personality workbench for GGUF models")
	parser.add_argument("--data-dir", default="", help="working folder for this run (profiles, levers, exports, settings, window layout); the one chosen in the settings is neither used nor changed")
	parser.add_argument("--load", default="", help="GGUF to load at startup (runs mapping + baseline profile)")
	parser.add_argument("--ctx", type=int, default=8192)
	parser.add_argument("--no-lens", action="store_true")
	parser.add_argument("--lever", default="", help="levers to apply after loading, e.g. warmth=-1,humor=0.8")
	parser.add_argument("--measure", action="store_true", help="measure the steered profile after applying --lever")
	parser.add_argument("--chat", default="", help="message to send once the model is ready")
	parser.add_argument("--shot", default="", help="save a screenshot of the window at the end of the script")
	parser.add_argument("--quit", action="store_true", help="quit after the screenshot")
	parser.add_argument("--size", default="", help="window size, e.g. 1720x1000")
	return parser.parse_args()


streams()
ARGS = parse()
if ARGS.data_dir:
	os.environ["PENDULUM_DATA_DIR"] = os.path.abspath(os.path.expanduser(ARGS.data_dir))

import config

config.setup_env()

from ui import instance

QUIET = bool(ARGS.quit or ARGS.shot)
if not config.DATA_DIR_ERROR and not instance.claim(config.DATA_DIR, QUIET):
	sys.exit(3)

from PySide6.QtCore import QLocale, QTimer
from PySide6.QtWidgets import QApplication

from engine import crashlog
from ui import qtlog


def main():
	args = ARGS
	sys.setswitchinterval(0.001)
	if sys.platform.startswith("win"):
		try:
			ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Pendulum.Workbench")
		except Exception:
			pass
	if not config.DATA_DIR_ERROR:
		crashlog.install(config.DATA_DIR)
		qtlog.install(os.path.join(config.DATA_DIR, "qt_errors.log"))
	QLocale.setDefault(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
	app = QApplication(sys.argv)
	app.setApplicationName("Pendulum")
	if config.DATA_DIR_ERROR:
		from ui.workfolder import use_default

		if not use_default():
			sys.exit(1)
		qtlog.install(os.path.join(config.DATA_DIR, "qt_errors.log"))
		if not instance.claim(config.DATA_DIR, QUIET):
			sys.exit(3)
	from ui.splash import Loading

	splash = Loading(config.DATA_DIR)
	splash.open()
	try:
		win = start(args, splash)
	except BaseException:
		splash.close()
		raise
	if args.shot and not args.load:
		QTimer.singleShot(4000, win._shot)
	from ui.worker import leave

	leave(app.exec(), win.worker)


def start(args, splash):
	from ui.splash import saved

	splash.preload()
	from ui import wizard

	if wizard.wanted():
		splash.hide()
		splash.stage("wizard")
		wizard.first_start()
		if not instance.claim(config.DATA_DIR, QUIET):
			sys.exit(3)
		splash.place(saved(config.DATA_DIR))
		splash.show()
	crashlog.install(config.DATA_DIR)
	qtlog.install(os.path.join(config.DATA_DIR, "qt_errors.log"))
	splash.load_window()
	from ui.window import MainWindow

	win = splash.build(lambda: MainWindow(args, stage=splash.stage))
	splash.hand_over(win)
	return win


if __name__ == "__main__":
	main()
