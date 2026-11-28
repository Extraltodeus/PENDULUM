from PySide6.QtWidgets import QMessageBox

import config
from ui import theme


def message():
	reason = config.DATA_DIR_ERROR.rsplit(": using ", 1)[0]
	default = config.DEFAULT_DATA_DIR.replace("\\", "/")
	return f"{reason}\n\nNothing has been written anywhere else.\n\nQUIT, then plug the drive back in or fix the folder, or use {default} for this run only: dialogues, history, levers and settings of this run would then be written there."


def use_default():
	box = QMessageBox(QMessageBox.Icon.Critical, "Working folder not found", message())
	box.setStyleSheet(theme.STYLE)
	quit_b = box.addButton("QUIT", QMessageBox.ButtonRole.RejectRole)
	default_b = box.addButton("USE THE DEFAULT FOLDER", QMessageBox.ButtonRole.AcceptRole)
	box.setDefaultButton(quit_b)
	box.setEscapeButton(quit_b)
	box.exec()
	return box.clickedButton() is default_b
