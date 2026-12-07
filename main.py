"""Launch the receive-only HackRF spectrum-analyzer desktop application."""

import sys

from PyQt6.QtWidgets import QApplication

from gui.main_window import MainWindow
from gui.style import APP_STYLESHEET


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLESHEET)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
