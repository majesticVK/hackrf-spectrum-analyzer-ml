"""Cooler dark 'instrument' theme for RF Spectrum Lab."""
APP_STYLESHEET = """
* { outline: none; }
QWidget { background: #0a0f1a; color: #dbe7f4; font-family: 'Segoe UI','Inter',sans-serif; font-size: 12px; }
QMainWindow { background: #0a0f1a; }
QLabel { background: transparent; }

QFrame#header {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #17293f, stop:1 #0f1a2b);
    border: 1px solid #274058; border-bottom: 2px solid #29d3ff; border-radius: 12px; padding: 12px;
}
QLabel#title { color: #52e6ff; font-size: 24px; font-weight: 800; }
QLabel#state {
    color: #6ff5d6; font-weight: 800; padding: 5px 12px;
    border: 1px solid #1f6058; border-radius: 6px; background: #0d2b2a;
}

QLabel#sectionTitle { color: #4fe3ff; font-size: 12px; font-weight: 800; padding: 11px 2px 6px; border-bottom: 1px solid #244a6c; }
QLabel#hint { color: #8ea4bd; padding: 8px; font-size: 11px; }
QLabel#bandTarget { color: #ffd25a; border: 1px solid #6d5a24; border-radius: 6px; padding: 6px 10px; font-weight: 700; background: #221d0f; }
QLabel#errorBanner {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #4a2331, stop:1 #391b27);
    color: #ffd7dd; padding: 11px; border: 1px solid #b1495f; border-left: 3px solid #fb7185; border-radius: 8px; font-weight: 600;
}
QLabel#readout { font-family: 'Cascadia Mono','Consolas','Courier New',monospace; color: #7cf0ff; font-size: 13px; font-weight: 600; }

QGroupBox { border: 1px solid #223850; border-radius: 10px; margin-top: 16px; padding: 14px 10px 10px; font-weight: 600; background: #0e1826; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; color: #7fb2dc; }

QPushButton, QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #1d2c40, stop:1 #16212f);
    border: 1px solid #35506e; border-radius: 7px; padding: 7px; min-height: 18px;
}
QPushButton:hover { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #294663, stop:1 #1f3348); border-color: #52c7ee; }
QPushButton:pressed { background: #315572; }
QPushButton#band { border-radius: 0; border: 1px solid #35506e; color: #8fdcf5; font-weight: 700; }
QPushButton:checked, QPushButton#band:checked {
    border: 1px solid #2ee6ff; color: #063040;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #46e6ff, stop:1 #1fb6e6); font-weight: 800;
}
QPushButton#primary {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #17a99b, stop:1 #0f7a70);
    color: #ffffff; font-weight: 700; border: 1px solid #2fd3c1;
}
QPushButton#primary:hover { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #1fc4b3, stop:1 #128a7f); }
QPushButton#record { color: #ffb1bc; border-color: #9f3f55; font-weight: 700; }
QPushButton#record:checked {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #d43a56, stop:1 #8f263b);
    border-color: #fb7185; color: #ffffff;
}
QPushButton#clean { color: #74eefd; border-color: #247c8c; font-weight: 700; }
QPushButton:disabled, QPushButton#primary:disabled { background: #141d2a; color: #5d6e84; border-color: #263749; }

QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus, QPushButton:focus { border: 1px solid #5eead4; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView { background: #16212f; border: 1px solid #35506e; selection-background-color: #2f6fa0; outline: none; }

QCheckBox { spacing: 8px; padding: 3px 0; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #43607f; border-radius: 4px; background: #16212f; }
QCheckBox::indicator:checked { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #46e6ff, stop:1 #1fb6e6); border-color: #2ee6ff; }

QTableWidget {
    background: #0b1420; alternate-background-color: #111d2c; gridline-color: #21344a; border: none;
    selection-background-color: #21506b; selection-color: #eafcff;
    font-family: 'Cascadia Mono','Consolas','Courier New',monospace; font-size: 11px;
}
QHeaderView::section {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #21334a, stop:1 #182739);
    color: #cfe2f4; padding: 8px; border: none; border-right: 1px solid #14202f; font-weight: 700;
}

QTabWidget::pane { border: 1px solid #223850; border-radius: 8px; top: -1px; }
QTabBar::tab { background: #131f2e; color: #9db2c9; padding: 9px 18px; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; }
QTabBar::tab:hover { color: #d7e6f6; }
QTabBar::tab:selected {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #26425a, stop:1 #182a3d);
    color: #ffffff; border-bottom: 2px solid #29d3ff;
}

QStatusBar { background: #0f1a29; color: #9db2c9; border-top: 1px solid #1c2f44; }
QStatusBar QLabel { color: #9db2c9; font-family: 'Cascadia Mono','Consolas',monospace; font-size: 11px; padding: 0 4px; }
QStatusBar::item { border: none; }

QSplitter::handle { background: #1a2a3c; }
QSplitter::handle:hover { background: #29d3ff; }
QScrollArea, QTextBrowser { border: none; background: transparent; }

QScrollBar:vertical { background: transparent; width: 11px; margin: 2px; }
QScrollBar::handle:vertical { background: #33506e; border-radius: 5px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #4c85b3; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: transparent; height: 11px; margin: 2px; }
QScrollBar::handle:horizontal { background: #33506e; border-radius: 5px; min-width: 30px; }
QScrollBar::handle:horizontal:hover { background: #4c85b3; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

QToolTip { background: #14283b; color: #eaf4ff; border: 1px solid #3f7aa6; border-radius: 6px; padding: 6px; }
"""
