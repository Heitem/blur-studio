"""How Blur Studio looks: colours, icons and the stylesheet.

The greys are neutral on purpose, so the window does not tint how footage is judged.
"""
from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

WINDOW = "#1c1c1e"
PANEL = "#242427"
RAISED = "#313135"
HOVER = "#3b3b40"
EDGE = "#121213"
LINE = "#3a3a3f"
TEXT = "#dcdce0"
DIM = "#92929a"
OFF = "#5c5c63"
ACCENT = "#3d7bf0"

PLATE = QColor(80, 190, 255)
FACE = QColor(255, 170, 60)
MANUAL = QColor(120, 255, 140)
KINDS = {"plate": PLATE, "face": FACE}

# 24x24 line icons; "F" shapes are filled
ICONS = {
    "open": '<path d="M3 19V5h6l2 3h10v11z"/>',
    "save": '<path d="M4 4h13l3 3v13H4z"/><path d="M8 4v5h8V4M7 20v-7h10v7"/>',
    "select": '<path d="M6 3l12 9-6 1 3 6-2.5 1.200-3-6L6 18z"/>',
    "add": '<path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M12 8v8M8 12h8"/>',
    "undo": '<path d="M8 5L4 9l4 4M4 9h10a5 5 0 0 1 0 10h-4"/>',
    "redo": '<path d="M16 5l4 4-4 4M20 9H10a5 5 0 0 0 0 10h4"/>',
    "play": '<path class="F" d="M7 4l13 8-13 8z"/>',
    "pause": '<path class="F" d="M6 4h4v16H6zM14 4h4v16h-4z"/>',
    "back_frame": '<path class="F" d="M17 5v14L8 12z"/><path d="M6 5v14"/>',
    "next_frame": '<path class="F" d="M7 5v14l9-7z"/><path d="M18 5v14"/>',
    "detect": '<circle cx="11" cy="11" r="6"/><path d="M15.500 15.500L21 21"/>',
    "render": '<path d="M3 5h18v14H3zM8 5v14M16 5v14M3 12h5M16 12h5"/>',
    "delete": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5"/>',
    "mark": '<path d="M12 21s-7-6.500-7-11a7 7 0 0 1 14 0c0 4.500-7 11-7 11z"/><circle cx="12" cy="10" r="2.500"/>',
    "track": '<path d="M3 17l5-5 4 3 8-9M15 6h5v5"/>',
    "download": '<path d="M12 4v11M7 11l5 5 5-5M5 20h14"/>',
    "panel": '<path d="M3 4h18v16H3zM9 4v16"/>',
    "minimise": '<path d="M6 12h12"/>',
    "maximise": '<path d="M6 6h12v12H6z"/>',
    "restore": '<path d="M6 9h9v9H6zM9 9V6h9v9h-3"/>',
    "close": '<path d="M6 6l12 12M18 6L6 18"/>',
    "stop": '<path class="F" d="M6 6h12v12H6z"/>',
    "start_edge": '<path d="M5 4v16M20 12H9M13 8l-4 4 4 4"/>',
    "end_edge": '<path d="M19 4v16M4 12h11M11 8l4 4-4 4"/>',
}

APP_SVG = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<rect x="2" y="2" width="60" height="60" rx="13" fill="#26262a"/>
<g fill="{ACCENT}"><rect x="17" y="25" width="7" height="7"/>
<rect x="31" y="25" width="7" height="7"/><rect x="24" y="32" width="7" height="7"/>
<rect x="38" y="32" width="7" height="7"/></g>
<g fill="#9dbdf8"><rect x="24" y="25" width="7" height="7"/>
<rect x="38" y="25" width="7" height="7"/><rect x="17" y="32" width="7" height="7"/>
<rect x="31" y="32" width="7" height="7"/></g>
<path d="M11 24v-8h9M44 16h9v8M53 40v8h-9M20 48h-9v-8" fill="none"
 stroke="#fff" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg>"""


def _render(svg, size):
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(0, 0, size, size))
    painter.end()
    return pixmap


def _line_svg(name, colour):
    body = ICONS[name].replace('class="F"', f'fill="{colour}"')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
            f'stroke="{colour}" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round">{body}</svg>')


def icon(name, colour=TEXT):
    made = QIcon()
    for size in (18, 27, 36, 54):          # sharp at 100 to 300% display scaling
        made.addPixmap(_render(_line_svg(name, colour), size))
        made.addPixmap(_render(_line_svg(name, OFF), size), QIcon.Disabled)
    return made


def app_icon():
    made = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        made.addPixmap(_render(APP_SVG, size))
    return made


STYLE = f"""
QWidget#titlebar {{ background: {PANEL}; }}
QMenuBar {{ background: transparent; padding: 2px 4px; }}
QMenuBar::item {{ padding: 5px 10px; background: transparent; border-radius: 4px; }}
QMenuBar::item:selected {{ background: {HOVER}; }}
QMenu {{ background: {PANEL}; border: 1px solid {LINE}; padding: 5px; }}
QMenu::item {{ padding: 6px 28px 6px 14px; border-radius: 4px; }}
QMenu::item:selected {{ background: {ACCENT}; color: white; }}
QMenu::item:disabled {{ color: {OFF}; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 5px 8px; }}

QFrame#toolbar {{ background: {PANEL}; border-top: 1px solid {EDGE};
                  border-bottom: 1px solid {EDGE}; }}
QFrame#transport {{ background: {PANEL}; }}
QFrame#panel {{ background: {PANEL}; border-right: 1px solid {EDGE}; }}
QFrame#divider {{ background: {LINE}; }}
QLabel#heading {{ font-weight: 600; }}
QLabel#dim {{ color: {DIM}; }}
QLabel#clock {{ background: {PANEL}; border-left: 1px solid {EDGE}; padding: 0 14px; }}
QLabel#pill {{ background: {RAISED}; color: {DIM}; border-radius: 8px; padding: 1px 8px; }}

QToolButton, QPushButton {{ background: {RAISED}; border: 1px solid {EDGE};
    border-radius: 5px; padding: 5px 9px; }}
QToolButton:hover, QPushButton:hover {{ background: {HOVER}; }}
QToolButton:pressed, QPushButton:pressed {{ background: {EDGE}; }}
QToolButton:disabled, QPushButton:disabled {{ color: {OFF}; background: {PANEL}; }}
QToolButton#flat {{ background: transparent; border-color: transparent; padding: 5px 6px; }}
QToolButton#flat:hover {{ background: {HOVER}; }}
QToolButton#flat:pressed {{ background: {EDGE}; }}
QToolButton#slim {{ background: transparent; border: none; padding: 0 4px; font-size: 11px; }}
QToolButton#slim:hover {{ background: {HOVER}; }}
QToolButton#caption, QToolButton#closer {{ background: transparent; border: none;
                                           border-radius: 0; padding: 0; }}
QToolButton#caption:hover {{ background: {HOVER}; }}
QToolButton#closer:hover {{ background: #c42b1c; }}
QToolButton#play {{ border-radius: 17px; padding: 0; }}
QToolButton#primary {{ background: {ACCENT}; color: white; font-weight: 600; }}
QToolButton#primary:hover {{ background: #5189f4; }}
QToolButton#primary:pressed {{ background: #2f66d0; }}
QToolButton#segment {{ background: {WINDOW}; border-radius: 0; color: {DIM}; }}
QToolButton#segment:hover {{ color: {TEXT}; }}
QToolButton#segment:checked {{ background: {ACCENT}; color: white; }}

QListWidget {{ background: {WINDOW}; border: 1px solid {EDGE}; border-radius: 5px;
               outline: none; }}
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {HOVER}; border-radius: 4px; min-height: 30px;
                               margin: 1px 2px; }}
QScrollBar::handle:vertical:hover {{ background: {OFF}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QStatusBar {{ background: {PANEL}; border-top: 1px solid {EDGE}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ font-size: 11px; }}
QProgressBar {{ background: {WINDOW}; border: 1px solid {EDGE}; border-radius: 4px;
                text-align: center; font-size: 10px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px; }}
"""


def apply(application):
    application.setStyle("Fusion")
    application.setFont(QFont("Segoe UI", 9))
    application.styleHints().setColorScheme(Qt.ColorScheme.Dark)   # title bar too
    palette = QPalette()
    for role, colour in ((QPalette.Window, WINDOW), (QPalette.Base, WINDOW),
                         (QPalette.AlternateBase, PANEL), (QPalette.Button, RAISED),
                         (QPalette.WindowText, TEXT), (QPalette.Text, TEXT),
                         (QPalette.ButtonText, TEXT), (QPalette.ToolTipBase, RAISED),
                         (QPalette.ToolTipText, TEXT), (QPalette.PlaceholderText, DIM),
                         (QPalette.Highlight, ACCENT), (QPalette.Accent, ACCENT),
                         (QPalette.HighlightedText, "#ffffff"), (QPalette.Link, ACCENT)):
        palette.setColor(role, QColor(colour))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor(OFF))
    application.setPalette(palette)
    application.setStyleSheet(STYLE)
    application.setWindowIcon(app_icon())