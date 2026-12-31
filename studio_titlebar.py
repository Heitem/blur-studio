"""A title bar that holds the menus, on a window Windows still treats as normal.

Only the caption is taken over: the real frame stays, and with it the shadow,
resizing, snapping, double-click to maximise and the right-click window menu.
"""
import ctypes
from ctypes import wintypes

from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenuBar, QSizePolicy, QToolButton, QWidget

import studio_theme as theme

WM_NCCALCSIZE, WM_NCHITTEST = 0x0083, 0x0084
HTCLIENT, HTCAPTION, HTTOP = 1, 2, 12
SM_CXSIZEFRAME, SM_CXPADDEDBORDER = 32, 92
FRAME_CHANGED = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020   # and move, size, order nothing


def _user32():
    user32 = ctypes.WinDLL("user32")
    user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                                      wintypes.LPARAM]
    user32.DefWindowProcW.restype = ctypes.c_ssize_t
    user32.GetDpiForWindow.argtypes = [wintypes.HWND]
    user32.IsZoomed.argtypes = [wintypes.HWND]
    user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND] + [ctypes.c_int] * 4 \
        + [wintypes.UINT]
    return user32


class TitleBar(QWidget):
    HEIGHT = 32

    def __init__(self, window, native):
        super().__init__(window)
        self.window_ = window
        self.setObjectName("titlebar")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setFixedHeight(self.HEIGHT)
        self.user32 = _user32() if native else None
        logo = QLabel()
        logo.setPixmap(theme.app_icon().pixmap(QSize(18, 18), window.devicePixelRatio()))
        self.menus = QMenuBar()
        self.menus.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.title = QLabel(window.windowTitle(), self)
        self.title.setObjectName("dim")
        self.title.setAttribute(Qt.WA_TransparentForMouseEvents)
        window.windowTitleChanged.connect(self._set_title)

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(logo)
        row.addWidget(self.menus)
        row.addStretch(1)
        self.buttons = []
        for name, tip, slot in (("minimise", "Minimise", window.showMinimized),
                                ("maximise", "Maximise", self.toggle),
                                ("close", "Close", window.close)):
            button = QToolButton()
            button.setObjectName("closer" if name == "close" else "caption")
            button.setIcon(theme.icon(name))
            button.setIconSize(QSize(16, 16))
            button.setToolTip(tip)
            button.setFocusPolicy(Qt.NoFocus)
            button.setFixedSize(46, self.HEIGHT)
            button.setVisible(native)
            button.clicked.connect(lambda _checked=False, run=slot: run())
            row.addWidget(button)
            self.buttons.append(button)

    def _set_title(self, text):
        self.title.setText(text)
        self._place_title()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_title()

    def _place_title(self):
        """Centred in the window, or in what is left when the menus are in the way."""
        self.title.adjustSize()
        left = self.menus.geometry().right() + 12
        right = self.buttons[0].x() if self.buttons[0].isVisible() else self.width()
        x = max(left, (self.width() - self.title.width()) // 2)
        self.title.move(x, (self.height() - self.title.height()) // 2)
        self.title.setVisible(x + self.title.width() < right)

    def toggle(self):
        if self.window_.isMaximized():
            self.window_.showNormal()
        else:
            self.window_.showMaximized()

    def update_state(self):
        full = self.window_.isMaximized()
        self.buttons[1].setIcon(theme.icon("restore" if full else "maximise"))
        self.buttons[1].setToolTip("Restore" if full else "Maximise")

    def install(self):
        """Have Windows ask again for the frame, now without its caption."""
        if self.user32:
            self.user32.SetWindowPos(int(self.window_.winId()), None, 0, 0, 0, 0,
                                     FRAME_CHANGED)

    def _border(self, handle):
        dpi = self.user32.GetDpiForWindow(handle)
        return (self.user32.GetSystemMetricsForDpi(SM_CXSIZEFRAME, dpi)
                + self.user32.GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi))

    def handle(self, address):
        """The answer to a Windows message, or None to leave it to Qt."""
        if not self.user32:
            return None
        message = wintypes.MSG.from_address(address)
        if message.message == WM_NCCALCSIZE and message.wParam:
            area = wintypes.RECT.from_address(message.lParam)
            top = area.top
            self.user32.DefWindowProcW(message.hWnd, message.message, message.wParam,
                                       message.lParam)
            # Maximised windows hang over the screen edge by one border
            area.top = top + (self._border(message.hWnd)
                              if self.user32.IsZoomed(message.hWnd) else 0)
            return 0
        if message.message == WM_NCHITTEST:
            return self._hit(message)
        return None

    def _hit(self, message):
        found = self.user32.DefWindowProcW(message.hWnd, message.message, message.wParam,
                                           message.lParam)
        if found not in (HTCLIENT, HTCAPTION):
            return found
        point = wintypes.POINT(ctypes.c_short(message.lParam & 0xFFFF).value,
                               ctypes.c_short((message.lParam >> 16) & 0xFFFF).value)
        self.user32.ScreenToClient(wintypes.HWND(message.hWnd), ctypes.byref(point))
        ratio = self.window_.devicePixelRatioF()
        if not self.window_.isMaximized() and point.y < self._border(message.hWnd) // 2:
            return HTTOP
        spot = QPoint(int(point.x / ratio), int(point.y / ratio))
        if not self.rect().contains(spot):
            return HTCLIENT
        child = self.childAt(spot)
        if child is self.menus:
            return HTCLIENT if self.menus.actionAt(
                self.menus.mapFrom(self, spot)) else HTCAPTION
        return HTCLIENT if child in self.buttons else HTCAPTION