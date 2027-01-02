"""The parts of Blur Studio that Qt has no ready-made widget for."""
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QSizePolicy, QSlider,
                               QStyle, QStyledItemDelegate, QToolButton, QWidget)

import studio_theme as theme


def region_colour(kind, source):
    if source == "manual":
        return theme.MANUAL
    return theme.KINDS.get(kind, QColor(255, 255, 255))


def tool_button(text, icon=None, tip="", slot=None, name="", icon_only=False):
    """A button that never takes the keyboard, so Space always plays."""
    button = QToolButton()
    button.setText(text)
    button.setFocusPolicy(Qt.NoFocus)
    if name:
        button.setObjectName(name)
    if icon:
        button.setIcon(theme.icon(icon, "#ffffff" if name == "primary" else theme.TEXT))
        button.setIconSize(QSize(18, 18))
        button.setToolButtonStyle(Qt.ToolButtonIconOnly if icon_only
                                  else Qt.ToolButtonTextBesideIcon)
    button.setToolTip(tip)
    if slot:
        button.clicked.connect(lambda _checked=False: slot())
    return button


class PlayButton(QToolButton):
    """Shows the icon for its text, "Play" or "Pause"."""

    def __init__(self):
        super().__init__()
        self.setObjectName("play")
        self.setFocusPolicy(Qt.NoFocus)
        self.setFixedSize(34, 34)
        self.setIconSize(QSize(18, 18))
        self.icons = {"Play": theme.icon("play"), "Pause": theme.icon("pause")}
        self.setText("Play")

    def setText(self, text):
        super().setText(text)
        self.setIcon(self.icons[text])
        self.setToolTip(f"{text}  (Space)")


class Segmented(QWidget):
    """A few choices side by side, with the parts of QComboBox the window uses."""

    currentIndexChanged = Signal(int)

    def __init__(self, choices):
        """choices: (value, label, icon or None, tooltip)"""
        super().__init__()
        self.values = [choice[0] for choice in choices]
        self.group = QButtonGroup(self)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        for index, (_value, label, icon, tip) in enumerate(choices):
            button = tool_button(label, icon, tip, name="segment")
            button.setCheckable(True)
            self.group.addButton(button, index)
            row.addWidget(button)
        self.group.button(0).setChecked(True)
        self.group.idToggled.connect(
            lambda index, on: self.currentIndexChanged.emit(index) if on else None)

    def currentIndex(self):
        return self.group.checkedId()

    def setCurrentIndex(self, index):
        self.group.button(index).setChecked(True)

    def setLabel(self, index, text):
        self.group.button(index).setText(text)

    def currentText(self):
        return self.values[self.currentIndex()]

    def setCurrentText(self, value):
        if value in self.values:
            self.setCurrentIndex(self.values.index(value))


class ElidedLabel(QLabel):
    """One line that shortens to fit instead of widening the window."""

    def __init__(self):
        super().__init__()
        self.setObjectName("dim")
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setPen(QColor(theme.DIM))
        painter.drawText(self.rect(), Qt.AlignVCenter | Qt.AlignLeft,
                         self.fontMetrics().elidedText(self.text(), Qt.ElideRight,
                                                       self.width()))


class Timeline(QSlider):
    """The seek bar, with every region drawn where it blurs: plates above faces."""

    RULER = 18
    PAD = 10
    STEPS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600)

    def __init__(self):
        super().__init__(Qt.Horizontal)
        self.setFixedHeight(66)
        self.setFocusPolicy(Qt.NoFocus)
        self.fps = 30.0
        self.regions = []
        self.markers = []
        self.selection = set()
        self.shown = set()          # regions on the picture right now

    def show_regions(self, regions, selection, markers, fps, shown=()):
        self.regions, self.selection = regions, set(selection)
        self.shown = set(shown)
        self.markers, self.fps = markers, fps or 30.0
        self.update()

    def _x(self, frame):
        span = max(1, self.maximum() - self.minimum())
        return self.PAD + (self.width() - 2 * self.PAD) * (frame - self.minimum()) / span

    def _seek(self, x):
        part = (x - self.PAD) / max(1, self.width() - 2 * self.PAD)
        self.setValue(round(self.minimum()
                            + max(0.0, min(1.0, part)) * (self.maximum() - self.minimum())))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._seek(event.position().x())

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self._seek(event.position().x())

    def mouseReleaseEvent(self, event):
        event.accept()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.WINDOW))
        lane = (self.height() - self.RULER - 8) / 2
        tops = {"plate": self.RULER + 2, "face": self.RULER + 5 + lane}
        for top in tops.values():
            painter.fillRect(QRectF(self.PAD, top, self.width() - 2 * self.PAD, lane),
                             QColor(theme.PANEL))
        if not self.isEnabled():
            return
        self._paint_ruler(painter)

        for chosen in (False, True):       # selected ones last, on top
            for index, event in enumerate(self.regions):
                if (index in self.selection) != chosen:
                    continue
                left = self._x(event["start"] * self.fps)
                right = self._x(event.get("blur_until", event["end"]) * self.fps)
                bar = QRectF(left, tops.get(event["kind"], tops["plate"]),
                             max(2.0, right - left), lane)
                colour = QColor(region_colour(event["kind"], event.get("source", "auto")))
                on_screen = index in self.shown
                colour.setAlpha(255 if chosen or on_screen else 165)
                painter.fillRect(bar, colour)
                if chosen or on_screen:
                    painter.setPen(QPen(QColor(255, 255, 255, 255 if chosen else 170), 1))
                    painter.drawRect(bar.adjusted(-1, -1, 0, 0))

        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        for marker in self.markers:
            x = self._x(marker["t"] * self.fps)
            colour = QColor(theme.KINDS.get(marker["kind"], QColor(theme.TEXT)))
            if marker.get("done"):
                colour.setAlpha(80)
            painter.setBrush(colour)
            painter.drawPolygon(QPolygonF([QPointF(x - 4, self.RULER - 6),
                                           QPointF(x + 4, self.RULER - 6),
                                           QPointF(x, self.RULER + 1)]))
        x = self._x(self.value())
        painter.setBrush(Qt.white)
        painter.drawPolygon(QPolygonF([QPointF(x - 6, 0), QPointF(x + 6, 0),
                                       QPointF(x + 6, 6), QPointF(x, 12),
                                       QPointF(x - 6, 6)]))
        painter.fillRect(QRectF(x - 0.75, 8, 1.5, self.height() - 8), Qt.white)

    def _paint_ruler(self, painter):
        font = QFont(self.font())
        font.setPixelSize(10)
        painter.setFont(font)
        seconds = max(1e-6, (self.maximum() - self.minimum()) / self.fps)
        room = max(1.0, (self.width() - 2 * self.PAD) / 75)       # labels that fit
        step = next((s for s in self.STEPS if seconds / s <= room), self.STEPS[-1])
        for at in range(0, int(seconds) + 1, step):
            x = self._x(at * self.fps)
            painter.setPen(QColor(theme.LINE))
            painter.drawLine(QPointF(x, 3), QPointF(x, self.RULER - 1))
            painter.setPen(QColor(theme.DIM))
            hours, rest = divmod(at, 3600)
            text = (f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours
                    else f"{rest // 60}:{rest % 60:02d}")
            if x + 45 < self.width():
                painter.drawText(QPointF(x + 4, 11), text)


class RegionDelegate(QStyledItemDelegate):
    """A region as a row: colour, start time, kind, and how long it lasts.

    Rows in `shown` are outlined: they are on the picture right now.
    """

    shown = frozenset()

    def sizeHint(self, _option, _index):
        return QSize(100, 42)

    def paint(self, painter, option, index):
        row = index.data(Qt.UserRole)
        if not row:
            return super().paint(painter, option, index)
        painter.save()
        chosen = bool(option.state & QStyle.State_Selected)
        if chosen:
            painter.fillRect(option.rect, QColor(48, 72, 122))
        elif option.state & QStyle.State_MouseOver:
            painter.fillRect(option.rect, QColor(theme.PANEL))
        area = QRectF(option.rect)
        painter.fillRect(QRectF(area.left(), area.top() + 5, 4, area.height() - 10),
                         region_colour(row["kind"], row["source"]))
        if index.row() in self.shown:
            painter.setPen(QPen(region_colour(row["kind"], row["source"]), 2))
            painter.drawRect(area.adjusted(1, 1, -1, -1))
        area.adjust(14, 4, -10, -4)
        bold = QFont(option.font)
        bold.setWeight(QFont.DemiBold)
        painter.setFont(bold)
        painter.setPen(QColor("#ffffff" if chosen else theme.TEXT))
        painter.drawText(area, Qt.AlignTop | Qt.AlignLeft, row["start"])
        painter.setFont(option.font)
        painter.drawText(area, Qt.AlignTop | Qt.AlignRight, row["duration"])
        painter.setPen(QColor("#c3cfe8" if chosen else theme.DIM))
        painter.drawText(area, Qt.AlignBottom | Qt.AlignLeft, row["detail"])
        painter.restore()