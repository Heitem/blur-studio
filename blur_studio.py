"""Blur Studio - watch a video, find plates automatically or point at them by hand.

The detection, tracking and rendering all belong to blur_privacy; this is a way to
look at what it found, disagree with it, and fix the result. Everything it writes
is an ordinary blur report, so a file edited here still renders from the command
line, and a report made on the command line still opens here.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QRectF, QPointF
from PySide6.QtGui import (QAction, QColor, QImage, QKeySequence, QPainter, QPen,
                           QPixmap, QShortcut)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox,
                               QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QSlider,
                               QVBoxLayout, QWidget)

import blur_privacy as bp

HERE = Path(__file__).resolve().parent
KIND_COLOUR = {"plate": QColor(80, 190, 255), "face": QColor(255, 170, 60)}
MANUAL_COLOUR = QColor(120, 255, 140)


def timecode(seconds):
    seconds = max(0.0, float(seconds))
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    hundredths = int((seconds - int(seconds)) * 100)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}.{hundredths:02d}"
    return f"{minutes}:{secs:02d}.{hundredths:02d}"


class Video:
    """Frame-accurate reader. Rolls forward for near seeks, jumps for far ones."""

    def __init__(self, path):
        self.path = str(path)
        self.capture = cv2.VideoCapture(self.path)
        if not self.capture.isOpened():
            raise IOError(f"Could not open {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.index = -1
        self.frame = None

    def advance(self):
        ok, frame = self.capture.read()
        if not ok:
            return None
        self.index += 1
        self.frame = frame
        return frame

    def at(self, index):
        index = max(0, min(int(index), max(0, self.count - 1)))
        if index == self.index and self.frame is not None:
            return self.frame
        # A seek costs a keyframe jump and a re-decode, so stepping is much
        # cheaper whenever the target is only a little way ahead
        if 0 < index - self.index <= 16:
            while self.index < index:
                if self.advance() is None:
                    break
            return self.frame
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.capture.read()
        if not ok:
            return self.frame
        self.index, self.frame = index, frame
        return frame

    def release(self):
        self.capture.release()


class Regions:
    """The blur report, as something that can be drawn and edited."""

    def __init__(self):
        self.report = {}
        self.events = []
        self.edited = []          # spans touched by hand, for patching

    def load(self, path):
        with open(path) as handle:
            self.report = json.load(handle)
        self.events = self.report.get("events", [])
        self.edited = []

    def blank(self, video):
        self.report = {
            "video": video.path,
            "output": None,
            "faces_enabled": True,
            "plates_enabled": True,
            "sample_interval": 0,
            "events": [],
            "scan": {"width": video.width, "height": video.height,
                     "fps": video.fps, "frame_count": video.count,
                     "sample_interval": 0},
            "analysed": [],
            "skipped": [],
        }
        self.events = self.report["events"]
        self.edited = []

    def at(self, timestamp):
        """Every region visible at this moment, as (event index, box)."""
        shown = []
        for index, event in enumerate(self.events):
            start = event.get("start", 0.0)
            end = event.get("blur_until", event.get("end", start))
            if not start - 0.05 <= timestamp <= end + 0.05:
                continue
            box = self._box_at(event, timestamp)
            if box:
                shown.append((index, box))
        return shown

    @staticmethod
    def _box_at(event, timestamp):
        points = event.get("points") or []
        if not points:
            return list(event.get("region") or [])
        before = after = None
        for point in points:
            if point["t"] <= timestamp and (before is None or point["t"] > before["t"]):
                before = point
            if point["t"] >= timestamp and (after is None or point["t"] < after["t"]):
                after = point
        if before and after and after["t"] > before["t"]:
            # Between two sampled frames the renderer follows the subject with
            # optical flow. A straight line between the two boxes is not what it
            # will do exactly, but it shows the right place within a few pixels.
            span = after["t"] - before["t"]
            k = (timestamp - before["t"]) / span
            return [b + (a - b) * k
                    for b, a in zip(before["region"], after["region"])]
        chosen = before or after
        return list(chosen["region"])

    def add(self, event):
        self.events.append(event)
        self.events.sort(key=lambda item: item["start"])
        self._mark(event)
        return self.events.index(event)

    def remove(self, index):
        if 0 <= index < len(self.events):
            self._mark(self.events[index])
            del self.events[index]

    def replace_box(self, index, box):
        event = self.events[index]
        event["region"] = [float(v) for v in box]
        for point in event.get("points") or []:
            point["region"] = [float(v) for v in box]
        self._mark(event)

    def _mark(self, event):
        self.edited.append((event.get("start", 0.0),
                            event.get("blur_until", event.get("end", 0.0))))

    def edited_spans(self, pad=1.0):
        """Merged time ranges that were changed, widened a little for context."""
        if not self.edited:
            return []
        spans = sorted((max(0.0, a - pad), b + pad) for a, b in self.edited)
        merged = [list(spans[0])]
        for start, end in spans[1:]:
            if start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return merged

    def save(self, path):
        self.report["events"] = self.events
        self.report["summary"] = {
            "face_regions": sum(1 for e in self.events if e["kind"] == "face"),
            "plate_regions": sum(1 for e in self.events if e["kind"] == "plate"),
            "blurred_seconds": round(
                sum(e.get("duration", 0.0) for e in self.events), 2),
            "hand_edited": sum(1 for e in self.events
                               if e.get("source") == "manual"),
        }
        with open(path, "w") as handle:
            json.dump(self.report, handle, indent=2)


class Canvas(QWidget):
    """Shows the frame and the boxes on it, and lets them be drawn and moved."""

    snapRequested = Signal(float, float)
    boxDrawn = Signal(QRectF)
    picked = Signal(int, bool)          # index, and whether to add to the selection
    boxMoved = Signal(int, QRectF)

    HANDLE = 9

    def __init__(self):
        super().__init__()
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)
        self.pixmap = None
        self.source = (0, 0)
        self.boxes = []
        self.selected = -1              # the one with handles, that drags
        self.marked = set()             # everything selected, including that one
        self.adding = False
        self._scale = 1.0
        self._origin = QPointF(0, 0)
        self._drag = None
        self._press = None

    def show_frame(self, frame):
        if frame is None:
            self.pixmap = None
            self.update()
            return
        height, width = frame.shape[:2]
        self.source = (width, height)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888)
        self.pixmap = QPixmap.fromImage(image.copy())
        self.update()

    def show_boxes(self, boxes, selected=-1, marked=()):
        self.boxes = boxes
        self.selected = selected
        self.marked = set(marked)
        self.update()

    # -- coordinate mapping -------------------------------------------------
    def _fit(self):
        if not self.pixmap:
            return 1.0, QPointF(0, 0)
        source_w, source_h = self.source
        scale = min(self.width() / source_w, self.height() / source_h)
        origin = QPointF((self.width() - source_w * scale) / 2,
                         (self.height() - source_h * scale) / 2)
        return scale, origin

    def to_source(self, point):
        return QPointF((point.x() - self._origin.x()) / self._scale,
                       (point.y() - self._origin.y()) / self._scale)

    def to_view(self, box):
        x1, y1, x2, y2 = box
        return QRectF(self._origin.x() + x1 * self._scale,
                      self._origin.y() + y1 * self._scale,
                      (x2 - x1) * self._scale, (y2 - y1) * self._scale)

    # -- painting -----------------------------------------------------------
    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 28))
        if not self.pixmap:
            painter.setPen(QColor(150, 150, 160))
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "Open a video to begin  (Ctrl+O)")
            return
        self._scale, self._origin = self._fit()
        target = QRectF(self._origin.x(), self._origin.y(),
                        self.source[0] * self._scale, self.source[1] * self._scale)
        painter.drawPixmap(target, self.pixmap, QRectF(self.pixmap.rect()))

        for index, kind, source, box in self.boxes:
            colour = (MANUAL_COLOUR if source == "manual"
                      else KIND_COLOUR.get(kind, QColor(255, 255, 255)))
            chosen = index == self.selected
            picked = chosen or index in self.marked
            painter.setPen(QPen(colour, 3 if picked else 2,
                                Qt.SolidLine if picked else Qt.DashLine))
            rect = self.to_view(box)
            painter.drawRect(rect)
            if chosen:
                painter.setBrush(colour)
                for corner in self._corners(rect):
                    painter.drawRect(QRectF(corner.x() - self.HANDLE / 2,
                                            corner.y() - self.HANDLE / 2,
                                            self.HANDLE, self.HANDLE))
                painter.setBrush(Qt.NoBrush)

        if self._drag and self._drag[0] == "new":
            painter.setPen(QPen(MANUAL_COLOUR, 2, Qt.DotLine))
            painter.drawRect(QRectF(self._drag[1], self._drag[2]).normalized())

    @staticmethod
    def _corners(rect):
        return [rect.topLeft(), rect.topRight(),
                rect.bottomLeft(), rect.bottomRight()]

    # -- interaction --------------------------------------------------------
    def mousePressEvent(self, event):
        if not self.pixmap or event.button() != Qt.LeftButton:
            return
        self._press = event.position()
        if self.adding:
            self._drag = ("new", event.position(), event.position())
            return
        additive = bool(event.modifiers() & Qt.ControlModifier)
        for index, _kind, _source, box in reversed(self.boxes):
            rect = self.to_view(box)
            for number, corner in enumerate(self._corners(rect)):
                if (corner - event.position()).manhattanLength() <= self.HANDLE:
                    self._drag = ("resize", index, number, list(box))
                    self.picked.emit(index, additive)
                    return
            if rect.contains(event.position()):
                self._drag = ("move", index, self.to_source(event.position()),
                              list(box))
                self.picked.emit(index, additive)
                return
        self.picked.emit(-1, additive)

    def mouseMoveEvent(self, event):
        if not self._drag:
            return
        mode = self._drag[0]
        if mode == "new":
            self._drag = ("new", self._drag[1], event.position())
        elif mode == "move":
            _mode, index, grabbed, original = self._drag
            now = self.to_source(event.position())
            dx, dy = now.x() - grabbed.x(), now.y() - grabbed.y()
            self._live(index, [original[0] + dx, original[1] + dy,
                               original[2] + dx, original[3] + dy])
        elif mode == "resize":
            _mode, index, corner, original = self._drag
            now = self.to_source(event.position())
            box = list(original)
            if corner in (0, 2):
                box[0] = now.x()
            else:
                box[2] = now.x()
            if corner in (0, 1):
                box[1] = now.y()
            else:
                box[3] = now.y()
            self._live(index, [min(box[0], box[2]), min(box[1], box[3]),
                               max(box[0], box[2]), max(box[1], box[3])])
        self.update()

    def _live(self, index, box):
        self.boxes = [(i, k, s, box if i == index else b)
                      for i, k, s, b in self.boxes]

    def mouseReleaseEvent(self, event):
        if not self._drag:
            return
        mode = self._drag[0]
        if mode == "new":
            start = self.to_source(self._drag[1])
            rect = QRectF(start, self.to_source(event.position())).normalized()
            if (event.position() - self._press).manhattanLength() < 6:
                self.snapRequested.emit(start.x(), start.y())
            elif rect.width() > 4 and rect.height() > 4:
                self.boxDrawn.emit(rect)
        else:
            index = self._drag[1]
            for i, _kind, _source, box in self.boxes:
                if i == index:
                    self.boxMoved.emit(index, QRectF(box[0], box[1],
                                                     box[2] - box[0],
                                                     box[3] - box[1]))
                    break
        self._drag = None
        self.update()


class Command(QThread):
    """Runs blur_privacy as a child process and relays what it prints."""

    line = Signal(str)
    ended = Signal(int)

    def __init__(self, arguments):
        super().__init__()
        self.arguments = arguments
        self.process = None

    def run(self):
        self.process = subprocess.Popen(
            [sys.executable, str(HERE / "blur_privacy.py")] + self.arguments,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", bufsize=1, cwd=str(HERE))
        for text in self.process.stdout:
            self.line.emit(text.rstrip())
        self.ended.emit(self.process.wait())

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()


class Snap(QThread):
    """Turns a click into a tracked region, using the pipeline's own detector."""

    ready = Signal(dict)
    failed = Signal(str)
    note = Signal(str)

    detectors = None

    def __init__(self, video_path, frame_index, point, kind, cfg, hold):
        super().__init__()
        self.video_path = video_path
        self.frame_index = int(frame_index)
        self.point = point
        self.kind = kind
        self.cfg = cfg
        self.hold = float(hold)

    def run(self):
        try:
            if Snap.detectors is None:
                self.note.emit("Loading detectors (first time only)...")
                Snap.detectors = bp.load_detectors(self.cfg)
            capture = cv2.VideoCapture(self.video_path)
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            capture.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
            ok, frame = capture.read()
            if not ok:
                self.failed.emit("Could not read that frame")
                return
            height, width = frame.shape[:2]
            box = self._find(frame, width, height)
            self.note.emit("Following it through the shot...")
            points = self._track(capture, frame, box, fps, total, width, height)
            capture.release()
            points.sort(key=lambda point: point["frame"])
            first, last = points[0]["t"], points[-1]["t"]
            self.ready.emit({
                "kind": self.kind, "start": round(first, 3), "end": round(last, 3),
                "region": [float(v) for v in box], "count": len(points),
                "max_score": 1.0, "source": "manual", "points": points,
                "blur_until": round(last, 3), "duration": round(last - first, 3),
            })
        except Exception as error:            # a window must not die over this
            self.failed.emit(str(error))

    def _find(self, frame, width, height):
        """A tight box on whatever was clicked, or a plausible one if unsure.

        The detectors run on the whole frame, not on a crop around the click.
        Both of them tile the image and size their tiles for a full frame, so a
        small crop arrives hugely magnified and they lock onto a piece of the
        subject: clicking a 110x42 plate that way returned 23x20, a fragment too
        small for the tracker to hold on to. On the whole frame the box is the
        one the automatic pass would have drawn, which is the point.
        """
        face_net, plate_net, _context, text_net = Snap.detectors
        cx, cy = self.point
        if self.kind == "plate":
            found = bp.detect_plates(plate_net, frame, self.cfg, None)
        else:
            found = bp.detect_faces(face_net, frame, self.cfg, None)

        best = None
        near = max(width * 0.05, 80)
        for box, score in found:
            box = [float(v) for v in box]
            inside = box[0] <= cx <= box[2] and box[1] <= cy <= box[3]
            away = ((box[0] + box[2]) / 2 - cx) ** 2 + ((box[1] + box[3]) / 2 - cy) ** 2
            if not inside and away > near ** 2:
                continue
            rank = (0 if inside else 1, away, -float(score))
            if best is None or rank < best[0]:
                best = (rank, box)
        if best:
            box = best[1]
            if self.kind == "plate":
                box, _grown = bp.complete_plate_box(text_net, frame, box, self.cfg,
                                                    (width, height))
            self.note.emit("Snapped to a detected " + self.kind)
            return bp.clamp(box, width, height)

        if self.kind == "plate" and text_net is not None:
            box = self._by_text(frame, width, height)
            if box:
                self.note.emit("No detection there - snapped to the text on it")
                return box

        self.note.emit("Nothing found there - placed a box you can resize")
        half_w = max(24.0, width * 0.022)
        return [cx - half_w, cy - half_w / 2.6, cx + half_w, cy + half_w / 2.6]

    def _by_text(self, frame, width, height):
        """Ask the text pass about a vehicle-shaped patch around the click.

        plate_text_on expects a carrier box and looks in the band where a plate
        sits on it, so the click is placed at the depth a plate is usually found
        (0.72 of the way down, from the survey in blur_privacy) and a carrier is
        invented around it.
        """
        _face, _plate, _context, text_net = Snap.detectors
        cx, cy = self.point
        carrier_h = max(160.0, height * 0.3)
        carrier_w = max(220.0, width * 0.18)
        top = cy - carrier_h * 0.72
        carrier = bp.clamp([cx - carrier_w / 2, top,
                            cx + carrier_w / 2, top + carrier_h], width, height)
        rows = bp.plate_text_on(text_net, frame, carrier, self.cfg, (width, height))
        best = None
        for box, _score in rows:
            away = ((box[0] + box[2]) / 2 - cx) ** 2 + ((box[1] + box[3]) / 2 - cy) ** 2
            if best is None or away < best[0]:
                best = (away, box)
        if not best:
            return None
        box, _grown = bp.complete_plate_box(text_net, frame, best[1], self.cfg,
                                            (width, height), from_text=True)
        return bp.clamp(box, width, height)

    def _track(self, capture, frame, box, fps, total, width, height):
        """Follow the region forwards and back with the pipeline's own tracker.

        The window is decoded once, in order, and kept as greyscale. Seeking to
        each frame instead cost a keyframe jump per step and made backwards
        tracking crawl; greyscale keeps a 60-frame window of 2560x1314 near
        200MB rather than 600.
        """
        span = max(1, int(round(self.hold * fps)))
        first = max(0, self.frame_index - span)
        last = min(total - 1, self.frame_index + span) if total else self.frame_index + span

        greys = {}
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        for index in range(first, last + 1):
            ok, other = capture.read()
            if not ok:
                break
            greys[index] = cv2.cvtColor(other, cv2.COLOR_BGR2GRAY)
        greys[self.frame_index] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        points = [{"t": round(self.frame_index / fps, 3),
                   "frame": self.frame_index, "region": [float(v) for v in box]}]
        for direction in (1, -1):
            region = list(box)
            index = self.frame_index
            while True:
                nxt = index + direction
                if nxt not in greys or index not in greys:
                    break
                moved = bp.track_region(greys[index], greys[nxt], region)
                if moved is None:
                    break
                region = bp.clamp(moved, width, height)
                points.append({"t": round(nxt / fps, 3), "frame": nxt,
                               "region": [float(v) for v in region]})
                index = nxt
        return points


class Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Blur Studio")
        self.resize(1400, 880)
        self.video = None
        self.regions = Regions()
        self.report_path = None
        self.cfg = bp.load_config(HERE / "project_config.json")["privacy"]
        self.job = None
        self.snapper = None
        self.selected = -1          # the region with handles, that drags
        self.selection = []         # every selected region, in list order
        self.pending_report = None

        self.canvas = Canvas()
        self.canvas.snapRequested.connect(self.snap_at)
        self.canvas.boxDrawn.connect(self.box_drawn)
        self.canvas.picked.connect(self.pick)
        self.canvas.boxMoved.connect(self.box_moved)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.slider_moved)
        self.clock = QLabel("0:00.00 / 0:00.00")
        self.clock.setMinimumWidth(230)

        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)

        self.back_5s = self._transport_button(
            "<< 5s", "Back five seconds  (Shift+Left)", lambda: self.skip(-5))
        self.back_1s = self._transport_button(
            "< 1s", "Back one second  (Ctrl+Left)", lambda: self.skip(-1))
        self.back_frame = self._transport_button(
            "< Frame", "Previous frame  (Left)", lambda: self.step(-1))
        self.next_frame_button = self._transport_button(
            "Frame >", "Next frame  (Right)", lambda: self.step(1))
        self.forward_1s = self._transport_button(
            "1s >", "Forward one second  (Ctrl+Right)", lambda: self.skip(1))
        self.forward_5s = self._transport_button(
            "5s >>", "Forward five seconds  (Shift+Right)", lambda: self.skip(5))

        self.mode = QComboBox()
        self.mode.addItems(["Select / edit", "Add blur"])
        self.mode.currentIndexChanged.connect(
            lambda index: setattr(self.canvas, "adding", index == 1))
        self.kind = QComboBox()
        self.kind.addItems(["plate", "face"])
        self.hold = QDoubleSpinBox()
        self.hold.setRange(0.1, 10.0)
        self.hold.setValue(1.0)
        self.hold.setSingleStep(0.5)
        self.hold.setSuffix(" s each way")

        self.events_list = QListWidget()
        self.events_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.events_list.currentRowChanged.connect(self.list_picked)
        self.events_list.itemSelectionChanged.connect(self.list_selection_changed)
        self.delete_button = QPushButton("Delete selected  (Del)")
        self.delete_button.clicked.connect(self.delete_selected)
        select_all = QPushButton("Select all")
        select_all.clicked.connect(self.select_all)
        self.select_all_button = select_all
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.log = QLabel("")
        self.log.setWordWrap(True)
        self.log.setStyleSheet("color:#99a0aa;")

        self._build_layout()
        self._build_actions()
        self.statusBar().showMessage("Open a video to begin")

    def _transport_button(self, text, tip, slot):
        button = QPushButton(text)
        button.setToolTip(tip)
        button.setFixedWidth(84)
        button.clicked.connect(slot)
        return button

    def _build_layout(self):
        transport = QHBoxLayout()
        for widget in (self.back_5s, self.back_1s, self.back_frame,
                       self.play_button, self.next_frame_button,
                       self.forward_1s, self.forward_5s,
                       self.slider, self.clock):
            transport.addWidget(widget)

        tools = QHBoxLayout()
        tools.addWidget(QLabel("Mode:"))
        tools.addWidget(self.mode)
        tools.addWidget(QLabel("Kind:"))
        tools.addWidget(self.kind)
        tools.addWidget(QLabel("Follow for:"))
        tools.addWidget(self.hold)
        tools.addStretch(1)

        left = QVBoxLayout()
        left.addWidget(self.canvas, 1)
        left.addLayout(transport)
        left.addLayout(tools)
        left.addWidget(self.progress)
        left.addWidget(self.log)

        right = QVBoxLayout()
        right.addWidget(QLabel("Blur regions   (Ctrl-click or Shift-click for several)"))
        right.addWidget(self.events_list, 1)
        right.addWidget(self.select_all_button)
        right.addWidget(self.delete_button)

        panel = QWidget()
        panel.setLayout(right)
        panel.setFixedWidth(320)

        row = QHBoxLayout()
        row.addLayout(left, 1)
        row.addWidget(panel)
        holder = QWidget()
        holder.setLayout(row)
        self.setCentralWidget(holder)

    def _build_actions(self):
        bar = self.menuBar()
        files = bar.addMenu("&File")
        self._action(files, "Open video...", "Ctrl+O", self.open_video)
        self._action(files, "Load report...", "Ctrl+L", self.load_report)
        self._action(files, "Save report", "Ctrl+S", self.save_report)
        self._action(files, "Save report as...", "Ctrl+Shift+S",
                     lambda: self.save_report(ask=True))

        find = bar.addMenu("&Detect")
        self._action(find, "Analyse whole video", None, self.analyse_all)
        self._action(find, "Analyse the next 15 seconds", "Ctrl+R", self.analyse_here)
        self._action(find, "Stop", None, self.stop_job)

        out = bar.addMenu("&Render")
        self._action(out, "Render the whole video...", None, self.render_all)
        self._action(out, "Patch edited scenes into a render...", None, self.patch)

        QShortcut(QKeySequence(Qt.Key_Space), self, self.toggle_play)
        QShortcut(QKeySequence(Qt.Key_Left), self, lambda: self.step(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, lambda: self.step(1))
        QShortcut(QKeySequence("Ctrl+Left"), self, lambda: self.skip(-1))
        QShortcut(QKeySequence("Ctrl+Right"), self, lambda: self.skip(1))
        QShortcut(QKeySequence("Shift+Left"), self, lambda: self.skip(-5))
        QShortcut(QKeySequence("Shift+Right"), self, lambda: self.skip(5))
        QShortcut(QKeySequence(Qt.Key_Delete), self, self.delete_selected)
        QShortcut(QKeySequence("A"), self, lambda: self.mode.setCurrentIndex(
            0 if self.mode.currentIndex() else 1))

    def _action(self, menu, text, shortcut, slot):
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    # -- files --------------------------------------------------------------
    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video", "",
            "Video files (*.mp4 *.mov *.mkv *.avi);;All files (*)")
        if not path:
            return
        self.timer.stop()
        if self.video:
            self.video.release()
        try:
            self.video = Video(path)
        except IOError as error:
            QMessageBox.critical(self, "Blur Studio", str(error))
            return
        self.regions.blank(self.video)
        self.report_path = None
        self.selection, self.selected = [], -1
        self.slider.setEnabled(True)
        self.slider.setRange(0, max(0, self.video.count - 1))
        self.slider.setValue(0)
        self.show_index(0)
        self.refresh_list()
        beside = Path(path).with_name(f"blur_report_{Path(path).stem}.json")
        if beside.exists():
            self._read_report(beside)
        self.statusBar().showMessage(
            f"{Path(path).name}   {self.video.width}x{self.video.height}   "
            f"{self.video.fps:.2f} fps   {self.video.count} frames")

    def load_report(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load blur report", "",
                                              "Blur report (*.json);;All files (*)")
        if path:
            self._read_report(Path(path))

    def _read_report(self, path):
        try:
            self.regions.load(path)
        except Exception as error:
            QMessageBox.critical(self, "Blur Studio",
                                 f"Could not read report:\n{error}")
            return
        self.report_path = path
        self.selection, self.selected = [], -1
        self.refresh_list()
        self.redraw()
        self.note(f"Loaded {len(self.regions.events)} regions from {path.name}")

    def save_report(self, ask=False):
        if not self.video:
            return
        path = self.report_path
        if ask or path is None:
            suggested = str(Path(self.video.path).with_name(
                f"blur_report_{Path(self.video.path).stem}.json"))
            chosen, _ = QFileDialog.getSaveFileName(self, "Save blur report",
                                                    suggested, "Blur report (*.json)")
            if not chosen:
                return
            path = Path(chosen)
        self.regions.save(path)
        self.report_path = path
        self.note(f"Saved {len(self.regions.events)} regions to {path.name}")

    # -- playback -----------------------------------------------------------
    def show_index(self, index):
        if not self.video:
            return
        self.canvas.show_frame(self.video.at(index))
        # The frame actually shown can differ from the one asked for, at the ends
        # of the file or when a decode falls short, and the slider has to agree
        # with the picture or the next step is measured from the wrong place
        self.slider.blockSignals(True)
        self.slider.setValue(self.video.index)
        self.slider.blockSignals(False)
        self.redraw()
        self.update_clock()

    def update_clock(self):
        total = self.video.count / self.video.fps if self.video.fps else 0
        self.clock.setText(f"{timecode(self.video.index / self.video.fps)} / "
                           f"{timecode(total)}    frame {self.video.index}")

    def redraw(self):
        if not self.video:
            return
        moment = self.video.index / self.video.fps
        boxes = [(index, self.regions.events[index]["kind"],
                  self.regions.events[index].get("source", "auto"), box)
                 for index, box in self.regions.at(moment)]
        self.canvas.show_boxes(boxes, self.selected, self.selection)

    def slider_moved(self, value):
        if self.video and value != self.video.index:
            self.show_index(value)

    def step(self, delta):
        if not self.video:
            return
        self.timer.stop()
        self.play_button.setText("Play")
        self.slider.setValue(max(0, min(self.video.count - 1,
                                        self.video.index + delta)))

    def skip(self, seconds):
        """Jump by wall-clock time, whatever the frame rate happens to be."""
        if not self.video:
            return
        self.step(int(round(seconds * self.video.fps)))

    def toggle_play(self):
        if not self.video:
            return
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("Play")
        else:
            self.timer.start(int(1000 / max(1.0, self.video.fps)))
            self.play_button.setText("Pause")

    def next_frame(self):
        if not self.video or self.video.index >= self.video.count - 1:
            self.timer.stop()
            self.play_button.setText("Play")
            return
        frame = self.video.advance()
        if frame is None:
            self.timer.stop()
            self.play_button.setText("Play")
            return
        self.canvas.show_frame(frame)
        self.redraw()
        self.slider.blockSignals(True)
        self.slider.setValue(self.video.index)
        self.slider.blockSignals(False)
        self.update_clock()

    # -- editing ------------------------------------------------------------
    def snap_at(self, x, y):
        if not self.video or self.snapper:
            return
        self.timer.stop()
        self.play_button.setText("Play")
        self.note("Looking for a plate where you clicked...")
        self.snapper = Snap(self.video.path, self.video.index, (x, y),
                            self.kind.currentText(), self.cfg, self.hold.value())
        self.snapper.note.connect(self.note)
        self.snapper.ready.connect(self.snapped)
        self.snapper.failed.connect(self.snap_failed)
        self.snapper.start()

    def snap_failed(self, message):
        self.snapper = None
        self.note(f"Could not add that: {message}")

    def snapped(self, event):
        self.snapper = None
        self.selected = self.regions.add(event)
        self.selection = [self.selected]
        self.refresh_list()
        self.redraw()
        self.note(f"Added a {event['kind']} blur over {event['duration']:.1f}s "
                  f"({event['count']} frames) - drag to adjust, Del to remove")

    def box_drawn(self, rect):
        if not self.video:
            return
        moment = self.video.index / self.video.fps
        box = [rect.left(), rect.top(), rect.right(), rect.bottom()]
        event = {"kind": self.kind.currentText(), "start": round(moment, 3),
                 "end": round(moment, 3), "region": box, "count": 1,
                 "max_score": 1.0, "source": "manual",
                 "points": [{"t": round(moment, 3), "frame": self.video.index,
                             "region": box}],
                 "blur_until": round(moment, 3), "duration": 0.0}
        self.selected = self.regions.add(event)
        self.selection = [self.selected]
        self.refresh_list()
        self.redraw()
        self.note("Added a box on this frame only - click instead of dragging to "
                  "follow it through the shot")

    def pick(self, index, additive=False):
        if additive and index >= 0:
            if index in self.selection:
                self.selection.remove(index)
                if self.selected == index:
                    self.selected = self.selection[-1] if self.selection else -1
            else:
                self.selection.append(index)
                self.selected = index
        elif index < 0:
            self.selection, self.selected = [], -1
        else:
            self.selection, self.selected = [index], index
        self._sync_list_selection()
        self.redraw()

    def _sync_list_selection(self):
        self.events_list.blockSignals(True)
        self.events_list.clearSelection()
        for index in self.selection:
            item = self.events_list.item(index)
            if item:
                item.setSelected(True)
        if self.selected >= 0:
            self.events_list.setCurrentRow(self.selected)
        self.events_list.blockSignals(False)
        self._update_delete_button()

    def list_selection_changed(self):
        self.selection = sorted(index.row()
                                for index in self.events_list.selectedIndexes())
        if self.selected not in self.selection:
            self.selected = self.selection[-1] if self.selection else -1
        self._update_delete_button()
        self.redraw()

    def _update_delete_button(self):
        count = len(self.selection)
        self.delete_button.setText(
            "Delete selected  (Del)" if count <= 1
            else f"Delete {count} selected  (Del)")
        self.delete_button.setEnabled(count > 0)

    def select_all(self):
        self.events_list.selectAll()
        self.events_list.setFocus()

    def list_picked(self, row):
        """Moving the current row jumps the video to where that region starts."""
        if row < 0 or row >= len(self.regions.events) or not self.video:
            return
        self.selected = row
        if row not in self.selection:
            self.selection = [row]
        self.slider.setValue(
            int(self.regions.events[row]["start"] * self.video.fps))

    def box_moved(self, index, rect):
        self.regions.replace_box(index, [rect.left(), rect.top(),
                                         rect.right(), rect.bottom()])
        self.refresh_list()
        self.redraw()

    def delete_selected(self):
        if not self.selection:
            return
        count = len(self.selection)
        # Highest index first, so removing one does not renumber the next
        for index in sorted(self.selection, reverse=True):
            self.regions.remove(index)
        self.selection, self.selected = [], -1
        self.refresh_list()
        self.redraw()
        self.note(f"Removed {count} region{'s' if count != 1 else ''}")

    def refresh_list(self):
        self.events_list.blockSignals(True)
        self.events_list.clear()
        for event in self.regions.events:
            mark = "hand" if event.get("source") == "manual" else "auto"
            item = QListWidgetItem(
                f"{timecode(event['start'])}   {event['kind']:<5} {mark}   "
                f"{event.get('duration', 0):.1f}s")
            if event.get("source") == "manual":
                item.setForeground(MANUAL_COLOUR)
            self.events_list.addItem(item)
        self.selection = [i for i in self.selection
                          if 0 <= i < len(self.regions.events)]
        for index in self.selection:
            self.events_list.item(index).setSelected(True)
        if self.selected >= len(self.regions.events):
            self.selected = -1
        self.events_list.setCurrentRow(self.selected)
        self.events_list.blockSignals(False)
        self._update_delete_button()

    # -- detection and rendering -------------------------------------------
    def note(self, text):
        self.log.setText(text)

    def _start(self, arguments, label):
        if self.job:
            QMessageBox.information(self, "Blur Studio",
                                    "Something is already running.")
            return
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.note(f"{label}...")
        self.job = Command(arguments)
        self.job.line.connect(self._job_line)
        self.job.ended.connect(lambda code: self._job_done(code, label))
        self.job.start()

    def _job_line(self, text):
        if text.strip():
            self.note(text.strip())

    def _job_done(self, code, label):
        self.job = None
        self.progress.setVisible(False)
        if code == 0:
            self.note(f"{label} finished")
            if self.pending_report and Path(self.pending_report).exists():
                self._read_report(Path(self.pending_report))
        else:
            self.note(f"{label} failed (exit {code}) - the last line above says why")
        self.pending_report = None

    def stop_job(self):
        if self.job:
            self.job.stop()
            self.note("Stopping...")

    def _needs_video(self):
        if not self.video:
            QMessageBox.information(self, "Blur Studio", "Open a video first.")
            return True
        return False

    def analyse_all(self):
        if self._needs_video():
            return
        answer = QMessageBox.question(
            self, "Analyse whole video",
            "Detection reads every frame. On a long file this takes hours, and "
            "the window will keep working while it runs.\n\nStart it?")
        if answer != QMessageBox.Yes:
            return
        out = str(Path(self.video.path).with_name(
            f"blur_report_{Path(self.video.path).stem}.json"))
        self.pending_report = out
        self._start(["--video", self.video.path, "--dry-run", "--every-frame",
                     "--report", out], "Analysing the whole video")

    def analyse_here(self):
        """Detect in the next 15 seconds only - minutes instead of hours."""
        if self._needs_video():
            return
        self.save_report()
        if not self.report_path:
            return
        start = self.video.index / self.video.fps
        out = str(Path(self.report_path).with_name("blur_report_scene.json"))
        self.pending_report = out
        self._start(["--video", self.video.path,
                     "--from-report", str(self.report_path),
                     "--recheck", f"{start:.2f}-{start + 15:.2f}",
                     "--dry-run", "--report", out],
                    f"Analysing {timecode(start)} to {timecode(start + 15)}")

    def render_all(self):
        if self._needs_video():
            return
        self.save_report()
        if not self.report_path:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Write blurred video to", "",
                                             "MP4 video (*.mp4)")
        if not out:
            return
        self._start(["--video", self.video.path,
                     "--from-report", str(self.report_path), "--output", out,
                     "--report", str(Path(out).with_suffix(".json"))],
                    "Rendering the whole video")

    def patch(self):
        if self._needs_video():
            return
        spans = self.regions.edited_spans()
        if not spans:
            QMessageBox.information(self, "Blur Studio",
                                    "Nothing has been edited in this session.")
            return
        base, _ = QFileDialog.getOpenFileName(
            self, "Which finished render should the edits go into?", "",
            "MP4 video (*.mp4)")
        if not base:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Write the patched copy to", "",
                                             "MP4 video (*.mp4)")
        if not out:
            return
        self.save_report()
        if not self.report_path:
            return
        text = ",".join(f"{a:.2f}-{b:.2f}" for a, b in spans)
        self._start(["--video", self.video.path,
                     "--from-report", str(self.report_path),
                     "--patch-spans", text, "--patch-into", base, "--output", out,
                     "--report", str(Path(out).with_suffix(".json"))],
                    f"Patching {len(spans)} scene(s) into {Path(base).name}")

    def closeEvent(self, event):
        self.timer.stop()
        if self.job:
            self.job.stop()
        if self.video:
            self.video.release()
        event.accept()


def main():
    application = QApplication(sys.argv)
    application.setApplicationName("Blur Studio")
    window = Studio()
    window.show()
    sys.exit(application.exec())


if __name__ == "__main__":
    main()