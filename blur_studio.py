"""Blur Studio - watch a video, find plates automatically or point at them by hand.

The detection, tracking and rendering all belong to blur_privacy; this is a way to
look at what it found, disagree with it, and fix the result. Everything it writes
is an ordinary blur report, so a file edited here still renders from the command
line, and a report made on the command line still opens here.
"""

import copy
import faulthandler
import gc
import os
from collections import OrderedDict
import json
import re
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

CRASH_LOG = Path(__file__).resolve().parent / "blur_studio.log"


def open_crash_log(path=CRASH_LOG):
    """Send anything fatal to a file, since pythonw has no console to show it.

    Returns the stream, and whether the previous session ended without closing.
    """
    crashed = False
    if path.exists():
        tail = path.read_text(encoding="utf-8", errors="replace")[-20000:]
        last = tail.rfind("=== started")
        crashed = last >= 0 and "=== closed" not in tail[last:]
        if path.stat().st_size > 1_000_000:
            path.replace(path.with_name(path.name + ".old"))
    stream = open(path, "a", encoding="utf-8", buffering=1)
    stream.write(f"=== started {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    faulthandler.enable(stream)             # segfaults and access violations

    def report(kind, value, trace):
        stream.write(f"--- {datetime.now():%H:%M:%S} unhandled {kind.__name__}\n")
        traceback.print_exception(kind, value, trace, file=stream)
        stream.flush()

    sys.excepthook = report
    threading.excepthook = lambda a: report(a.exc_type, a.exc_value, a.exc_traceback)
    if sys.stderr is None:                  # pythonw
        sys.stderr = stream
    return stream, crashed


if __name__ == "__main__":
    import studio_setup
    studio_setup.run_if_needed()      # on a fresh download, fetch the libraries first

# Before the heavy imports, so a failure loading torch or Qt is caught too
CRASH_STREAM, CRASHED_BEFORE = (open_crash_log() if __name__ == "__main__"
                                else (None, False))

import cv2
from PySide6.QtCore import (Qt, QEvent, QThread, Signal, QTimer, QRectF, QPointF, QSize,
                            QtMsgType,
                            qInstallMessageHandler)
from PySide6.QtGui import (QAction, QColor, QImage, QKeySequence, QPainter, QPen,
                           QPixmap, QShortcut)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox,
                               QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QProgressBar, QSizePolicy, QStackedWidget,
                               QSystemTrayIcon,
                               QVBoxLayout, QWidget)

import blur_privacy as bp
import components
import model_store
import sam_follow
import studio_setup
import studio_theme as theme
from studio_marks import MARK_MODE, Marking
from studio_models import ModelsDialog
from studio_titlebar import TitleBar
from studio_widgets import (ElidedLabel, PlayButton, RegionDelegate, Segmented, Timeline,
                            region_colour, tool_button)

HERE = Path(__file__).resolve().parent
MANUAL_COLOUR = theme.MANUAL


def timecode(seconds):
    seconds = max(0.0, float(seconds))
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    hundredths = int((seconds - int(seconds)) * 100)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}.{hundredths:02d}"
    return f"{minutes}:{secs:02d}.{hundredths:02d}"


class Video:
    """Frame-accurate reader for display, decoding on the GPU when it can.

    A seek re-decodes from the last keyframe, which in an 8 s GOP averages
    350 ms on the CPU and 170 ms on the GPU. Recent frames are kept, so
    stepping back is instant, and stepping back past them decodes a block.
    Display only: detection decodes on the CPU so its results do not shift.

    With the GPU's memory full its decoder drops pictures, and OpenCV goes on
    with the wrong ones. Each frame's own timestamp gives that away, and the
    reader then moves to the CPU for good.
    """

    CACHE_BYTES = 400 * 2 ** 20
    BLOCK = 30      # frames decoded when stepping back past the cache
    ROLL = 60       # grab forward rather than seek when this close

    def __init__(self, path):
        self.path = str(path)
        self.capture = cv2.VideoCapture(
            self.path, cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
        if not self.capture.isOpened():
            self.capture = cv2.VideoCapture(self.path)
        if not self.capture.isOpened():
            raise IOError(f"Could not open {path}")
        self.gpu = self.capture.get(cv2.CAP_PROP_HW_ACCELERATION) > 0
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.index = -1
        self.frame = None
        self.pos = 0                # the frame the capture decodes next
        self.cache = OrderedDict()
        frame_bytes = max(1, self.width * self.height * 3)
        self.limit = max(self.BLOCK + 2, self.CACHE_BYTES // frame_bytes)

    def _read(self):
        ok, frame = self.capture.read()
        if not ok:
            return None
        if self.gpu and self._own_index() != self.pos:
            return None
        self.cache[self.pos] = frame
        self.cache.move_to_end(self.pos)
        while len(self.cache) > self.limit:
            self.cache.popitem(last=False)
        self.pos += 1
        return frame

    def _own_index(self):
        return round(self.capture.get(cv2.CAP_PROP_POS_MSEC) * self.fps / 1000)

    def _use_cpu(self):
        self.capture.release()
        self.capture = cv2.VideoCapture(self.path)
        self.gpu = False
        self.pos = 0

    def _seek(self, index):
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        self.pos = index

    def _decode(self, index):
        frame = self._fetch(index)
        if frame is None and self.gpu:
            self._use_cpu()
            frame = self._fetch(index)
        return frame

    def _fetch(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        if self.pos <= index <= self.pos + self.ROLL:
            while self.pos < index:
                if not self.capture.grab():
                    return None
                self.pos += 1
            return self._read()
        if 0 < self.index - index <= 2:
            # Stepping back: decode the block ending here, so the next steps are cached
            self._seek(max(0, index - self.BLOCK + 1))
            frame = None
            while self.pos <= index:
                frame = self._read()
                if frame is None:
                    return None
            return frame
        self._seek(index)
        return self._read()

    def advance(self):
        if self.count and self.index + 1 >= self.count:
            return None
        frame = self._decode(self.index + 1)
        if frame is None:
            return None
        self.index += 1
        self.frame = frame
        return frame

    def at(self, index):
        index = max(0, min(int(index), max(0, self.count - 1)))
        if index == self.index and self.frame is not None:
            return self.frame
        frame = self._decode(index)
        if frame is None:
            return self.frame
        self.index, self.frame = index, frame
        return frame

    def release(self):
        self.capture.release()


class Regions:
    """The blur report, as something that can be drawn and edited."""

    LIMIT = 100               # how many steps back it is worth being able to go
    # How far apart two marks can be and still describe the same subject moving.
    # Beyond this a straight line between them is not a path, it is a guess.
    MAX_GAP_SECONDS = 5.0

    def __init__(self):
        self.report = {}
        self.events = []
        self.edited = []          # spans touched by hand, for patching
        self.history = []         # (before, after, label), oldest first
        self.future = []          # what undo took away, for redo

    # -- undo ---------------------------------------------------------------
    def _snapshot(self, mutating=()):
        """The list as it stands, sharing every region the action will not touch.

        Copying the whole list each time would be the obvious approach and the
        wrong one: a scanned report holds ~1500 regions with a point per frame,
        8MB of JSON, and duplicating all of it for every mark would cost far
        more than the edit does. Only the regions an action rewrites in place
        are copied; the others are the same objects in both snapshots.
        """
        return (list(self.events),
                {index: copy.deepcopy(self.events[index]) for index in mutating})

    def _restore(self, snapshot):
        order, copies = snapshot
        self.events[:] = order          # in place: the report holds this list
        for index, event in copies.items():
            self.events[index] = event

    def _record(self, before, after, label):
        self.history.append((before, after, label))
        del self.history[:-self.LIMIT]
        self.future.clear()

    def can_undo(self):
        return bool(self.history)

    def can_redo(self):
        return bool(self.future)

    def undo(self):
        if not self.history:
            return None
        step = self.history.pop()
        self._restore(step[0])
        self.future.append(step)
        return step[2]

    def redo(self):
        if not self.future:
            return None
        step = self.future.pop()
        self._restore(step[1])
        self.history.append(step)
        return step[2]

    def forget_history(self):
        self.history.clear()
        self.future.clear()

    def load(self, path):
        with open(path) as handle:
            self.report = json.load(handle)
        self.events = self.report.get("events", [])
        self.edited = []
        self.forget_history()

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
        self.forget_history()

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

    @classmethod
    def _box_at(cls, event, timestamp):
        points = event.get("points") or []
        if not points:
            return list(event.get("region") or [])
        # Nothing is drawn in a hole. A region can span a gap far larger than
        # anything it covers - two marks minutes apart, before that was stopped -
        # and drawing a box straight through it would show a blur that the render
        # will not produce.
        if min(abs(point["t"] - timestamp) for point in points) > cls.MAX_GAP_SECONDS:
            return None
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
        before = self._snapshot()
        self.events.append(event)
        self.events.sort(key=lambda item: item["start"])
        self._mark(event)
        index = self.events.index(event)
        self._record(before, self._snapshot(), "add region")
        return index

    def merge_into(self, index, points, fps, max_gap_seconds=None):
        """Fold more keyframes into an existing hand-made region.

        Placing a box every second used to leave every second blurred and the
        29 frames between it readable, because each box was its own one-frame
        region. Boxes added to the same region are keyframes now: the frames
        between two of them are filled in by moving the box along a straight
        line, which is what somebody marking a plate every second means.
        """
        before = self._snapshot([index])
        if max_gap_seconds is None:
            max_gap_seconds = self.MAX_GAP_SECONDS
        event = self.events[index]
        merged = {int(point["frame"]): point
                  for point in (event.get("points") or [])}
        for point in points:
            # A followed point never replaces a mark placed by hand
            held = merged.get(int(point["frame"]))
            if held is not None and held.get("mark") and not point.get("mark"):
                continue
            merged[int(point["frame"])] = point
        ordered = [merged[frame] for frame in sorted(merged)]

        filled = []
        limit = int(max_gap_seconds * fps)
        for point, following in zip(ordered, ordered[1:]):
            filled.append(point)
            gap = int(following["frame"]) - int(point["frame"])
            # A long gap is two separate appearances, not one movement across
            if gap < 2 or gap > limit:
                continue
            for step in range(1, gap):
                k = step / gap
                frame = int(point["frame"]) + step
                filled.append({
                    "t": round(frame / fps, 3), "frame": frame,
                    "region": [a + (b - a) * k for a, b in
                               zip(point["region"], following["region"])],
                    "filled": True,
                })
        filled.append(ordered[-1])

        event["points"] = filled
        event["count"] = len(filled)
        event["start"] = round(filled[0]["t"], 3)
        event["end"] = round(filled[-1]["t"], 3)
        event["blur_until"] = event["end"]
        event["duration"] = round(event["end"] - event["start"], 3)
        region = list(filled[0]["region"])
        for point in filled[1:]:
            region = [min(region[0], point["region"][0]),
                      min(region[1], point["region"][1]),
                      max(region[2], point["region"][2]),
                      max(region[3], point["region"][3])]
        event["region"] = region
        self.events.sort(key=lambda item: item["start"])
        self._mark(event)
        moved = self.events.index(event)
        self._record(before, self._snapshot([moved]), "carry region on")
        return moved

    def set_span(self, index, first, last, fps):
        """Move where a region starts or ends, keeping what is inside it.

        Trimming drops the points outside. Extending holds the edge box still
        rather than carrying its motion on: the subject may have turned, stopped
        or left, and a box that sits where the plate last was is wrong in a way
        you can see and correct, where one that flies off on the old heading is
        wrong somewhere you are not looking.
        """
        event = self.events[index]
        first, last = int(first), int(last)
        if last < first:
            return 0
        before = self._snapshot([index])
        points = {int(p["frame"]): p for p in (event.get("points") or [])}
        if not points:
            return 0
        low, high = min(points), max(points)

        kept = {f: p for f, p in points.items() if first <= f <= last}
        for edge, span in ((low, range(first, min(low, last + 1))),
                           (high, range(max(high + 1, first), last + 1))):
            region = list(points[edge]["region"])
            for frame in span:
                kept.setdefault(frame, {"t": round(frame / fps, 3), "frame": frame,
                                        "region": list(region), "filled": True})
        if not kept:
            return 0

        ordered = [kept[f] for f in sorted(kept)]
        event["points"] = ordered
        event["count"] = len(ordered)
        event["start"] = round(ordered[0]["t"], 3)
        event["end"] = round(ordered[-1]["t"], 3)
        event["blur_until"] = event["end"]
        event["duration"] = round(event["end"] - event["start"], 3)
        region = list(ordered[0]["region"])
        for point in ordered[1:]:
            region = [min(region[0], point["region"][0]),
                      min(region[1], point["region"][1]),
                      max(region[2], point["region"][2]),
                      max(region[3], point["region"][3])]
        event["region"] = region
        self.events.sort(key=lambda item: item["start"])
        self._mark(event)
        moved = self.events.index(event)
        self._record(before, self._snapshot([moved]), "change where a region runs")
        return len(ordered)

    def keyframes(self, index):
        """How many of these the person placed, as opposed to tracked or filled."""
        return sum(1 for point in (self.events[index].get("points") or [])
                   if point.get("mark"))

    def remove(self, index, label="delete region"):
        if 0 <= index < len(self.events):
            before = self._snapshot()
            self._mark(self.events[index])
            del self.events[index]
            self._record(before, self._snapshot(), label)

    def remove_many(self, indices):
        """Delete several regions as one step, so one undo brings them all back."""
        indices = sorted({i for i in indices if 0 <= i < len(self.events)},
                         reverse=True)
        if not indices:
            return 0
        before = self._snapshot()
        for index in indices:
            self._mark(self.events[index])
            del self.events[index]
        count = len(indices)
        self._record(before, self._snapshot(),
                     f"delete {count} region{'s' if count != 1 else ''}")
        return count

    def correct_at(self, index, frame, box, fps):
        """Fix where the box sits on one frame, and rebuild the frames around it.

        Correcting a frame used to write the new box onto *every* frame of the
        region, which turned a region that followed the plate into one static
        box sitting where the plate used to be - so the one action for fixing a
        drifting track was the action that destroyed it.

        A correction is a mark, like any other. Only the stretch between the
        marks either side of it is rebuilt, by running a straight line through
        them; tracked frames beyond those marks are left alone, because they
        were following the subject and nobody said otherwise.
        """
        before = self._snapshot([index])
        event = self.events[index]
        frame = int(frame)
        box = [float(v) for v in box]

        points = {int(point["frame"]): point
                  for point in (event.get("points") or [])}
        points[frame] = {"t": round(frame / fps, 3), "frame": frame,
                         "region": box, "mark": True}
        order = sorted(points)

        earlier = [f for f in order if f < frame and points[f].get("mark")]
        later = [f for f in order if f > frame and points[f].get("mark")]
        low = earlier[-1] if earlier else (order[0] if order[0] < frame else frame)
        high = later[0] if later else (order[-1] if order[-1] > frame else frame)

        for start, end in ((low, frame), (frame, high)):
            if end - start < 2:
                continue
            first, last = points[start]["region"], points[end]["region"]
            for step in range(1, end - start):
                k = step / (end - start)
                at = start + step
                points[at] = {"t": round(at / fps, 3), "frame": at, "filled": True,
                              "region": [a + (b - a) * k
                                         for a, b in zip(first, last)]}

        event["points"] = [points[f] for f in sorted(points)]
        event["count"] = len(event["points"])
        region = list(event["points"][0]["region"])
        for point in event["points"][1:]:
            region = [min(region[0], point["region"][0]),
                      min(region[1], point["region"][1]),
                      max(region[2], point["region"][2]),
                      max(region[3], point["region"][3])]
        event["region"] = region
        event["start"] = round(event["points"][0]["t"], 3)
        event["end"] = round(event["points"][-1]["t"], 3)
        event["blur_until"] = event["end"]
        event["duration"] = round(event["end"] - event["start"], 3)
        self._mark(event)
        self._record(before, self._snapshot([index]), "correct region on one frame")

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
        self.pins = []                  # (x, y, kind, box, strength) of marks near here
        self.index = 0                  # the frame on show, and the one pressed on
        self.pressed_index = None
        # What the renderer will actually paint is the box plus a margin, and a
        # box that looks right here but blurs wider there is exactly the kind of
        # surprise this window exists to remove
        self.auto_margin = 0.05
        self.manual_margin = 0.0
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
        painter.fillRect(self.rect(), QColor(14, 14, 15))
        if not self.pixmap:
            self._paint_empty(painter)
            return
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        self._scale, self._origin = self._fit()
        target = QRectF(self._origin.x(), self._origin.y(),
                        self.source[0] * self._scale, self.source[1] * self._scale)
        painter.drawPixmap(target, self.pixmap, QRectF(self.pixmap.rect()))

        for index, kind, source, box in self.boxes:
            colour = region_colour(kind, source)
            chosen = index == self.selected
            picked = chosen or index in self.marked
            pad = self.manual_margin if source == "manual" else self.auto_margin
            if pad > 0:
                x1, y1, x2, y2 = box
                dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
                faint = QColor(colour)
                faint.setAlpha(110)
                painter.setPen(QPen(faint, 1, Qt.DotLine))
                painter.drawRect(self.to_view([x1 - dx, y1 - dy, x2 + dx, y2 + dy]))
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

        self._paint_pins(painter)

        if self._drag and self._drag[0] == "new":
            painter.setPen(QPen(MANUAL_COLOUR, 2, Qt.DotLine))
            painter.drawRect(QRectF(self._drag[1], self._drag[2]).normalized())

    def _paint_pins(self, painter):
        painter.setRenderHint(QPainter.Antialiasing)
        for x, y, kind, box, strength in self.pins:
            colour = QColor(theme.KINDS.get(kind, QColor(255, 255, 255)))
            colour.setAlphaF(strength)
            if box:
                painter.setPen(QPen(colour, 2, Qt.DotLine))
                painter.setBrush(Qt.NoBrush)
                painter.drawRect(self.to_view(box))
            spot = self.to_view([x, y, x, y]).topLeft()
            painter.setPen(QPen(QColor(0, 0, 0, int(200 * strength)), 4))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(spot, 9, 9)
            painter.setPen(QPen(colour, 2))
            painter.drawEllipse(spot, 9, 9)
            painter.setPen(Qt.NoPen)
            painter.setBrush(colour)
            painter.drawEllipse(spot, 2.5, 2.5)
        painter.setBrush(Qt.NoBrush)
        painter.setRenderHint(QPainter.Antialiasing, False)

    def _paint_empty(self, painter):
        middle = self.rect().center()
        theme.app_icon().paint(painter, middle.x() - 36, middle.y() - 92, 72, 72)
        font = painter.font()
        font.setPointSizeF(font.pointSizeF() * 1.5)
        painter.setFont(font)
        painter.setPen(QColor(theme.TEXT))
        painter.drawText(self.rect().adjusted(0, 30, 0, 0), Qt.AlignCenter,
                         "Open a video to begin")
        painter.setFont(self.font())
        painter.setPen(QColor(theme.DIM))
        painter.drawText(self.rect().adjusted(0, 86, 0, 0), Qt.AlignCenter, "Ctrl+O")

    @staticmethod
    def _corners(rect):
        return [rect.topLeft(), rect.topRight(),
                rect.bottomLeft(), rect.bottomRight()]

    # -- interaction --------------------------------------------------------
    def mousePressEvent(self, event):
        if not self.pixmap or event.button() != Qt.LeftButton:
            return
        self._press = event.position()
        self.pressed_index = self.index      # playback may move on before release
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
        self.stopping = False

    def run(self):
        self.process = subprocess.Popen(
            [sys.executable, str(HERE / "blur_privacy.py")] + self.arguments,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", bufsize=1, cwd=str(HERE))
        if self.stopping:                # stopped before the process existed
            self.process.terminate()
        for text in self.process.stdout:
            self.line.emit(text.rstrip())
        self.ended.emit(self.process.wait())

    def stop(self):
        self.stopping = True
        if self.process and self.process.poll() is None:
            self.process.terminate()


class Snap(QThread):
    """Turns a click into a tracked region, using the pipeline's own detector."""

    ready = Signal(dict)
    failed = Signal(str)
    note = Signal(str)

    detectors = None

    def __init__(self, video_path, frame_index, point, kind, cfg, hold, box=None,
                 until_gone=False):
        super().__init__()
        self.video_path = video_path
        self.frame_index = int(frame_index)
        self.point = point
        self.kind = kind
        self.cfg = cfg
        self.hold = float(hold)
        self.box = box          # given when the box was drawn, not clicked
        self.until_gone = until_gone
        self.guessed = False    # nothing was detected at the click

    def run(self):
        try:
            capture = cv2.VideoCapture(self.video_path)
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            capture.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
            ok, frame = capture.read()
            if not ok:
                self.failed.emit("Could not read that frame")
                return
            height, width = frame.shape[:2]
            sam = self.until_gone and self._sam_ready()
            if Snap.detectors is None and (self.box is None or self.until_gone):
                self.note.emit("Loading detectors (first time only)...")
                Snap.detectors = bp.load_detectors(self.cfg)
            if self.box is not None:
                box = bp.clamp(list(self.box), width, height)
            else:
                box = self._find(frame, width, height)
            if sam:
                points = self._sam_follow(capture, frame, box, fps, total, width, height)
            elif self.until_gone:
                points = self._follow(capture, frame, box, fps, total, width, height)
            else:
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

        self.guessed = True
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

        points = [{"t": round(self.frame_index / fps, 3), "mark": True,
                   "frame": self.frame_index, "region": [float(v) for v in box]}]
        flow_only = self.cfg.get("tracker") == "flow"
        for direction in (1, -1):
            region = list(box)
            index = self.frame_index
            follower = (None if flow_only else
                        bp.RegionFollower(greys[index], region, self.cfg))
            while True:
                nxt = index + direction
                if nxt not in greys or index not in greys:
                    break
                if follower is None:
                    moved = bp.track_region(greys[index], greys[nxt], region)
                else:
                    moved = follower.step(greys[nxt])
                if moved is None:
                    break
                region = bp.clamp(moved, width, height)
                if follower is not None:
                    follower.region = list(region)
                points.append({"t": round(nxt / fps, 3), "frame": nxt,
                               "region": [float(v) for v in region]})
                index = nxt
        return points

    # -- following with SAM 2.1 ----------------------------------------------
    sam = None

    def _sam_ready(self):
        """SAM follows unless the config says otherwise or it is not installed."""
        if self.cfg.get("follower", "sam") != "sam":
            return False
        return Snap.sam is not None or (sam_follow.model_dir() / "model.safetensors").exists()

    def _sam_follow(self, capture, frame, box, fps, total, width, height):
        """Follow the box both ways with SAM until the subject has gone.

        The template follower drifted onto bodywork and road once a plate turned
        blurry, and stopped where the detector lost it. SAM segments the object
        itself on every frame, so one box holds a plate from a distant speck to
        where it leaves the picture, as a single region.

        SAM will also follow a patch of road for as long as the clip runs, so its
        follow is kept only once the detector has confirmed the subject on some
        frame of it; otherwise the template follower takes over, as before.
        A plate keeps the clicked box's shape (see sam_follow.rigid).
        """
        if Snap.sam is None:
            self.note.emit("Loading SAM 2.1 (first time only)...")
            Snap.sam = sam_follow.SamFollower()
        cfg = self.cfg
        limit = int(round(float(cfg.get("follow_max_seconds", 30.0)) * fps))
        patience = max(1, int(round(float(cfg.get("sam_patience_seconds", 0.5)) * fps)))
        every = max(1, int(cfg.get("follow_detect_every", 2)))
        net = self._net()
        confirmed = net is not None and self._redetect(net, frame, box) is not None
        shape = (box[2] - box[0]) / max(1.0, box[3] - box[1])
        min_width = float(cfg.get("sam_min_plate_px", 16))
        self.note.emit("Following it with SAM until it leaves the picture (Esc stops)...")
        seen = {self.frame_index: [float(v) for v in box]}
        for direction in (1, -1):
            if self.isInterruptionRequested():
                break

            def frames():
                yield self.frame_index, frame
                for step, item in enumerate(self._frames(capture, direction, total, limit), 1):
                    if self.isInterruptionRequested():
                        return
                    if step % 30 == 0:
                        self.note.emit(f"Following it {'forwards' if direction == 1 else 'back'}"
                                       f"... {step / fps:.1f}s so far (Esc stops)")
                    yield item

            for step, (index, image, region, _score) in enumerate(
                    Snap.sam.follow(frames(), box, patience=patience)):
                if index == self.frame_index:
                    continue
                if not confirmed and net is not None and step % every == 0:
                    confirmed = self._redetect(net, image, region) is not None
                if self.kind == "plate":
                    region = sam_follow.rigid(region, shape, min_width)
                seen[index] = bp.clamp(region, width, height)
        if not confirmed and not self.isInterruptionRequested():
            # Not a plate or face as far as the detector can tell: back to the
            # template follower and its Follow-for leash
            return self._follow(capture, frame, box, fps, total, width, height)
        points = [{"t": round(index / fps, 3), "frame": index,
                   "region": [float(v) for v in region]}
                  for index, region in sorted(seen.items())]
        for point in points:
            if point["frame"] == self.frame_index:
                point["mark"] = True
        return points

    # -- following until the subject has gone ------------------------------
    def _net(self):
        """The YOLO runner for this kind, or None when there is none to ask."""
        face_net, plate_net, _context, _text = Snap.detectors or (None,) * 4
        net = plate_net if self.kind == "plate" else face_net
        return net if isinstance(net, bp._YoloRunner) else None

    def _redetect(self, net, image, around):
        """The detector's box for the subject near `around`, or None.

        A crop at least 4x the box, scaled to the model's 640: large enough that
        the model sees the whole subject rather than a magnified piece of it. A
        fragment inside the box would still have little overlap with it, so the
        IoU floor turns those away.
        """
        height, width = image.shape[:2]
        box_w, box_h = around[2] - around[0], around[3] - around[1]
        side = max(320.0, 4.0 * max(box_w, box_h))
        cx, cy = (around[0] + around[2]) / 2, (around[1] + around[3]) / 2
        x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x2, y2 = int(min(width, cx + side / 2)), int(min(height, cy + side / 2))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return None
        blob, scales = bp._letterbox_blob([image[y1:y2, x1:x2]], 640)
        conf = float(self.cfg.get("follow_confidence", 0.2))
        best = None
        for box, _score in bp._decode(net(blob)[0], scales[0], conf):
            box = [box[0] + x1, box[1] + y1, box[2] + x1, box[3] + y1]
            overlap = _iou(box, around)
            if overlap >= 0.3 and (best is None or overlap > best[0]):
                best = (overlap, box)
        return best[1] if best else None

    @staticmethod
    def _relation(box, raw):
        """How the box sits on the detector's box: offset, width, and its shape.

        The detector sets where the box goes and how wide; the shape stays the
        clicked box's. A plate is rigid, while the detector's boxes on a distant
        one come out thin: copying their shape left the van at 42:00 under a
        43x6 blur on a plate 12px tall.
        """
        raw_w = max(1.0, raw[2] - raw[0])
        return (((box[0] + box[2]) - (raw[0] + raw[2])) / 2 / raw_w,
                ((box[1] + box[3]) - (raw[1] + raw[3])) / 2 / raw_w,
                (box[2] - box[0]) / raw_w,
                (box[2] - box[0]) / max(1.0, box[3] - box[1]))

    @staticmethod
    def _apply(relation, raw):
        """The box that sits on `raw` the way the first one sat on its own."""
        dx, dy, scale, aspect = relation
        raw_w = raw[2] - raw[0]
        cx = (raw[0] + raw[2]) / 2 + dx * raw_w
        cy = (raw[1] + raw[3]) / 2 + dy * raw_w
        half_w = scale * raw_w / 2
        return [cx - half_w, cy - half_w / aspect, cx + half_w, cy + half_w / aspect]

    def _frames(self, capture, direction, total, limit):
        """Frames moving away from the clicked one, without holding them all.

        Forwards is one sequential read. Backwards cannot be, so it reads short
        stretches forwards and hands them out in reverse; holding a whole span
        would be about 10MB a frame at 2560x1314.
        """
        if direction == 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index + 1)
            for index in range(self.frame_index + 1, self.frame_index + 1 + limit):
                if total and index >= total:
                    return
                ok, image = capture.read()
                if not ok:
                    return
                yield index, image
            return
        end, handed = self.frame_index - 1, 0
        while end >= 0 and handed < limit:
            start = max(0, end - 23, end - (limit - handed) + 1)
            capture.set(cv2.CAP_PROP_POS_FRAMES, start)
            stretch = []
            for index in range(start, end + 1):
                ok, image = capture.read()
                if not ok:
                    break
                stretch.append((index, image))
            if not stretch:
                return
            for item in reversed(stretch):
                handed += 1
                yield item
            end = start - 1

    def _follow(self, capture, frame, box, fps, total, width, height):
        """Follow the subject both ways for as long as the detector sees it.

        The template follower carries the box from frame to frame and the
        detector re-finds the subject around it every follow_detect_every
        frames, re-anchoring the box so it cannot drift. Past the last sighting
        the template gets the leash it always had - the Follow-for time, or
        follow_patience if longer - and stops sooner if it loses the subject.

        So the detector only ever extends a follow. Cutting back to the last
        sighting was tried and was worse than not detecting at all: on the van
        at 42:00, which the plate model barely sees, it covered 151-170 where
        the template alone held 135-170. On its own, unleashed, the template
        would follow road texture for the whole cap.
        """
        net = self._net()
        relation = None
        if net is not None:
            raw = self._redetect(net, frame, box)
            if raw is not None:
                relation = self._relation(box, raw)
        if relation is None:
            self.note.emit("The detector cannot see this one - following it for "
                           f"{self.hold:g}s each way instead (Esc stops)")
        else:
            self.note.emit("Following it until it leaves the picture (Esc stops)...")
        points = [{"t": round(self.frame_index / fps, 3), "mark": True,
                   "frame": self.frame_index, "region": [float(v) for v in box]}]
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for direction in (1, -1):
            if self.isInterruptionRequested():
                break
            points += self._follow_one_way(capture, grey, box, relation, net, direction,
                                           fps, total, width, height)
        return points

    def _follow_one_way(self, capture, grey, box, relation, net, direction, fps, total,
                        width, height):
        cfg = self.cfg
        every = max(1, int(cfg.get("follow_detect_every", 2)))
        unseen_limit = max(1, int(round(self.hold * fps)))
        leash = max(unseen_limit, every,
                    int(round(float(cfg.get("follow_patience", 1.0)) * fps)))
        limit = int(round(float(cfg.get("follow_max_seconds", 30.0)) * fps))
        region = list(box)
        shape = (box[2] - box[0]) / max(1.0, box[3] - box[1])
        follower = bp.RegionFollower(grey, region, cfg)
        seen = 0 if relation is not None else None     # step it was last seen at
        kept = []
        for step, (index, image) in enumerate(self._frames(capture, direction, total,
                                                           limit), start=1):
            if self.isInterruptionRequested():
                break
            if seen is None and step > unseen_limit:
                break
            if seen is not None and step - seen > leash:
                break
            if step % 30 == 0:
                self.note.emit(f"Following it {'forwards' if direction == 1 else 'back'}"
                               f"... {step / fps:.1f}s so far (Esc stops)")
            grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            moved = follower.step(grey) if follower is not None else None
            found = None
            if net is not None and (step % every == 0 or moved is None):
                raw = self._redetect(net, image, moved or region)
                if raw is not None:
                    if relation is None:                # first sighting sets the shape
                        relation = self._relation(moved or region, raw)
                    found = bp.clamp(self._apply(relation, raw), width, height)
            if found is not None:
                region, seen = found, step
                follower = bp.RegionFollower(grey, region, cfg)
            elif moved is not None:
                # Back to the clicked shape: the template rounds each size down
                # to whole pixels, which on a plate 9px tall flattens the box a
                # little more every frame - 3.2 to 4.6 on the van at 42:00
                cx, cy = (moved[0] + moved[2]) / 2, (moved[1] + moved[3]) / 2
                half_w = (moved[2] - moved[0]) / 2
                region = bp.clamp([cx - half_w, cy - half_w / shape,
                                   cx + half_w, cy + half_w / shape], width, height)
                follower.region = list(region)
            elif seen is None:
                break                   # the template lost one the detector never saw
            else:
                # Hidden or gone. Only the detector may pick it up again: a
                # template that has lost its subject resumes on whatever it next
                # matches - on the van at 42:00, bodywork, then trees, then road.
                follower = None
                continue
            kept.append({"t": round(index / fps, 3), "frame": index,
                         "region": [float(v) for v in region]})
        return kept


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    overlap = (x2 - x1) * (y2 - y1)
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
                      - overlap)


class Studio(Marking, QMainWindow):
    def __init__(self):
        super().__init__()
        theme.apply(QApplication.instance())
        self.setWindowTitle("Blur Studio")
        self.resize(1400, 880)
        self.video = None
        self.regions = Regions()
        self.report_path = None
        self.cfg = bp.load_config(HERE / "project_config.json")["privacy"]
        self.job = None
        self.job_started = 0.0
        self.tray = None            # made with the first job or mark, to notify
        self.snapper = None
        self.snap_stopped = False
        self.models_window = None
        self._init_marks()          # placed here by clicking, to track together
        self.markers = []           # Resolve markers to step through
        self.selected = -1          # the region with handles, that drags
        self.selection = []         # every selected region, in list order
        self.pending_report = None

        self.canvas = Canvas()
        self.canvas.auto_margin = float(self.cfg.get("region_margin", 0.05))
        self.canvas.manual_margin = float(self.cfg.get("manual_region_margin", 0.0))
        self.canvas.snapRequested.connect(self.canvas_clicked)
        self.canvas.boxDrawn.connect(self.box_drawn)
        self.canvas.picked.connect(self.pick)
        self.canvas.boxMoved.connect(self.box_moved)

        self.slider = Timeline()
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.slider_moved)
        self.clock = QLabel()
        self.clock.setObjectName("clock")
        self.clock.setMinimumWidth(190)
        self._show_clock(0, 0, 0)

        self.play_button = PlayButton()
        self.play_button.clicked.connect(self.toggle_play)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)

        self.back_5s = self._transport_button(
            "-5 s", "Back five seconds  (Shift+Left)", lambda: self.skip(-5))
        self.back_1s = self._transport_button(
            "-1 s", "Back one second  (Ctrl+Left)", lambda: self.skip(-1))
        self.back_frame = self._transport_button(
            "< Frame", "Previous frame  (Left)", lambda: self.step(-1),
            "back_frame")
        self.next_frame_button = self._transport_button(
            "Frame >", "Next frame  (Right)", lambda: self.step(1),
            "next_frame")
        self.forward_1s = self._transport_button(
            "+1 s", "Forward one second  (Ctrl+Right)", lambda: self.skip(1))
        self.forward_5s = self._transport_button(
            "+5 s", "Forward five seconds  (Shift+Right)", lambda: self.skip(5))

        self.mode = Segmented([
            ("select", "Select", "select", "Select, move and resize regions  (A)"),
            ("add", "Add blur", "add", "Click a plate or face, or draw a box round it, and "
             "follow it at once  (A)"),
            ("mark", "Mark", "mark", "Click every plate and face, even while playing, then "
             "track them all  (M)")])
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.kind = Segmented([("plate", "Plate", None, "Marks and new regions are plates  (1)"),
                               ("face", "Face", None, "Marks and new regions are faces  (2)")])
        self.hold = QDoubleSpinBox()
        self.hold.setRange(0.1, 10.0)
        self.hold.setValue(1.0)
        self.hold.setSingleStep(0.5)
        self.hold.setSuffix(" s each way")
        self.until_gone = QCheckBox("until gone")
        self.until_gone.setChecked(True)
        self.until_gone.setToolTip(
            "Keep blurring a clicked plate until it leaves the picture, with the "
            "detector re-finding it as it goes.\nOne the detector cannot see is "
            "followed for the time on the left instead. Esc stops a follow early.")

        self.track_button = tool_button("Track", "track", "Follow every mark and blur it  "
                                        "(Ctrl+T)", self.start_tracking)
        self.track_button.setEnabled(False)
        self.undo_button = tool_button("Undo", "undo", "Undo the last change  (Ctrl+Z)",
                                       self.undo, "flat", icon_only=True)
        self.redo_button = tool_button("Redo", "redo", "Redo what was undone  (Ctrl+Y)",
                                       self.redo, "flat", icon_only=True)

        self.events_list = QListWidget()
        self.events_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.events_list.currentRowChanged.connect(self.list_picked)
        self.events_list.itemSelectionChanged.connect(self.list_selection_changed)
        self.rows = RegionDelegate(self.events_list)
        self.events_list.setItemDelegate(self.rows)
        self.events_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.events_list.setMouseTracking(True)
        self.events_list.setToolTip("Ctrl-click or Shift-click for several")
        self.panel_tabs = Segmented([
            ("regions", "Regions  0", None, "What will be blurred"),
            ("marks", "Marks  0", None, "The plates and faces marked by clicking")])
        self._build_marks_list()
        self.remove_marks_button = tool_button(
            "Remove mark  (Del)", "delete", "Regions already tracked stay",
            self.remove_picked_marks)
        self.remove_marks_button.setEnabled(False)
        self.span_label = QLabel("no region selected")
        self.span_label.setObjectName("dim")
        self.start_here = tool_button(
            "Start here", "start_edge", "Make the selected region begin at the playhead  ([)",
            lambda: self.move_edge("start"))
        self.end_here = tool_button(
            "End here", "end_edge", "Make the selected region end at the playhead  (])",
            lambda: self.move_edge("end"))
        self.delete_button = tool_button("Delete selected  (Del)", "delete",
                                         slot=self.delete_selected)
        self.select_all_button = tool_button("Select all", None, "Select everything in the list",
                                             self.select_all, "flat")
        self.progress = QProgressBar()
        self.progress.setFixedSize(220, 12)
        self.progress.setVisible(False)
        self.stop_button = tool_button("Stop", "stop", "Stop the running job",
                                       self.stop_job, "slim")
        self.stop_button.setIconSize(QSize(11, 11))
        self.stop_button.setVisible(False)
        self.log = ElidedLabel()
        self.info = QLabel("")
        self.info.setObjectName("dim")

        self.title_bar = TitleBar(self, QApplication.platformName() == "windows")
        self.setMenuWidget(self.title_bar)
        self.panel_button = tool_button("Regions", "panel", "Hide the blur regions  (Ctrl+B)",
                                        self.toggle_panel, "flat", icon_only=True)
        self._build_layout()
        self._build_actions()
        self._update_history_buttons()
        self._update_delete_button()
        # The picture holds the keyboard, so arrows step frames and not a number box
        self.canvas.setFocusPolicy(Qt.ClickFocus)
        self.hold.setFocusPolicy(Qt.ClickFocus)
        self.hold.editingFinished.connect(self.canvas.setFocus)
        self.until_gone.setFocusPolicy(Qt.NoFocus)
        self.canvas.setFocus()

    def _transport_button(self, text, tip, slot, icon=None):
        button = tool_button(text, icon, tip, slot, "flat", icon_only=bool(icon))
        button.setFixedHeight(self.play_button.height())
        return button

    def _build_toolbar(self):
        def divider():
            line = QFrame()
            line.setObjectName("divider")
            line.setFixedSize(1, 22)
            return line

        bar = QFrame()
        bar.setObjectName("toolbar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 7, 8, 7)
        row.setSpacing(5)
        hold_label = QLabel("Follow")
        hold_label.setObjectName("dim")
        for widget in (
                self.panel_button,
                tool_button("Open", "open", "Open a video  (Ctrl+O)", self.open_video, "flat",
                            icon_only=True),
                tool_button("Save", "save", "Save the report  (Ctrl+S)", self.save_report,
                            "flat", icon_only=True),
                divider(), self.undo_button, self.redo_button, divider(),
                self.mode, self.kind, hold_label, self.hold, self.until_gone):
            row.addWidget(widget)
        row.addStretch(1)
        row.addWidget(self.track_button)
        row.addWidget(tool_button("Analyse", "detect", "Find plates and faces in the "
                                  "whole video", self.analyse_all))
        row.addWidget(tool_button("Render", "render", "Render the whole video with its "
                                  "blurs", self.render_all, "primary"))
        return bar

    def _build_layout(self):
        # The timeline sits directly under the picture, where it lines up with
        # what it is scrubbing; the buttons get their own row beneath it
        seekbar = QHBoxLayout()
        seekbar.setSpacing(0)
        seekbar.addWidget(self.slider, 1)
        seekbar.addWidget(self.clock)

        transport = QFrame()
        transport.setObjectName("transport")
        buttons = QHBoxLayout(transport)
        buttons.setContentsMargins(0, 6, 0, 6)
        buttons.addStretch(1)
        for widget in (self.back_5s, self.back_1s, self.back_frame,
                       self.play_button, self.next_frame_button,
                       self.forward_1s, self.forward_5s):
            buttons.addWidget(widget)
        buttons.addStretch(1)

        left = QVBoxLayout()
        left.setSpacing(0)
        left.addWidget(self.canvas, 1)
        left.addLayout(seekbar)
        left.addWidget(transport)

        panel = self.panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(300)
        right = QVBoxLayout(panel)
        right.setContentsMargins(12, 10, 12, 12)
        right.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(self.panel_tabs)
        top.addStretch(1)
        top.addWidget(self.select_all_button)
        right.addLayout(top)
        pages = QStackedWidget()
        right.addWidget(pages, 1)
        right, second = [self._panel_page(pages) for _ in range(2)]
        self.panel_tabs.currentIndexChanged.connect(pages.setCurrentIndex)
        second.addWidget(self.marks_list, 1)
        second.addWidget(self.remove_marks_button)
        self.remove_marks_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        right.addWidget(self.events_list, 1)
        right.addWidget(self.span_label)
        edges = QHBoxLayout()
        for button in (self.start_here, self.end_here, self.delete_button):
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        edges.addWidget(self.start_here)
        edges.addWidget(self.end_here)
        right.addLayout(edges)
        right.addWidget(self.delete_button)

        row = QHBoxLayout()
        row.setSpacing(0)
        row.addWidget(panel)
        row.addLayout(left, 1)
        holder = QWidget()
        whole = QVBoxLayout(holder)
        whole.setContentsMargins(0, 0, 0, 0)
        whole.setSpacing(0)
        whole.addWidget(self._build_toolbar())
        whole.addLayout(row, 1)
        self.setCentralWidget(holder)

        status = self.statusBar()
        status.setSizeGripEnabled(False)
        status.setContentsMargins(8, 0, 8, 0)
        status.setFixedHeight(20)
        status.addWidget(self.log, 1)
        status.addPermanentWidget(self.progress)
        status.addPermanentWidget(self.stop_button)
        status.addPermanentWidget(self.info)

    @staticmethod
    def _panel_page(pages):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        pages.addWidget(page)
        return layout

    def toggle_panel(self):
        shown = self.panel.isHidden()
        self.panel.setVisible(shown)
        self.panel_button.setToolTip(
            f"{'Hide' if shown else 'Show'} the blur regions  (Ctrl+B)")

    def nativeEvent(self, kind, message):
        bar = getattr(self, "title_bar", None)
        answer = bar.handle(int(message)) if bar else None
        if answer is None:
            return super().nativeEvent(kind, message)
        return True, answer

    def showEvent(self, event):
        super().showEvent(event)
        self.title_bar.install()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange and hasattr(self, "title_bar"):
            self.title_bar.update_state()

    def _mode_changed(self, index):
        self.canvas.adding = index > 0
        if index == MARK_MODE:
            self.panel_tabs.setCurrentIndex(1)
        self.canvas.setCursor(Qt.CrossCursor if index > 0 else Qt.ArrowCursor)
        self._update_history_buttons()

    def _build_actions(self):
        bar = self.title_bar.menus
        files = bar.addMenu("&File")
        self._action(files, "Open video...", "Ctrl+O", self.open_video)
        self._action(files, "Load report...", "Ctrl+L", self.load_report)
        self._action(files, "Save report", "Ctrl+S", self.save_report)
        self._action(files, "Save report as...", "Ctrl+Shift+S",
                     lambda: self.save_report(ask=True))

        edit = bar.addMenu("&Edit")
        self.undo_action = self._action(edit, "Undo", "Ctrl+Z", self.undo)
        self.redo_action = self._action(edit, "Redo", "Ctrl+Y", self.redo)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, self.redo)
        edit.addSeparator()
        self._action(edit, "Select all regions", None, self.select_all)
        self._action(edit, "Delete selected", None, self.delete_selected)

        view = bar.addMenu("&View")
        self._action(view, "Show or hide the blur regions", "Ctrl+B", self.toggle_panel)

        find = bar.addMenu("&Detect")
        self._action(find, "Analyse whole video", None, self.analyse_all)
        self._action(find, "Analyse at Resolve markers...", None, self.analyse_markers)
        self._action(find, "Analyse the next 15 seconds", "Ctrl+R", self.analyse_here)
        self._action(find, "Stop", None, self.stop_job)
        find.addSeparator()
        self._action(find, "Downloads...", None, self.show_models)

        marks = bar.addMenu("&Markers")
        self._action(marks, "Mark plates and faces", "M", self.toggle_marking)
        self._action(marks, "Track all marks", "Ctrl+T", self.start_tracking)
        self._action(marks, "Clear marks...", None, self.clear_marks)
        marks.addSeparator()
        self._action(marks, "Load Resolve markers...", None, self.load_markers)
        self._action(marks, "Next marker", "N", lambda: self.goto_marker(1))
        self._action(marks, "Previous marker", "Shift+N", lambda: self.goto_marker(-1))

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
        QShortcut(QKeySequence(Qt.Key_Delete), self, self.delete_pressed)
        QShortcut(QKeySequence(Qt.Key_Escape), self, self.stop_follow)
        QShortcut(QKeySequence("["), self, lambda: self.move_edge("start"))
        QShortcut(QKeySequence("]"), self, lambda: self.move_edge("end"))
        QShortcut(QKeySequence("1"), self, lambda: self.kind.setCurrentText("plate"))
        QShortcut(QKeySequence("2"), self, lambda: self.kind.setCurrentText("face"))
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
        self.stop_tracking(quiet=True)
        self.progress.setVisible(self.job is not None)
        self.stop_button.setVisible(self.job is not None)
        if self.video:
            self.video.release()
        try:
            self.video = Video(path)
        except IOError as error:
            QMessageBox.critical(self, "Blur Studio", str(error))
            return
        self.regions.blank(self.video)
        self.markers = []
        self._load_marks()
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
        self.setWindowTitle(f"{Path(path).name} - Blur Studio")
        self.info.setText(
            f"{self.video.width} x {self.video.height}    {self.video.fps:.2f} fps    "
            f"{self.video.count} frames")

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
        # Saving a handful of hand-placed marks over a full scan destroys hours
        # of detection, and it happened: a report holding 1537 regions was
        # replaced by one holding 4, silently
        if not self._may_overwrite(path):
            return
        self.regions.save(path)
        self.report_path = path
        self.note(f"Saved {len(self.regions.events)} regions to {path.name}")

    def _may_overwrite(self, path):
        """Refuse to quietly replace a bigger report with a smaller one."""
        if not Path(path).exists():
            return True
        try:
            with open(path) as handle:
                existing = len(json.load(handle).get("events", []))
        except Exception:
            return True
        if existing <= len(self.regions.events):
            return True
        answer = QMessageBox.warning(
            self, "Blur Studio",
            f"{Path(path).name} already holds {existing} regions, and this would "
            f"replace it with {len(self.regions.events)}.\n\n"
            f"Overwrite it?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return answer == QMessageBox.Yes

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
        fps = self.video.fps or 30.0
        self._show_clock(self.video.index / fps, self.video.count / fps, self.video.index)

    def _show_clock(self, now, total, frame):
        self.clock.setText(
            f'<div style="font-size:19px; font-weight:600">{timecode(now)}</div>'
            f'<div style="color:{theme.DIM}">of {timecode(total)} &nbsp; frame {frame}</div>')

    def redraw(self):
        if not self.video:
            return
        moment = self.video.index / self.video.fps
        boxes = [(index, self.regions.events[index]["kind"],
                  self.regions.events[index].get("source", "auto"), box)
                 for index, box in self.regions.at(moment)]
        self.canvas.show_boxes(boxes, self.selected, self.selection)
        shown = {index for index, *_rest in boxes}
        self.slider.show_regions(self.regions.events, self.selection, self.show_marks(),
                                 self.video.fps, shown)
        self._outline_rows(shown)

    def _outline_rows(self, shown):
        """Outline the regions on the picture now, and bring them into the list's view."""
        if shown == self.rows.shown:
            return
        self.rows.shown = shown
        view = self.events_list.viewport()
        items = [self.events_list.item(index) for index in sorted(shown)]
        items = [item for item in items if item]
        if items and not any(view.rect().contains(self.events_list.visualItemRect(item))
                             for item in items):
            self.events_list.scrollToItem(items[0], QAbstractItemView.PositionAtCenter)
        view.update()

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
    def snap_at(self, x, y, box=None):
        if not self.video:
            return
        if self.snapper:
            # Dropping the mark silently would be the worst of the options: the
            # box vanishes and nothing says why
            self.note("Still following the last mark - give it a moment (Esc stops "
                      "it) and place this one again")
            return
        if self._needs_models():
            return
        self.timer.stop()
        self.play_button.setText("Play")
        self.note("Following the box through the shot..." if box is not None
                  else "Looking for a plate where you clicked...")
        self._show_tray()
        self.snap_stopped = False
        self.snapper = Snap(self.video.path, self.video.index, (x, y),
                            self.kind.currentText(), self.cfg, self.hold.value(),
                            box=box, until_gone=self.until_gone.isChecked())
        self.snapper.note.connect(self.note)
        self.snapper.ready.connect(self.snapped)
        self.snapper.failed.connect(self.snap_failed)
        self.snapper.start()

    def _mark_worker(self, mark):
        return Snap(self.video.path, mark["frame"], (mark["x"], mark["y"]), mark["kind"],
                    self.cfg, self.hold.value(), box=mark["box"], until_gone=True)

    def _timecode(self, seconds):
        return timecode(seconds)

    def toggle_marking(self):
        self.mode.setCurrentIndex(0 if self.mode.currentIndex() == MARK_MODE else MARK_MODE)

    def stop_follow(self):
        """Cut a long follow short, keeping what has been followed so far."""
        if self.tracking:
            self.stop_tracking()
        elif self.snapper:
            self.snap_stopped = True
            self.snapper.requestInterruption()
            self.note("Stopping - keeping what was followed so far...")

    def snap_failed(self, message):
        self._retire("snapper")
        self.note(f"Could not add that: {message}")
        if not self.snap_stopped:
            self.notify("Could not add the region", message, failed=True)

    def snapped(self, event):
        self._retire("snapper")
        into = self._extendable()
        if into is None:
            self.selected = self.regions.add(event)
            self.note(f"Added a {event['kind']} blur over {event['duration']:.1f}s "
                      f"({event['count']} frames) - mark it again further on to "
                      f"carry it, Del to remove")
            title = f"{event['kind'].capitalize()} region added"
        else:
            self.selected = self.regions.merge_into(into, event["points"],
                                                    self.video.fps)
            grown = self.regions.events[self.selected]
            self.note(f"Carried the region on to {timecode(grown['end'])} - "
                      f"{self.regions.keyframes(self.selected)} marks, "
                      f"{grown['count']} frames covered")
            title = f"{grown['kind'].capitalize()} region extended"
        self.selection = [self.selected]
        self.refresh_list()
        self.redraw()
        if not self.snap_stopped:
            region = self.regions.events[self.selected]
            self.notify(title, f"{timecode(region['start'])} to "
                               f"{timecode(region['end'])}, {region['count']} frames")

    def _extendable(self):
        """The hand-made region a new mark should join, if there is one.

        Adding to the *selected* region is the rule, because it is the one thing
        that is unambiguous: two plates can be on screen together, and guessing
        which one a new box belongs to would get it wrong exactly when it
        matters. Click empty space to deselect and the next box starts afresh.

        The mark also has to be near that region in time. Selection alone used to
        be enough, so a mark at 1:27 and one at 7:10 joined into a single region
        claiming to run 339 seconds - one plate, two vehicles, five minutes of
        nothing in between. A gap too large to fill in is too large to join
        across, so the limit here is the one `merge_into` fills up to.
        """
        if self.selected < 0 or self.selected >= len(self.regions.events):
            return None
        event = self.regions.events[self.selected]
        if event.get("source") != "manual" or event["kind"] != self.kind.currentText():
            return None
        moment = self.video.index / self.video.fps
        reach = Regions.MAX_GAP_SECONDS
        if not (event["start"] - reach <= moment <=
                event.get("blur_until", event["end"]) + reach):
            return None
        return self.selected

    def box_drawn(self, rect):
        """A drawn box is followed through the shot, exactly like a clicked one.

        It used to cover the single frame it was drawn on, which at 30fps is
        invisible: four boxes placed a second apart blurred 4 frames out of 121
        and left the plate readable for the other 117.
        """
        if not self.video:
            return
        box = [rect.left(), rect.top(), rect.right(), rect.bottom()]
        if self.mode.currentIndex() == MARK_MODE:
            self.add_mark(rect.center().x(), rect.center().y(), self._pressed_frame(), box)
        else:
            self.snap_at(rect.center().x(), rect.center().y(), box=box)

    def pick(self, index, additive=False):
        if index >= 0:
            self.marks_list.clearSelection()     # Del is for the region now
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

    def undo(self):
        waiting = self.pending() if self.mode.currentIndex() == MARK_MODE else []
        if waiting:                  # while marking, undo takes back the last mark
            self.remove_mark(waiting[-1])
            return
        self._step_history(self.regions.undo, "Undid")

    def redo(self):
        self._step_history(self.regions.redo, "Redid")

    def _step_history(self, action, word):
        # Whatever was selected may be gone, or may be a different region at the
        # same position, so selection is worked out again from what changed
        before = {id(event) for event in self.regions.events}
        label = action()
        if label is None:
            self.note("Nothing to undo" if word == "Undid" else "Nothing to redo")
            return
        # Land on whatever the step brought back. Undoing a delete selects the
        # regions it restored, and redoing a mark selects that mark, so carrying
        # on marking after an undo continues the same region instead of quietly
        # starting a new one.
        self.selection = [index for index, event in enumerate(self.regions.events)
                          if id(event) not in before]
        self.selected = self.selection[-1] if self.selection else -1
        self.refresh_list()
        self.redraw()
        self.note(f"{word}: {label}")

    def _update_history_buttons(self):
        marking = self.mode.currentIndex() == MARK_MODE and bool(self._waiting)
        undo, redo = self.regions.can_undo() or marking, self.regions.can_redo()
        self.undo_button.setEnabled(undo)
        self.redo_button.setEnabled(redo)
        # The menu is built after the widgets, so this can run before it exists
        if hasattr(self, "undo_action"):
            self.undo_action.setEnabled(undo)
            self.redo_action.setEnabled(redo)

    def move_edge(self, which):
        """Drag the start or end of the selected region to the playhead."""
        if self.selected < 0 or not self.video:
            self.note("Select a region first, then move to where it should "
                      "start or end")
            return
        event = self.regions.events[self.selected]
        fps = self.video.fps
        first = int(round(event["start"] * fps))
        last = int(round(event.get("blur_until", event["end"]) * fps))
        here = self.video.index
        if which == "start":
            if here > last:
                self.note("That is past the end of this region")
                return
            first = here
        else:
            if here < first:
                self.note("That is before the start of this region")
                return
            last = here
        was = event.get("duration", 0.0)
        count = self.regions.set_span(self.selected, first, last, fps)
        if not count:
            self.note("Nothing to change")
            return
        self.selection = [self.regions.events.index(event)]
        self.selected = self.selection[0]
        self.refresh_list()
        self.redraw()
        grown = self.regions.events[self.selected]
        self.note(f"Region now runs {timecode(grown['start'])} to "
                  f"{timecode(grown['end'])} - {was:.1f}s to {grown['duration']:.1f}s, "
                  f"{count} frames")

    def _update_span_label(self):
        if self.selected < 0 or self.selected >= len(self.regions.events):
            self.span_label.setText("no region selected")
            self.start_here.setEnabled(False)
            self.end_here.setEnabled(False)
            return
        event = self.regions.events[self.selected]
        self.span_label.setText(
            f"{timecode(event['start'])} to {timecode(event.get('blur_until', event['end']))}"
            f"   ({event.get('duration', 0):.1f}s, {event.get('count', 0)} frames)")
        self.start_here.setEnabled(True)
        self.end_here.setEnabled(True)

    def _update_delete_button(self):
        self._update_history_buttons()
        self._update_span_label()
        count = len(self.selection)
        self.delete_button.setText(
            "Delete selected  (Del)" if count <= 1
            else f"Delete {count} selected  (Del)")
        self.delete_button.setEnabled(count > 0)

    def select_all(self):
        shown = self.events_list if self.panel_tabs.currentIndex() == 0 else self.marks_list
        shown.selectAll()
        shown.setFocus()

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
        self.regions.correct_at(index, self.video.index,
                                [rect.left(), rect.top(),
                                 rect.right(), rect.bottom()],
                                self.video.fps)
        self.refresh_list()
        self.redraw()
        self.note(f"Corrected this region at {timecode(self.video.index / self.video.fps)} "
                  f"- the frames back to the previous mark follow the correction")

    def delete_pressed(self):
        if self.panel_tabs.currentIndex() == 1 and self.marks_list.selectedItems():
            self.remove_picked_marks()
        else:
            self.delete_selected()

    def delete_selected(self):
        if not self.selection:
            return
        count = self.regions.remove_many(self.selection)
        self.selection, self.selected = [], -1
        self.refresh_list()
        self.redraw()
        self.note(f"Removed {count} region{'s' if count != 1 else ''}")

    def refresh_list(self):
        self.events_list.blockSignals(True)
        self.events_list.clear()
        for event in self.regions.events:
            mark = "hand" if event.get("source") == "manual" else "auto"
            marks = ""
            if event.get("source") == "manual":
                count = sum(1 for point in (event.get("points") or [])
                             if point.get("mark"))
                marks = f"  {count} mark{'s' if count != 1 else ''}"
            item = QListWidgetItem(
                f"{timecode(event['start'])}   {event['kind']:<5} {mark}   "
                f"{event.get('duration', 0):.1f}s{marks}")
            detail = event["kind"].capitalize()
            if event.get("source") == "manual":
                detail += f", by hand, {marks.strip()}"
            item.setData(Qt.UserRole, {
                "kind": event["kind"], "source": event.get("source", "auto"),
                "start": timecode(event["start"]), "detail": detail,
                "duration": f"{event.get('duration', 0):.1f} s"})
            self.events_list.addItem(item)
        self.panel_tabs.setLabel(0, f"Regions  {len(self.regions.events)}")
        self.selection = [i for i in self.selection
                          if 0 <= i < len(self.regions.events)]
        for index in self.selection:
            self.events_list.item(index).setSelected(True)
        if self.selected >= len(self.regions.events):
            self.selected = -1
        self.events_list.setCurrentRow(self.selected)
        self.events_list.blockSignals(False)
        self._update_delete_button()

    # -- models ---------------------------------------------------------------
    def show_models(self):
        if self.models_window is None:
            self.models_window = ModelsDialog(self)
            self.models_window.changed.connect(self._models_changed)
            self.models_window.releasing.connect(self._release_models)
            self.models_window.uninstall_library.connect(self._reopen_to_uninstall)
            self.models_window.in_use = lambda: bool(
                self.job or self.snapper or self.tracking)
        self.models_window.refresh()
        self.models_window.show()
        self.models_window.raise_()

    def _models_changed(self):
        Snap.detectors = None            # loaded again with the new file next time

    def _release_models(self):
        Snap.detectors = Snap.sam = None
        gc.collect()

    def _reopen_to_uninstall(self, name):
        """Libraries are in use while this runs: a new process removes them after it."""
        studio_setup.reopen(["--uninstall", name, "--after", str(os.getpid())])
        self.models_window.close()
        self.close()

    def _needs_models(self, tools_only=False):
        """Offer the download when something is missing, instead of failing later."""
        lacking = components.missing() + ([] if tools_only else model_store.missing())
        if not lacking:
            return False
        self.note("Missing: " + ", ".join(m["name"].lower() for m in lacking))
        self.show_models()
        return True

    # -- detection and rendering -------------------------------------------
    def note(self, text):
        self.log.setText(text)

    def _retire(self, name):
        """Drop a worker only once its run() has returned.

        Workers report as their last act, so this slot can run while run() is
        still unwinding. Dropping the last reference then destroys a running
        QThread, which Qt treats as fatal and aborts the whole app.
        """
        thread = getattr(self, name)
        if thread is not None:
            thread.wait()
        setattr(self, name, None)

    def _start(self, arguments, label):
        if self.job or self.tracking:
            QMessageBox.information(self, "Blur Studio",
                                    "Something is already running.")
            return
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)         # busy, until a percentage is printed
        self.stop_button.setVisible(True)
        self.note(f"{label}...")
        self._show_tray()
        self.job_started = time.monotonic()
        self.job = Command(arguments)
        self.job.line.connect(self._job_line)
        self.job.ended.connect(lambda code: self._job_done(code, label))
        self.job.start()

    def _job_line(self, text):
        if text.strip():
            self.note(text.strip())
        percent = re.search(r"\((\d+)%\)", text)
        marker = re.search(r"marker (\d+)/(\d+)", text)
        if percent:
            self.progress.setRange(0, 100)
            self.progress.setValue(int(percent.group(1)))
        elif marker:
            self.progress.setRange(0, int(marker.group(2)))
            self.progress.setValue(int(marker.group(1)))

    def _show_tray(self):
        """Windows only shows a notification for an icon that is in the tray."""
        if self.tray is None and QSystemTrayIcon.isSystemTrayAvailable():
            self.tray = QSystemTrayIcon(
                theme.app_icon(), self)
            self.tray.setToolTip("Blur Studio")
            self.tray.activated.connect(lambda _reason: self._come_forward())
            self.tray.messageClicked.connect(self._come_forward)
            self.tray.show()

    def _come_forward(self):
        self.setWindowState(self.windowState() & ~Qt.WindowMinimized)
        self.raise_()
        self.activateWindow()

    def notify(self, title, text, failed=False):
        if self.tray:
            self.tray.showMessage(title, text, QSystemTrayIcon.Critical if failed
                                  else QSystemTrayIcon.Information)

    def _job_done(self, code, label):
        stopped = self.job is not None and self.job.stopping
        last_line = self.log.text()
        self._retire("job")
        self.progress.setVisible(False)
        self.stop_button.setVisible(False)
        name = Path(self.video.path).name if self.video else ""
        minutes, seconds = divmod(int(time.monotonic() - self.job_started), 60)
        if code == 0:
            self.note(f"{label} finished")
            if self.pending_report and Path(self.pending_report).exists():
                self._read_report(Path(self.pending_report))
            self.notify(f"{label} finished", f"{name}\nTook {minutes} min {seconds} s")
        elif stopped:
            self.note(f"{label} stopped")
        else:
            self.notify(f"{label} failed", f"{name}\n{last_line}", failed=True)
            self.note(f"{label} failed (exit {code}) - the last line above says why")
        self.pending_report = None

    def stop_job(self):
        if self.tracking:
            self.stop_tracking()
        elif self.job:
            self.job.stop()
            self.note("Stopping...")

    def _needs_video(self):
        if not self.video:
            QMessageBox.information(self, "Blur Studio", "Open a video first.")
            return True
        return False

    def analyse_all(self):
        if self._needs_video() or self._needs_models():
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

    def analyse_markers(self):
        """Detect only around markers exported from DaVinci Resolve."""
        if self._needs_video() or self._needs_models():
            return
        csv_path, _ = QFileDialog.getOpenFileName(
            self, "Resolve marker export (yellow = plate, purple = face)",
            str(Path(self.video.path).parent), "Marker CSV (*.csv)")
        if not csv_path:
            return
        out = str(Path(self.video.path).with_name(
            f"blur_report_{Path(self.video.path).stem}.json"))
        if Path(out).exists() and QMessageBox.question(
                self, "Analyse at markers",
                f"{Path(out).name} already exists and will be replaced, hand-placed "
                "regions included.\n\nReplace it?") != QMessageBox.Yes:
            return
        self.pending_report = out
        self._start(["--video", self.video.path, "--dry-run", "--every-frame",
                     "--markers", csv_path, "--report", out],
                    "Analysing around the Resolve markers")

    def load_markers(self):
        """Read Resolve's marker export, to visit each marker in turn."""
        if self._needs_video():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Resolve markers", str(Path(self.video.path).parent), "CSV (*.csv)")
        if not path:
            return
        try:
            markers = bp.parse_resolve_markers(path, self.video.fps)
        except Exception as error:
            self.note(f"Could not read those markers: {error}")
            return
        total = self.video.count / self.video.fps
        self.markers = [m for m in markers if 0 <= m["t"] < total]
        self.redraw()
        late = len(markers) - len(self.markers)
        self.note(f"{len(self.markers)} markers loaded - N goes to the next one, click the "
                  f"plate or face there and SAM follows it"
                  + (f" ({late} outside this video ignored)" if late else ""))

    def goto_marker(self, direction):
        """Jump to the next or previous marker and set plate or face from its colour."""
        stops = sorted(self.markers + self.marks, key=lambda m: m["t"])
        if not self.video or not stops:
            self.note("No marks yet - pick Mark (M) and click plates and faces")
            return
        here = self.video.index
        frames = [int(round(m["t"] * self.video.fps)) for m in stops]
        if direction > 0:
            picks = [i for i, f in enumerate(frames) if f > here]
            number = picks[0] if picks else None
        else:
            picks = [i for i, f in enumerate(frames) if f < here]
            number = picks[-1] if picks else None
        if number is None:
            self.note("No more markers that way")
            return
        marker = stops[number]
        self.timer.stop()
        self.play_button.setText("Play")
        self.kind.setCurrentText(marker["kind"])
        self.selected, self.selection = -1, []   # a new box starts a new region
        self.show_index(frames[number])
        advice = (f" ({marker['name']}) - click it or draw a box" if "name" in marker
                  else " - tracked" if self._is_done(marker) else " - to track")
        self.note(f"Mark {number + 1}/{len(stops)}: {marker['kind']}{advice}")

    def analyse_here(self):
        """Detect in the next 15 seconds only - minutes instead of hours."""
        if self._needs_video() or self._needs_models():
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
        if self._needs_video() or self._needs_models(tools_only=True):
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
        if self._needs_video() or self._needs_models(tools_only=True):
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
        self.stop_tracking(quiet=True)
        if self.models_window:
            self.models_window.shut_down()
        if self.job:
            self.job.stop()
            self.job.wait()
        if self.snapper:
            self.note("Finishing the last mark before closing...")
            self.snapper.requestInterruption()
            self.snapper.wait()
        if self.video:
            self.video.release()
        if self.tray:
            self.tray.hide()
        event.accept()


def log_qt_messages(stream):
    """Qt explains a fatal abort only through this handler, just before it dies."""
    def handle(mode, _context, message):
        if mode == QtMsgType.QtDebugMsg or mode == QtMsgType.QtInfoMsg:
            return
        level = {QtMsgType.QtWarningMsg: "warning", QtMsgType.QtCriticalMsg: "critical",
                 QtMsgType.QtFatalMsg: "FATAL"}.get(mode, str(mode))
        stream.write(f"--- {datetime.now():%H:%M:%S} Qt {level}: {message}\n")
        stream.flush()
    qInstallMessageHandler(handle)


def main():
    if sys.platform == "win32":
        # Its own taskbar button and icon, instead of Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("BlurStudio")
    application = QApplication(sys.argv)
    application.setApplicationName("Blur Studio")
    if CRASH_STREAM:
        log_qt_messages(CRASH_STREAM)
    window = Studio()
    window.show()
    if CRASHED_BEFORE:
        window.note(f"The last session ended unexpectedly - {CRASH_LOG.name} "
                    "next to the app says why")
    code = application.exec()
    if CRASH_STREAM:
        CRASH_STREAM.write(f"=== closed {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    sys.exit(code)


if __name__ == "__main__":
    main()