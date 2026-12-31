"""Mark every plate and face first, then track them all in one go.

A mark is a click (or a drawn box) on one frame. Placing one costs nothing, so a
whole video can be marked while it plays. Tracking then turns each mark into one
region, in the background. Marks are kept in a small file beside the video.
"""
import json
import os
import uuid
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

MARK_MODE = 2
NEAR_FRAMES = 15        # a mark shows, faded, this far from its own frame
PIN_REACH = 12          # pixels on screen within which a click takes a mark away


class Marking:
    """The part of the window that keeps marks and tracks them."""

    def _init_marks(self):
        self.marks = []
        self.tracking = None        # the mark being followed right now
        self.tried = set()          # marks this run is done with, found or not
        self.track_done = 0
        self.track_problems = []
        self._waiting, self._waiting_for = set(), None

    # -- the file beside the video --------------------------------------------
    def _marks_path(self):
        video = Path(self.video.path)
        return video.with_name(f"blur_marks_{video.stem}.json")

    def _load_marks(self):
        self._init_marks()
        path = self._marks_path()
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))["marks"]
                self.marks = [{key: mark[key] for key in
                               ("id", "frame", "t", "kind", "x", "y", "box")}
                              for mark in saved]
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.note(f"Could not read {path.name}: {error}")

    def _save_marks(self):
        path = self._marks_path()
        try:
            if not self.marks:
                path.unlink(missing_ok=True)
                return
            partial = path.with_name(path.name + ".part")
            partial.write_text(json.dumps({"marks": self.marks}, indent=1),
                               encoding="utf-8")
            os.replace(partial, path)
        except OSError as error:
            self.note(f"Could not save the marks: {error}")

    # -- placing and removing -------------------------------------------------
    def canvas_clicked(self, x, y):
        if self.mode.currentIndex() != MARK_MODE:
            self.snap_at(x, y)
        elif self.video:
            frame = self._pressed_frame()
            under = self._mark_under(x, y, frame)
            if under:
                self.remove_mark(under)
            else:
                self.add_mark(x, y, frame)

    def _pressed_frame(self):
        """The frame clicked on, which playback may have left since."""
        frame = self.canvas.pressed_index
        return self.video.index if frame is None else frame

    def _mark_under(self, x, y, frame):
        reach = PIN_REACH / max(1e-6, self.canvas._scale)
        near = [mark for mark in self.marks if mark["frame"] == frame
                and abs(mark["x"] - x) <= reach and abs(mark["y"] - y) <= reach]
        return near[-1] if near else None

    def add_mark(self, x, y, frame, box=None):
        self.marks.append({
            "id": uuid.uuid4().hex[:12], "frame": int(frame),
            "t": round(frame / self.video.fps, 3), "kind": self.kind.currentText(),
            "x": float(x), "y": float(y), "box": box and [float(v) for v in box]})
        self._marks_changed()
        self.note(f"{self.kind.currentText().capitalize()} marked - {self._count(self.pending())}"
                  f" to track. Click a mark again to remove it.")

    def remove_mark(self, mark):
        if mark is self.tracking:
            self.note("That one is being tracked right now")
            return
        self.marks.remove(mark)
        self._marks_changed()
        self.note(f"Mark removed - {self._count(self.pending())} to track")

    def clear_marks(self):
        if self.tracking:
            self.note("Stop the tracking first")
            return
        if self.marks and QMessageBox.question(
                self, "Clear marks", f"Remove all {self._count(self.marks)}? "
                "Regions already tracked stay.") == QMessageBox.Yes:
            self.marks = []
            self._marks_changed()

    def _marks_changed(self):
        self._save_marks()
        self.redraw()

    @staticmethod
    def _count(marks):
        return f"{len(marks)} mark{'s' if len(marks) != 1 else ''}"

    # -- which are done -------------------------------------------------------
    def _is_done(self, mark):
        """A region came from this mark, or already blurs the spot it is on."""
        for event in self.regions.events:
            if event.get("from_mark") == mark["id"]:
                return True
            if event["kind"] != mark["kind"] or not (
                    event["start"] <= mark["t"] <= event.get("blur_until", event["end"])):
                continue
            box = self.regions._box_at(event, mark["t"])
            if box and box[0] <= mark["x"] <= box[2] and box[1] <= mark["y"] <= box[3]:
                return True
        return False

    def pending(self):
        return [mark for mark in self.marks if not self._is_done(mark)]

    def show_marks(self):
        """Pins on the picture, triangles on the timeline, the number on the button."""
        # Worked out again at every change, but not for every frame while playing
        state = (len(self.marks), len(self.regions.events))
        if not self.timer.isActive() or state != self._waiting_for:
            self._waiting = {mark["id"] for mark in self.pending()}
            self._waiting_for = state
        waiting = self._waiting
        here = self.video.index
        self.canvas.index = here
        pins = []
        for mark in self.marks:
            away = abs(mark["frame"] - here)
            if mark["id"] in waiting and away <= NEAR_FRAMES:
                pins.append((mark["x"], mark["y"], mark["kind"],
                             mark["box"] if away == 0 else None, 1.0 if away == 0 else 0.35))
        self.canvas.pins = pins
        self.canvas.update()
        self.track_button.setText(f"Track ({len(waiting)})" if waiting else "Track")
        self.track_button.setEnabled(bool(waiting) and self.tracking is None)
        self._update_history_buttons()
        return self.markers + [dict(mark, done=mark["id"] not in waiting)
                               for mark in self.marks]

    # -- tracking -------------------------------------------------------------
    def start_tracking(self):
        if self._needs_video() or self._needs_models() or self.tracking:
            return
        if self.job or self.snapper:
            self.note("Something is already running - wait for it, or stop it first")
            return
        if not self.pending():
            self.note("Nothing to track - pick Mark (M) and click plates and faces first")
            return
        self._show_tray()
        self.tried, self.track_done, self.track_problems = set(), 0, []
        self.progress.setVisible(True)
        self.stop_button.setVisible(True)
        self._track_next()

    def _left(self):
        return sorted((mark for mark in self.pending() if mark["id"] not in self.tried),
                      key=lambda mark: mark["frame"])

    def _track_next(self):
        # Asked again each time, so marks placed meanwhile join in and one plate
        # marked twice is followed once
        left = self._left()
        if not left:
            self._tracking_over()
            return
        mark = self.tracking = left[0]
        done = len(self.tried)
        self.progress.setRange(0, done + len(left))
        self.progress.setValue(done)
        self.note(f"Tracking {done + 1} of {done + len(left)}...")
        self.snapper = self._mark_worker(mark)
        self.snapper.ready.connect(self._mark_tracked)
        self.snapper.failed.connect(self._mark_failed)
        self.snapper.start()
        self.redraw()

    def _mark_tracked(self, event, mark=None):
        mark = mark or self.tracking
        if mark is None or mark is not self.tracking:   # stopped, or another video opened
            return
        if self.canvas._drag:               # adding now would renumber the box in hand
            QTimer.singleShot(150, lambda: self._mark_tracked(event, mark))
            return
        guessed = self.snapper.guessed
        self._retire("snapper")
        event["from_mark"] = mark["id"]
        if guessed:
            self.track_problems.append((mark, "nothing detected there, check the box"))
        chosen = [self.regions.events[i] for i in self.selection]
        current = self.regions.events[self.selected] if self.selected >= 0 else None
        self.regions.add(event)
        self.selection = [i for i, e in enumerate(self.regions.events)
                          if any(e is one for one in chosen)]
        self.selected = next((i for i, e in enumerate(self.regions.events)
                              if e is current), -1)
        self.track_done += 1
        self._mark_finished(mark)

    def _mark_failed(self, message):
        if self.tracking is None:
            return
        mark = self.tracking
        self._retire("snapper")
        self.track_problems.append((mark, message))
        self._mark_finished(mark)

    def _mark_finished(self, mark):
        self.tried.add(mark["id"])
        self.tracking = None
        self.refresh_list()
        self._track_next()

    def stop_tracking(self, quiet=False):
        """The mark in hand is dropped and stays to be tracked; the rest are kept."""
        if self.tracking is None:
            return
        self.tracking = None
        self.snapper.requestInterruption()
        self._retire("snapper")
        if not quiet:
            self._tracking_over(stopped=True)

    def _tracking_over(self, stopped=False):
        self.tracking = None
        self.progress.setVisible(False)
        self.stop_button.setVisible(False)
        self.redraw()
        text = (f"{self.track_done} region{'s' if self.track_done != 1 else ''} added"
                " - Ctrl+S saves them")
        if stopped:
            text = f"Stopped: {text}, {self._count(self.pending())} left"
        if self.track_problems:
            text += ". Check: " + ", ".join(
                f"{self._timecode(mark['t'])} ({why})" for mark, why in self.track_problems)
        self.note(text)
        if not stopped:
            self.notify("Tracking finished", text)