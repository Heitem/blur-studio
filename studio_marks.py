"""Mark every plate and face first, then track them all in one go.

A mark is a click (or a drawn box) on one frame. Placing one costs nothing, so a
whole video can be marked while it plays. Tracking then turns each mark into one
region, in the background. Marks are kept in a small file beside the video.
"""
import json
import os
import uuid
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QAbstractItemView, QListWidget, QListWidgetItem, QMessageBox

from studio_widgets import RegionDelegate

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
        self._listed = None         # what the list shows, to redo it only on change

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
        self._list_marks()
        return self.markers + [dict(mark, done=mark["id"] not in waiting)
                               for mark in self.marks]

    # -- the list ---------------------------------------------------------------
    def _build_marks_list(self):
        self.marks_list = QListWidget()
        self.marks_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.marks_list.setItemDelegate(RegionDelegate(self.marks_list))
        self.marks_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.marks_list.setMouseTracking(True)
        self.marks_list.currentRowChanged.connect(self._mark_picked)
        self.marks_list.itemSelectionChanged.connect(self._update_marks_button)

    def _mark_state(self, mark):
        """The word on the right of a row, and what there is to say about it."""
        problem = next((why for one, why in self.track_problems
                        if one["id"] == mark["id"]), "")
        if mark is self.tracking:
            return "Tracking", ""
        if mark["id"] in self._waiting:
            return ("Failed", problem) if problem else ("To track", "")
        return ("Check", problem) if problem else ("Tracked", "")

    def _list_marks(self):
        rows = [(mark, *self._mark_state(mark))
                for mark in sorted(self.marks, key=lambda mark: mark["frame"])]
        listed = [(mark["id"], state, problem) for mark, state, problem in rows]
        if listed == self._listed:
            return
        self._listed = listed
        chosen = {item.data(Qt.UserRole)["id"] for item in self.marks_list.selectedItems()}
        current = self.marks_list.currentItem()
        current = current.data(Qt.UserRole)["id"] if current else None
        scrolled = self.marks_list.verticalScrollBar().value()
        self.marks_list.blockSignals(True)
        self.marks_list.clear()
        for mark, state, problem in rows:
            detail = mark["kind"].capitalize() + (", drawn box" if mark["box"] else "")
            item = QListWidgetItem(f"{self._timecode(mark['t'])} {mark['kind']} {state}")
            item.setData(Qt.UserRole, {
                "id": mark["id"], "kind": mark["kind"], "source": "mark",
                "start": self._timecode(mark["t"]), "duration": state,
                "detail": f"{detail}, {problem}" if problem else detail})
            item.setToolTip(problem)
            self.marks_list.addItem(item)
            if mark["id"] == current:
                self.marks_list.setCurrentItem(item)
        for row in range(self.marks_list.count()):
            item = self.marks_list.item(row)
            item.setSelected(item.data(Qt.UserRole)["id"] in chosen)
        self.marks_list.blockSignals(False)
        self.marks_list.verticalScrollBar().setValue(scrolled)
        self.panel_tabs.setLabel(1, f"Marks  {len(rows)}")
        self._update_marks_button()

    def _picked_marks(self):
        ids = {item.data(Qt.UserRole)["id"] for item in self.marks_list.selectedItems()}
        return [mark for mark in self.marks if mark["id"] in ids]

    def _update_marks_button(self):
        count = len(self.marks_list.selectedItems())
        self.remove_marks_button.setEnabled(count > 0)
        self.remove_marks_button.setText(
            f"Remove {count} marks  (Del)" if count > 1 else "Remove mark  (Del)")

    def _mark_picked(self, row):
        """Show the frame a mark was placed on."""
        item = self.marks_list.item(row)
        if item is None or not self.video:
            return
        mark = next(m for m in self.marks if m["id"] == item.data(Qt.UserRole)["id"])
        self.timer.stop()
        self.play_button.setText("Play")
        self.selection, self.selected = [], -1      # Del is for the mark now
        self._sync_list_selection()
        self.show_index(mark["frame"])

    def remove_picked_marks(self):
        picked = [mark for mark in self._picked_marks() if mark is not self.tracking]
        if not picked:
            return
        if len(picked) > 1 and QMessageBox.question(
                self, "Remove marks", f"Remove {self._count(picked)}? "
                "Regions already tracked stay.") != QMessageBox.Yes:
            return
        gone = {mark["id"] for mark in picked}
        self.marks = [mark for mark in self.marks if mark["id"] not in gone]
        self._marks_changed()
        self.note(f"Removed {self._count(picked)}")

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