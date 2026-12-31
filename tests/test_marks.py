"""Marking plates and faces by clicking, then tracking them all."""
import sys
import time
import _support
from PySide6.QtCore import QPoint, QRectF, QThread, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
import blur_studio as bs

fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

app = QApplication.instance() or QApplication(sys.argv)
clip = _support.clip()
beside = clip.with_name("blur_marks_clip.json")
beside.unlink(missing_ok=True)
w = bs.Studio(); w.resize(1400, 880); w.show()
bs.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (str(clip), ""))
w._read_report = lambda path: None
sent = []
w.notify = lambda title, text, failed=False: sent.append((title, text))
w.open_video(); app.processEvents()

def click(x, y):
    spot = w.canvas.to_view([x, y, x, y]).topLeft()
    QTest.mouseClick(w.canvas, Qt.LeftButton, pos=QPoint(round(spot.x()), round(spot.y())))
def wait(until, limit=20):
    end = time.time() + limit
    while not until() and time.time() < end:
        app.processEvents(); time.sleep(0.005)

print("\n-- marking")
check("nothing to track yet", not w.track_button.isEnabled())
QTest.keyClick(w, Qt.Key_M)
check("M starts marking", w.mode.currentIndex() == 2 and w.canvas.adding)
w.show_index(150); app.processEvents(); click(1670, 1014)
check("a click only marks", len(w.marks) == 1 and w.snapper is None and not w.regions.events)
mark = w.marks[0]
check("where and when it was clicked", mark["frame"] == 150 and mark["kind"] == "plate"
      and abs(mark["x"] - 1670) < 3 and abs(mark["y"] - 1014) < 3, str(mark))
QTest.keyClick(w, Qt.Key_2); w.show_index(200); click(500, 500)
check("2 marks faces", w.marks[1]["kind"] == "face")
check("button counts them", w.track_button.text() == "Track (2)" and w.track_button.isEnabled())
click(500, 500)
check("clicking a mark removes it", len(w.marks) == 1)
click(600, 600); QTest.keyClick(w, Qt.Key_Z, Qt.ControlModifier)
check("Ctrl+Z takes back the last mark", len(w.marks) == 1)
QTest.keyClick(w, Qt.Key_1)
w.canvas.pressed_index = 80
w.canvas.boxDrawn.emit(QRectF(100, 100, 80, 30))
check("a drawn box is a mark, on the frame pressed on",
      w.marks[1]["box"] == [100, 100, 180, 130] and w.marks[1]["frame"] == 80)
w.toggle_play(); before = w.video.index
wait(lambda: w.video.index > before + 3)
click(900, 700)
check("marking does not stop playback", w.timer.isActive() and len(w.marks) == 3)
w.toggle_play()

print("\n-- kept beside the video")
ids = [m["id"] for m in w.marks]
w.open_video(); app.processEvents()
check("back after opening again", [m["id"] for m in w.marks] == ids)
w.show_index(0); w.goto_marker(1)
check("N goes to marks in order", w.video.index == 80, f"{w.video.index}")

print("\n-- the list of marks")
def rows():
    data = [w.marks_list.item(i).data(Qt.UserRole) for i in range(w.marks_list.count())]
    return [(d["start"], d["kind"], d["duration"]) for d in data]
def pick_row(row, keys=Qt.NoModifier):
    spot = w.marks_list.visualItemRect(w.marks_list.item(row)).center()
    QTest.mouseClick(w.marks_list.viewport(), Qt.LeftButton, keys, spot)
check("marking shows it", w.panel_tabs.currentIndex() == 1 and w.marks_list.isVisible())
check("every mark, in video order", len(rows()) == 3 and
      [r[0] for r in rows()] == sorted(r[0] for r in rows())
      and all(r[2] == "To track" for r in rows()), str(rows()))
check("counted on the tab", w.panel_tabs.group.button(1).text() == "Marks  3")
w.show_index(0); pick_row(2)
last = max(w.marks, key=lambda m: m["frame"])
check("clicking one goes to its frame", w.video.index == last["frame"], f"{w.video.index}")
w.add_mark(50, 50, 10); w.add_mark(60, 60, 12)
check("the picked one stays picked when others are added",
      [m["id"] for m in w._picked_marks()] == [last["id"]])
pick_row(0); QTest.keyClick(w, Qt.Key_Delete)
check("Del removes the picked mark", len(rows()) == 4 and not any(m["frame"] == 10 for m in w.marks))
bs.QMessageBox.question = staticmethod(lambda *a, **k: bs.QMessageBox.No)
w.select_all(); QTest.keyClick(w, Qt.Key_Delete)
check("several are asked about first", len(rows()) == 4)
w.marks_list.clearSelection(); pick_row(0); w.remove_marks_button.click()
check("the button removes too", len(rows()) == 3 and [m["id"] for m in w.marks] == ids)

print("\n-- tracking them all")
class Fake(QThread):
    """Answers like Snap, without the models."""
    ready, failed, note = Signal(dict), Signal(str), Signal(str)
    running = most = 0
    def __init__(self, mark):
        super().__init__(); self.mark, self.guessed = mark, mark["frame"] == 80
    def run(self):
        Fake.running += 1; Fake.most = max(Fake.most, Fake.running)
        self.msleep(60)
        Fake.running -= 1
        m = self.mark
        if m["x"] == 777:
            return self.failed.emit("no good")
        t, box = m["t"], [m["x"] - 20, m["y"] - 10, m["x"] + 20, m["y"] + 10]
        self.ready.emit({"kind": m["kind"], "source": "manual", "start": t - 0.5, "end": t + 0.5,
                         "blur_until": t + 0.5, "duration": 1.0, "count": 31, "region": box,
                         "points": [{"t": t + d, "frame": m["frame"] + int(d * 30), "region": box}
                                    for d in (-0.5, 0, 0.5)]})
real_worker = w._mark_worker
w._mark_worker = Fake
w.add_mark(1672, 1012, 155)              # the same plate again, five frames later
w.add_mark(777, 300, 280)
w.pick(-1)
QTest.keyClick(w, Qt.Key_T, Qt.ControlModifier)
check("Ctrl+T starts", w.tracking is not None and not w.stop_button.isHidden())
w.add_mark(300, 900, 20)                 # placed while it runs
wait(lambda: w.tracking is None)
check("one region per subject, the repeat skipped", len(w.regions.events) == 4,
      f"{len(w.regions.events)} regions from {len(w.marks)} marks")
check("one at a time", Fake.most == 1, f"{Fake.most}")
check("the one placed meanwhile was tracked too",
      any(abs(e["start"] - (20 / 30 - 0.5)) < 0.01 for e in w.regions.events))
check("told once, with what to check", len(sent) == 1 and "no good" in sent[0][1]
      and "nothing detected" in sent[0][1], str(sent))
states = [r[2] for r in rows()]
check("the list says how each went", states.count("Failed") == 1 and states.count("Check") == 1
      and states.count("Tracked") == 4, str(states))
w.pick(0); w.marks_list.item(0)
kept_marks = len(w.marks)
regions = len(w.regions.events); QTest.keyClick(w, Qt.Key_Delete)
check("Del on a picked region leaves the marks alone",
      len(w.regions.events) == regions - 1 and len(w.marks) == kept_marks)
w.regions.undo(); w.refresh_list(); w.redraw()
check("only the failed one is left", w.track_button.text() == "Track (1)", w.track_button.text())

print("\n-- stopping, and opening a video meanwhile")
w.regions.events.clear(); w.refresh_list()
w.start_tracking(); wait(lambda: len(w.regions.events) == 1)
w.stop_tracking(); app.processEvents()
kept = len(w.regions.events)
wait(lambda: False, 0.4)
check("stops, keeping what was done", w.tracking is None and w.snapper is None
      and len(w.regions.events) == kept == 1, f"{len(w.regions.events)}")
check("the rest still to track", len(w.pending()) >= 3, f"{len(w.pending())}")
w.start_tracking(); w.open_video(); wait(lambda: False, 0.4)
check("nothing lands in the newly opened video", not w.regions.events and w.tracking is None)

print("\n-- for real, on the van")
w.marks = []; w._mark_worker = real_worker
w.kind.setCurrentText("plate")
w.add_mark(1670, 1014, 150); w.add_mark(1672, 1014, 152)
w.start_tracking(); wait(lambda: w.tracking is None, 240)
check("two marks on one plate give one region", len(w.regions.events) == 1,
      f"{len(w.regions.events)}: {w.log.text()}")
if w.regions.events:
    e = w.regions.events[0]
    check("followed both ways from the click", e["points"][0]["frame"] < 145 or
          e["points"][-1]["frame"] > 160, f"{e['points'][0]['frame']} to {e['points'][-1]['frame']}")
w.marks = []; w._save_marks()
check("no marks, no file", not beside.exists())
w.close()

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)