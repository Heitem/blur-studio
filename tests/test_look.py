"""The timeline, segmented buttons, region rows and progress bar do what they show."""
import sys
import _support
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
import blur_studio as bs

fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

app = QApplication.instance() or QApplication(sys.argv)
w = bs.Studio(); w.resize(1400, 880); w.show()
clip = str(_support.clip())
bs.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (clip, ""))
w._read_report = lambda path: None          # no report left by another suite
w.markers = [{"t": 1.0, "kind": "plate", "name": "old video"}]
w.open_video(); app.processEvents()
check("a new video drops the old markers", w.markers == [])
check("title names the video", "clip.mp4" in w.windowTitle())

print("\n-- keyboard")
w.activateWindow(); app.processEvents()
def press(key):
    QTest.keyClick(app.focusWidget() or w, key)
w.show_index(100); press(Qt.Key_Right)
check("arrows step frames from the start", w.video.index == 101, f"index {w.video.index}")
QTest.mouseClick(w.hold.lineEdit(), Qt.LeftButton); press(Qt.Key_Return); press(Qt.Key_Left)
check("and again after editing the follow time", w.video.index == 100, f"index {w.video.index}")

print("\n-- timeline")
line = w.slider
for frame in (0, 150, 299):
    QTest.mouseClick(line, Qt.LeftButton, pos=QPoint(round(line._x(frame)), 40))
    check(f"click at frame {frame}", w.video.index == frame, f"index {w.video.index}")
QTest.mousePress(line, Qt.LeftButton, pos=QPoint(round(line._x(30)), 40))
QTest.mouseMove(line, QPoint(round(line._x(90)), 40)); app.processEvents()
QTest.mouseRelease(line, Qt.LeftButton, pos=QPoint(round(line._x(90)), 40))
check("dragging follows the mouse", w.video.index == 90, f"index {w.video.index}")

def event(kind, source, start, end):
    return {"kind": kind, "source": source, "start": start, "end": end, "blur_until": end,
            "duration": end - start, "count": 30, "region": [10, 10, 60, 30],
            "points": [{"frame": int(start * 30), "t": start, "region": [10, 10, 60, 30]}]}
w.regions.events = [event("plate", "auto", 1, 3), event("face", "auto", 5, 7)]
w.refresh_list(); w.redraw(); w.show_index(0); app.processEvents()
image = line.grab().toImage()
scale = image.width() / line.width()
def colour(seconds, y):
    return image.pixelColor(round(line._x(seconds * 30) * scale), round(y * scale))
plate, face, empty = colour(2, 30), colour(6, 52), colour(6, 30)
check("plate drawn blue in the upper lane", plate.blue() > plate.red() + 40, plate.name())
check("face drawn orange in the lower lane", face.red() > face.blue() + 40, face.name())
check("nothing drawn where nothing blurs", abs(empty.red() - empty.blue()) < 10, empty.name())
check("count shown", w.panel_tabs.group.button(0).text() == "Regions  2")
check("rows carry their details",
      w.events_list.item(1).data(Qt.UserRole)["detail"] == "Face")

print("\n-- what is on the picture now")
w.show_index(60); app.processEvents()
check("outlined while shown", w.rows.shown == {0} and w.slider.shown == {0}, str(w.rows.shown))
def edge(row):
    rect = w.events_list.visualItemRect(w.events_list.item(row))
    shot = w.events_list.viewport().grab().toImage(); k = shot.width() / w.events_list.viewport().width()
    return shot.pixelColor(round(rect.center().x() * k), round((rect.top() + 1) * k))
check("the outline is drawn on that row only", edge(0).blue() > 200 and edge(1).blue() < 80,
      f"{edge(0).name()} {edge(1).name()}")
w.show_index(120); app.processEvents()
check("gone between regions", w.rows.shown == set() and edge(0).blue() < 80)
w.regions.events = [event("plate", "auto", n / 10, n / 10 + 0.05) for n in range(90)]
w.refresh_list(); w.show_index(0); app.processEvents()
w.show_index(240); app.processEvents()
rect = w.events_list.visualItemRect(w.events_list.item(min(w.rows.shown or {0})))
check("the list follows to it", w.rows.shown and w.events_list.viewport().rect().contains(rect),
      f"{w.rows.shown} {rect}")
w.regions.events = [event("plate", "auto", 1, 3), event("face", "auto", 5, 7)]
w.refresh_list(); w.show_index(0)

print("\n-- buttons")
QTest.mouseClick(w.mode.group.button(1), Qt.LeftButton)
check("Add blur switches the canvas", w.canvas.adding and w.mode.currentIndex() == 1)
QTest.keyClick(w, Qt.Key_A)
check("A switches back", not w.canvas.adding and w.mode.currentIndex() == 0)
QTest.mouseClick(w.kind.group.button(1), Qt.LeftButton)
check("Face picked", w.kind.currentText() == "face")
QTest.keyClick(w, Qt.Key_Space)
check("Space plays after clicking buttons", w.timer.isActive() and w.play_button.text() == "Pause")
QTest.keyClick(w, Qt.Key_Space)

print("\n-- progress")
w.progress.setRange(0, 0)
w._job_line("   126/300 frames (42%) - 5 regions so far")
check("percentage", (w.progress.value(), w.progress.maximum()) == (42, 100))
w._job_line("   marker 7/141 plate at 0:49.20: NOTHING FOUND")
check("markers", (w.progress.value(), w.progress.maximum()) == (7, 141))
w.note("long " * 200); app.processEvents()
check("a long message does not widen the window", w.width() == 1400, f"{w.width()}")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)