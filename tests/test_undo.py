import os, sys, json
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import _support
from pathlib import Path
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QApplication
import blur_studio as bs

T = _support.WORK
fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

app = QApplication.instance() or QApplication(sys.argv)
w = bs.Studio(); w.resize(1400, 880); w.show()
w.video = bs.Video(T / "clip.mp4"); w.regions.blank(w.video)
w.slider.setEnabled(True); w.slider.setRange(0, w.video.count - 1)
w.hold.setValue(0.2)

def draw(frame, x, y=1020):
    w.show_index(frame)
    w.canvas.boxDrawn.emit(QRectF(x, y, 120, 44))
    w.snapper.wait(); app.processEvents()

print("\n-- buttons start disabled")
check("undo off", not w.undo_button.isEnabled())
check("redo off", not w.redo_button.isEnabled())

print("\n-- undo an added region")
w.pick(-1); draw(165, 1930)
check("region added", len(w.regions.events) == 1)
check("undo now available", w.undo_button.isEnabled())
w.undo_button.click()
check("region gone", len(w.regions.events) == 0, f"{len(w.regions.events)}")
check("redo now available", w.redo_button.isEnabled())
w.redo_button.click()
check("region back", len(w.regions.events) == 1)

print("\n-- undo a carry-on, restoring the shorter region")
covered = w.regions.events[0]["count"]
draw(195, 1990)
check("carried on", w.regions.events[0]["count"] > covered,
      f"{covered} -> {w.regions.events[0]['count']} frames")
w.undo()
check("back to the shorter region", w.regions.events[0]["count"] == covered,
      f"{w.regions.events[0]['count']} frames")
w.redo()
check("carried again", w.regions.events[0]["count"] > covered)

print("\n-- undo a move")
w.pick(0)
first = list(w.regions.events[0]["region"])
w.box_moved(0, QRectF(400, 400, 120, 44))
check("moved", w.regions.events[0]["region"][0] == 400)
w.undo()
check("move undone", w.regions.events[0]["region"] == first,
      f"{[round(v) for v in w.regions.events[0]['region']]}")

print("\n-- a bulk delete is one step")
w.pick(-1); draw(100, 1000)
w.pick(-1); draw(130, 1050)
count = len(w.regions.events)
check("three regions", count == 3, f"{count}")
w.select_all()
w.delete_button.click()
check("all deleted", len(w.regions.events) == 0)
w.undo()
check("one undo brings all three back", len(w.regions.events) == 3,
      f"{len(w.regions.events)}")

print("\n-- a new action clears the redo stack")
w.undo()
check("redo available after undo", w.redo_button.isEnabled())
w.pick(-1); draw(200, 1500)
check("redo cleared by a new change", not w.redo_button.isEnabled())

print("\n-- history does not survive loading another report")
w.regions.load(T / "blur_report_clip.json")
check("history cleared on load", not w.regions.can_undo() and not w.regions.can_redo())

print("\n-- undoing everything gets back to the loaded state")
loaded = len(w.regions.events)
w.pick(-1); draw(165, 1930)
w.pick(-1); draw(120, 1200)
while w.regions.can_undo():
    w.regions.undo()
check("back to what was loaded", len(w.regions.events) == loaded,
      f"{len(w.regions.events)} vs {loaded}")

print("\n-- snapshots share untouched regions rather than copying them")
big = [dict(kind="plate", start=float(n), end=float(n), region=[0, 0, 1, 1],
            points=[{"t": float(n), "frame": n, "region": [0, 0, 1, 1]}] * 50,
            duration=0.0) for n in range(1500)]
w.regions.events[:] = big
w.regions.forget_history()
snap = w.regions._snapshot([3])
check("only the touched region is copied", len(snap[1]) == 1, f"{len(snap[1])} copies")
check("the rest are the same objects",
      all(a is b for i, (a, b) in enumerate(zip(snap[0], big)) if i != 3))

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)