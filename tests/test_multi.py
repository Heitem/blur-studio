import os, sys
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
w.video = bs.Video(T / "clip.mp4")
w.regions.blank(w.video)
w.slider.setEnabled(True); w.slider.setRange(0, w.video.count - 1)
w.show_index(150)

# five hand-drawn boxes spread over the clip
for n in range(5):
    w.show_index(100 + n * 10)
    w.pick(-1)                        # a fresh region each time, not one carried on
    w.canvas.boxDrawn.emit(QRectF(300 + n * 40, 500, 120, 44))
    w.snapper.wait(); app.processEvents()
check("five regions", len(w.regions.events) == 5, f"{len(w.regions.events)}")

print("\n-- selecting")
w.pick(1)
check("single click selects one", w.selection == [1] and w.selected == 1, str(w.selection))
w.pick(3, additive=True)
check("ctrl-click adds", sorted(w.selection) == [1, 3], str(w.selection))
w.pick(1, additive=True)
check("ctrl-click again removes", w.selection == [3], str(w.selection))
w.pick(-1)
check("clicking empty space clears", w.selection == [] and w.selected == -1)

print("\n-- the button reflects the selection")
check("disabled with nothing selected", not w.delete_button.isEnabled())
w.pick(0); w.pick(2, additive=True); w.pick(4, additive=True)
check("label counts them", w.delete_button.text().startswith("Delete 3 selected"),
      w.delete_button.text())
check("enabled", w.delete_button.isEnabled())

print("\n-- canvas knows what is selected")
w.show_index(100)
boxes = [b[0] for b in w.canvas.boxes]
check("canvas marked set matches", w.canvas.marked == set(w.selection),
      f"{sorted(w.canvas.marked)} vs {sorted(w.selection)}")

print("\n-- deleting them all at once")
before = [id(e) for e in w.regions.events]
kept = [before[1], before[3]]
w.delete_button.click()
check("three removed", len(w.regions.events) == 2, f"{len(w.regions.events)} left")
check("the right two survived", [id(e) for e in w.regions.events] == kept)
check("selection cleared", w.selection == [] and w.selected == -1)
check("button disabled again", not w.delete_button.isEnabled())

print("\n-- select all, then delete all")
w.select_all()
check("select all picks everything", sorted(w.selection) == [0, 1], str(w.selection))
w.delete_selected()
check("all gone", len(w.regions.events) == 0)

print("\n-- list selection drives the app selection")
for n in range(3):
    w.show_index(120 + n * 5)
    w.pick(-1)
    w.canvas.boxDrawn.emit(QRectF(700, 400, 100, 40))
    w.snapper.wait(); app.processEvents()
w.events_list.item(0).setSelected(True)
w.events_list.item(2).setSelected(True)
check("list multi-select understood", sorted(w.selection) == [0, 2], str(w.selection))

print("\n-- deleting is safe when indexes shift")
w.selection = [0, 1, 2]; w.selected = 0
w.delete_selected()
check("no leftovers, no crash", len(w.regions.events) == 0)

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)