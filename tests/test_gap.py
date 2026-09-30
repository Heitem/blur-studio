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
w.video = bs.Video(T / "clip.mp4"); w.regions.blank(w.video)
w.slider.setEnabled(True); w.slider.setRange(0, w.video.count - 1)
w.hold.setValue(0.2)

def draw(frame, x, y=1020):
    w.show_index(frame)
    w.canvas.boxDrawn.emit(QRectF(x, y, 120, 44))
    w.snapper.wait(); app.processEvents()

print("\n-- a mark far away starts its own region")
w.pick(-1); draw(30, 1000)          # 1.0s
first_end = w.regions.events[0].get("blur_until")
draw(280, 1500)                     # 9.3s: eight seconds past the end of the first
check("two regions, not one", len(w.regions.events) == 2,
      f"{len(w.regions.events)} region(s)")
durations = [round(e["duration"], 1) for e in w.regions.events]
check("neither claims the whole gap", max(durations) < 5.0, f"durations {durations}")

print("\n-- a mark close by still joins")
w.regions.events.clear(); w.regions.forget_history(); w.pick(-1)
draw(100, 1000)
w.pick(0)
draw(160, 1120)                     # 2.0s later, inside the limit
check("joined into one", len(w.regions.events) == 1, f"{len(w.regions.events)}")
check("covers the span", w.regions.events[0]["duration"] > 1.9,
      f"{w.regions.events[0]['duration']:.2f}s")

print("\n-- just past the limit does not join")
w.regions.events.clear(); w.regions.forget_history(); w.pick(-1)
draw(100, 1000)
w.pick(0)
draw(100 + int(30 * (bs.Regions.MAX_GAP_SECONDS + 3)), 1400)
check("separate regions past the limit", len(w.regions.events) == 2,
      f"{len(w.regions.events)}")

print("\n-- nothing is drawn inside a hole")
hole = {"kind": "plate", "source": "manual", "start": 87.0, "end": 430.0,
        "blur_until": 430.0, "duration": 343.0, "count": 2, "max_score": 1.0,
        "region": [0, 0, 100, 40],
        "points": [{"t": 87.0, "frame": 2610, "region": [10.0, 10.0, 110.0, 50.0]},
                   {"t": 430.0, "frame": 12900, "region": [900.0, 500.0, 1000.0, 540.0]}]}
check("box shown at the first mark", bs.Regions._box_at(hole, 87.0) is not None)
check("box shown at the second mark", bs.Regions._box_at(hole, 430.0) is not None)
check("nothing shown in the middle", bs.Regions._box_at(hole, 250.0) is None)
check("nothing shown well past a mark", bs.Regions._box_at(hole, 100.0) is None)
check("still shown just after a mark", bs.Regions._box_at(hole, 89.0) is not None)

print("\n-- a sampled automatic report still draws between its points")
sampled = {"kind": "plate", "start": 10.0, "end": 12.0, "blur_until": 12.0,
           "duration": 2.0, "count": 5, "max_score": 0.9, "region": [0, 0, 10, 10],
           "points": [{"t": 10.0 + n * 0.5, "frame": 300 + n * 15,
                       "region": [n * 10.0, 0.0, n * 10.0 + 100, 40.0]}
                      for n in range(5)]}
check("drawn between two sampled points",
      bs.Regions._box_at(sampled, 10.25) is not None)

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)