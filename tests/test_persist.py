import os, sys, json
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import _support
from pathlib import Path
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QApplication
import blur_studio as bs
import blur_privacy as bp

T = _support.WORK
fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

app = QApplication.instance() or QApplication(sys.argv)
w = bs.Studio(); w.resize(1400, 880); w.show()
w.video = bs.Video(T / "clip.mp4"); w.regions.blank(w.video)
w.slider.setEnabled(True); w.slider.setRange(0, w.video.count - 1)
w.hold.setValue(0.2)          # short tracking, so gap-filling is what is tested
fps = w.video.fps

def draw(frame, x, y=600):
    """Mark a box the way the window does, waiting for the tracker."""
    w.show_index(frame)
    w.canvas.boxDrawn.emit(QRectF(x, y, 120, 44))
    w.snapper.wait()
    app.processEvents()

print("\n-- marking the plate once a second")
draw(165, 1930, 1020)                 # the van plate: content the flow can follow
check("a drawn box is followed, not left on one frame",
      w.regions.events[0]["count"] > 5, f"{w.regions.events[0]['count']} frames")
w.regions.events.clear(); w.pick(-1)

draw(100, 1000)
check("first mark makes a region", len(w.regions.events) == 1)

for n, x in [(130, 1040), (160, 1080), (190, 1120)]:
    draw(n, x)
check("still one region, not four", len(w.regions.events) == 1,
      f"{len(w.regions.events)} regions")

event = w.regions.events[0]
frames = sorted(p["frame"] for p in event["points"])
check("marks joined into one span", frames[0] <= 100 and frames[-1] >= 190,
      f"frames {frames[0]}..{frames[-1]}")
check("no holes between the marks",
      frames == list(range(frames[0], frames[-1] + 1)),
      f"{len(frames)} points across {frames[-1] - frames[0] + 1} frames")
check("four marks recorded", w.regions.keyframes(0) == 4, f"{w.regions.keyframes(0)}")

print("\n-- the filled frames move the box along")
by_frame = {p["frame"]: p["region"] for p in event["points"]}
check("box at 115 sits between the marks at 100 and 130",
      by_frame[100][0] < by_frame[115][0] < by_frame[130][0],
      f"{by_frame[100][0]:.0f} < {by_frame[115][0]:.0f} < {by_frame[130][0]:.0f}")

print("\n-- and it actually renders")
report = T / "persist.json"
w.regions.save(report)
prev, scan = bp.scan_from_report(report)
check("every frame in the span has a detection",
      len(scan["detections"]) == frames[-1] - frames[0] + 1,
      f"{len(scan['detections'])} detections over {frames[-1] - frames[0] + 1} frames")
check("all marked hand-placed", all(d.get("manual") for d in scan["detections"]))

print("\n-- deselecting starts a new region")
w.pick(-1)
draw(250, 1500)
check("new region when nothing is selected", len(w.regions.events) == 2,
      f"{len(w.regions.events)}")

print("\n-- a different kind never joins the wrong region")
w.pick(0); w.kind.setCurrentText("face")
draw(120, 1010)
check("face does not merge into a plate region", len(w.regions.events) == 3,
      f"{len(w.regions.events)}")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)