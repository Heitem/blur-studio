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

# a region that runs 100..160, drifting steadily to the right
points = [{"t": round(f / 30, 3), "frame": f,
           "region": [1000.0 + (f - 100) * 5, 600.0, 1120.0 + (f - 100) * 5, 644.0]}
          for f in range(100, 161)]
points[0]["mark"] = True
w.regions.events.append({"kind": "plate", "start": points[0]["t"],
                         "end": points[-1]["t"], "blur_until": points[-1]["t"],
                         "region": [1000.0, 600.0, 1420.0, 644.0], "count": len(points),
                         "max_score": 1.0, "source": "manual", "points": points,
                         "duration": 2.0})
w.refresh_list()
original = {p["frame"]: list(p["region"]) for p in points}

print("\n-- correcting one frame does not flatten the rest")
w.show_index(130); w.pick(0)
w.box_moved(0, QRectF(1500, 700, 120, 44))
pts = {p["frame"]: p["region"] for p in w.regions.events[0]["points"]}
check("the corrected frame took the new box", pts[130][:2] == [1500.0, 700.0],
      f"{[round(v) for v in pts[130]]}")
check("frames past the next mark are untouched", pts[160] == original[160],
      f"{[round(v) for v in pts[160]]} vs {[round(v) for v in original[160]]}")
check("the region did not collapse to one box",
      len({tuple(r) for r in pts.values()}) > 30,
      f"{len({tuple(r) for r in pts.values()})} distinct boxes")

print("\n-- the frames between the marks run to the correction")
check("frame 115 sits between the mark at 100 and the correction at 130",
      pts[100][0] < pts[115][0] < pts[130][0],
      f"{pts[100][0]:.0f} < {pts[115][0]:.0f} < {pts[130][0]:.0f}")
check("and it moves toward the corrected y as well",
      pts[100][1] < pts[115][1] < pts[130][1],
      f"{pts[100][1]:.0f} < {pts[115][1]:.0f} < {pts[130][1]:.0f}")

print("\n-- a second correction only rebuilds between the two")
w.show_index(150)
w.box_moved(0, QRectF(1800, 900, 120, 44))
pts = {p["frame"]: p["region"] for p in w.regions.events[0]["points"]}
check("frame 140 now runs between the two corrections",
      pts[130][0] < pts[140][0] < pts[150][0],
      f"{pts[130][0]:.0f} < {pts[140][0]:.0f} < {pts[150][0]:.0f}")
check("the first correction survived", pts[130][:2] == [1500.0, 700.0])
check("frames before the first mark unchanged", pts[100] == original[100])

print("\n-- corrections are marks, and count as such")
check("three marks now", w.regions.keyframes(0) == 3, f"{w.regions.keyframes(0)}")

print("\n-- span and coverage stay whole")
event = w.regions.events[0]
frames = sorted(p["frame"] for p in event["points"])
check("no holes", frames == list(range(frames[0], frames[-1] + 1)),
      f"{len(frames)} points, {frames[0]}..{frames[-1]}")
check("count matches", event["count"] == len(frames))

print("\n-- and it can be undone")
w.undo()
pts = {p["frame"]: p["region"] for p in w.regions.events[0]["points"]}
check("second correction undone", pts[150] != [1800.0, 900.0, 1920.0, 944.0])
check("first correction still there", pts[130][:2] == [1500.0, 700.0])

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)