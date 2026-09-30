import os, sys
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

def fresh():
    w.regions.events.clear(); w.regions.forget_history()
    pts = [{"t": round(f/30, 3), "frame": f, "region": [1000.0 + f, 600.0, 1120.0 + f, 644.0]}
           for f in range(100, 141)]
    pts[0]["mark"] = True
    w.regions.events.append({"kind": "plate", "source": "manual", "start": pts[0]["t"],
        "end": pts[-1]["t"], "blur_until": pts[-1]["t"], "duration": round(40/30, 3),
        "region": [1000.0, 600.0, 1260.0, 644.0], "count": len(pts), "max_score": 1.0,
        "points": pts})
    w.pick(0); w.refresh_list()

print("\n-- buttons are off with nothing selected")
w.pick(-1); w._update_span_label()
check("start disabled", not w.start_here.isEnabled())
check("label says so", "no region" in w.span_label.text(), w.span_label.text())

print("\n-- trimming the end")
fresh()
w.show_index(120); w.pick(0)
w.end_here.click()
e = w.regions.events[0]
frames = [p["frame"] for p in e["points"]]
check("ends at the playhead", max(frames) == 120, f"last frame {max(frames)}")
check("start untouched", min(frames) == 100, f"first frame {min(frames)}")
check("duration recomputed", abs(e["duration"] - 20/30) < 0.01, f"{e['duration']:.3f}s")

print("\n-- trimming the start")
w.show_index(110); w.pick(0)
w.start_here.click()
frames = [p["frame"] for p in w.regions.events[0]["points"]]
check("starts at the playhead", min(frames) == 110, f"first frame {min(frames)}")
check("no holes", frames == list(range(110, 121)), f"{len(frames)} points")

print("\n-- extending past the end holds the edge box")
fresh()
w.show_index(160); w.pick(0)
last_box = list(w.regions.events[0]["points"][-1]["region"])
w.end_here.click()
pts = {p["frame"]: p for p in w.regions.events[0]["points"]}
check("extends to the playhead", max(pts) == 160, f"last frame {max(pts)}")
check("new frames hold the last box", pts[160]["region"] == last_box,
      f"{[round(v) for v in pts[160]['region']]} vs {[round(v) for v in last_box]}")
check("added frames are marked filled", pts[160].get("filled") is True)
check("original frames untouched", pts[140]["region"] == last_box)

print("\n-- extending before the start")
fresh()
w.show_index(60); w.pick(0)
first_box = list(w.regions.events[0]["points"][0]["region"])
w.start_here.click()
pts = {p["frame"]: p for p in w.regions.events[0]["points"]}
check("extends back to the playhead", min(pts) == 60, f"first frame {min(pts)}")
check("new frames hold the first box", pts[60]["region"] == first_box)

print("\n-- an edge cannot cross the other")
fresh()
w.show_index(200); w.pick(0)
before = dict(w.regions.events[0])
w.start_here.click()
check("start past the end refused", w.regions.events[0]["duration"] == before["duration"],
      f"{w.regions.events[0]['duration']:.3f}s")
w.show_index(10); w.pick(0)
w.end_here.click()
check("end before the start refused", w.regions.events[0]["duration"] == before["duration"])

print("\n-- it can be undone")
fresh()
original = w.regions.events[0]["duration"]
w.show_index(120); w.pick(0); w.end_here.click()
check("changed", abs(w.regions.events[0]["duration"] - original) > 0.1)
w.undo()
check("undone", abs(w.regions.events[0]["duration"] - original) < 0.001,
      f"{w.regions.events[0]['duration']:.3f}s")

print("\n-- the renderer agrees with the new span")
fresh()
w.show_index(120); w.pick(0); w.end_here.click()
report = T / "span.json"
w.regions.save(report)
prev, scan = bp.scan_from_report(report)
frames = sorted(d["frame"] for d in scan["detections"])
check("renderer sees exactly the kept frames", frames == list(range(100, 121)),
      f"{len(frames)} detections, {frames[0]}..{frames[-1]}")

print("\n-- label reflects the selection")
w.pick(0); w._update_span_label()
check("label shows the span", "to" in w.span_label.text() and "frames" in w.span_label.text(),
      w.span_label.text())

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)