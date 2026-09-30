"""Drive Blur Studio without a screen and check the pieces actually work."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import _support

from PySide6.QtCore import QPointF, QRectF                       # noqa: E402
from PySide6.QtWidgets import QApplication                       # noqa: E402

import blur_studio as bs                                          # noqa: E402
import blur_privacy as bp                                         # noqa: E402

CLIP = _support.clip()
REPORT = CLIP.with_name("blur_report_clip.json")

fails = []


def check(name, condition, detail=""):
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not condition:
        fails.append(name)


app = QApplication.instance() or QApplication(sys.argv)
window = bs.Studio()
window.resize(1400, 880)
window.show()

print("\n-- opening the video")
window.video = bs.Video(CLIP)
window.regions.blank(window.video)
window.slider.setEnabled(True)
window.slider.setRange(0, window.video.count - 1)
window.show_index(0)
check("video opened", window.video.count == 300,
      f"{window.video.width}x{window.video.height} {window.video.count} frames")
check("frame decoded", window.canvas.pixmap is not None)

print("\n-- seeking")
window.show_index(165)                      # 5.5s in, van close and plate legible
check("seek lands on the asked frame", window.video.index == 165,
      f"index={window.video.index}")
window.show_index(166)
check("single step forward", window.video.index == 166)
window.show_index(40)
check("backward seek", window.video.index == 40)

print("\n-- coordinate mapping (source <-> view)")
window.canvas.show_frame(window.video.at(165))
window.canvas.resize(1280, 660)
scale, origin = window.canvas._fit()
window.canvas._scale, window.canvas._origin = scale, origin
point = window.canvas.to_source(QPointF(origin.x() + 100 * scale,
                                        origin.y() + 50 * scale))
check("view point maps back to source", abs(point.x() - 100) < 0.5 and abs(point.y() - 50) < 0.5,
      f"({point.x():.2f}, {point.y():.2f})")

print("\n-- click-to-snap on the van plate (runs the real detector)")
frame_index = 165
snap = bs.Snap(str(CLIP), frame_index, (2000.0, 1045.0), "plate", window.cfg, 0.5)
messages = []
snap.note.connect(messages.append)
result = {}
snap.ready.connect(result.update)
snap.failed.connect(lambda m: result.update({"error": m}))
snap.run()                                   # synchronous, no thread needed here
check("snap produced an event", "error" not in result and bool(result),
      result.get("error", ""))
if result and "error" not in result:
    box = result["region"]
    check("box is plate-shaped", 1.2 < (box[2] - box[0]) / max(1, box[3] - box[1]) < 6.0,
          f"{box[2]-box[0]:.0f}x{box[3]-box[1]:.0f}")
    check("tracked both ways", result["count"] > 15, f"{result['count']} frames")
    frames = [p["frame"] for p in result["points"]]
    check("covers frames either side", min(frames) < frame_index < max(frames),
          f"{min(frames)}..{max(frames)}")
    print("     notes:", " | ".join(messages))

print("\n-- adding, drawing, moving, deleting")
window.regions.add(dict(result))
check("event stored", len(window.regions.events) == 1)
window.show_index(frame_index)
visible = window.regions.at(frame_index / window.video.fps)
check("region is visible on its own frame", len(visible) == 1)
window.pick(-1)                       # nothing selected, so this starts its own region
window.canvas.boxDrawn.emit(QRectF(500, 500, 120, 40))
window.snapper.wait(); app.processEvents()
check("drawn box added", len(window.regions.events) == 2,
      f"{len(window.regions.events)} regions")
window.selected = 1
window.box_moved(1, QRectF(600, 520, 120, 40))
moved = window.regions.events[1]["region"]
check("box moved", abs(moved[0] - 600) < 1, f"x1={moved[0]:.0f}")
window.delete_selected()
check("box deleted", len(window.regions.events) == 1)

print("\n-- interpolation between tracked points")
event = window.regions.events[0]
points = sorted(event["points"], key=lambda p: p["t"])
if len(points) > 2:
    middle = (points[0]["t"] + points[1]["t"]) / 2
    between = bs.Regions._box_at(event, middle)
    low, high = points[0]["region"][0], points[1]["region"][0]
    check("interpolated box sits between its neighbours",
          min(low, high) - 0.01 <= between[0] <= max(low, high) + 0.01,
          f"{low:.1f} <= {between[0]:.1f} <= {high:.1f}")

print("\n-- saving, and reading it back through the pipeline")
window.regions.save(REPORT)
check("report written", REPORT.exists())
previous, scan = bp.scan_from_report(REPORT)
check("blur_privacy reads the report", len(scan["detections"]) == result["count"],
      f"{len(scan['detections'])} detections")
check("scan metadata intact",
      scan["width"] == 2560 and scan["height"] == 1314 and scan["frame_count"] == 300)
events = bp.group_events(scan, window.cfg)
check("regrouped into events", len(events) >= 1, f"{len(events)} event(s)")

print("\n-- edited spans for patching")
spans = window.regions.edited_spans()
check("edited spans reported", len(spans) == 1, str([[round(a, 2), round(b, 2)] for a, b in spans]))

print("\n-- report round-trips into the app again")
again = bs.Regions()
again.load(REPORT)
check("reloaded", len(again.events) == 1)

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)