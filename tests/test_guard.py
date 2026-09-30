import os, sys, json
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import _support
from pathlib import Path
from PySide6.QtWidgets import QApplication, QMessageBox
import blur_studio as bs

T = _support.WORK
fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

app = QApplication.instance() or QApplication(sys.argv)
w = bs.Studio(); w.video = bs.Video(T / "clip.mp4"); w.regions.blank(w.video)

big = T / "guard_big.json"
json.dump({"events": [{"kind": "plate", "start": n, "end": n, "region": [0, 0, 1, 1],
                       "points": [], "duration": 0.0} for n in range(50)]},
          open(big, "w"))

print("\n-- a smaller save over a bigger report has to ask")
asked = {"n": 0}
answer = {"value": QMessageBox.No}
bs.QMessageBox.warning = lambda *a, **k: (asked.__setitem__("n", asked["n"] + 1),
                                          answer["value"])[1]
w.regions.events = [{"kind": "plate", "start": 1.0, "end": 1.0, "region": [0, 0, 1, 1],
                     "points": [], "duration": 0.0}]
w.report_path = big
w.save_report()
check("it asked", asked["n"] == 1, f"asked {asked['n']} time(s)")
check("answering No leaves the file alone",
      len(json.load(open(big))["events"]) == 50,
      f"{len(json.load(open(big))['events'])} events still there")

print("\n-- answering Yes goes through")
answer["value"] = QMessageBox.Yes
w.save_report()
check("overwritten on purpose", len(json.load(open(big))["events"]) == 1)

print("\n-- growing a report never asks")
asked["n"] = 0
w.regions.events = [dict(w.regions.events[0]) for _ in range(5)]
w.save_report()
check("no prompt when saving more than is there", asked["n"] == 0)
check("written", len(json.load(open(big))["events"]) == 5)

print("\n-- a new file never asks")
fresh = T / "guard_new.json"
if fresh.exists(): fresh.unlink()
asked["n"] = 0
w.report_path = fresh
w.save_report()
check("no prompt for a new file", asked["n"] == 0 and fresh.exists())

print("\n-- an unreadable existing file does not block the save")
bad = T / "guard_bad.json"
bad.write_text("this is not json")
asked["n"] = 0
w.report_path = bad
w.save_report()
check("saved over the broken file", asked["n"] == 0 and
      len(json.load(open(bad))["events"]) == 5)

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)