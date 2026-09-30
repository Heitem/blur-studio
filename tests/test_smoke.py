"""Cover what the span controls could have broken, since the old suites are gone."""
import os, sys, json
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import _support
from pathlib import Path
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QApplication, QMessageBox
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

def add(n, x):
    pts = [{"t": round(f/30,3), "frame": f, "region": [x, 600.0, x+120, 644.0]}
           for f in range(n, n+20)]
    pts[0]["mark"] = True
    w.regions.events.append({"kind":"plate","source":"manual","start":pts[0]["t"],
        "end":pts[-1]["t"],"blur_until":pts[-1]["t"],"duration":round(19/30,3),
        "region":[x,600.0,x+120,644.0],"count":len(pts),"max_score":1.0,"points":pts})

print("\n-- transport still steps")
w.show_index(150)
w.next_frame_button.click(); check("next frame", w.video.index == 151, f"{w.video.index}")
w.back_5s.click();          check("-5s", w.video.index == 151-150, f"{w.video.index}")
w.forward_1s.click();       check("+1s", w.video.index == 1+30, f"{w.video.index}")

print("\n-- multi-select and bulk delete still work")
w.regions.events.clear(); w.regions.forget_history()
for i in range(3): add(100 + i*40, 500.0 + i*100)
w.refresh_list()
w.pick(0); w.pick(2, additive=True)
check("two selected", sorted(w.selection) == [0,2], str(w.selection))
check("button counts them", w.delete_button.text().startswith("Delete 2"), w.delete_button.text())
w.delete_button.click()
check("both removed", len(w.regions.events) == 1, f"{len(w.regions.events)}")
w.undo()
check("one undo restores both", len(w.regions.events) == 3, f"{len(w.regions.events)}")

print("\n-- span label follows selection changes")
w.pick(1); check("label populated", "to" in w.span_label.text(), w.span_label.text())
w.pick(-1); check("label cleared", "no region" in w.span_label.text(), w.span_label.text())
check("edge buttons disabled with no selection", not w.end_here.isEnabled())

print("\n-- the overwrite guard still refuses")
big = T / "smoke_big.json"
json.dump({"events":[{"kind":"plate","start":n,"end":n,"region":[0,0,1,1],
                      "points":[],"duration":0.0} for n in range(40)]}, open(big,"w"))
asked = {"n": 0}
bs.QMessageBox.warning = lambda *a, **k: (asked.__setitem__("n", asked["n"]+1), QMessageBox.No)[1]
w.report_path = big
w.save_report()
check("it asked", asked["n"] == 1)
check("file untouched", len(json.load(open(big))["events"]) == 40)

print("\n-- correcting one frame still only rebuilds around it")
w.regions.events.clear(); w.regions.forget_history(); add(100, 1000.0); w.refresh_list()
w.show_index(110); w.pick(0)
w.box_moved(0, QRectF(1500, 700, 120, 44))
pts = {p["frame"]: p["region"] for p in w.regions.events[0]["points"]}
check("corrected frame took the box", pts[110][:2] == [1500.0, 700.0])
check("region did not collapse", len({tuple(r) for r in pts.values()}) > 5,
      f"{len({tuple(r) for r in pts.values()})} distinct boxes")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)