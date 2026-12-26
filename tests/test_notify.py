"""Jobs and added regions notify once when done; what the user stopped stays quiet."""
import sys
import time
import _support
from PySide6.QtWidgets import QApplication
import blur_studio as bs

fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

app = QApplication.instance() or QApplication(sys.argv)
w = bs.Studio()
w.video = bs.Video(_support.clip()); w.regions.blank(w.video)
sent = []
w.notify = lambda title, text, failed=False: sent.append((title, text, failed))

# a stand-in for blur_privacy.py, so real child processes run through Command
stub = _support.WORK / "notify"
stub.mkdir(exist_ok=True)
(stub / "blur_privacy.py").write_text(
    "import sys, time\n"
    "print('no such model', flush=True)\n"
    "time.sleep(60 if sys.argv[1] == 'slow' else 0)\n"
    "sys.exit(3 if sys.argv[1] == 'bad' else 0)\n")
bs.HERE = stub

def run(mode, stop=False):
    sent.clear()
    w._start([mode], "Rendering")
    until = time.time() + 30
    while w.job and time.time() < until:
        app.processEvents()
        if stop and w.job and w.job.process and not w.job.stopping:
            w.stop_job()
        time.sleep(0.01)
    check(f"{mode}: job ended", w.job is None)

run("good")
check("finished notifies once", len(sent) == 1 and sent[0][0] == "Rendering finished", f"{sent}")
check("names the video", bool(sent) and "clip.mp4" in sent[0][1])
run("bad")
check("failure notifies with the reason", len(sent) == 1 and sent[0][2]
      and "no such model" in sent[0][1], f"{sent}")
run("slow", stop=True)
check("stopping is quiet", not sent, f"{sent}")
check("and says stopped", w.log.text() == "Rendering stopped", w.log.text())

def event(start):
    points = [{"frame": f, "t": f / w.video.fps, "region": [100, 100, 160, 120],
               "mark": f == start} for f in range(start, start + 30)]
    return {"kind": "plate", "source": "manual", "start": points[0]["t"],
            "end": points[-1]["t"], "blur_until": points[-1]["t"],
            "duration": points[-1]["t"] - points[0]["t"], "count": len(points),
            "points": points}

print("\n-- adding regions")
sent.clear(); w.snapped(event(30))
check("adding notifies once", len(sent) == 1 and sent[0][0] == "Plate region added", f"{sent}")
w.show_index(60)
sent.clear(); w.snapped(event(60))
check("extending notifies once", len(sent) == 1 and sent[0][0] == "Plate region extended",
      f"{sent}")
sent.clear(); w.snap_failed("nothing there")
check("failing to add notifies", len(sent) == 1 and sent[0][2], f"{sent}")
w.snap_stopped = True
sent.clear(); w.snapped(event(60)); w.snap_failed("stopped")
check("a stopped follow is quiet", not sent, f"{sent}")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)