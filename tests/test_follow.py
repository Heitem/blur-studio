"""One click on a plate, followed for as long as it can be seen.

The van at 42:00 is the scene: readable from frame 127, where it is small and far
off, until it passes the camera at 170. The plate model barely sees it, which makes
it a hard case - the follow has to lean on the template between sightings, and
must not carry on over the bodywork and trees once the van has gone.
"""
import sys
import time

import _support
from PySide6.QtWidgets import QApplication

import blur_privacy as bp
import blur_studio as bs

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(name)


app = QApplication.instance() or QApplication([])
cfg = bp.load_config(_support.ROOT / "project_config.json")["privacy"]
CLIP = str(_support.clip())
VAN = (165, (2000.0, 1045.0))


def mark(frame, point, until_gone, box=None, hold=1.0):
    snap = bs.Snap(CLIP, frame, point, "plate", cfg, hold, box=box, until_gone=until_gone)
    got = {}
    snap.ready.connect(got.update)
    snap.failed.connect(lambda message: got.update(error=message))
    snap.run()
    return got


def frames(event):
    return sorted(point["frame"] for point in event["points"])


def aspect(box):
    return (box[2] - box[0]) / max(1.0, box[3] - box[1])


print("\n-- the relation between a box and the detector's box")
box, raw = [100.0, 200.0, 220.0, 240.0], [110.0, 205.0, 190.0, 235.0]
relation = bs.Snap._relation(box, raw)
back = bs.Snap._apply(relation, raw)
check("applying it to the same detection gives the box back",
      max(abs(a - b) for a, b in zip(back, box)) < 1e-6, str([round(v, 1) for v in back]))
doubled = bs.Snap._apply(relation, [2 * v for v in raw])
check("a detection twice the size gives a box twice the size",
      max(abs(a - 2 * b) for a, b in zip(doubled, box)) < 1e-6)
thin = bs.Snap._apply(relation, [110.0, 215.0, 190.0, 225.0])
check("a thin detection does not flatten the box", abs(aspect(thin) - aspect(box)) < 1e-6,
      f"aspect {aspect(thin):.2f} vs {aspect(box):.2f}")

print("\n-- one click on the van plate")
old = mark(*VAN, until_gone=False)
new = mark(*VAN, until_gone=True)
check("both produce a region", "error" not in old and "error" not in new,
      old.get("error", "") + new.get("error", ""))
if "error" not in old and "error" not in new:
    old_f, new_f = frames(old), frames(new)
    check("covers everything the old one-second follow did",
          new_f[0] <= old_f[0] and new_f[-1] >= old_f[-1],
          f"old {old_f[0]}..{old_f[-1]}, new {new_f[0]}..{new_f[-1]}")
    check("reaches further back, towards where the plate is first readable",
          new_f[0] < old_f[0] - 4, f"starts at {new_f[0]}")
    check("stops once the van has passed the camera", new_f[-1] <= 175,
          f"ends at {new_f[-1]}")
    clicked = aspect(new["region"])
    shapes = [aspect(point["region"]) for point in new["points"]]
    check("keeps the shape of the clicked box", all(abs(s / clicked - 1) < 0.3 for s in shapes),
          f"clicked {clicked:.1f}, along the way {min(shapes):.1f}-{max(shapes):.1f}")
    # Passing the camera the van sweeps 79px a frame, so the size of a step says
    # nothing; a box that lost its subject and landed elsewhere breaks the rhythm
    ordered = sorted(new["points"], key=lambda p: p["frame"])
    centres = [(p["region"][0] + p["region"][2]) / 2 for p in ordered]
    steps = [b - a for a, b in zip(centres, centres[1:])]
    changes = [abs(b - a) for a, b in zip(steps, steps[1:])]
    check("moves smoothly, without lurching onto something else", max(changes) < 25,
          f"steps up to {max(abs(s) for s in steps):.0f}px, changing by at most "
          f"{max(changes):.0f}px")

print("\n-- a box on something the detector cannot see")
blank = mark(150, (0.0, 0.0), until_gone=True, box=[500.0, 500.0, 620.0, 540.0], hold=0.5)
if "error" in blank:
    check("produces a region", False, blank["error"])
else:
    blank_f = frames(blank)
    check("is followed for the Follow-for time only, not until the cap",
          blank_f[-1] - blank_f[0] <= 2 * 15 + 1, f"{blank_f[0]}..{blank_f[-1]}")

print("\n-- stopping a follow early")
snap = bs.Snap(CLIP, VAN[0], VAN[1], "plate", cfg, 1.0, until_gone=True)
got = {}
snap.ready.connect(got.update)
started = time.time()
snap.start()
snap.requestInterruption()
snap.wait()
app.processEvents()
check("returns promptly", time.time() - started < 20, f"{time.time() - started:.1f}s")
check("keeps what it had, starting with the click", bool(got) and got["count"] >= 1,
      f"{got.get('count')} points")

print("\n-- the window passes the switch through")
w = bs.Studio()
w.video = bs.Video(_support.clip())
w.regions.blank(w.video)
check("until gone is on by default", w.until_gone.isChecked())
w.show_index(VAN[0])
w.until_gone.setChecked(False)
w.snap_at(*VAN[1])
w.snapper.wait()
app.processEvents()
check("unticked, a click follows for the Follow-for time",
      len(w.regions.events) == 1 and frames(w.regions.events[0])[0] >= VAN[0] - 31,
      f"{frames(w.regions.events[0])[0]}..{frames(w.regions.events[0])[-1]}"
      if w.regions.events else "no region")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)