"""Compare trackers on the van at 42:00 - the hard case, a plate growing as it nears.

Reference boxes come from the plate detector run on every frame, which is the same
thing the automatic pass would use; frames where it finds nothing are skipped rather
than guessed at. Not a pass/fail test, so run_all leaves it out.
"""
import json

import cv2
import numpy as np

import _support
import blur_privacy as bp

D = _support.WORK
_support.clip("clip2.mp4")
SCENES = [("clip.mp4", 120, 200, "van at 42:00, plate growing as it nears"),
          ("clip2.mp4", 60, 200, "truck at 1:29, plate receding")]
CLIP = str(D / "clip.mp4")
REF = D / "bench_reference.json"
FIRST, LAST = 120, 200


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    overlap = (x2 - x1) * (y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def build_reference(cfg):
    if REF.exists():
        return {int(k): v for k, v in json.load(open(REF)).items()}
    detectors = bp.load_detectors(cfg)
    capture = cv2.VideoCapture(CLIP)
    capture.set(cv2.CAP_PROP_POS_FRAMES, FIRST)
    reference = {}
    for frame_no in range(FIRST, LAST + 1):
        ok, frame = capture.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        found, skipped = [], []
        # The whole pipeline, not just the plate model: on this van the plate
        # model sees nothing and the text pass is what finds it
        bp.analyse_frame(frame, frame_no, 30.0, cfg, detectors, (width, height),
                         found, skipped)
        best = None
        for record in found:
            if record["kind"] != "plate" or record.get("presumed"):
                continue          # a presumed zone is a band, not a plate box
            box = [float(v) for v in record["region"]]
            if not (900 < (box[1] + box[3]) / 2 < 1200):
                continue
            if best is None or (box[2] - box[0]) > (best[2] - best[0]):
                best = box
        if best is not None:
            reference[frame_no] = best
    capture.release()
    json.dump(reference, open(REF, "w"))
    return reference


def frames(first, last):
    capture = cv2.VideoCapture(CLIP)
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = {}
    for frame_no in range(first, last + 1):
        ok, frame = capture.read()
        if not ok:
            break
        out[frame_no] = frame
    capture.release()
    return out


def run_flow(images, start, box, last):
    """Lucas-Kanade on features, translation only."""
    got = {start: list(box)}
    region = list(box)
    grey = {n: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for n, f in images.items()}
    for frame_no in range(start + 1, last + 1):
        if frame_no not in grey:
            break
        moved = bp.track_region(grey[frame_no - 1], grey[frame_no], region)
        if moved is None:
            break
        region = moved
        got[frame_no] = list(region)
    return got


def run_builtin(name, images, start, box, last):
    maker = getattr(cv2, f"Tracker{name}_create", None) or getattr(cv2, f"Tracker{name}", None)
    if maker is None:
        return None
    try:
        tracker = maker.create() if hasattr(maker, "create") else maker()
    except Exception:
        try:
            tracker = maker()
        except Exception:
            return None
    x1, y1, x2, y2 = [int(v) for v in box]
    try:
        tracker.init(images[start], (x1, y1, x2 - x1, y2 - y1))
    except Exception as error:
        return {"error": str(error)}
    got = {start: list(box)}
    for frame_no in range(start + 1, last + 1):
        if frame_no not in images:
            break
        ok, rect = tracker.update(images[frame_no])
        if not ok:
            break
        x, y, w, h = rect
        got[frame_no] = [float(x), float(y), float(x + w), float(y + h)]
    return got


def run_template(images, start, box, last, scales=(0.94, 0.97, 1.0, 1.03, 1.06)):
    """Normalised cross-correlation in a local window, searching a few scales.

    Optical flow can only translate a box. A plate on an approaching vehicle also
    grows, and that is most of what goes wrong: the box stays the size it was and
    slides off the end of a plate that has outgrown it. Matching a template at
    several scales lets the box follow the growth without any new dependency.
    """
    got = {start: list(box)}
    region = list(box)
    grey = {n: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for n, f in images.items()}
    template = None
    for frame_no in range(start, last + 1):
        if frame_no not in grey:
            break
        if frame_no == start:
            x1, y1, x2, y2 = [int(v) for v in region]
            template = grey[start][y1:y2, x1:x2]
            continue
        best = None
        w, h = region[2] - region[0], region[3] - region[1]
        pad = max(24.0, w * 0.6)
        cx1 = int(max(0, region[0] - pad))
        cy1 = int(max(0, region[1] - pad))
        cx2 = int(min(grey[frame_no].shape[1], region[2] + pad))
        cy2 = int(min(grey[frame_no].shape[0], region[3] + pad))
        window = grey[frame_no][cy1:cy2, cx1:cx2]
        for scale in scales:
            tw, th = int(w * scale), int(h * scale)
            if tw < 8 or th < 6 or tw > window.shape[1] or th > window.shape[0]:
                continue
            sized = cv2.resize(template, (tw, th))
            result = cv2.matchTemplate(window, sized, cv2.TM_CCOEFF_NORMED)
            _, score, _, where = cv2.minMaxLoc(result)
            if best is None or score > best[0]:
                best = (score, [cx1 + where[0], cy1 + where[1],
                                cx1 + where[0] + tw, cy1 + where[1] + th])
        if best is None or best[0] < 0.45:
            break
        region = [float(v) for v in best[1]]
        got[frame_no] = list(region)
        # follow slow changes in appearance without letting the template drift away
        x1, y1, x2, y2 = [int(v) for v in region]
        fresh = grey[frame_no][y1:y2, x1:x2]
        if fresh.size and template.shape == fresh.shape:
            template = cv2.addWeighted(template, 0.7, fresh, 0.3, 0)
        elif fresh.size:
            template = fresh
    return got


cfg = json.load(open(_support.ROOT / "project_config.json"))["privacy"]

RUNNERS = [("optical flow", lambda i, s, b, l: run_flow(i, s, b, l)),
           ("template + scales", lambda i, s, b, l: run_template(i, s, b, l)),
           ("CSRT", lambda i, s, b, l: run_builtin("CSRT", i, s, b, l)),
           ("KCF", lambda i, s, b, l: run_builtin("KCF", i, s, b, l)),
           ("MIL", lambda i, s, b, l: run_builtin("MIL", i, s, b, l))]

overall = {name: [] for name, _ in RUNNERS}
for clip, first, last, description in SCENES:
    CLIP = str(D / clip)
    REF = D / f"bench_ref_{clip}.json"
    FIRST, LAST = first, last
    reference = build_reference(cfg)
    print(f"\n=== {description}")
    print(f"    plate found on {len(reference)} of {last - first + 1} frames")
    if len(reference) < 8:
        print("    too few reference frames to judge; skipped")
        continue
    images = frames(first, last)
    starts = [n for n in sorted(reference) if n + 20 <= max(reference)][:8]
    for name, runner in RUNNERS:
        means, held = [], []
        for begin in starts:
            got = runner(images, begin, reference[begin], last)
            if not isinstance(got, dict) or "error" in got:
                continue
            checked = [iou(got[n], reference[n]) for n in sorted(got)
                       if n in reference and n != begin]
            if checked:
                means.append(float(np.mean(checked)))
                held.append(sum(1 for v in checked if v >= 0.3) / len(checked))
        if not means:
            print(f"    {name:<22} unavailable")
            continue
        overall[name].append((float(np.mean(means)), float(np.mean(held))))
        print(f"    {name:<22} mean IoU {np.mean(means):.2f}   "
              f"frames held {np.mean(held):.0%}   over {len(means)} starts")

print("\n=== both scenes together")
for name, _ in RUNNERS:
    rows = overall[name]
    if not rows:
        continue
    print(f"    {name:<22} mean IoU {np.mean([r[0] for r in rows]):.2f}   "
          f"frames held {np.mean([r[1] for r in rows]):.0%}")