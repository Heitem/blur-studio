"""Train a plate detector on the boxes placed by hand in Blur Studio.

    python train_plates.py build REPORT VIDEO [REPORT VIDEO ...]
    python train_plates.py train [--model yolo26m.pt] [--epochs 120]
    python train_plates.py export training/runs/<run>/weights/best.pt
    python train_plates.py evaluate models/license_plate_<name>.onnx [--pipeline]

Everything is written under training/, which git ignores: the crops are your
footage, plates and all. Base weights go to models/yolo26/.

Crops are cut at the size of the tiles the pipeline runs the detector on, so the
model learns plates at the scale it will meet them. Scenes - plates marked within
SCENE_GAP seconds of each other - go wholly to training or wholly to validation:
neighbouring frames are near copies, and a scene split across both would score the
model on frames it has effectively already seen.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")   # never pip-install mid-run

import cv2
import numpy as np

import blur_privacy as bp

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "training"
DATA = WORK / "data"
WEIGHTS = ROOT / "models" / "yolo26"
CURRENT = bp.model_store.MODEL_DIR / "license_plate_yolo11x.onnx"

SCENE_GAP = 10.0          # seconds between marks that still count as one scene
VAL_SHARE = 5             # one scene in this many is held out
TILE_ASPECT = 1.46        # the pipeline's tiles are about 960x657
AMBIGUOUS_CONF = 0.5      # a plate the current model is this sure of, unmarked


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    overlap = (x2 - x1) * (y2 - y1)
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


def visible(box, crop):
    """Share of `box` inside `crop`."""
    x1, y1 = max(box[0], crop[0]), max(box[1], crop[1])
    x2, y2 = min(box[2], crop[2]), min(box[3], crop[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1) / max(1.0, (box[2] - box[0]) * (box[3] - box[1]))


def plate_shaped(box, crop_w):
    w, h = box[2] - box[0], box[3] - box[1]
    return h > 0 and 1.2 <= w / h <= 8.0 and w < crop_w * 0.5


def detect(runner, image, conf):
    blob, scales = bp._letterbox_blob([image], 640)
    return bp._decode(runner(blob)[0], scales[0], conf)


# -- build -------------------------------------------------------------------
def frames_to_label(report, tracked_every):
    """{frame: [boxes]} for every plate on a sampled frame, and the frames sampled.

    Frames are sampled from regions placed by hand: every mark, plus every n-th
    tracked frame. Frames filled in between marks are left out - they are a
    straight line, not something anyone looked at. Every plate on a sampled frame
    is labelled, whoever placed it, or it would be taught as background.
    """
    boxes, sampled, scene_of = {}, set(), {}
    for event in report["events"]:
        if event.get("kind") != "plate":
            continue
        for point in event.get("points") or []:
            boxes.setdefault(point["frame"], []).append([float(v) for v in point["region"]])
    events = sorted((e for e in report["events"]
                     if e.get("kind") == "plate" and e.get("source") == "manual"),
                    key=lambda e: e["start"])
    scene, last_end = -1, None
    for event in events:
        if last_end is None or event["start"] - last_end > SCENE_GAP:
            scene += 1
        last_end = max(last_end or 0.0, event["end"])
        for n, point in enumerate(sorted(event["points"], key=lambda p: p["frame"])):
            if point.get("filled"):
                continue
            if point.get("mark") or (tracked_every and n % tracked_every == 0):
                sampled.add(point["frame"])
                scene_of[point["frame"]] = scene
    return boxes, sorted(sampled), scene_of


def crop_around(box, width, height, rng):
    """A tile-sized crop holding `box`, at a random size and offset."""
    crop_w = min(width, rng.uniform(640, 1100))
    crop_h = min(height, crop_w / TILE_ASPECT)
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw > crop_w * 0.8 or bh > crop_h * 0.8:
        crop_w, crop_h = min(width, bw / 0.5), min(height, bh / 0.5)
    lo_x, hi_x = max(0.0, box[2] - crop_w), min(box[0], width - crop_w)
    lo_y, hi_y = max(0.0, box[3] - crop_h), min(box[1], height - crop_h)
    x = rng.uniform(lo_x, hi_x) if hi_x > lo_x else max(0.0, min(box[0], width - crop_w))
    y = rng.uniform(lo_y, hi_y) if hi_y > lo_y else max(0.0, min(box[1], height - crop_h))
    return [x, y, x + crop_w, y + crop_h]


def background_crop(labels, width, height, rng):
    """A tile-sized crop touching no plate, or None after a few tries.

    Kept to the lower part of the frame: road, bodywork and signs teach the model
    what is not a plate, where crops placed anywhere were mostly sky.
    """
    for _ in range(20):
        crop_w = rng.uniform(640, 1100)
        crop_h = crop_w / TILE_ASPECT
        x = rng.uniform(0, width - crop_w)
        y = rng.uniform(0.3 * (height - crop_h), height - crop_h)
        crop = [x, y, x + crop_w, y + crop_h]
        if all(visible(box, crop) == 0 for box in labels):
            return crop
    return None


def build(args):
    if DATA.exists():
        shutil.rmtree(DATA)
    for split in ("train", "val"):
        (DATA / "images" / split).mkdir(parents=True)
        (DATA / "labels" / split).mkdir(parents=True)
    runner = bp._YoloRunner(CURRENT, True)
    rng = random.Random(0)
    manifest, counts = [], {"positive": 0, "background": 0, "ambiguous": 0,
                            "unreadable": 0}
    pairs = list(zip(args.inputs[0::2], args.inputs[1::2]))
    labelled = []
    for report_path, video in pairs:
        report = json.load(open(report_path, encoding="utf-8"))
        boxes, sampled, scene_of = frames_to_label(report, args.tracked_every)
        labelled.append((report_path, video, boxes, sampled, scene_of))
        print(f"{Path(report_path).name}: {len(sampled)} frames from "
              f"{len(set(scene_of.values()))} scenes")
    # Decided over every input at once: a drive with one scene is fine when the
    # others supply the rest. Scenes are ranked by hash and every fifth held
    # out, so the share is exact where a hash taken modulo 5 drifted to 12%.
    keys = sorted({f"{Path(video).name}:{s}" for _r, video, _b, _f, scene_of in labelled
                   for s in scene_of.values()},
                  key=lambda k: hashlib.sha1(k.encode()).hexdigest())
    held_out = set(keys[::VAL_SHARE])
    few = len(keys) < VAL_SHARE
    if few:
        print("fewer scenes than a fair split needs - splitting by frame blocks, which "
              "leaks between halves: fine for testing the tools, not for a verdict")
    scenes_seen = {}
    for report_path, video, boxes, sampled, scene_of in labelled:
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            sys.exit(f"cannot open {video}")
        position = None                     # the frame the next read() returns
        for count, frame_no in enumerate(sampled, 1):
            # Marks come in runs a few frames apart, and a seek decodes from the
            # last keyframe, so reading on is cheaper than seeking when close
            if position is None or not 0 <= frame_no - position <= 90:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            else:
                for _ in range(frame_no - position):
                    capture.grab()
            ok, frame = capture.read()
            position = frame_no + 1
            if not ok:
                counts["unreadable"] += 1
                continue
            height, width = frame.shape[:2]
            scene = f"{Path(video).name}:{scene_of[frame_no]}"
            val = (frame_no // 10) % VAL_SHARE == 0 if few else scene in held_out
            split = "val" if val else "train"
            scenes_seen.setdefault(split, set()).add(scene)
            labels = boxes[frame_no]
            crops = [("positive", crop_around(box, width, height, rng)) for box in labels]
            if rng.random() < args.background:
                crop = background_crop(labels, width, height, rng)
                if crop:
                    crops.append(("background", crop))
            for kind, crop in crops:
                x1, y1, x2, y2 = (int(round(v)) for v in crop)
                image = frame[y1:y2, x1:x2]
                inside = [b for b in labels if visible(b, [x1, y1, x2, y2]) >= 0.4]
                if kind == "positive" and not inside:
                    continue
                # an unmarked plate the current model is sure of would be taught as
                # background; such crops are dropped rather than learnt wrongly
                found = [d for d, s in detect(runner, image, AMBIGUOUS_CONF)
                         if plate_shaped(d, x2 - x1)]
                local = [[b[0] - x1, b[1] - y1, b[2] - x1, b[3] - y1] for b in inside]
                if any(max([iou(d, b) for b in local] or [0]) < 0.1 for d in found):
                    counts["ambiguous"] += 1
                    continue
                name = f"{Path(video).stem}_{frame_no:07d}_{kind[0]}{len(manifest):05d}"
                cv2.imwrite(str(DATA / "images" / split / f"{name}.jpg"), image,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                cw, ch = x2 - x1, y2 - y1
                with open(DATA / "labels" / split / f"{name}.txt", "w") as out:
                    for b in local:
                        bx1, by1 = max(0.0, b[0]), max(0.0, b[1])
                        bx2, by2 = min(cw, b[2]), min(ch, b[3])
                        out.write(f"0 {(bx1 + bx2) / 2 / cw:.6f} {(by1 + by2) / 2 / ch:.6f} "
                                  f"{(bx2 - bx1) / cw:.6f} {(by2 - by1) / ch:.6f}\n")
                manifest.append({"name": name, "split": split, "kind": kind,
                                 "video": str(video), "frame": frame_no, "scene": scene,
                                 "crop": [x1, y1, x2, y2], "labels": local})
                counts[kind] += 1
            if count % 200 == 0:
                print(f"  {count}/{len(sampled)} frames", flush=True)
        capture.release()
    (DATA / "data.yaml").write_text(
        f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: License_Plate\n", encoding="utf-8")
    json.dump(manifest, open(DATA / "manifest.json", "w"), indent=1)
    for split in ("train", "val"):
        rows = [m for m in manifest if m["split"] == split]
        print(f"{split:>5}: {len(rows)} crops, {sum(len(m['labels']) for m in rows)} plates, "
              f"{sum(m['kind'] == 'background' for m in rows)} background, "
              f"{len(scenes_seen.get(split, ()))} scenes")
    print(f"dropped: {counts['ambiguous']} crops holding a plate nobody marked, "
          f"{counts['unreadable']} frames that would not decode")


# -- train and export ----------------------------------------------------------
def train(args):
    from ultralytics import YOLO, settings
    settings.update({"sync": False})                  # no usage reporting
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS / args.model))            # fetched there on first use
    model.train(data=str(DATA / "data.yaml"), epochs=args.epochs, imgsz=640,
                batch=args.batch, workers=args.workers, patience=args.patience,
                project=str(WORK / "runs"), name=args.name, seed=0, cos_lr=True,
                plots=True, verbose=False)


def export(args):
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    weights = Path(args.weights)
    made = Path(YOLO(str(weights)).export(format="onnx", imgsz=640, dynamic=True,
                                          simplify=True))
    target = bp.model_store.MODEL_DIR / f"license_plate_{args.name}.onnx"
    shutil.move(str(made), target)
    runner = bp._YoloRunner(target, True)
    out = runner(np.zeros((2, 3, 640, 640), np.float32))
    print(f"wrote {target} - runs on {runner.device}, output {tuple(out.shape)}")
    if out.shape[1] != 5:
        sys.exit("unexpected output layout: the pipeline decodes (batch, 5, anchors)")


# -- evaluate ------------------------------------------------------------------
def evaluate(args):
    manifest = [m for m in json.load(open(DATA / "manifest.json")) if m["split"] == "val"]
    models = [("current", CURRENT)] + [(Path(c).stem, Path(c)) for c in args.candidates]
    plates = sum(len(m["labels"]) for m in manifest)
    background = [m for m in manifest if m["kind"] == "background"]
    print(f"held-out scenes: {len({m['scene'] for m in manifest})}, {len(manifest)} crops, "
          f"{plates} plates, {len(background)} background crops")
    print("recall: plates found (IoU >= 0.3, hand boxes run tighter than the detector's); "
          "false: detections on no marked plate")
    images = {m["name"]: cv2.imread(str(DATA / "images" / "val" / f"{m['name']}.jpg"))
              for m in manifest}
    for label, path in models:
        runner = bp._YoloRunner(path, True)
        for conf in (0.25, 0.15):
            hit = false = 0
            for m in manifest:
                found = detect(runner, images[m["name"]], conf)
                matched = set()
                for box, _score in found:
                    best = max(range(len(m["labels"])),
                               key=lambda i: iou(box, m["labels"][i]), default=None)
                    if best is not None and iou(box, m["labels"][best]) >= 0.3:
                        matched.add(best)
                    else:
                        false += 1
                hit += len(matched)
            print(f"  {label:<34} conf {conf:.2f}   recall {hit / max(1, plates):6.1%}   "
                  f"false per crop {false / max(1, len(manifest)):.2f}")
    if args.pipeline:
        evaluate_pipeline(manifest, models)


def evaluate_pipeline(manifest, models):
    """The number that matters: held-out plates the whole pipeline would blur."""
    cfg = bp.load_config(ROOT / "project_config.json")["privacy"]
    face, _plate, context, text = bp.load_detectors(cfg)
    frames = sorted({(m["video"], m["frame"]) for m in manifest if m["kind"] == "positive"})
    marks = {}
    for m in manifest:
        if m["kind"] == "positive":
            x1, y1 = m["crop"][:2]
            marks.setdefault((m["video"], m["frame"]), [])
            for b in m["labels"]:
                box = [b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1]
                if all(iou(box, other) < 0.9 for other in marks[(m["video"], m["frame"])]):
                    marks[(m["video"], m["frame"])].append(box)
    total = sum(len(v) for v in marks.values())
    print(f"\nwhole pipeline on {len(frames)} held-out frames, {total} plates:")
    for label, path in models:
        detectors = (face, bp._YoloRunner(path, True), context, text)
        covered = 0
        captures = {}
        for video, frame_no in frames:
            capture = captures.setdefault(video, cv2.VideoCapture(video))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = capture.read()
            if not ok:
                continue
            hits, skips = [], []
            height, width = frame.shape[:2]
            bp.analyse_frame(frame, frame_no, 30.0, cfg, detectors, (width, height),
                             hits, skips)
            kept = [h["region"] for h in hits if h["kind"] == "plate"]
            covered += sum(1 for box in marks[(video, frame_no)]
                           if any(iou(box, k) >= 0.2 for k in kept))
        print(f"  {label:<34} blurs {covered / max(1, total):6.1%} of them")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="cut training crops from reports and their videos")
    b.add_argument("inputs", nargs="+", help="REPORT VIDEO pairs")
    b.add_argument("--tracked-every", type=int, default=6,
                   help="also use every n-th tracked frame (0: marks only)")
    b.add_argument("--background", type=float, default=0.25,
                   help="chance of adding a plate-free crop per frame")
    t = sub.add_parser("train", help="fine-tune a YOLO26 model on the built crops")
    t.add_argument("--model", default="yolo26m.pt")
    t.add_argument("--epochs", type=int, default=120)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--patience", type=int, default=30)
    t.add_argument("--name", default="plates")
    e = sub.add_parser("export", help="export trained weights to ONNX in models/")
    e.add_argument("weights")
    e.add_argument("--name", default="yolo26_custom")
    v = sub.add_parser("evaluate", help="compare against the current model on held-out scenes")
    v.add_argument("candidates", nargs="+")
    v.add_argument("--pipeline", action="store_true",
                   help="also run the whole pipeline on the held-out frames")
    args = parser.parse_args()
    if args.command == "build" and len(args.inputs) % 2:
        parser.error("build takes REPORT VIDEO pairs")
    {"build": build, "train": train, "export": export, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()