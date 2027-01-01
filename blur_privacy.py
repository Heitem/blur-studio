#!/usr/bin/env python3
"""
Blur faces and licence plates, and report where the blur landed.

Uses purpose-trained detectors rather than guessing from a person or vehicle box:

    faces   YOLOv11 fine-tuned for faces (models/face_yolo11*.onnx), with OpenCV's
            YuNet as a fallback
    plates  YOLOv11 fine-tuned for licence plates (models/license_plate_*.onnx)

Both run through OpenCV's DNN module, so there is no extra Python dependency.
Plates are detected on overlapping tiles of the frame: a plate is a small object,
and shrinking a 4K frame to the detector's 640px input leaves too little of it -
tiling recovered a plate at 0.66 confidence that whole-frame inference found at
0.41, and matched the hand-measured position to within a few pixels.

Two stages, so the cheap one can be run on its own:

    --dry-run   detect and write the report, touch no video
    (default)   detect, render a blurred copy, write the report

Every blurred region is recorded with its time range, and everything deliberately
left alone is recorded with the reason, so the report answers both "where was the
blur applied" and "what did it decide not to hide".
"""

import argparse
import bisect
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch      # first: onnxruntime reuses the CUDA and cuDNN DLLs torch loads
from PIL import Image
from torchvision.models.detection import (fasterrcnn_resnet50_fpn,
                                          FasterRCNN_ResNet50_FPN_Weights)

import components
import model_store
import output_paths

try:
    if hasattr(os, "add_dll_directory"):
        _torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if _torch_lib.is_dir():
            os.add_dll_directory(str(_torch_lib))
    import onnxruntime as ort
except Exception:                       # CPU-only install, or no onnxruntime
    ort = None

components.use_tools()
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
# YOLO face models first. Measured against YuNet on real dashcam frames: both find
# the same real faces at similar confidence, but YuNet's false positives are large
# - a road sign at 356px, car bodywork at 71px - so they clear the size gate, while
# YOLO's are 13-23px blobs the gate removes on its own.
FACE_MODELS = ("face_yolo11l.onnx", "face_yolo11m.onnx", "face_yolo11n.onnx")
# Largest available plate model first - accuracy is worth the extra inference time
PLATE_MODELS = ("license_plate_yolo11x.onnx", "license_plate_yolo11l.onnx",
                "license_plate_yolo11m.onnx", "license_plate_yolo11s.onnx")


def model_path(name):
    """A model in the chosen folder, or one of your own left in the app's models/."""
    path = model_store.MODEL_DIR / name
    own = model_store.DEFAULT_DIR / name
    return own if own.exists() and not path.exists() else path


def _first_existing(names):
    for name in names:
        path = model_path(name)
        if path.exists():
            return path
    return model_path(names[-1])


def plate_model_path(cfg):
    """privacy.plate_model when set - a file in models/ - else the best one present."""
    name = str(cfg.get("plate_model") or "").strip()
    return model_path(name) if name else _first_existing(PLATE_MODELS)
# Generic scene-text detection, used only where the plate detector came up empty.
# A plate the plate model cannot recognise is still readable characters: on the
# truck at 7:04 all three plate models return nothing at any confidence while this
# boxes the number at 0.96.
TEXT_MODEL = "text_detection_en_ppocrv3_2023may.onnx"

PERSON_LABEL = 1
VEHICLE_LABELS = {3, 4, 6, 8}   # car, motorcycle, bus, truck
# A plate is a far larger share of a motorcycle than of a car, so the carrier
# tests have to know which one they are looking at
TWO_WHEELER_LABELS = {2, 4}     # bicycle, motorcycle


def load_config(path):
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_detectors(cfg):
    """Load the face and plate detectors, or explain what is missing."""
    face = plate = None
    if cfg.get("blur_faces", True):
        wanted = str(cfg.get("face_detector", "auto")).lower()
        face_model = _first_existing(FACE_MODELS)
        if wanted in ("auto", "yolo") and face_model.exists():
            runner = _YoloRunner(face_model, cfg.get("use_gpu", True))
            face = {"kind": "yolo", "net": runner,
                    "name": f"{face_model.name} [{runner.device}]"}
        elif model_path(YUNET_MODEL).exists():
            face = {"kind": "yunet", "name": YUNET_MODEL,
                    "det": cv2.FaceDetectorYN.create(
                        str(model_path(YUNET_MODEL)), "", (320, 320),
                        float(cfg.get("face_confidence", 0.5)), 0.3, 5000)}
        else:
            raise FileNotFoundError(
                f"No face model in {model_store.MODEL_DIR}. Download it in "
                "Blur Studio: Detect > Downloads...")
    context = None
    if cfg.get("require_context", True):
        # One COCO pass per sampled frame gives person and vehicle boxes, used to
        # throw out detections that land where their subject cannot be
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        # Two jobs, two thresholds. Corroboration wants a vehicle it can trust
        # before it will accept a plate; the presumed-plate fallback wants recall,
        # because a vehicle it never hears about is a plate it cannot cover. The
        # truck at 7:04 is detected at 0.22-0.29 - under a 0.3 bar, and its plate
        # is readable in those frames. Detect down to the lower bar and filter per
        # use rather than choosing one number for both.
        # torch looks in <hub folder>/checkpoints
        torch.hub.set_dir(str(model_store.cars_folder().parent))
        model = fasterrcnn_resnet50_fpn(
            weights=weights,
            box_score_thresh=min(
                float(cfg.get("context_score_threshold", 0.3)),
                float(cfg.get("presume_context_score_threshold", 0.15))))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        context = (model.to(device).eval(), weights.transforms(), device)
    if cfg.get("blur_plates", True):
        path = plate_model_path(cfg)
        if not path.exists():
            raise FileNotFoundError(
                f"Plate model missing: {path}. "
                "Download it in Blur Studio: Detect > Downloads...")
        plate = _YoloRunner(path, cfg.get("use_gpu", True))
    text = load_text_detector(cfg) if cfg.get("blur_plates", True) else None
    return face, plate, context, text


def _yunet_on(detector, image, min_side=320):
    """Run YuNet on one image, upscaling small crops into its comfortable range."""
    height, width = image.shape[:2]
    if height < 8 or width < 8:
        return []
    scale = 1.0
    if min(width, height) < min_side:
        scale = min_side / min(width, height)
        image = cv2.resize(image, (int(width * scale), int(height * scale)),
                           interpolation=cv2.INTER_CUBIC)
    detector.setInputSize((image.shape[1], image.shape[0]))
    count, faces = detector.detect(image)
    if faces is None:
        return []
    results = []
    for face in faces:
        x, y, w, h = (float(v) / scale for v in face[:4])
        results.append(([x, y, x + w, y + h], float(face[-1])))
    return results


def detect_faces(detector, frame, cfg, people=None):
    """Face boxes, over the whole frame and again inside each person box.

    A face 30px across is a handful of pixels once a 4K frame is fed in whole, so
    each person crop is re-run enlarged. Slower, but it is the difference between
    finding a distant pedestrian's face and missing it.
    """
    if detector is None:
        return []
    confidence = float(cfg.get("face_confidence", 0.4))

    # Same reasoning as the plate tiles: with require_context on, a face outside
    # every person box is rejected later, so a frame with nobody in it cannot
    # produce a kept face however hard it is searched.
    if (people is not None and not len(people)
            and cfg.get("require_context", True)
            and cfg.get("prune_to_context", True)):
        return []

    crops, origins = [frame], [(0, 0)]
    if people is not None and cfg.get("face_crop_pass", True):
        pad = float(cfg.get("crop_padding", 0.15))
        height, width = frame.shape[:2]
        for box in people:
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            cx1 = max(0, int(x1 - bw * pad)); cy1 = max(0, int(y1 - bh * pad))
            cx2 = min(width, int(x2 + bw * pad)); cy2 = min(height, int(y2 + bh * pad))
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            crops.append(crop)
            origins.append((cx1, cy1))

    if detector["kind"] == "yolo":
        per_crop = _yolo_batch(detector["net"], crops, confidence,
                               max_batch=int(cfg.get("inference_batch", 8)))
    else:
        per_crop = [_yunet_on(detector["det"], crop) for crop in crops]

    results = []
    for (ox, oy), boxes in zip(origins, per_crop):
        for box, score in boxes:
            results.append(([box[0] + ox, box[1] + oy,
                             box[2] + ox, box[3] + oy], score))
    return _merge(results, confidence)


def _merge(detections, threshold, containment=0.8):
    """Collapse duplicate boxes from overlapping passes.

    NMS alone is not enough here. The tiled and crop passes often return both a
    plate and a smaller box sitting inside it; their IoU is well under the 0.4
    threshold, so both survive, and downstream only one of them gets used. A box
    almost entirely inside another of the same kind is the same find seen twice,
    so the larger one absorbs it.
    """
    if len(detections) < 2:
        return detections
    boxes = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b, _ in detections]
    scores = [s for _, s in detections]
    keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.4)
    kept = [detections[i] for i in np.array(keep).flatten()]

    kept.sort(key=lambda item: -((item[0][2] - item[0][0]) *
                                 (item[0][3] - item[0][1])))
    merged = []
    for region, score in kept:
        if any(_contained_fraction(region, bigger) >= containment
               for bigger, _ in merged):
            continue
        merged.append((region, score))
    return merged


class _YoloRunner:
    """Runs a single-class YOLO ONNX, on the GPU when onnxruntime can reach it.

    OpenCV's DNN module is the fallback, not the preference: the PyPI
    opencv-python wheel is built without CUDA, so cv2.dnn always lands on the CPU
    however the backend is set, and the tiled plate pass was 95% of the runtime
    because of it.

    onnxruntime-gpu reuses the CUDA and cuDNN DLLs that torch already loads, so
    torch has to be imported first - it is, at module import. `add_dll_directory`
    makes that explicit rather than incidental.
    """

    def __init__(self, path, prefer_gpu=True):
        self.name = Path(path).name
        self.session = None
        self.device = "cpu"
        if prefer_gpu and ort is not None:
            try:
                options = ort.SessionOptions()
                options.log_severity_level = 3      # warnings only
                self.session = ort.InferenceSession(
                    str(path), options,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                if "CUDAExecutionProvider" in self.session.get_providers():
                    self.device = "cuda"
                else:                                # loaded, but fell back
                    self.session = None
            except Exception:
                self.session = None
        if self.session is not None:
            self.input_name = self.session.get_inputs()[0].name
        else:
            self.net = cv2.dnn.readNetFromONNX(str(path))

    def __call__(self, blob):
        """blob: (N, 3, size, size) float32 -> (N, 5, anchors) float32."""
        if self.session is not None:
            return self.session.run(None, {self.input_name: blob})[0]
        if blob.shape[0] == 1:
            self.net.setInput(blob)
            return self.net.forward()
        out = []
        for single in blob:
            self.net.setInput(single[None])
            out.append(self.net.forward())
        return np.concatenate(out, axis=0)


def _letterbox_blob(images, size):
    """Pack images into one (N, 3, size, size) batch, returning each one's scale."""
    blob = np.zeros((len(images), size, size, 3), dtype=np.uint8)
    scales = []
    for index, image in enumerate(images):
        height, width = image.shape[:2]
        scale = min(size / width, size / height)
        new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
        blob[index, :new_h, :new_w] = cv2.resize(image, (new_w, new_h))
        scales.append(scale)
    batch = blob.astype(np.float32)[..., ::-1] / 255.0     # BGR->RGB, 0-1
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2)), scales


def _decode(prediction, scale, conf_threshold):
    """One YOLO output plane (5, anchors) -> boxes in the source image's coords."""
    prediction = prediction.T                     # (anchors, 4 + 1)
    scores = prediction[:, 4]
    hits = prediction[scores >= conf_threshold]
    if not len(hits):
        return []
    boxes, kept = [], []
    for row in hits:
        cx, cy, bw, bh = row[:4]
        boxes.append([int((cx - bw / 2) / scale), int((cy - bh / 2) / scale),
                      int(bw / scale), int(bh / scale)])
        kept.append(float(row[4]))
    keep = cv2.dnn.NMSBoxes(boxes, kept, conf_threshold, 0.45)
    results = []
    for index in np.array(keep).flatten():
        x, y, w, h = boxes[index]
        results.append(([float(x), float(y), float(x + w), float(y + h)], kept[index]))
    return results


def _yolo_batch(runner, images, conf_threshold, size=640, max_batch=8):
    """Run several crops through the detector in as few passes as possible.

    Batching is most of the GPU speed-up: eight 640px crops cost 19ms each where
    one alone costs 23ms. It does not keep scaling, though - measured on a 12GB
    card, per-image cost is flat from 2 to 12 and then jumps to 81ms at 16, once
    the working set stops fitting. A frame produces twelve tiles plus a crop per
    vehicle, so an unbounded batch lands on the far side of that cliff and runs
    slower than no batching at all. Keep max_batch well under it.
    """
    usable = [(index, image) for index, image in enumerate(images)
              if image is not None and image.shape[0] >= 8 and image.shape[1] >= 8]
    results = [[] for _ in images]
    for start in range(0, len(usable), max_batch):
        chunk = usable[start:start + max_batch]
        blob, scales = _letterbox_blob([image for _, image in chunk], size)
        predictions = runner(blob)
        for (index, _), prediction, scale in zip(chunk, predictions, scales):
            results[index] = _decode(prediction, scale, conf_threshold)
    return results


def _yolo_boxes(runner, image, conf_threshold, size=640):
    """Run a single-class YOLO ONNX over one image and return boxes in its coords."""
    if image is None or image.shape[0] < 8 or image.shape[1] < 8:
        return []
    return _yolo_batch(runner, [image], conf_threshold, size)[0]


def detect_plates(net, frame, cfg, vehicles=None):
    """Plate boxes: tiled over the whole frame, then again inside each vehicle.

    Tiling keeps a plate near its native size instead of shrinking it into the
    detector's 640px input - it recovered a plate at 0.66 confidence that
    whole-frame inference found at 0.41. Re-running on each vehicle crop goes
    further still, because a crop scaled up to 640 makes even a distant plate
    large; that pass alone scored the same plate at 0.78.
    """
    if net is None:
        return []
    conf = float(cfg.get("plate_confidence", 0.35))
    cols = int(cfg.get("plate_tile_cols", 3))
    rows = int(cfg.get("plate_tile_rows", 2))
    overlap = float(cfg.get("plate_tile_overlap", 0.2))

    height, width = frame.shape[:2]
    tile_w, tile_h = int(width / cols), int(height / rows)
    pad_x, pad_y = int(tile_w * overlap), int(tile_h * overlap)

    # With require_context on, a plate that is not sitting inside a vehicle box is
    # thrown out later regardless - so a tile holding no vehicle can only produce
    # detections that are already destined to be rejected, and inferring on it is
    # pure waste. Measured over the clip: 2.8 of 12 tiles hold a vehicle, and 35%
    # of frames hold none at all. Skipping the rest changes no output and is the
    # single biggest saving available.
    prune = (vehicles is not None and cfg.get("require_context", True)
             and cfg.get("prune_to_context", True))
    if prune and not len(vehicles):
        return []
    carriers = []
    if prune:
        for box, _label, _score in vehicles:
            bx1, by1, bx2, by2 = (float(v) for v in box)
            mx, my = (bx2 - bx1) * 0.05, (by2 - by1) * 0.05
            carriers.append([bx1 - mx, by1 - my, bx2 + mx, by2 + my])

    # Every tile and vehicle crop goes through the detector in one batch. On the
    # GPU a pass over twelve tiles costs little more than a pass over one.
    crops, origins = [], []
    for row in range(rows):
        for col in range(cols):
            x1 = max(0, col * tile_w - pad_x)
            y1 = max(0, row * tile_h - pad_y)
            x2 = min(width, (col + 1) * tile_w + pad_x)
            y2 = min(height, (row + 1) * tile_h + pad_y)
            if prune and not any(_overlaps([x1, y1, x2, y2], c) for c in carriers):
                continue
            crops.append(frame[y1:y2, x1:x2])
            origins.append((x1, y1))

    if vehicles is not None and cfg.get("plate_crop_pass", True):
        pad = float(cfg.get("crop_padding", 0.15))
        for box, _label, _score in vehicles:
            vx1, vy1, vx2, vy2 = box
            bw, bh = vx2 - vx1, vy2 - vy1
            cx1 = max(0, int(vx1 - bw * pad)); cy1 = max(0, int(vy1 - bh * pad))
            cx2 = min(width, int(vx2 + bw * pad)); cy2 = min(height, int(vy2 + bh * pad))
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            crops.append(crop)
            origins.append((cx1, cy1))

    found = []
    batched = _yolo_batch(net, crops, conf,
                          max_batch=int(cfg.get("inference_batch", 8)))
    for (ox, oy), boxes in zip(origins, batched):
        for box, score in boxes:
            found.append(([box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy], score))

    return _merge(found, conf)


def clamp(region, width, height):
    x1, y1, x2, y2 = region
    return [max(0, int(x1)), max(0, int(y1)), min(width, int(x2)), min(height, int(y2))]


CANONICAL_WIDTH = 128


def sharpness(frame, region):
    """How much real detail a region holds, measured at a fixed scale.

    Laplacian variance on the raw crop is useless here: it rises with contrast and
    falls with area, so a 20px patch of roadside clutter scored 18000 while a 566px
    stretch of smooth car body scored 20. Resampling every region to the same width
    first removes that. A large sharp plate keeps its edges when scaled down and
    still scores high; a tiny or smeared one turns to mush when scaled up and
    scores low - which is the distinction we actually want.
    """
    x1, y1, x2, y2 = (int(v) for v in region)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return 0.0
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    scale = CANONICAL_WIDTH / gray.shape[1]
    target = (CANONICAL_WIDTH, max(8, int(round(gray.shape[0] * scale))))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    gray = cv2.resize(gray, target, interpolation=interpolation)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def legibility(kind, region, frame, cfg, carrier=None):
    """Decide whether a region is big and crisp enough to be worth hiding.

    Returns (should_blur, measurements). Blurring what nobody could identify only
    damages the picture, so anything under either bar is reported and left alone.
    """
    width_px = region[2] - region[0]
    height_px = region[3] - region[1]
    # Every pixel floor below was measured on 3840-wide footage. A plate filling
    # the same slice of a 2560-wide frame is only two thirds as many pixels, so
    # the same limits reject it: a van's rear plate measured 57px there, under a
    # 70px floor that means 47px at this width. Scale the floors with the frame
    # rather than restating them per camera.
    scale = 1.0
    if frame is not None:
        reference = float(cfg.get("threshold_reference_width", 3840))
        if reference > 0:
            scale = frame.shape[1] / reference
    # Sharpness, not size, is what decides whether a plate can be read. Every
    # plate detected in a minute of real 4K footage measured 72-146px wide, yet
    # only some were legible: the ones with discernible characters scored 375-689
    # on normalized sharpness, the washed-out blobs 3-232, with nothing in
    # between. 300 sits in that gap.
    #
    # Faces get no sharpness test at all, because the measure runs backwards on
    # them. Laplacian variance rewards high-frequency detail, and skin has almost
    # none: across a minute of footage the plainly recognisable faces measured
    # 1-11, while the things that were not faces - windscreen reflections, a
    # roadside tree - measured 106-652. An 8.0 floor threw away eight identifiable
    # people, including a 68px face at 0.81 confidence, and kept the reflections.
    # Size is the only legibility proxy a face gets; whether it is a face at all
    # is settled by corroborated() instead.
    if kind == "face":
        min_px = float(cfg.get("min_face_width_px", 24)) * scale
        min_sharp = float(cfg.get("min_face_sharpness", 0))
    else:
        min_px = float(cfg.get("min_plate_width_px", 70)) * scale
        min_sharp = float(cfg.get("min_plate_sharpness", 300))
        if carrier in TWO_WHEELER_LABELS:
            # A motorbike plate is a smaller object than a car's, so the floor
            # measured on cars rejects readable ones: three at 57-64px on
            # confirmed motorcycles, every one of them legible on inspection.
            min_px = float(cfg.get("min_plate_width_px_two_wheeler", 45)) * scale
            # Sharpness is measured after resampling to a fixed width, so a 60px
            # plate is upscaled and loses by construction against the 72-146px
            # car plates the 300 bar came from. The motorbike plates here measure
            # 106-215 and are legible.
            min_sharp = float(cfg.get("min_plate_sharpness_two_wheeler", 100))

    measured = {"width_px": int(width_px), "height_px": int(height_px)}
    if width_px < min_px:
        measured["skip_reason"] = f"too small ({int(width_px)}px wide, need {int(min_px)})"
        return False, measured

    # A wide plate is readable even when the sharpness score says otherwise. The
    # score is Laplacian variance after resampling to a fixed width, so it falls
    # with contrast as well as with focus, and a plate on a car passing at an
    # angle is both skewed and in shadow. Measured on real footage: a 139px plate
    # scoring 84 has legible digits, while a 90px plate scoring 244 does not.
    # Past this width there are enough pixels per character to read regardless.
    if kind == "plate":
        readable_px = float(cfg.get("plate_readable_width_px", 135)) * scale
        if readable_px and width_px >= readable_px:
            measured["sharpness"] = round(sharpness(frame, region), 1)
            return True, measured

    if min_sharp > 0:
        measured["sharpness"] = round(sharpness(frame, region), 1)
        if measured["sharpness"] < min_sharp:
            measured["skip_reason"] = (f"not legible (sharpness {measured['sharpness']:.0f}, "
                                       f"need {min_sharp:.0f})")
            return False, measured
    return True, measured


def context_boxes(context, frame, cfg_person_threshold=0.3):
    """Person and vehicle boxes for the frame, used to sanity-check detections."""
    if context is None:
        return None, None
    model, transform, device = context
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        output = model([transform(image).to(device)])[0]
    boxes = output["boxes"].cpu().numpy()
    labels = output["labels"].cpu().numpy()
    people = [b for b, l, sc in zip(boxes, labels, output["scores"].cpu().numpy())
              if int(l) == PERSON_LABEL
              and sc >= float(cfg_person_threshold)]
    scores = output["scores"].cpu().numpy()
    vehicles = [(b, int(l), float(sc)) for b, l, sc in zip(boxes, labels, scores)
                if int(l) in VEHICLE_LABELS]
    return people, vehicles


def _contained_fraction(inner, outer):
    """How much of `inner` lies inside `outer`."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    overlap = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return overlap / area


def plausible_shape(kind, region, frame_width, cfg, frame_height=None,
                    carrier=None):
    """Reject boxes that cannot be the thing they claim to be.

    Lowering the detector threshold for recall let through a 1442px-wide "plate"
    covering road and sky. Shape and size rule those out without costing a real
    detection: plates are wide, short and small relative to the frame; faces are
    taller than they are wide.
    """
    width = region[2] - region[0]
    height = region[3] - region[1]
    if width < 2 or height < 2:
        return False, "degenerate box"
    aspect = width / height

    # A box against a frame edge is only part of the thing it found, so its
    # measured aspect is not the object's aspect and cannot be tested as if it
    # were. Clipped left or right, the width is cut short and the true aspect is
    # *at least* what was measured, so only the upper bound still means anything;
    # clipped top or bottom, only the lower bound does. Without this a plate on a
    # car drawing alongside collapses to square as it leaves the frame and is
    # thrown out mid-pass - one frame at 34.3s sat between two blurred ones.
    clipped_x = region[0] <= 1 or region[2] >= frame_width - 1
    clipped_y = frame_height is not None and (region[1] <= 1
                                              or region[3] >= frame_height - 1)

    if kind == "plate":
        # Wide enough to exclude a badge, loose enough to keep a plate seen at an
        # angle: the same plate that measures 3.4 head-on foreshortens to 1.8 as
        # the car passes.
        lo = float(cfg.get("plate_aspect_min", 1.7))
        if carrier in TWO_WHEELER_LABELS:
            # Motorcycle plates are commonly two-line, and taller than wide:
            # measured on real ones, 0.48 to 1.24. A floor of 0.8 - guessed from
            # "square-ish" - still rejected the tallest of them.
            lo = float(cfg.get("plate_aspect_min_two_wheeler", 0.45))
        hi = float(cfg.get("plate_aspect_max", 7.0))
        max_frac = float(cfg.get("plate_max_frame_fraction", 0.2))
        if aspect < lo and not clipped_x:
            return False, f"wrong shape for a plate (aspect {aspect:.1f})"
        if aspect > hi and not clipped_y:
            return False, f"wrong shape for a plate (aspect {aspect:.1f})"
        if width > frame_width * max_frac:
            return False, f"too wide for a plate ({int(width)}px)"
    else:
        lo = float(cfg.get("face_aspect_min", 0.4))
        hi = float(cfg.get("face_aspect_max", 1.6))
        max_frac = float(cfg.get("face_max_frame_fraction", 0.25))
        if aspect < lo and not clipped_x:
            return False, f"wrong shape for a face (aspect {aspect:.1f})"
        if aspect > hi and not clipped_y:
            return False, f"wrong shape for a face (aspect {aspect:.1f})"
        if width > frame_width * max_frac:
            return False, f"too wide for a face ({int(width)}px)"
    return True, None


def corroborated(kind, region, candidates, cfg, score=None, frame_size=None):
    """True when the detection sits inside something that could plausibly carry it.

    Three things have to hold, each added after something got through:

    * containment - most of the box inside a person or vehicle. Overlap alone is
      useless, a box spanning half the frame overlaps everything.
    * relative size - a plate is a small part of its car. Without this the
      detector's habit of returning the whole vehicle as one "plate" passes,
      because a car is trivially contained in its own box.
    * position - a plate sits low on the vehicle, not across its roof.
    """
    if candidates is None:
        return True, None, None
    needed = float(cfg.get("containment", 0.7))
    slack = float(cfg.get("context_slack", 0.15))
    max_ratio = float(cfg.get("plate_max_carrier_ratio", 0.45))
    min_depth = float(cfg.get("plate_min_carrier_depth", 0.6))
    max_offset = float(cfg.get("plate_max_carrier_offset", 0.25))

    width = region[2] - region[0]
    height = region[3] - region[1]
    saw_carrier = False

    # A detection against a frame edge is part of an object whose real extent is
    # off-screen, and so is its carrier's. Containment measured against the box
    # the detector drew is then meaningless - a motorbike plate at x=0 sat 80px
    # to the left of the bike's own box and was rejected as having no carrier at
    # all. Reach is widened by the carrier's size rather than the region's, and
    # the offset test, which assumes a carrier centred where it appears, is
    # skipped.
    clipped = False
    if frame_size:
        frame_w, frame_h = frame_size
        clipped = (region[0] <= 1 or region[1] <= 1
                   or region[2] >= frame_w - 1 or region[3] >= frame_h - 1)

    for candidate in candidates:
        # Vehicles arrive as (box, COCO label); people as bare boxes
        label = None
        if isinstance(candidate, tuple):
            candidate, label = candidate[0], candidate[1]
        box = [float(v) for v in candidate]
        reach_x, reach_y = width * slack, height * slack
        if clipped:
            reach_x = max(reach_x, (box[2] - box[0]) * slack)
            reach_y = max(reach_y, (box[3] - box[1]) * slack)
        outer = [box[0] - reach_x, box[1] - reach_y,
                 box[2] + reach_x, box[3] + reach_y]
        if _contained_fraction(region, outer) < needed:
            continue
        saw_carrier = True
        carrier_width = max(1e-6, box[2] - box[0])
        carrier_height = max(1e-6, box[3] - box[1])
        centre_y = (region[1] + region[3]) / 2.0

        if kind == "face":
            # A face is a modest part of a person, near the top. Without this a
            # taillight sitting inside a person box passes as a face.
            #
            # Measured over the same minute of footage: every confirmed face was
            # 0.07-0.22 of its person box. The three confirmed non-faces sat at
            # 0.297, 0.38 and 0.54 - a windscreen reflection that the person
            # detector also called a person, and a framed picture at a roadside
            # stall. 0.25 splits the two groups; the gap either side of it is
            # only about 0.03, so treat this as the knob to revisit first if a
            # real face goes unblurred or a reflection comes back.
            if height / carrier_height > float(cfg.get("face_max_carrier_ratio", 0.25)):
                continue
            centre_y = (region[1] + region[3]) / 2.0
            if (centre_y - box[1]) / carrier_height > float(
                    cfg.get("face_max_carrier_depth", 0.5)):
                continue
            return True, None, label

        # Measured against six confirmed plates in real footage, which cluster
        # tightly: 0.22-0.28 of the carrier's width, 0.12-0.21 off its centre
        # line, 0.70-0.74 of the way down. Every false positive reviewed sat
        # outside that on at least one axis - a TOYOTA tailgate badge too high,
        # a roadside wall and lettering on a truck flank too far off centre.
        # A plate spans a good share of a motorcycle's width where it is a small
        # part of a car's, so the same limit cannot serve both. Rear plate ~150mm
        # wide on a bike about 700mm across is over 0.2 before any camera angle;
        # the car figure measured 0.16-0.26 of a carrier several times wider.
        limit = max_ratio
        if label in TWO_WHEELER_LABELS:
            limit = float(cfg.get("plate_max_carrier_ratio_two_wheeler", 0.85))
        if width / carrier_width > limit:
            continue                      # this "plate" is most of the vehicle
        # A rear plate sits far higher on the body than a front one - on a van or
        # an SUV tailgate it measures 0.40-0.51 of the way down where a front
        # plate measures 0.66-0.91. A single floor cannot hold both, and 0.6 threw
        # away every rear plate in the footage: a Fiat van at 0.78 confidence, a
        # Mercedes at 0.79, a Mitsubishi front plate at 0.78.
        #
        # What the floor was actually guarding against is lettering high on a
        # flank, and on real footage that arrives weakly: the sign-written truck
        # that gets through at a lower floor scores 0.26-0.41 where the real
        # plates score 0.74-0.84. So the strict floor applies to a doubtful
        # detection, and a confident one needs less propping up.
        depth_floor = min_depth
        if score is not None and score >= float(
                cfg.get("plate_trusted_confidence", 0.65)):
            depth_floor = float(cfg.get("plate_min_carrier_depth_trusted", 0.35))
        if (centre_y - box[1]) / carrier_height < depth_floor:
            continue                      # too high up the vehicle to be a plate
        centre_x = (region[0] + region[2]) / 2.0
        carrier_centre_x = (box[0] + box[2]) / 2.0
        # Generous, because this only rules out the extreme case. A car passing at
        # an angle has a box spanning its front *and* its flank, so the plate sits
        # well off that box's centre through no fault of its own - confirmed
        # plates on angled cars measured 0.28-0.43 against 0.17-0.25 head-on, and
        # one at 0.45 as the car drew alongside. Tightening this has twice thrown
        # away a real plate and, measured over a whole clip, removing it entirely
        # admitted nothing new - so it is kept only as a backstop, set loose.
        if not clipped and abs(centre_x - carrier_centre_x) / carrier_width > max_offset:
            continue                      # plates sit on the face, not the flank
        return True, None, label

    if not saw_carrier:
        return False, ("no person there" if kind == "face"
                       else "no vehicle there"), None
    return False, ("does not sit on the person like a face" if kind == "face"
                   else "does not sit on the vehicle like a plate"), None


def parse_timespans(text):
    """Turn "0:34-0:35.5,41.2-42" into [(34.0, 35.5), (41.2, 42.0)] seconds.

    Both plain seconds and mm:ss(.s) are accepted, because a timestamp noticed
    while scrubbing a video is read off in mm:ss.
    """
    def seconds(part):
        part = part.strip()
        if not part:
            raise ValueError("empty timestamp")
        total = 0.0
        for piece in part.split(":"):
            total = total * 60 + float(piece)
        return total

    spans = []
    for chunk in str(text).replace(" ", "").split(","):
        if not chunk:
            continue
        if "-" not in chunk:
            # a bare timestamp means that one moment, widened to a frame or two
            middle = seconds(chunk)
            spans.append((middle, middle))
            continue
        start, _, end = chunk.partition("-")
        first, last = seconds(start), seconds(end)
        if last < first:
            first, last = last, first
        spans.append((first, last))
    if not spans:
        raise ValueError("no timespans given")
    return spans


def recheck_spans(video_path, cfg, spans, scan=None):
    """Re-examine every frame inside the given spans and merge what turns up.

    The normal scan is a compromise: thresholds set so a whole clip comes out
    right on average. When a plate is visible in a particular second and was not
    blurred, the useful question is not "why" but "look again, harder, just
    here" - the span itself is the reviewer asserting there is something there.
    So the gates are relaxed inside it, from the `privacy.recheck` block.

    Corroboration is not relaxed by default: a face still has to sit on a person
    and a plate on a vehicle, which is what keeps roadside foliage out. Set
    `recheck.require_context` to false to drop even that.
    """
    tuned = dict(cfg)
    tuned.update(cfg.get("recheck") or {})
    detectors = load_detectors(tuned)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Cannot open " + str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    wanted = set()
    for first, last in spans:
        begin = max(0, int(round(first * fps)))
        finish = int(round(last * fps))
        if finish < begin:
            finish = begin
        for index in range(begin, finish + 1):
            if total and index >= total:
                break
            wanted.add(index)
    if not wanted:
        capture.release()
        return [], []

    pretty = ", ".join(f"{a:g}-{b:g}s" if a != b else f"{a:g}s" for a, b in spans)
    print(f"🔁 Rechecking {len(wanted)} frame(s) in {pretty}")

    detections, skipped = [], []
    # Carried person/vehicle boxes. A recheck jumps between spans, and the frame
    # number decides whether they are still fresh, so a jump discards them.
    carried = {}
    ordered = sorted(wanted)
    last_wanted = ordered[-1]
    # Seek to each span rather than decoding up to it. On a two-hour file a span
    # at 42 minutes is 75,000 frames in; walking there would cost more than the
    # detection does.
    index = ordered[0]
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    while index <= last_wanted:
        if index not in wanted:
            # Skip forward to the next wanted frame, seeking over a long gap and
            # grabbing over a short one where seeking costs more than it saves
            nxt = min(f for f in ordered if f > index)
            if nxt - index > 30:
                capture.set(cv2.CAP_PROP_POS_FRAMES, nxt)
                index = nxt
            else:
                if not capture.grab():
                    break
                index += 1
            continue
        ok, frame = capture.read()
        if not ok:
            break
        analyse_frame(frame, index, fps, tuned, detectors, (width, height),
                      detections, skipped, context=carried)
        index += 1
    capture.release()

    if scan is not None:
        merge_recheck(scan, detections, skipped, wanted)
    print(f"   found {len(detections)} region(s), {len(skipped)} left alone")
    return detections, skipped


def merge_recheck(scan, detections, skipped, frames):
    """Replace whatever the original scan said about these frames.

    A recheck is a second opinion on a known set of frames, not an addition to
    the first one - keeping both would leave the old rejections in the report
    contradicting the new detections, and double up the boxes that agree.
    """
    scan["detections"] = [d for d in scan.get("detections", [])
                          if d.get("frame") not in frames] + detections
    scan["skipped"] = [s for s in scan.get("skipped", [])
                       if s.get("frame") not in frames] + skipped
    scan["detections"].sort(key=lambda d: (d["kind"], d.get("frame") or 0))
    scan["skipped"].sort(key=lambda d: (d["kind"], d.get("frame") or 0))
    scan["rechecked_frames"] = sorted(frames)
    scan["analysed"] = sorted(set(scan.get("analysed") or []) | set(frames))
    return scan


class _TextRunner:
    """PP-OCR text detection on the GPU, with OpenCV's own version as the fallback.

    `cv2.dnn.TextDetectionModel_DB` is the obvious way to run this model and the
    slow one: the pip build of OpenCV has no CUDA backend, so it runs on the CPU
    at roughly 50ms per tile, and the text pass reads two or three tiles per
    vehicle on half the frames of a drive. The same model through onnxruntime,
    which is already carrying the plate and face detectors on the GPU, takes
    4.6ms.

    The model only produces a probability map; everything after that - threshold,
    contours, score, unclip - is OpenCV's DB post-processing done here instead,
    which is why it is worth checking the two agree rather than assuming.
    """

    MEAN = np.array([122.67891434, 116.66876762, 104.00698793], np.float32)

    def __init__(self, path, cfg):
        self.size = int(cfg.get("text_input_size", 736))
        self.binary = float(cfg.get("text_binary_threshold", 0.3))
        self.polygon = float(cfg.get("text_polygon_threshold", 0.5))
        self.unclip = float(cfg.get("text_unclip_ratio", 2.0))
        self.candidates = int(cfg.get("text_max_candidates", 200))
        self.session = None
        self.fallback = None
        self.device = "cpu"
        if ort is not None and cfg.get("use_gpu", True):
            try:
                options = ort.SessionOptions()
                options.log_severity_level = 3
                self.session = ort.InferenceSession(
                    str(path), options,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                self.input = self.session.get_inputs()[0].name
                if "CUDAExecutionProvider" in self.session.get_providers():
                    self.device = "cuda"
            except Exception:
                self.session = None
        if self.session is None:
            self.fallback = cv2.dnn.TextDetectionModel_DB(str(path))
            self.fallback.setBinaryThreshold(self.binary)
            self.fallback.setPolygonThreshold(self.polygon)
            self.fallback.setMaxCandidates(self.candidates)
            self.fallback.setUnclipRatio(self.unclip)
            # numpy scalars are not numbers as far as this binding is concerned
            self.fallback.setInputParams(1 / 255.0, (self.size, self.size),
                                         tuple(float(v) for v in self.MEAN), True)

    def detect(self, canvas):
        """Boxes and scores on a square canvas, in its own pixels."""
        if self.session is None:
            try:
                return self.fallback.detect(canvas)
            except cv2.error:
                return [], []
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb - self.MEAN) / 255.0).transpose(2, 0, 1)[None]
        try:
            probability = self.session.run(None, {self.input: blob})[0]
        except Exception:
            return [], []
        probability = np.asarray(probability, np.float32).reshape(
            canvas.shape[0], canvas.shape[1])
        return self._boxes(probability)

    def _boxes(self, probability):
        mask = (probability > self.binary).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_SIMPLE)
        boxes, scores = [], []
        for contour in contours[:self.candidates]:
            if len(contour) < 4:
                continue
            (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
            if min(w, h) < 3:
                continue
            score = self._score(probability, contour)
            if score < self.polygon:
                continue
            # Vatti offset of a rectangle is just the rectangle grown by
            # area * ratio / perimeter on every side
            perimeter = 2.0 * (w + h)
            if perimeter <= 0:
                continue
            grow = (w * h) * self.unclip / perimeter
            points = cv2.boxPoints(((cx, cy), (w + 2 * grow, h + 2 * grow), angle))
            boxes.append(points.astype(np.float32))
            scores.append(float(score))
        return boxes, scores

    @staticmethod
    def _score(probability, contour):
        """Mean probability inside the contour, as OpenCV's DB scores it."""
        x, y, w, h = cv2.boundingRect(contour)
        x2 = min(probability.shape[1], x + w)
        y2 = min(probability.shape[0], y + h)
        x, y = max(0, x), max(0, y)
        if x2 <= x or y2 <= y:
            return 0.0
        patch = probability[y:y2, x:x2]
        mask = np.zeros(patch.shape, np.uint8)
        cv2.fillPoly(mask, [contour - [x, y]], 1)
        if not mask.any():
            return 0.0
        return float(cv2.mean(patch, mask)[0])


def load_text_detector(cfg):
    """PP-OCR text detection, or None when it is off or missing."""
    if not cfg.get("text_fallback", True) or not model_path(TEXT_MODEL).exists():
        return None
    runner = _TextRunner(model_path(TEXT_MODEL), cfg)
    return {"det": runner, "size": runner.size,
            "name": f"{TEXT_MODEL} [{runner.device}]"}


def text_boxes(detector, image):
    """Text regions in one image, in its own coordinates.

    The model works at a fixed 736px input, so a plate in a whole 4K frame shrinks
    to a couple of dozen pixels and disappears - on full frames this finds nothing
    at all. It has to be given a crop, which is why it runs per vehicle.
    """
    if detector is None:
        return []
    height, width = image.shape[:2]
    if height < 16 or width < 16:
        return []
    size = detector["size"]
    scale = min(size / width, size / height)
    canvas = np.zeros((size, size, 3), np.uint8)
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    canvas[:new_h, :new_w] = cv2.resize(image, (new_w, new_h))
    polygons, confidences = detector["det"].detect(canvas)
    results = []
    for polygon, confidence in zip(polygons, confidences):
        points = np.array(polygon, dtype=np.float32) / scale
        results.append(([float(points[:, 0].min()), float(points[:, 1].min()),
                         float(points[:, 0].max()), float(points[:, 1].max())],
                        float(confidence)))
    return results


def _band_text(detector, frame, box, cfg, lo_depth, hi_depth):
    """Text in a vehicle's plate band, looked at closely enough to read it.

    PP-OCR works at a fixed 736px input, so handing it a whole vehicle *shrinks*
    the plate instead of showing it. Measured on the van at 42:00: on the carrier
    crop the model scaled by 0.98-1.37 and returned a fragment of the digits on
    two frames and nothing at all on a third. Cropping to the band where a plate
    can be and sweeping it in overlapping tiles scales the same plate up by 2.3x,
    and the trailing character - the one that was being left readable - comes back
    on five of those six frames at 0.95-0.98.
    """
    left, top, right, bottom = (int(v) for v in box)
    carrier_h = bottom - top
    y1 = max(0, top + int(carrier_h * lo_depth))
    y2 = min(frame.shape[0], top + int(carrier_h * hi_depth))
    left, right = max(0, left), min(frame.shape[1], right)
    if y2 - y1 < 8 or right - left < 8:
        return []

    tile = max(64, int(cfg.get("text_tile_width", 320)))
    overlap = min(0.9, max(0.0, float(cfg.get("text_tile_overlap", 0.3))))
    width = right - left
    step = max(1, int(tile * (1.0 - overlap)))
    starts = list(range(left, max(left + 1, right - tile + 1), step))
    if not starts or starts[-1] + tile < right:
        starts.append(max(left, right - tile))

    found = []
    for x in starts:
        crop = frame[y1:y2, x:min(right, x + tile)]
        if crop.size == 0:
            continue
        for (a, b, c, d), confidence in text_boxes(detector, crop):
            found.append(([a + x, b + y1, c + x, d + y1], confidence))
    return found


def plate_text_on(detector, frame, box, cfg, frame_size):
    """Text on this vehicle that sits where a plate sits and is shaped like one.

    The detector finds *any* text, so on its own it is not a plate finder - on one
    truck it boxed the red-and-white hazard panels at 0.77-0.90 and missed the
    plate. Filtering to the plate band of the vehicle, and to plate-like
    proportions, is what makes it usable.
    """
    if detector is None:
        return []
    left, top, right, bottom = (int(v) for v in box)
    carrier_w, carrier_h = right - left, bottom - top
    if carrier_w < 8 or carrier_h < 8:
        return []
    scale = 1.0
    reference = float(cfg.get("threshold_reference_width", 3840))
    if frame_size and reference > 0:
        scale = frame_size[0] / reference
    if carrier_w < float(cfg.get("text_min_carrier_width_px", 150)) * scale:
        return []
    lo_depth = float(cfg.get("presume_zone_top", 0.5))
    hi_depth = float(cfg.get("presume_zone_bottom", 0.95))
    # Text too small to be a plate is the reflective hazard panels on a truck
    # tailgate, and taking those *instead* of the zone made coverage worse: the
    # markers measured 12px where the plate measured 43px on the same vehicle,
    # and 33-69px on the van.
    min_width = float(cfg.get("text_min_width_px", 40)) * scale
    lo_aspect = float(cfg.get("text_aspect_min", 1.2))
    hi_aspect = float(cfg.get("text_aspect_max", 8.0))
    min_conf = float(cfg.get("text_min_confidence", 0.5))
    margin = float(cfg.get("text_box_margin", 0.25))

    # A plate is one row of text, but PP-OCR returns it as several boxes - it
    # split `98360 | letter | 6` into a 53px box and a 7px box - so the row is
    # rebuilt before it is judged. Filtering the fragments individually is what
    # left plates half covered: `text_min_width_px` threw the 7px box away and
    # the trailing character stayed sharp on 6 of 13 frames at 42:00.
    candidates = []
    for (x1, y1, x2, y2), confidence in _band_text(detector, frame, box, cfg,
                                                   lo_depth, hi_depth):
        if confidence < min_conf:
            continue
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        candidates.append(([x1 - left, y1 - top, x2 - left, y2 - top], confidence))

    found = []
    for group, confidence in _text_rows(candidates, cfg):
        x1, y1, x2, y2 = group["region"]
        width, height = x2 - x1, y2 - y1
        # The width floor applies to the row, not to its pieces, but the row
        # still has to *contain* a piece that clears it. That is what keeps the
        # reflective hazard markers on a truck tailgate out: they sit in a line
        # at one height and would merge happily, but at 12px not one of them is
        # plate-sized, where a plate always carries its digit block.
        if width < max(2.0, min_width) or group["widest"] < min_width:
            continue
        if not lo_aspect <= width / height <= hi_aspect:
            continue
        depth = ((y1 + y2) / 2.0) / max(1.0, carrier_h)
        if not lo_depth <= depth <= hi_depth:
            continue
        # A single box hugs its characters and needs the full margin; a rebuilt
        # row already spans the plate end to end, so it needs much less
        pad = margin if group["count"] == 1 else float(
            cfg.get("text_merged_margin", 0.10))
        region = expand([x1 + left, y1 + top, x2 + left, y2 + top], pad)
        found.append((region, confidence, width))

    # A vehicle shows one plate, and reading the band closely enough to find the
    # plate also finds the manufacturer's badge and the model name next to it. On
    # the van at 42:00 the plate came back 127-130px wide against 41-57px for the
    # badges, so the widest row is the plate and the rest is bodywork lettering
    # that does not need hiding.
    if found and cfg.get("text_best_row_only", True):
        found = [max(found, key=lambda item: (item[2], item[1]))]
    return [(region, confidence) for region, confidence, _ in found]


def _text_rows(candidates, cfg):
    """Group text boxes that read as one line of text on one surface."""
    overlap_min = float(cfg.get("text_merge_band_overlap", 0.5))
    ratio_max = float(cfg.get("text_merge_height_ratio", 2.5))
    gap_max = float(cfg.get("text_merge_gap_heights", 3.0))

    rows = []
    for box, confidence in sorted(candidates, key=lambda item: item[0][0]):
        x1, y1, x2, y2 = box
        height = y2 - y1
        for row in rows:
            rx1, ry1, rx2, ry2 = row["region"]
            row_h = ry2 - ry1
            # Same band: the two overlap vertically, by enough of the shorter
            shared = min(y2, ry2) - max(y1, ry1)
            if shared < overlap_min * min(height, row_h):
                continue
            # Same size of lettering, so a number plate does not absorb the
            # manufacturer's name printed above it
            tall, short = max(height, row_h), min(height, row_h)
            if tall / max(1.0, short) > ratio_max:
                continue
            # Close enough along the row to be the same line of text
            if x1 - rx2 > gap_max * tall:
                continue
            row["region"] = _union(row["region"], box)
            row["widest"] = max(row["widest"], x2 - x1)
            row["count"] += 1
            row["score"] = max(row["score"], confidence)
            break
        else:
            rows.append({"region": list(box), "widest": x2 - x1,
                         "count": 1, "score": confidence})
    return [(row, row["score"]) for row in rows]


def complete_plate_box(detector, frame, region, cfg, frame_size, from_text=False):
    """Grow a plate box sideways onto characters the detector cut off.

    Moroccan plates read `digits | letter | region`, and the plate model - trained
    on single-block European plates - takes the first separator bar for the edge
    of the plate. On the van at 41:59 it returned 81px of a 112px plaque: `98360`
    blurred, the trailing letter and `6` left sharp. The text fallback clips the
    same plate the same way, because PP-OCR returns each character group as its
    own box.

    Widening by aspect cannot fix it, because the missing part is all on one side.
    The plaque's true aspect there is 2.67; growing symmetrically to that stops
    9px short of the last digit while spilling 40px onto the van, and reaching the
    digit needs 3.5, which covers 41px of bodywork on the other side.

    So the box is grown onto text that is actually there. The search runs in
    passes, each one cropping tight around the box as it currently stands, and
    that is the whole trick: PP-OCR works at a fixed 736px input, so a crop wide
    enough to *reach* a trailing character is too coarse to *see* it. Measured on
    the same frame, a 237px crop scales the glyph to 53px and finds it at 0.96; a
    473px crop scales it to 26px and misses it entirely. Widening the reach in one
    step made coverage worse on five of six frames. Stepping instead keeps every
    look at full resolution and walks along the plate one character group at a
    time.
    """
    if detector is None or not cfg.get("complete_plate_box", True):
        return region, False

    x1, y1, x2, y2 = region
    box_w, box_h = x2 - x1, y2 - y1
    if box_w < 8 or box_h < 4:
        return region, False
    # A text row is a box around bare characters, so its height is the glyph
    # height; a detector box includes the plaque around them. The same plate
    # measures 2.67 one way and 4.65 the other, so the two need their own gates.
    gate = float(cfg.get("complete_below_aspect_text", 4.5) if from_text
                 else cfg.get("complete_below_aspect", 2.6))
    if box_w / box_h >= gate:
        return region, False              # already plaque-shaped

    reach_scale = float(cfg.get("complete_reach", 1.0))
    passes = int(cfg.get("complete_passes", 3))
    frame_h, frame_w = frame.shape[:2]
    min_conf = float(cfg.get("complete_min_confidence", 0.8))
    lo_ratio = float(cfg.get("complete_height_ratio_min", 0.35))
    hi_ratio = float(cfg.get("complete_height_ratio_max", 1.6))
    # The band a glyph on this plate has to sit in, fixed to where the plate was
    # found. Without it the "RENAULT" badge below and the model name beside it
    # are both text on the same vehicle, and both would drag the box off the
    # plate; letting the band travel with the box would do the same thing slowly.
    band_lo, band_hi = y1 - box_h * 0.25, y2 + box_h * 0.25
    limit = box_w * float(cfg.get("complete_max_growth", 2.2))

    grown = list(region)
    for _ in range(max(1, passes)):
        gx1, gy1, gx2, gy2 = grown
        reach = (gx2 - gx1) * reach_scale
        pad_y = box_h * 0.5
        cx1, cy1 = int(max(0, gx1 - reach)), int(max(0, gy1 - pad_y))
        cx2, cy2 = int(min(frame_w, gx2 + reach)), int(min(frame_h, gy2 + pad_y))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            break

        widened = list(grown)
        for (a, b, c, d), confidence in text_boxes(detector, crop):
            if confidence < min_conf:
                continue
            glyph = [a + cx1, b + cy1, c + cx1, d + cy1]
            height = glyph[3] - glyph[1]
            if height < 2 or not lo_ratio <= height / box_h <= hi_ratio:
                continue
            centre = (glyph[1] + glyph[3]) / 2.0
            if not band_lo <= centre <= band_hi:
                continue
            widened = _union(widened, glyph)

        # A cap, so one stray box on a neighbouring vehicle cannot turn a plate
        # into a banner across the frame
        if widened[2] - widened[0] > limit:
            break
        if int(widened[2] - widened[0]) == int(grown[2] - grown[0]):
            break                          # this pass found nothing new
        grown = widened

    changed = int(grown[2] - grown[0]) != int(box_w)
    return (grown, changed) if changed else (region, False)


def presumed_plate_zone(box, frame_size, cfg):
    """Where a plate has to be on this vehicle, when none was detected.

    A plate the detector cannot see is still readable to a person - at 7:04 in
    real footage a truck's plate reads clearly while all three models return
    nothing at any confidence, on the whole frame and on a tight crop of the
    plate itself. No threshold reaches that; the only cover left is to hide the
    part of the vehicle a plate can occupy.

    The band covers where a plate *could* be, from 148 confirmed plates measured
    against the smallest vehicle box that actually contains them:

                        p5      median   p95
        top edge       0.582    0.658   0.751   of the carrier's height
        bottom edge    0.696    0.774   0.862
        centre offset  0.095    0.208   0.322   of its width
        plate width    0.158    0.308   0.369

    Matching matters more than it sounds. A first pass accepted any vehicle box
    the plate merely *overlapped*, which paired plates with neighbouring cars and
    stretched the apparent range to 0.395-0.965 vertically - so the zone was built
    two thirds of a vehicle tall when the real spread needs under half that.
    Requiring the plate to sit 90% inside its carrier, and taking the smallest box
    that qualifies, gives the numbers above.

    It is still a coarse guarantee rather than a measurement: it hides a band of a
    vehicle, not a plate, and only runs where the detector found nothing.
    """
    width = box[2] - box[0]
    height = box[3] - box[1]
    if width < 4 or height < 4:
        return None
    # A vehicle seen from the side shows no plate, and its box is much wider
    # than it is tall
    if width / height > float(cfg.get("presume_max_carrier_aspect", 1.8)):
        return None
    scale = 1.0
    if frame_size:
        reference = float(cfg.get("threshold_reference_width", 3840))
        if reference > 0:
            scale = frame_size[0] / reference
    if width < float(cfg.get("presume_min_carrier_width_px", 260)) * scale:
        return None                       # too far away for its plate to be read

    zone_w = width * float(cfg.get("presume_zone_width", 0.42))
    top = box[1] + height * float(cfg.get("presume_zone_top", 0.52))
    bottom = box[1] + height * float(cfg.get("presume_zone_bottom", 0.90))
    centre = (box[0] + box[2]) / 2.0
    return [centre - zone_w / 2, top, centre + zone_w / 2, bottom]


def _drifted(boxes, steps, cfg, size):
    """Last frame's boxes, grown to allow for however far things have moved.

    Apparent motion scales with how close a thing is, and so does its box, so a
    fraction of the box is a fair allowance for one frame of movement: a car
    filling the frame can cross 230px in a frame, one near the horizon a couple.
    """
    if not boxes:
        return boxes
    grow = float(cfg.get("context_drift", 0.12)) * max(1, steps)
    width, height = size
    out = []
    for entry in boxes:
        box = entry[0] if isinstance(entry, tuple) else entry
        box = clamp(expand([float(v) for v in box], grow), width, height)
        out.append((box,) + tuple(entry[1:]) if isinstance(entry, tuple) else box)
    return out


def analyse_frame(frame, index, fps, cfg, detectors, size, detections, skipped,
                  context=None):
    """Run the detectors on one frame, sorting every box into kept or skipped.

    Shared by the main scan and by --recheck, so a re-examined frame is judged by
    exactly the same code as a normally scanned one.
    """
    face_detector, plate_net, context_model, text_detector = detectors
    width, height = size
    timestamp = index / fps
    # The person/vehicle model is the single most expensive thing here - 59ms a
    # frame against 81ms for an average frame overall - and it runs on every
    # frame to answer a question whose answer barely changes between them.
    # Re-using it for a couple of frames, with the boxes grown to allow for
    # movement, is most of the scan time back.
    interval = max(1, int(cfg.get("context_interval", 1)))
    people = vehicles = None
    fresh = True
    if context is not None and interval > 1:
        since = index - context.get("frame", -10 ** 9)
        if 0 < since < interval:
            people = _drifted(context["people"], since, cfg, size)
            vehicles = _drifted(context["vehicles"], since, cfg, size)
            fresh = False
    if people is None and vehicles is None:
        people, vehicles = context_boxes(
            context_model, frame, cfg.get("context_score_threshold", 0.3))
        if context is not None:
            context.update(frame=index, people=people, vehicles=vehicles)
    trusted = [(box, label) for box, label, score in vehicles
               if score >= float(cfg.get("context_score_threshold", 0.3))]

    found = [("face", box, score)
             for box, score in detect_faces(face_detector, frame, cfg, people)]
    found += [("plate", box, score)
              for box, score in detect_plates(plate_net, frame, cfg, vehicles)]

    for kind, box, score in found:
        region = clamp(box, width, height)
        # Carrier first, shape second. "Wrong shape" is eligible for rescue and
        # "no carrier" is not, so a detection with no carrier at all has to be
        # recorded as such - otherwise it depends on which test happened to fire
        # first, and skipping empty tiles (prune_to_context) would quietly change
        # the result.
        support = people if kind == "face" else trusted
        ok_context, context_reason, carrier = corroborated(kind, region, support,
                                                           cfg, float(score),
                                                           (width, height))
        if not ok_context:
            skipped.append(_record(kind, timestamp, index, score, region,
                                   skip_reason=context_reason))
            continue

        ok_shape, shape_reason = plausible_shape(kind, region, width, cfg, height,
                                                 carrier)
        if not ok_shape:
            skipped.append(_record(kind, timestamp, index, score, region,
                                   skip_reason=shape_reason))
            continue

        keep, measured = legibility(kind, region, frame, cfg, carrier)
        completed = False
        if keep and kind == "plate":
            # Completion is a coverage fix, not a decision. Every gate above
            # judged the detector's own box, so growing it here cannot change
            # what was kept, or the reason recorded for what was not.
            region, completed = complete_plate_box(text_detector, frame, region,
                                                   cfg, (width, height))
            region = clamp(region, width, height)
        record = _record(kind, timestamp, index, score, region)
        record.update(measured)
        if completed:
            record["completed"] = True
        (detections if keep else skipped).append(record)

    # Anything the plate detector could not find on a vehicle close enough to be
    # read gets its plate zone covered instead. Only vehicles it found nothing
    # on: where a plate was detected, the tight box beats this guess.
    if cfg.get("presume_plate_zone", True) and vehicles:
        blurred = [d["region"] for d in detections
                   if d["kind"] == "plate" and d.get("frame") == index]
        for box, _label, _score in vehicles:
            box = [float(v) for v in box]
            if any(_overlaps(box, region) for region in blurred):
                continue
            # Real text beats a guessed band: it is an actual box on actual
            # characters. The zone is the fallback to the fallback.
            #
            # Reading the band in tiles is what finds a clipped plate, and it is
            # also the most expensive thing in the scan - 137ms per vehicle
            # against 59ms for the context model - on roughly half the frames of
            # a drive. Running it every few frames and letting the gaps bridge
            # costs coverage only if the bridging cannot reach, which is what
            # `text_interval` is measured against.
            step = max(1, int(cfg.get("text_interval", 1)))
            spotted = (plate_text_on(text_detector, frame, box, cfg, (width, height))
                       if index % step == 0 else [])
            if spotted:
                for region, confidence in spotted:
                    region, done = complete_plate_box(text_detector, frame, region,
                                                      cfg, (width, height),
                                                      from_text=True)
                    record = _record("plate", timestamp, index, confidence,
                                     clamp(region, width, height))
                    record["from_text"] = True
                    if done:
                        record["completed"] = True
                    detections.append(record)
                continue
            # The zone, unlike the text pass, needs the carrier to have been
            # seen on *this* frame. It is already a guess about where a plate
            # sits on a vehicle, and placing it on a carried, deliberately
            # over-grown box guesses twice: three of the regions that appeared
            # when context was first sampled were bands of empty hillside.
            # Nothing is lost by waiting for the next frame that looked - a
            # presumed zone bridges gaps of up to `max_bridge_frames_presumed`.
            if not fresh:
                continue
            zone = presumed_plate_zone(box, (width, height), cfg)
            if zone is None:
                continue
            record = _record("plate", timestamp, index, 0.0,
                             clamp(zone, width, height))
            record["presumed"] = True
            detections.append(record)
    return len(found)


def _record(kind, timestamp, index, score, region, skip_reason=None):
    entry = {
        "kind": kind,
        "timestamp": round(timestamp, 3),
        "frame": index,
        "score": float(score),
        "region": region,
        "width_px": int(region[2] - region[0]),
        "height_px": int(region[3] - region[1]),
    }
    if skip_reason is not None:
        entry["skip_reason"] = skip_reason
    return entry


def _keyframes_around(path, start, end, pad=30.0):
    """Keyframe timestamps near a span, without parsing the whole file.

    A two-hour file takes minutes to scan for keyframes and about a second to
    scan around one span, so the probe is windowed.
    """
    begin = max(0.0, start - pad)
    window = (end - begin) + pad * 2
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
         "-show_entries", "frame=pts_time", "-read_intervals",
         f"{begin:.3f}%+{window:.3f}", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    times = []
    for line in out.stdout.splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        try:
            times.append(float(line))
        except ValueError:
            pass
    return sorted(times)


def _snap_to_keyframes(base, spans, duration):
    """Widen each span to the keyframes around it, and merge what then overlaps.

    Stream copy can only cut on a keyframe, so a patch has to start on the
    keyframe at or before it and end on the one at or after - the segment is
    re-encoded a little wider than asked for, and everything else is copied
    untouched.
    """
    snapped = []
    for start, end in spans:
        keys = _keyframes_around(base, start, end)
        before = [k for k in keys if k <= start]
        after = [k for k in keys if k >= end]
        first = max(before) if before else 0.0
        last = min(after) if after else duration
        snapped.append((first, last))
    snapped.sort()
    merged = []
    for span in snapped:
        if merged and span[0] <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], span[1]))
        else:
            merged.append(span)
    return merged


def patch_into(base, video_path, scan, events, cfg, spans, output_path):
    """Rebuild only the given spans, and stream-copy the rest of an existing render.

    Re-encoding a whole two-hour file to fix three fourteen-second scenes costs an
    hour and a fresh generation of compression on footage that was already correct.

    The split is done by ffmpeg's segment muxer rather than by seeking. Both
    obvious alternatives are wrong: `-ss` with `-c copy` backs up to the keyframe
    *before* the one asked for (a tail meant to start at 33.3s began at 25.0s and
    ran 250 frames long), and the concat demuxer's inpoint/outpoint leave the
    stream a few frames out at each join, which shifted everything after the first
    one. The segment muxer cuts where it is told and round-trips exactly: split and
    rejoin measured 1950 frames, identical duration, mean pixel difference 0.0000.
    """
    fps = scan["fps"]
    duration = scan["frame_count"] / max(fps, 1)
    patches = _snap_to_keyframes(base, spans, duration)
    if not patches:
        raise ValueError("no spans to patch")

    edges = []
    for first, last in patches:
        for value in (first, last):
            if 1e-3 < value < duration - 1e-3:
                edges.append(value)
    edges = sorted(set(edges))

    print("🩹 Patching {} span(s) into {}".format(len(patches), Path(base).name))
    for first, last in patches:
        print(f"   {_timestamp(first)} - {_timestamp(last)}  "
              f"({last - first:.1f}s re-encoded)")

    work = Path(output_path).parent / f".patch_{Path(output_path).stem}"
    work.mkdir(parents=True, exist_ok=True)
    try:
        print(f"   splitting the existing render at {len(edges)} keyframe(s)")
        # Ask a hair early: the muxer cuts at the first keyframe at or after the
        # time given, and asking for the keyframe's own timestamp overshoots to
        # the next one
        times = ",".join(f"{max(0.0, e - 0.05):.3f}" for e in edges)
        run = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(base), "-c", "copy",
             "-f", "segment", "-segment_times", times, "-reset_timestamps", "1",
             str(work / "seg_%04d.mp4")], capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError("split failed: " + run.stderr[-800:])

        segments = sorted(work.glob("seg_*.mp4"))
        bounds, cursor = [], 0.0
        for segment in segments:
            length = _video_duration_of(segment)
            bounds.append((cursor, cursor + length))
            cursor += length

        for index, (segment, (seg_start, seg_end)) in enumerate(zip(segments, bounds)):
            # Overlap, not containment. The spans were snapped to keyframes and
            # the file was split at those same keyframes, so a segment that
            # touches a span is the segment that span asked for - where asking
            # for containment meant a few milliseconds of slack decided it, and
            # when it decided wrong the patch copied the base through and said
            # nothing: right frame count, right duration, no blur.
            touched = any(seg_start < last - 1e-3 and seg_end > first + 1e-3
                          for first, last in patches)
            if not touched:
                continue
            rebuilt = work / f"new_{index:04d}.mp4"
            _render_range(video_path, scan, events, cfg, seg_start, seg_end,
                          base, rebuilt)
            segment.unlink()
            rebuilt.rename(segment)

        listing = work / "parts.txt"
        with open(listing, "w", encoding="utf-8") as handle:
            for segment in segments:
                handle.write("file '" + segment.as_posix() + "'" + chr(10))
        print(f"   joining {len(segments)} segment(s) without re-encoding")
        # Joining the parts builds a fresh container, so the chapters and file
        # metadata have to be asked for by name or they are simply not there:
        # a 2h35m render came out of the patcher with its three route chapters
        # gone. They are taken from the render being patched, which is the file
        # this one is meant to be indistinguishable from.
        run = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-i", str(base),
             # video and audio only: dashcam files carry data tracks that
             # mp4 refuses to rewrite, and the parts have none anyway
             "-map", "0:v", "-map", "0:a?", "-c", "copy",
             "-map_chapters", "1", "-map_metadata", "1", str(output_path)],
            capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError("concat failed: " + run.stderr[-800:])
        print(f"   ✓ Wrote {output_path}")
    finally:
        for leftover in work.glob("*"):
            try:
                leftover.unlink()
            except OSError:
                pass
        try:
            work.rmdir()
        except OSError:
            pass


def _video_duration_of(path):
    """How long the *picture* lasts, which is what a patch span is measured in.

    A container is as long as its longest stream, and an audio frame does not end
    where a video frame does - a segment whose video ran 8.333333s reported
    8.354666s because one AAC frame hung off the end. Placing segments on the
    timeline with that number put them 21ms out.
    """
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=duration,nb_frames,r_frame_rate", "-of", "default=nw=1",
         str(path)], capture_output=True, text=True).stdout
    values = dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)
    frames, rate = values.get("nb_frames"), values.get("r_frame_rate", "")
    if frames and frames != "N/A" and "/" in rate:
        top, _, bottom = rate.partition("/")
        try:
            fps = float(top) / float(bottom)
            if fps > 0:
                return int(frames) / fps
        except (ValueError, ZeroDivisionError):
            pass
    try:
        return float(values.get("duration", ""))
    except ValueError:
        return _duration_of(path)


def _duration_of(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def _render_range(video_path, scan, events, cfg, start, end, base, destination):
    """Blur one time range of the source, matching the base's encoding."""
    first = int(round(start * scan["fps"]))
    last = int(round(end * scan["fps"]))
    trimmed = dict(scan)
    trimmed["detections"] = [d for d in scan.get("detections", [])
                             if first <= (d.get("frame") or -1) < last]
    trimmed["analysed"] = [f for f in (scan.get("analysed") or [])
                           if first <= f < last]
    render(video_path, destination, trimmed,
           [e for e in events if e["blur_until"] >= start and e["start"] <= end],
           cfg, frame_range=(first, last), audio_from=base, audio_offset=start)


def detect_regions(video_path, cfg):
    """Scan the video and return every region needing a blur, with timings."""
    interval = float(cfg.get("sample_interval", 0.5))
    face_detector, plate_net, context, text_detector = load_detectors(cfg)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Cannot open " + str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # sample_interval 0 means every frame: no gap for a subject to hide in, at
    # roughly one second of compute per frame
    step = 1 if interval <= 0 else max(1, int(round(fps * interval)))
    interval = step / fps

    print(f"🔍 Scanning {Path(video_path).name} ({width}x{height}, {total} frames) "
          f"{'every frame' if step == 1 else f'every {interval:.3g}s'}")
    print(f"   faces: {face_detector['name'] if face_detector else 'off'} | "
          f"plates: {f'{plate_net.name} tiled [{plate_net.device}]' if plate_net else 'off'}"
          f"{' | text fallback: ' + text_detector['name'] if text_detector else ''}")

    detections = []
    skipped = []
    analysed = []
    frame_index = 0
    scanned = 0
    start_time = time.time()

    detectors = (face_detector, plate_net, context, text_detector)

    def analyse(index, frame):
        nonlocal scanned
        analyse_frame(frame, index, fps, cfg, detectors, (width, height),
                      detections, skipped, context=carried)
        analysed.append(index)
        scanned += 1
        if scanned % 20 == 0 and total:
            print(f"   {index}/{total} frames ({index/total:.0%}) - "
                  f"{len(detections)} regions so far")

    carried = {}
    while True:
        if not capture.grab():
            break
        if frame_index % step == 0:
            ok, frame = capture.retrieve()
            if not ok:
                break
            analyse(frame_index, frame)
        frame_index += 1

    capture.release()
    print(f"   ✓ Scanned {scanned} frames in {time.time()-start_time:.0f}s, "
          f"found {len(detections)} regions")
    if skipped:
        reasons = {}
        for item in skipped:
            key = item.get("skip_reason", "?").split(" (")[0]
            reasons[key] = reasons.get(key, 0) + 1
        detail = ", ".join(f"{n} {why}" for why, n in
                           sorted(reasons.items(), key=lambda kv: -kv[1]))
        print(f"   {len(skipped)} left alone: {detail}")

    return {
        "video": str(video_path), "width": width, "height": height, "fps": fps,
        "frame_count": frame_index, "sample_interval": interval,
        "face_detector": face_detector["name"] if face_detector else "off",
        "detections": detections, "skipped": skipped,
        "analysed": sorted(analysed),
    }


MARKER_KINDS = {"yellow": "plate", "purple": "face"}


def _timecode_frames(text, rate):
    """'01:02:03:04' -> frames at a nominal `rate` (non-drop)."""
    h, m, s, f = (int(p) for p in text.replace(";", ":").split(":"))
    return ((h * 60 + m) * 60 + s) * rate + f


def parse_resolve_markers(path, fps, timeline_start="01:00:00:00"):
    """Markers from a DaVinci Resolve marker CSV, as [{t, kind, name}] in seconds.

    Record In is the timeline position, so it matches the exported video once the
    timeline's start timecode is taken off. Yellow marks a plate, purple a face;
    other colours are reported and ignored.
    """
    rate = int(round(fps))
    origin = _timecode_frames(timeline_start, rate)
    markers, ignored = [], {}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            colour = (row.get("Color") or "").strip().lower()
            kind = MARKER_KINDS.get(colour)
            if kind is None:
                ignored[colour or "none"] = ignored.get(colour or "none", 0) + 1
                continue
            frame = _timecode_frames(row["Record In"], rate) - origin
            markers.append({"t": round(frame / rate, 3), "kind": kind,
                            "name": (row.get("Notes") or row.get("Name") or "").strip()})
    if ignored:
        print("   ignored markers: " + ", ".join(f"{n} {c}" for c, n in ignored.items()))
    return sorted(markers, key=lambda m: m["t"])


class _FrameReader:
    """Random access that reads on over short gaps instead of seeking."""

    def __init__(self, capture):
        self.capture = capture
        self.position = None

    def read(self, index):
        if self.position is None or not 0 <= index - self.position <= 30:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        else:
            for _ in range(index - self.position):
                self.capture.grab()
        ok, frame = self.capture.read()
        self.position = index + 1 if ok else None
        return frame if ok else None


def scan_markers(video_path, cfg, markers):
    """Scan only around markers that say a plate or face is on screen there.

    From each marker the scan probes outward, both ways, every
    `marker_probe_seconds`, until that kind has gone undetected for
    `marker_patience_seconds` (never less than `marker_min_seconds`, never more
    than `marker_max_seconds` either side). The span found is then read at the
    normal sampling rate. Only the marker's kind is looked for, and presumed plate
    zones do not extend a span, or any passing vehicle would.
    """
    face_detector, plate_net, context, text_detector = load_detectors(cfg)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Cannot open " + str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reader = _FrameReader(capture)
    interval = float(cfg.get("sample_interval", 0.5))
    step = 1 if interval <= 0 else max(1, int(round(fps * interval)))
    probe = max(1, int(round(fps * float(cfg.get("marker_probe_seconds", 0.5)))))
    patience = int(round(fps * float(cfg.get("marker_patience_seconds", 2.0))))
    least = int(round(fps * float(cfg.get("marker_min_seconds", 1.0))))
    most = int(round(fps * float(cfg.get("marker_max_seconds", 30.0))))

    late = [m for m in markers if not 0 <= m["t"] * fps < total]
    if late:
        raise SystemExit(f"{len(late)} marker(s) fall outside this {total / fps:.0f}s video "
                         f"(first at {late[0]['t']:.1f}s) - is it the export of that "
                         "timeline, and does the timeline start at --timeline-start?")
    tuned = {"face": dict(cfg, presume_plate_zone=False), "plate": cfg}
    detectors = {"face": (face_detector, None, context, None),
                 "plate": (None, plate_net, context, text_detector)}
    print(f"🎯 Scanning around {len(markers)} marker(s) in {Path(video_path).name} "
          f"({sum(m['kind'] == 'plate' for m in markers)} plate, "
          f"{sum(m['kind'] == 'face' for m in markers)} face)")

    detections, skipped, done = [], [], {}
    carried = {"face": {}, "plate": {}}
    start_time = time.time()

    def look(kind, index):
        """Analyse one frame for one kind; True if that kind was really found."""
        if index in done.setdefault(kind, {}):
            return done[kind][index]
        frame = reader.read(index)
        if frame is None:
            done[kind][index] = False
            return False
        before = len(detections)
        analyse_frame(frame, index, fps, tuned[kind], detectors[kind], (width, height),
                      detections, skipped, context=carried[kind])
        found = any(d["kind"] == kind and not d.get("presumed")
                    for d in detections[before:])
        done[kind][index] = found
        return found

    for number, marker in enumerate(markers, 1):
        kind, centre = marker["kind"], int(round(marker["t"] * fps))
        reach = []
        for direction in (-1, 1):
            last_seen, offset = 0, 0
            while offset < most:
                offset += probe
                index = centre + direction * offset
                if not 0 <= index < total:
                    break
                if look(kind, index):
                    last_seen = offset
                elif offset - last_seen >= patience and offset >= least:
                    break
            reach.append(max(last_seen + probe, least))
        first = max(0, centre - reach[0])
        last = min(total - 1, centre + reach[1])
        hits = sum(look(kind, i) for i in range(first, last + 1, step))
        marker.update(start=round(first / fps, 3), end=round(last / fps, 3),
                      found=hits > 0)
        print(f"   marker {number}/{len(markers)} {kind} at {_timestamp(marker['t'])}: "
              f"{_timestamp(first / fps)}-{_timestamp(last / fps)}, "
              f"{'found' if hits else 'NOTHING FOUND'}")
    capture.release()

    analysed = sorted({i for frames in done.values() for i in frames})
    missing = [m for m in markers if not m["found"]]
    print(f"   ✓ Looked at {len(analysed)} of {total} frames "
          f"({len(analysed) / max(1, total):.0%}) in {time.time() - start_time:.0f}s, "
          f"found {len(detections)} regions")
    if missing:
        print(f"   ⚠️  nothing found at {len(missing)} marker(s), mark those by hand: "
              + ", ".join(f"{_timestamp(m['t'])} {m['kind']}" for m in missing))
    return {
        "video": str(video_path), "width": width, "height": height, "fps": fps,
        "frame_count": total, "sample_interval": step / fps,
        "face_detector": face_detector["name"] if face_detector else "off",
        "detections": detections, "skipped": skipped, "analysed": analysed,
        "markers": markers,
    }


def follow_markers(video_path, cfg, markers):
    """One region per Resolve marker: find the marked subject, follow it with SAM.

    On the marker frame (or a few frames either side, if nothing is found there)
    the detector looks for the marker's kind. When several turn up, the plate
    model's own boxes beat text-reader boxes, which are mostly signs, and the
    most confident wins - right for about 9 markers in 10 on hand-marked footage.
    Close calls are flagged so they can be checked. SAM then follows the chosen
    subject both ways until it leaves the picture.
    """
    import sam_follow
    face_detector, plate_net, context, text_detector = load_detectors(cfg)
    follower = sam_follow.SamFollower()
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Cannot open " + str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    late = [m for m in markers if not 0 <= m["t"] * fps < total]
    if late:
        raise SystemExit(f"{len(late)} marker(s) fall outside this {total / fps:.0f}s video "
                         f"(first at {late[0]['t']:.1f}s) - is it the export of that "
                         "timeline, and does the timeline start at --timeline-start?")
    tuned = {"face": dict(cfg, presume_plate_zone=False), "plate": cfg}
    detectors = {"face": (face_detector, None, context, None),
                 "plate": (None, plate_net, context, text_detector)}
    reach = int(round(float(cfg.get("follow_max_seconds", 30.0)) * fps))
    patience = max(1, int(round(float(cfg.get("sam_patience_seconds", 0.5)) * fps)))
    min_width = float(cfg.get("sam_min_plate_px", 16))
    offsets = [0] + [d * k for k in (3, 6, 10, 15) for d in (1, -1)]
    print(f"🎯 Following {len(markers)} marker(s) in {Path(video_path).name} with SAM")

    events, analysed, started = [], set(), time.time()
    for number, marker in enumerate(markers, 1):
        kind, centre = marker["kind"], int(round(marker["t"] * fps))
        candidates, at = [], centre
        for offset in offsets:
            at = centre + offset
            if not 0 <= at < total:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, at)
            ok, image = capture.read()
            if not ok:
                continue
            found, skipped = [], []
            analyse_frame(image, at, fps, tuned[kind], detectors[kind], (width, height),
                          found, skipped, context={})
            candidates = [d for d in found if d["kind"] == kind and not d.get("presumed")]
            if candidates:
                break
        # Plate-model boxes first, then the most confident
        candidates.sort(key=lambda d: (bool(d.get("from_text")), -d["score"]))
        taken = [e for e in events if e["kind"] == kind]
        free = [d for d in candidates
                if not any(at in e["_boxes"] and _overlaps(e["_boxes"][at], d["region"])
                           for e in taken)]
        label = f"   marker {number}/{len(markers)} {kind} at {_timestamp(marker['t'])}"
        if not candidates:
            marker["found"] = False
            print(f"{label}: NOTHING FOUND")
            continue
        if not free:
            marker["found"] = True
            marker["same_as_previous"] = True
            print(f"{label}: already followed by an earlier marker")
            continue
        choice = free[0]
        model = [d for d in free if not d.get("from_text")]
        marker["ambiguous"] = (len(model) > 1 and model[1]["score"] > model[0]["score"] - 0.1)
        box = [float(v) for v in choice["region"]]
        shape = (box[2] - box[0]) / max(1.0, box[3] - box[1]) if kind == "plate" else None
        boxes = sam_follow.follow_both_ways(follower, capture, at, box, reach, patience,
                                            shape=shape, min_width=min_width)
        analysed.update(boxes)
        frames = sorted(boxes)
        first, last = frames[0] / fps, frames[-1] / fps
        events.append({
            "kind": kind, "start": round(first, 3), "end": round(last, 3),
            "blur_until": round(last, 3), "duration": round(last - first, 3),
            "region": [min(b[0] for b in boxes.values()), min(b[1] for b in boxes.values()),
                       max(b[2] for b in boxes.values()), max(b[3] for b in boxes.values())],
            "count": len(frames), "max_score": round(float(choice["score"]), 3),
            "source": "marker", "marker": marker.get("name", ""),
            "points": [{"t": round(f / fps, 3), "frame": f, "region": boxes[f]} for f in frames],
            "_boxes": boxes,
        })
        marker.update(found=True, start=round(first, 3), end=round(last, 3))
        print(f"{label}: {_timestamp(first)}-{_timestamp(last)}"
              + ("  (several close candidates - check it)" if marker["ambiguous"] else ""))
    capture.release()
    for event in events:
        del event["_boxes"]
    missing = [m for m in markers if not m.get("found")]
    unsure = [m for m in markers if m.get("ambiguous")]
    print(f"   ✓ {len(events)} region(s) for {len(markers)} marker(s) in "
          f"{time.time() - started:.0f}s")
    if missing:
        print(f"   ⚠️  nothing found at {len(missing)} marker(s), mark those by hand: "
              + ", ".join(f"{_timestamp(m['t'])} {m['kind']}" for m in missing))
    if unsure:
        print(f"   ⚠️  check {len(unsure)} marker(s) where several were close: "
              + ", ".join(f"{_timestamp(m['t'])} {m['kind']}" for m in unsure))
    return {
        "video": str(video_path), "width": width, "height": height, "fps": fps,
        "frame_count": total, "sample_interval": 1 / fps,
        "face_detector": face_detector["name"] if face_detector else "off",
        "detections": [], "skipped": [], "analysed": sorted(analysed),
        "markers": markers, "events": sorted(events, key=lambda e: e["start"]),
    }


def _overlaps(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _predicted_centre(points, t, fps, history=10):
    """Where a track's centre should be at t, moving as over its last frames."""
    last = points[-1]
    cx = (last["region"][0] + last["region"][2]) / 2
    cy = (last["region"][1] + last["region"][3]) / 2
    older = next((p for p in points[-2::-1]
                  if (last["t"] - p["t"]) * fps >= min(history, 3)
                  or p is points[0]), None)
    if older is None or last["t"] <= older["t"]:
        return cx, cy
    span = last["t"] - older["t"]
    if span * fps > history * 2:
        return cx, cy
    ox = (older["region"][0] + older["region"][2]) / 2
    oy = (older["region"][1] + older["region"][3]) / 2
    k = (t - last["t"]) / span
    return cx + (cx - ox) * k, cy + (cy - oy) * k


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def rescue_confirmed(scan, cfg):
    """Blur a subject for its whole pass, not only the frames it reads well on.

    A plate grows from 30px to 180px as a car approaches, and clears the
    legibility bar for only part of that. Blurring just those frames leaves the
    same plate visible either side of them and makes the blur flicker on and off
    one car. Once any frame of a subject is confirmed, neighbouring frames that
    found the same thing are blurred too, and the chain extends outwards from
    there for as long as the detections keep overlapping.

    Only legibility rejections are eligible. "Wrong shape" and "no vehicle there"
    mean it was never the thing it claimed to be, and no neighbour makes it one.
    """
    if not cfg.get("rescue_confirmed", True):
        return 0
    window = float(cfg.get("rescue_window_seconds", 1.0))
    # Plates link only to the next few samples: at every frame a 1s window let one
    # plate pull in blobs 30x its size away, which chained across the frame
    fps = float(scan.get("fps") or 30.0)
    steps = int(cfg.get("rescue_max_gap_steps", 2))
    max_gap = max(steps, int(round(steps * float(scan.get("sample_interval") or 0) * fps)))
    slack = float(cfg.get("rescue_overlap_slack", 0.6))
    # How far the subject is allowed to have moved, per frame of gap, as a
    # multiple of its own size. A car drawing alongside covers 250px in one frame
    # - more than its own plate is wide - so a fixed slack cannot reach from one
    # confirmed frame to the next and the chain breaks exactly where the subject
    # is closest and most readable.
    motion = float(cfg.get("rescue_motion_slack", 1.0))
    # "Wrong shape" is eligible too: a plate leaving the frame is clipped, and the
    # part still visible is the wrong shape for a plate through no fault of its
    # own. Rejections that mean "there is no carrier here" stay ineligible - no
    # neighbour turns a tree into a plate.
    eligible = ("too small", "not legible", "wrong shape")

    pool = [item for item in scan["skipped"]
            if any(item.get("skip_reason", "").startswith(w) for w in eligible)]
    taken = [False] * len(pool)
    frontier = list(scan["detections"])
    rescued = []

    while frontier:
        nxt = []
        for index, item in enumerate(pool):
            if taken[index]:
                continue
            region = item["region"]
            width = region[2] - region[0]
            height = region[3] - region[1]
            for other in frontier:
                if other["kind"] != item["kind"]:
                    continue
                if abs(other["timestamp"] - item["timestamp"]) > window:
                    continue
                gap = abs((other.get("frame") or 0) - (item.get("frame") or 0)) or 1
                if gap > max_gap and item["kind"] == "plate":
                    continue
                reach = slack + motion * gap
                grown = [region[0] - width * reach, region[1] - height * reach,
                         region[2] + width * reach, region[3] + height * reach]
                if not _overlaps(grown, other["region"]):
                    continue
                promoted = dict(item)
                promoted["rescued_from"] = promoted.pop("skip_reason")
                taken[index] = True
                rescued.append(promoted)
                nxt.append(promoted)
                break
        frontier = nxt

    if rescued:
        scan["detections"].extend(rescued)
        scan["detections"].sort(key=lambda d: (d["kind"], d["timestamp"]))
        keep = [item for index, item in enumerate(pool) if taken[index]]
        dropped = {(i["kind"], i["timestamp"], tuple(i["region"])) for i in keep}
        scan["skipped"] = [item for item in scan["skipped"]
                           if (item["kind"], item["timestamp"],
                               tuple(item["region"])) not in dropped]
        reasons = sorted({r["rescued_from"].split(" (")[0] for r in rescued})
        print(f"   + {len(rescued)} rescued as part of a confirmed subject "
              f"({', '.join(reasons)})")
    return len(rescued)


def bridge_gaps(scan, cfg):
    """Fill single-frame holes where the detector blinked.

    A plate visible across twenty frames is occasionally missed on one of them -
    motion blur, a shadow - and the blur flicks off for 1/24th of a second. The
    rescue pass cannot help: it promotes rejected candidates, and on these frames
    the detector returned nothing at all to promote. Measured over a 60s clip, 16
    frames sat unblurred between two blurred ones; 12 had the same subject either
    side, and 6 of those had no candidate whatsoever.

    Two detections of one subject a frame or two apart bracket where it was in
    between, so the gap is filled by interpolating between them - not by tracking,
    which guesses forward from one end and drifts.
    """
    if not cfg.get("bridge_gaps", True):
        return 0
    span = int(cfg.get("max_bridge_frames", 3))
    # A presumed zone is already a coarse band covering a whole vehicle, so
    # carrying it across a longer gap risks little - and the gaps are longer,
    # because they come from the vehicle detector losing a truck in its own dust
    # rather than from the plate detector blinking.
    presumed_span = int(cfg.get("max_bridge_frames_presumed", 12))
    slack = float(cfg.get("rescue_motion_slack", 1.0))
    detections = scan.get("detections") or []
    have = {}
    for det in detections:
        if det.get("frame") is not None:
            have.setdefault((det["kind"], det["frame"]), []).append(det["region"])

    added = []
    by_kind = {}
    for det in detections:
        if det.get("frame") is not None:
            by_kind.setdefault(det["kind"], []).append(det)
    for kind, items in by_kind.items():
        items.sort(key=lambda d: d["frame"])
        for index, first in enumerate(items):
            for second in items[index + 1:]:
                gap = second["frame"] - first["frame"]
                if gap < 2:
                    continue
                # Presumed zones and text-derived boxes are both fallbacks for a
                # vehicle the plate detector cannot see, and both come with the
                # same long dropouts in vehicle detection. Treating only zones as
                # bridgeable meant a text box at one end of a run cut the bridge
                # short and lost five frames that had been covered.
                def fallback(entry):
                    return bool(entry.get("presumed") or entry.get("from_text"))
                both_presumed = fallback(first) and fallback(second)
                if gap > (presumed_span if both_presumed else span) + 1:
                    break
                if not _overlaps(expand(first["region"], slack * gap),
                                 second["region"]):
                    continue
                for step in range(1, gap):
                    frame = first["frame"] + step
                    ratio = step / gap
                    region = [int(round(a + (b - a) * ratio))
                              for a, b in zip(first["region"], second["region"])]
                    if any(_overlaps(region, other)
                           for other in have.get((kind, frame), [])):
                        continue
                    entry = {
                        "presumed": True if both_presumed else None,
                        "kind": kind,
                        "timestamp": round(frame / max(scan.get("fps") or 1, 1), 3),
                        "frame": frame,
                        "score": min(first.get("score", 1.0),
                                     second.get("score", 1.0)),
                        "region": region,
                        "width_px": region[2] - region[0],
                        "height_px": region[3] - region[1],
                        "bridged": True,
                    }
                    if not entry["presumed"]:
                        entry.pop("presumed")
                    have.setdefault((kind, frame), []).append(region)
                    added.append(entry)
                break
    if added:
        detections.extend(added)
        detections.sort(key=lambda d: (d["kind"], d.get("frame") or 0))
        # Bridged frames were examined; the region is simply known to be there
        scan["analysed"] = sorted(set(scan.get("analysed") or [])
                                  | {a["frame"] for a in added})
        print(f"   + {len(added)} frame(s) bridged where the detector blinked")
    return len(added)


def group_events(scan, cfg):
    """Link detections of the same subject into tracks.

    Each track keeps its individual sample points, not just a bounding union. On a
    dashcam the subject crosses a large part of the frame in under a second, so a
    single union region blurred for the whole span sits mostly on empty road - the
    renderer interpolates between the points instead.
    """
    hold = float(cfg.get("hold_seconds", max(0.2, scan["sample_interval"] * 1.5)))
    # Strict overlap split one plate into many regions: the detector misses it
    # for a few frames, and a close car moves 2-3 plate widths per frame. Link
    # across short misses to where the track's own motion says it should be.
    slack = float(cfg.get("link_slack", 0.5))
    motion = float(cfg.get("link_motion_slack", 0.8))
    face_motion = float(cfg.get("link_face_motion_slack", motion))
    reach = max(hold, float(cfg.get("link_gap_seconds", 0.5)))
    ratio = float(cfg.get("link_size_ratio", 3.0))
    low_ratio = 1.0 / ratio
    floor = float(cfg.get("link_min_px", 20))
    first_jump = float(cfg.get("link_face_first_jump", 6.0))
    fps = float(scan.get("fps") or 30.0)
    frame_w = float(scan.get("width") or 10 ** 6)
    frame_h = float(scan.get("height") or 10 ** 6)
    ordered = sorted(scan["detections"], key=lambda d: (d["kind"], d["timestamp"]))
    # Real boxes first. A presumed zone stands in for a plate the frame did not
    # read, so one that falls on a plate already being followed is dropped
    # rather than started as a second region on the same car.
    real = [d for d in ordered if not d.get("presumed")]
    guessed = [d for d in ordered if d.get("presumed")]
    tracks = []

    def link(det, candidates):
        match, best = None, None
        dx1, dy1, dx2, dy2 = det["region"]
        for track in candidates:
            gap = det["timestamp"] - track["end"]
            if track["kind"] != det["kind"] or gap > reach:
                continue
            last = track["points"][-1]
            if last["t"] == det["timestamp"]:
                # A second box on the same plate in the same frame joins it
                if _overlaps(last["region"], det["region"]):
                    return track
                continue  # otherwise one region per track per frame
            lx1, ly1, lx2, ly2 = last["region"]
            width = max(1.0, lx2 - lx1)
            # A plate leaving the picture is clipped and shrinks fast
            low = 0.1 if dx1 <= 1 or dx2 >= frame_w - 1 or dy2 >= frame_h - 1 else low_ratio
            if not low <= (dx2 - dx1) / width <= ratio:
                continue
            px, py = _predicted_centre(track["points"], det["timestamp"], fps)
            error = math.hypot((dx1 + dx2) / 2 - px, (dy1 + dy2) / 2 - py)
            size = max(width, dx2 - dx1, floor)
            moves = face_motion if det["kind"] == "face" else motion
            allowed = size * (slack + moves * math.sqrt(max(1.0, gap * fps)))
            if det["kind"] == "face" and len(track["points"]) == 1:
                # A passer-by sweeps outward 3-7 face widths a frame, and with
                # one point there is no motion yet to predict from
                lcx, dcx = (lx1 + lx2) / 2, (dx1 + dx2) / 2
                if (dcx - lcx) * (lcx - frame_w / 2) >= 0:
                    allowed = max(allowed, size * first_jump * math.sqrt(max(1.0, gap * fps)))
            if error > allowed:
                continue
            if best is None or error / width < best:
                match, best = track, error / width
        return match

    def add(det, match):
        point = {"t": det["timestamp"], "frame": det.get("frame"),
                 "region": list(det["region"])}
        for flag in ("bridged", "presumed", "from_text", "completed"):
            if det.get(flag):
                point[flag] = True
        if match and match["points"][-1]["t"] == det["timestamp"]:
            last = match["points"][-1]
            last["region"] = _union(last["region"], det["region"])
            match["region"] = _union(match["region"], det["region"])
            return
        if match:
            match["end"] = det["timestamp"]
            match["count"] += 1
            match["points"].append(point)
            match["region"] = _union(match["region"], det["region"])
            match["max_score"] = max(match["max_score"], det["score"])
            if det.get("manual"):
                match["source"] = "manual"
            return
        track = {
            "kind": det["kind"], "start": det["timestamp"], "end": det["timestamp"],
            "region": list(det["region"]), "count": 1, "max_score": det["score"],
            "points": [point],
        }
        if det.get("manual"):
            track["source"] = "manual"
        tracks.append(track)

    for det in real:
        add(det, link(det, reversed(tracks)))
    followed = list(tracks)
    for det in guessed:
        t = det["timestamp"]
        if any(track["kind"] == det["kind"] and track["start"] - hold <= t <= track["end"] + hold
               and _overlaps(det["region"], _box_between(track["points"], t))
               for track in followed):
            continue
        add(det, link(det, [track for track in reversed(tracks) if track not in followed]))
    for track in tracks:
        track["blur_until"] = round(track["end"] + hold, 3)
        track["duration"] = round(track["blur_until"] - track["start"], 3)
    return sorted(tracks, key=lambda t: t["start"])


def _box_between(points, t):
    """A track's box at t, on a straight line between its neighbouring points."""
    times = [p["t"] for p in points]
    i = bisect.bisect_left(times, t)
    if i == 0:
        return points[0]["region"]
    if i == len(points):
        return points[-1]["region"]
    a, b = points[i - 1], points[i]
    k = (t - a["t"]) / max(1e-6, b["t"] - a["t"])
    return [x + (y - x) * k for x, y in zip(a["region"], b["region"])]


def expand(region, margin):
    width = region[2] - region[0]
    height = region[3] - region[1]
    return [region[0] - width * margin, region[1] - height * margin,
            region[2] + width * margin, region[3] + height * margin]


class RegionFollower:
    """Follows a region from frame to frame by matching it, at several sizes.

    `track_region` can only move a box, never resize it, and that is most of what
    goes wrong: a plate on an approaching vehicle grows - 52x13 to 88x79 over 39
    frames on one van - while the box stays the size it started, until the plate
    has outgrown it and slid out the side.

    Measured against the detector's own boxes on two scenes, one where the plate
    grows and one where it shrinks:

                              van (growing)   truck (receding)   both
        optical flow            0.48 / 74%      0.19 / 24%     0.33 / 49%
        this, at five scales    0.55 / 91%      0.52 / 65%     0.53 / 78%
        CSRT                    0.55 / 87%      0.08 / 13%     0.31 / 50%
        KCF                     0.55 / 98%      0.14 / 15%     0.34 / 57%
        MIL                     0.31 / 54%      0.07 / 11%     0.19 / 33%

    (mean IoU / share of frames held above 0.3, averaged over eight starting
    points each.) CSRT and KCF were worth measuring and worth rejecting: on the
    scene where the plate grows they match this, and on the one where it recedes
    they lose the plate almost at once, which is no better than what they would
    have replaced - and they need opencv-contrib, where this needs nothing.
    """

    def __init__(self, grey, region, cfg):
        self.cfg = cfg
        self.region = [float(v) for v in region]
        self.scales = [float(s) for s in
                       cfg.get("track_scales", [0.94, 0.97, 1.0, 1.03, 1.06])]
        self.pad = float(cfg.get("track_search_pad", 0.6))
        self.floor = float(cfg.get("track_min_score", 0.45))
        self.blend = float(cfg.get("track_template_blend", 0.3))
        self.template = self._crop(grey, self.region)

    @staticmethod
    def _crop(grey, region):
        x1, y1, x2, y2 = (int(v) for v in region)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(grey.shape[1], x2), min(grey.shape[0], y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        return grey[y1:y2, x1:x2]

    def step(self, grey):
        """Where the region has moved to, or None when it can no longer be found."""
        if self.template is None or self.template.size == 0:
            return None
        width = self.region[2] - self.region[0]
        height = self.region[3] - self.region[1]
        reach = max(24.0, width * self.pad)
        x1 = int(max(0, self.region[0] - reach))
        y1 = int(max(0, self.region[1] - reach))
        x2 = int(min(grey.shape[1], self.region[2] + reach))
        y2 = int(min(grey.shape[0], self.region[3] + reach))
        window = grey[y1:y2, x1:x2]
        if window.size == 0:
            return None

        best = None
        for scale in self.scales:
            tw, th = int(width * scale), int(height * scale)
            if tw < 8 or th < 6 or tw > window.shape[1] or th > window.shape[0]:
                continue
            sized = cv2.resize(self.template, (tw, th))
            found = cv2.matchTemplate(window, sized, cv2.TM_CCOEFF_NORMED)
            _, score, _, where = cv2.minMaxLoc(found)
            if best is None or score > best[0]:
                best = (score, [float(x1 + where[0]), float(y1 + where[1]),
                                float(x1 + where[0] + tw), float(y1 + where[1] + th)])
        # Stopping beats guessing: a region that cannot be found is better left
        # behind than dragged onto whatever happened to score highest
        if best is None or best[0] < self.floor:
            return None

        self.region = best[1]
        # Follow slow changes in appearance - dust, angle, light - without letting
        # the template wander off the subject one frame at a time
        fresh = self._crop(grey, self.region)
        if fresh is not None and fresh.shape == self.template.shape:
            self.template = cv2.addWeighted(self.template, 1.0 - self.blend,
                                            fresh, self.blend, 0)
        elif fresh is not None:
            self.template = fresh
        return list(self.region)


def track_region(prev_gray, gray, region):
    """Carry a region from one frame to the next with optical flow.

    Detection runs a few times a second, but a car crosses a large part of the
    frame in that time, so a region held still between detections trails behind
    the thing it is meant to hide. Tracking the pixels inside it keeps the blur
    on the subject; returns None when the region can no longer be followed.
    """
    x1, y1, x2, y2 = (int(v) for v in region)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(prev_gray.shape[1], x2), min(prev_gray.shape[0], y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None

    patch = prev_gray[y1:y2, x1:x2]
    points = cv2.goodFeaturesToTrack(patch, maxCorners=40, qualityLevel=0.01,
                                     minDistance=3, blockSize=5)
    if points is None or len(points) < 4:
        return None
    points = points.reshape(-1, 2) + [x1, y1]

    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, points.astype("float32"), None, **lk)
    if moved is None:
        return None
    good = status.reshape(-1) == 1
    if good.sum() < 4:
        return None

    shift = np.median(moved[good] - points[good], axis=0)
    return [region[0] + shift[0], region[1] + shift[1],
            region[2] + shift[0], region[3] + shift[1]]


def drop_unsupported(events, scan, cfg):
    """Optionally drop one-off detections with nothing nearby to back them up.

    A plate or face normally appears over several samples as the vehicle or person
    moves through the frame. A detection that shows up once, with nothing similar
    near it in space or time, is more often detector noise - on real footage this
    caught windscreen glare read as a face and a dark grille patch read as a plate.

    Off by default, deliberately. A stray blur costs a little picture quality; a
    dropped real face costs the anonymity this tool exists to provide, and among
    the detections this rule removed were faces never confirmed to be false.
    """
    if not cfg.get("require_support", False) or len(events) < 2:
        return events, []
    window = float(cfg.get("support_window_seconds", 1.5))
    dx = float(cfg.get("support_max_dx", 600))
    dy = float(cfg.get("support_max_dy", 250))

    def centre(event):
        region = event["region"]
        return (region[0] + region[2]) / 2.0, (region[1] + region[3]) / 2.0

    kept, dropped = [], []
    for event in events:
        cx, cy = centre(event)
        supported = False
        for other in events:
            if other is event or other["kind"] != event["kind"]:
                continue
            if abs(other["start"] - event["start"]) > window:
                continue
            ox, oy = centre(other)
            if abs(ox - cx) <= dx and abs(oy - cy) <= dy:
                supported = True
                break
        if supported:
            kept.append(event)
        else:
            dropped.append({
                "kind": event["kind"], "timestamp": event["start"],
                "score": event["max_score"], "region": event["region"],
                "width_px": int(event["region"][2] - event["region"][0]),
                "height_px": int(event["region"][3] - event["region"][1]),
                "skip_reason": "no nearby support",
            })
    if dropped:
        print(f"   {len(dropped)} one-off detection(s) dropped for lack of support")
    return kept, dropped


def scan_from_report(path):
    """Rebuild a previous scan from its report, so review costs no re-detection.

    Scanning a minute of 4K takes ten minutes; reviewing the contact sheet and
    deciding what was wrong takes seconds. Those should not be coupled.
    """
    with open(path) as handle:
        report = json.load(handle)
    meta = report.get("scan")
    if not meta:
        raise ValueError("Report has no scan metadata - rerun the detection once "
                         "to produce a report that can be reused")
    detections = []
    for event in report.get("events", []):
        for point in event.get("points", []):
            detections.append({"kind": event["kind"], "timestamp": point["t"],
                               "frame": point.get("frame"),
                               "score": event.get("max_score", 1.0),
                               "region": point["region"],
                               "manual": event.get("source") == "manual",
                               **{flag: True for flag in
                                  ("bridged", "presumed", "from_text", "completed")
                                  if point.get(flag)}})
    scan = dict(meta)
    scan["detections"] = detections
    scan["skipped"] = report.get("skipped", [])
    scan["analysed"] = _from_ranges(report.get("analysed") or [])
    return report, scan


def _as_ranges(frames):
    """[1,2,3,7,8] -> [[1,3],[7,8]], so a report does not carry 1442 integers."""
    out = []
    for index in sorted(frames):
        if out and index == out[-1][1] + 1:
            out[-1][1] = index
        else:
            out.append([index, index])
    return out


def _from_ranges(ranges):
    frames = []
    for pair in ranges:
        if not pair:
            continue
        first = pair[0]
        last = pair[1] if len(pair) > 1 else pair[0]
        frames.extend(range(int(first), int(last) + 1))
    return frames


def apply_exclusions(events, scan, excluded):
    """Drop detections the reviewer marked as wrong, by contact-sheet index."""
    if not excluded:
        return events, []
    kept, dropped = [], []
    for index, event in enumerate(events):
        if index in excluded:
            dropped.append({
                "kind": event["kind"], "timestamp": event["start"],
                "score": event["max_score"], "region": event["region"],
                "width_px": int(event["region"][2] - event["region"][0]),
                "height_px": int(event["region"][3] - event["region"][1]),
                "skip_reason": "excluded by reviewer",
            })
            continue
        kept.append(event)
    if dropped:
        print(f"   ✂️  {len(dropped)} detection(s) excluded by hand: "
              + ", ".join(str(i) for i in sorted(excluded)))
    # the renderer seeds from raw detections, so drop those too
    removed = [d["region"] for d in dropped]
    scan["detections"] = [
        det for det in scan["detections"]
        if not any(_contained_fraction(det["region"], region) > 0.5
                   and abs(det["timestamp"] - drop["timestamp"]) < 0.01
                   for region, drop in zip(removed, dropped))]
    return kept, dropped


def blur_planes(planes, region, cfg, size):
    """Blur one region across the three planes of a yuv420p frame.

    Chroma is stored at half resolution in each direction, so the same box
    covers half as many samples there; dividing the coordinates is all it takes.
    """
    width, height = size
    y_plane, u_plane, v_plane = planes
    x1, y1, x2, y2 = (int(v) for v in region)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    pixelate = cfg.get("pixelate", True)
    blocks = max(2, int(cfg.get("pixel_blocks", 8)))
    kernel = max(3, int(cfg.get("blur_kernel", 51)) | 1)
    for plane, step in ((y_plane, 1), (u_plane, 2), (v_plane, 2)):
        px1, py1 = x1 // step, y1 // step
        px2, py2 = max(px1 + 1, x2 // step), max(py1 + 1, y2 // step)
        patch = plane[py1:py2, px1:px2]
        if patch.size == 0:
            continue
        if pixelate:
            small = cv2.resize(patch, (min(blocks, patch.shape[1]),
                                       min(blocks, patch.shape[0])),
                               interpolation=cv2.INTER_AREA)
            plane[py1:py2, px1:px2] = cv2.resize(
                small, (patch.shape[1], patch.shape[0]),
                interpolation=cv2.INTER_NEAREST)
        else:
            size_k = max(3, (kernel // step) | 1)
            plane[py1:py2, px1:px2] = cv2.GaussianBlur(patch, (size_k, size_k), 0)


def blur_region(frame, region, cfg):
    x1, y1, x2, y2 = region
    if x2 <= x1 or y2 <= y1:
        return
    patch = frame[y1:y2, x1:x2]
    if cfg.get("_debug_boxes"):
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        return
    if cfg.get("pixelate", True):
        blocks = max(2, int(cfg.get("pixel_blocks", 8)))
        small = cv2.resize(patch, (blocks, blocks), interpolation=cv2.INTER_AREA)
        frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1),
                                         interpolation=cv2.INTER_NEAREST)
    else:
        kernel = max(3, int(cfg.get("blur_kernel", 51)) | 1)
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(patch, (kernel, kernel), 0)


def _expiry(seeded, analysed, fps, max_track_seconds):
    """The first frame this region must no longer be drawn on.

    Whichever comes first: the next frame the detectors examined without
    re-seeding it, or the tracking limit.
    """
    limit = seeded + max(0, int(round(max_track_seconds * fps))) + 1
    if analysed:
        position = bisect.bisect_right(analysed, seeded)
        if position < len(analysed):
            limit = min(limit, analysed[position])
    return limit


def render(video_path, output_path, scan, events, cfg, frame_range=None,
           audio_from=None, audio_offset=0.0):
    """Re-encode the video with every recorded region blurred.

    `frame_range` limits the work to [first, last) for patching one span of an
    existing render; `audio_from` takes the sound from that file instead, so a
    patched segment carries exactly the audio the file it is going back into has.
    """
    width, height, fps = scan["width"], scan["height"], scan["fps"]
    export = cfg.get("_export", {})
    codec = export.get("video_codec", "hevc_nvenc")

    if width % 2 or height % 2:
        raise RuntimeError(f"{width}x{height} has an odd dimension; yuv420p needs "
                           "both even")

    first_frame, last_frame = (frame_range or (0, None))

    # Decoding to yuv420p and blurring the planes keeps the colour untouched from
    # end to end. Going through BGR, as this used to, costs 2.1dB before the
    # encoder has seen anything - measured on six seconds of this footage, 40.0dB
    # encoded straight from yuv against 37.9dB through the same encoder via
    # bgr24 - because every frame is upsampled to 4:4:4, rounded into 8-bit RGB
    # and downsampled again. Nothing in here needs RGB: detection ran in its own
    # pass, blurring is per-plane, and the tracker wants grey, which is the Y
    # plane already.
    decode = ["ffmpeg", "-v", "error"]
    if first_frame:
        decode += ["-ss", f"{int(first_frame) / fps:.6f}"]
    decode += ["-i", str(video_path), "-f", "rawvideo", "-pix_fmt", "yuv420p",
               "-an", "-"]
    reader = subprocess.Popen(decode, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL,
                              bufsize=width * height * 3)

    audio_source = str(audio_from or video_path)
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}",
           "-r", str(fps), "-i", "-"]
    if audio_offset:
        cmd += ["-ss", f"{audio_offset:.3f}"]
    cmd += [
        "-i", audio_source,
        "-map", "0:v:0", "-map", "1:a:0?",
    ]
    # Chapters and the file's own metadata live in the container, and the video
    # here arrives down a pipe that carries neither. ffmpeg would take them from
    # the audio input by default, but only by accident of it being the first
    # input that has any - and a segment must not inherit whole-file chapter
    # times, which would place marks outside the piece being written.
    if frame_range is None:
        cmd += ["-map_chapters", "1", "-map_metadata", "1"]
    else:
        cmd += ["-map_chapters", "-1"]
    cmd += ["-c:v", codec, "-preset", str(export.get("preset", "p4"))]
    # Without -rc, nvenc ignores -cq entirely: cq 18 and cq 23 came out 0.1%
    # apart, so the quality in the config was decorative. constqp with -qp is
    # the setting that answers.
    rate = str(export.get("rc", "constqp"))
    cmd += ["-rc", rate]
    if rate == "constqp":
        cmd += ["-qp", str(export.get("qp", export.get("cq", 20)))]
    else:
        cmd += ["-cq", str(export.get("cq", 23)), "-b:v", "0"]
    cmd += [
        "-pix_fmt", export.get("pixel_format", "p010le"),
        "-c:a", "copy", "-shortest", str(output_path),
    ]
    print(f"🎨 Rendering blurred copy with {codec} -> {output_path}")
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Detections indexed by the frame they were sampled on, so each one re-seeds
    # its region exactly where the detector saw it
    seeds = {}
    for det in scan["detections"]:
        number = det.get("frame")
        if number is None:
            number = int(round(det["timestamp"] * fps))
        seeds.setdefault(int(number), []).append(det)

    # Padding around each box, as a fraction of its size on every side. Covers
    # detection jitter without spilling far onto the car around the plate.
    margin = float(cfg.get("region_margin", 0.05))
    # A box drawn by hand has no jitter to cover - somebody looked at the plate
    # and said where it was - so padding it only makes the blur bigger than what
    # they asked for. On a 120x44 box the 5% margin painted 132x49, 1.23x the
    # area, which is visible and was never wanted.
    hand_margin = float(cfg.get("manual_region_margin", 0.0))
    # Only bridge the gap to the next detection. Tracking for longer lets a
    # region drift off its subject onto whatever texture the flow latches on to,
    # which is how outlines end up floating in trees and on the road.
    # How long a region may free-run on the tracker after its last detection.
    #
    # Tracking exists only to bridge the gap between sampled frames, so when
    # detection runs on every frame there is no gap and nothing to bridge - and
    # tracking then only adds error. Measured on a car passing close: it crosses
    # ~230px per frame, well past what the optical flow window can follow, so the
    # median shift is noise. On one frame it moved a region 86px to the *right*
    # while the car went left, dropping it on a wheel arch, where it survived
    # alongside the correct box and blurred both.
    #
    # The real limit is the next frame the detectors looked at: if they examined
    # it and did not find this subject, the subject is gone, and carrying the
    # region past that point is guesswork. `analysed` makes that exact even when
    # the spacing is uneven - after --recheck, part of the clip is dense and the
    # rest is not, and one global window cannot suit both.
    analysed = sorted(scan.get("analysed") or [])
    if scan["sample_interval"] * fps <= 1.5:
        default_track = 0.0
    else:
        default_track = scan["sample_interval"] * 1.5
    max_track_seconds = float(cfg.get("max_track_seconds", default_track))

    frame_index = int(first_frame)
    blurred_frames = 0
    active = []          # regions currently being followed
    prev_gray = None
    start = time.time()

    frame_bytes = width * height * 3 // 2
    luma = width * height
    chroma = luma // 4

    try:
        while True:
            if last_frame is not None and frame_index >= last_frame:
                break
            raw = reader.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            # One writable buffer, three views onto it: no copying between the
            # planes and the frame that goes back out
            buffer = np.frombuffer(raw, np.uint8).copy()
            y_plane = buffer[:luma].reshape(height, width)
            u_plane = buffer[luma:luma + chroma].reshape(height // 2, width // 2)
            v_plane = buffer[luma + chroma:].reshape(height // 2, width // 2)
            gray = y_plane

            # Carry existing regions forward onto this frame
            if prev_gray is not None and active:
                carried = []
                for item in active:
                    if frame_index >= item["expires"]:
                        continue
                    moved = track_region(prev_gray, gray, item["region"])
                    if moved is None:
                        continue
                    item["region"] = moved
                    carried.append(item)
                active = carried

            # A fresh detection replaces whatever was being *tracked* for it. The
            # comparison is deliberately generous: a region that has drifted off
            # its subject no longer overlaps the box that replaces it, so a strict
            # test left the drifted copy alive next to the new one and blurred
            # both. Matching on grown boxes absorbs the stale one instead.
            #
            # Only older regions are eligible. Detections from this same frame are
            # all current, and evicting one with another cost real coverage: a
            # frame carrying both a plate and a smaller box inside it ended up
            # blurring only the smaller, leaving half the plate readable.
            for det in seeds.get(frame_index, []):
                fresh = expand(det["region"], 0.5)
                active = [item for item in active
                          if item["seeded"] == frame_index
                          or not (item["kind"] == det["kind"]
                                  and _overlaps(expand(item["region"], 0.5), fresh))]
                active.append({"kind": det["kind"], "region": list(det["region"]),
                               "seeded": frame_index,
                               "manual": bool(det.get("manual")),
                               "expires": _expiry(frame_index, analysed, fps,
                                                  max_track_seconds)})

            for item in active:
                pad = hand_margin if item.get("manual") else margin
                region = clamp(expand(item["region"], pad), width, height)
                blur_planes((y_plane, u_plane, v_plane), region, cfg,
                            (width, height))
            if active:
                blurred_frames += 1

            # The tracker compares this frame with the next, so the Y plane has
            # to survive the blur that was just painted into it
            prev_gray = y_plane.copy() if active else y_plane
            process.stdin.write(buffer.tobytes())
            frame_index += 1
            if frame_index % 500 == 0 and scan["frame_count"]:
                print(f"   {frame_index}/{scan['frame_count']} frames "
                      f"({frame_index/scan['frame_count']:.0%})")
    finally:
        try:
            reader.stdout.close()
        except Exception:
            pass
        reader.wait()
        try:
            process.stdin.close()
        except Exception:
            pass
        process.wait()

    if process.returncode != 0:
        print(process.stderr.read().decode("utf-8", "ignore")[-2000:])
        raise RuntimeError("ffmpeg failed while writing the blurred copy")

    print(f"   ✓ Wrote {frame_index - int(first_frame)} frames in {time.time()-start:.0f}s "
          f"({blurred_frames} carried a blur)")
    return blurred_frames


def _letterbox(image, width, height):
    """Fit an image into a tile without stretching it.

    Squashing a tall face crop into a wide tile made real faces unrecognisable on
    the sheet, which is the one place they have to be recognisable. Returns the
    tile and the mapping needed to draw on it: (tile, scale, dx, dy).
    """
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)),
                                 max(1, int(image.shape[0] * scale))),
                         interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((height, width, 3), np.uint8)
    dx = (width - resized.shape[1]) // 2
    dy = (height - resized.shape[0]) // 2
    canvas[dy:dy + resized.shape[0], dx:dx + resized.shape[1]] = resized
    return canvas, scale, dx, dy


def write_contact_sheet(video_path, scan, events, destination, cfg):
    """One image showing every detection, so all of them can be judged at a glance.

    Sampling a handful of crops hides the failures that matter: a white roadside
    structure read as a plate, and a whole SUV returned as one box, both survived
    a five-crop spot check and were obvious the moment every detection was laid
    out together. Green marks what will be blurred, red what was left alone.
    """
    tile_w = int(cfg.get("contact_tile_width", 300))
    tile_h = int(cfg.get("contact_tile_height", 260))
    columns = int(cfg.get("contact_sheet_columns", 4))
    max_tiles = int(cfg.get("contact_sheet_max_tiles", 60))

    entries = []
    for event in events:
        first = event["points"][0]
        entries.append({"t": event["start"], "frame": first.get("frame"),
                        "region": first["region"], "kept": True,
                        "label": "{} {:.2f}".format(event["kind"], event["max_score"]),
                        "note": ""})
    for item in scan.get("skipped", []):
        entries.append({"t": item["timestamp"], "frame": item.get("frame"),
                        "region": item["region"], "kept": False,
                        "label": "{} {:.2f}".format(item["kind"], item["score"]),
                        "note": item.get("skip_reason", "")})
    if not entries:
        print("   nothing detected - no contact sheet written")
        return None

    entries.sort(key=lambda e: (not e["kept"], e["t"]))
    truncated = max(0, len(entries) - max_tiles)
    entries = entries[:max_tiles]

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return None
    fps = scan["fps"]
    tiles = []
    for index, entry in enumerate(entries):
        # Seek by the recorded frame index, never by timestamp. int(42.083 * 24)
        # is 1009, but the detector looked at frame 1010, and one frame of dashcam
        # motion is enough to put a different thing under the box - which made
        # this sheet, the tool used to judge the detector, report real faces as
        # blank sky and get them thrown out.
        number = entry.get("frame")
        if number is None:
            number = int(round(entry["t"] * fps))
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(number))
        ok, frame = capture.read()
        if not ok:
            continue
        x1, y1, x2, y2 = (int(v) for v in entry["region"])
        pad = max(8, int(max(x2 - x1, y2 - y1) * 0.6))
        crop = frame[max(0, y1 - pad):min(frame.shape[0], y2 + pad),
                     max(0, x1 - pad):min(frame.shape[1], x2 + pad)]
        if crop.size == 0:
            continue
        tile, scale, dx, dy = _letterbox(crop, tile_w, tile_h)
        # Outline the detection itself, so a tile shows both what was found and
        # enough around it to tell whether the box is on the right thing
        ox = int((x1 - max(0, x1 - pad)) * scale) + dx
        oy = int((y1 - max(0, y1 - pad)) * scale) + dy
        cv2.rectangle(tile, (ox, oy),
                      (ox + int((x2 - x1) * scale), oy + int((y2 - y1) * scale)),
                      (0, 220, 220), 1)
        colour = (0, 200, 0) if entry["kept"] else (0, 0, 220)
        header = "{} {} {}s {}px".format(index, entry["label"],
                                         round(entry["t"], 1), x2 - x1)
        cv2.rectangle(tile, (0, 0), (tile_w, 18), (0, 0, 0), -1)
        cv2.putText(tile, header[:44], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1)
        if entry["note"]:
            cv2.rectangle(tile, (0, tile_h - 16), (tile_w, tile_h), (0, 0, 0), -1)
            cv2.putText(tile, entry["note"][:44], (3, tile_h - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
        tiles.append(cv2.copyMakeBorder(tile, 3, 3, 3, 3, cv2.BORDER_CONSTANT,
                                        value=colour))
    capture.release()
    if not tiles:
        return None

    blank = np.zeros_like(tiles[0])
    while len(tiles) % columns:
        tiles.append(blank)
    rows = [cv2.hconcat(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    sheet = cv2.vconcat(rows)

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), sheet)
    kept = sum(1 for e in entries if e["kept"])
    print("🖼  Contact sheet: {} ({} blurred, {} left alone{})".format(
        destination, kept, len(entries) - kept,
        ", {} more not shown".format(truncated) if truncated else ""))
    return destination


def _timestamp(seconds):
    return f"{int(seconds)//60}:{seconds%60:05.2f}"


def print_report(events, scan):
    if not events:
        print("\n✅ Nothing detected - no faces or plates found, nothing blurred")
        return
    faces = [e for e in events if e["kind"] == "face"]
    plates = [e for e in events if e["kind"] == "plate"]
    print(f"\n🕵️  Blur applied in {len(events)} place(s): "
          f"{len(faces)} face region(s), {len(plates)} plate region(s)")
    header = f"{'kind':<7} {'start':>9} {'end':>9} {'dur':>7}  {'region x1,y1,x2,y2':<26} conf"
    print(header)
    print("-" * len(header))
    for event in events:
        x1, y1, x2, y2 = (int(v) for v in event["region"])
        box = f"{x1},{y1},{x2},{y2}"
        print(f"{event['kind']:<7} {_timestamp(event['start']):>9} "
              f"{_timestamp(event['blur_until']):>9} {event['duration']:>6.1f}s  "
              f"{box:<26} {event['max_score']:.2f}")
    print("-" * len(header))
    # Union, not sum: several subjects are usually on screen at once, and adding
    # their durations reported "4.0s of 3s"
    spans = sorted((e["start"], e["blur_until"]) for e in events)
    covered = 0.0
    open_start = open_end = None
    for start, end in spans:
        if open_end is None or start > open_end:
            if open_end is not None:
                covered += open_end - open_start
            open_start, open_end = start, end
        else:
            open_end = max(open_end, end)
    if open_end is not None:
        covered += open_end - open_start
    total = scan["frame_count"] / max(scan["fps"], 1)
    covered = min(covered, total)      # a hold running past the last frame is not extra footage
    print(f"blurred time: {covered:.1f}s of {total:.0f}s ({covered/max(total,1):.1%}), "
          f"{len(events)} subject(s)")


def main():
    # Windows picks cp1252 when stdout is a pipe or a file, and the progress lines
    # carry emoji, so redirecting the output killed the run before it started.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Blur faces and licence plates, and report where the blur landed")
    parser.add_argument("--video", required=True, help="Source video")
    parser.add_argument("--output", default=None,
                        help="Blurred copy (default: <output folder>/<name>_blurred.mp4)")
    parser.add_argument("--report", default=None,
                        help="Report JSON (default: <output folder>/blur_report_<name>.json)")
    parser.add_argument("--config", default="project_config.json", help="Project config JSON")
    parser.add_argument("--dry-run", action="store_true",
                        help="Detect and report only - do not render a video")
    parser.add_argument("--no-faces", dest="faces", action="store_false", default=True,
                        help="Skip face blurring")
    parser.add_argument("--no-plates", dest="plates", action="store_false", default=True,
                        help="Skip licence plate blurring")
    parser.add_argument("--sample-interval", type=float, default=None,
                        help="Seconds between detection frames, 0 for every frame")
    parser.add_argument("--every-frame", action="store_true",
                        help="Detect on every frame - no sampling gap, ~5x slower")
    parser.add_argument("--patch-into", default=None, metavar="BLURRED",
                        help="Rebuild only the --recheck spans and splice them "
                             "into this existing blurred video, copying the rest")
    parser.add_argument("--patch-spans", default=None, metavar="SPANS",
                        help="With --patch-into, rebuild these spans from the "
                             "report exactly as it stands, without re-analysing "
                             "them - this is how hand-edited regions are kept")
    parser.add_argument("--recheck", default=None, metavar="SPANS",
                        help="Re-examine every frame in these spans with relaxed "
                             "thresholds, e.g. 0:34-0:35.5,41.2-42. Pair with "
                             "--from-report to skip re-scanning the rest")
    parser.add_argument("--blur", choices=["pixelate", "gaussian"], default=None,
                        help="Blur style (default pixelate)")
    parser.add_argument("--debug-boxes", action="store_true",
                        help="Draw outlines instead of blurring, to check the geometry")
    parser.add_argument("--contact-sheet", nargs="?", const=True, default=None,
                        metavar="PATH",
                        help="Write one image showing every detection for review "
                             "(green = blurred, red = left alone)")
    parser.add_argument("--from-report", default=None, metavar="PATH",
                        help="Reuse detections from a previous report instead of "
                             "scanning again")
    parser.add_argument("--exclude", default=None, metavar="LIST",
                        help="Comma-separated contact-sheet indices to drop, for "
                             "false positives spotted during review")
    parser.add_argument("--markers", default=None, metavar="CSV",
                        help="DaVinci Resolve marker export: scan only around the "
                             "markers (yellow = plate, purple = face), skipping the rest")
    parser.add_argument("--timeline-start", default="01:00:00:00", metavar="TC",
                        help="Start timecode of the Resolve timeline the markers "
                             "came from (default 01:00:00:00)")
    parser.add_argument("--fast", action="store_true",
                        help="Trade recall for speed: no crop passes, coarser tiling, "
                             "sparser sampling (~4x quicker, misses distant plates)")
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        print(f"❌ Video not found: {video_path}")
        sys.exit(1)

    project = load_config(args.config)
    cfg = dict(project.get("privacy", {}))
    cfg["_export"] = project.get("export", {})
    cfg["blur_faces"] = args.faces
    cfg["blur_plates"] = args.plates
    if args.sample_interval is not None:
        cfg["sample_interval"] = args.sample_interval
    if args.every_frame:
        cfg["sample_interval"] = 0
    if args.blur:
        cfg["pixelate"] = (args.blur == "pixelate")
    cfg["_debug_boxes"] = args.debug_boxes
    if args.fast:
        cfg.update({"face_crop_pass": False, "plate_crop_pass": False,
                    "plate_tile_cols": 3, "plate_tile_rows": 2,
                    "plate_tile_overlap": 0.2, "sample_interval": 0.5})
        print("⚡ Fast mode: crop passes off, coarser tiles, 0.5s sampling")
    cfg.setdefault("sample_interval", 0.5)

    root = output_paths.output_root(video_path, project, create=True)
    output_file = Path(args.output) if args.output else root / f"{video_path.stem}_blurred.mp4"
    report_file = Path(args.report) if args.report else root / f"blur_report_{video_path.stem}.json"

    previous = None
    spans = parse_timespans(args.recheck) if args.recheck else None
    # Spans to rebuild but *not* re-examine. Re-analysing a span throws away
    # anything a person put there by hand, so editing regions and patching them
    # back in needs a way to say "rebuild these, do not look again".
    keep_spans = parse_timespans(args.patch_spans) if args.patch_spans else None
    if args.markers and args.from_report:
        raise SystemExit("--markers starts a new scan; it cannot be combined with "
                         "--from-report")
    if args.from_report:
        previous, scan = scan_from_report(args.from_report)
        print(f"♻️  Reusing detections from {args.from_report} "
              f"({len(scan['detections'])} detections, no re-scan)")
    elif args.markers:
        capture = cv2.VideoCapture(str(video_path))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        capture.release()
        markers = parse_resolve_markers(args.markers, fps, args.timeline_start)
        if not cfg["blur_faces"]:
            markers = [m for m in markers if m["kind"] != "face"]
        if not cfg["blur_plates"]:
            markers = [m for m in markers if m["kind"] != "plate"]
        if cfg.get("marker_mode", "follow") == "follow":
            scan = follow_markers(video_path, cfg, markers)
        else:
            scan = scan_markers(video_path, cfg, markers)
    else:
        scan = detect_regions(video_path, cfg)
    if "events" in scan:
        events, unsupported = scan["events"], []   # one region per marker, as followed
    else:
        if spans:
            recheck_spans(video_path, cfg, spans, scan)
        if not args.from_report or spans:
            # Rescue reads the whole scan, so it has to run after a recheck has put
            # its frames in - otherwise a newly found plate cannot pull in the
            # frames either side of it
            rescue_confirmed(scan, cfg)
        bridge_gaps(scan, cfg)

        events = group_events(scan, cfg)
        events, unsupported = drop_unsupported(events, scan, cfg)
    scan["skipped"].extend(unsupported)

    excluded = set()
    if args.exclude:
        excluded = {int(part) for part in args.exclude.replace(" ", "").split(",")
                    if part.isdigit()}
    events, hand_dropped = apply_exclusions(events, scan, excluded)
    scan["skipped"].extend(hand_dropped)

    print_report(events, scan)

    sheet_path = None
    if args.contact_sheet:
        sheet_path = (root / f"blur_contact_{video_path.stem}.png"
                      if args.contact_sheet is True else Path(args.contact_sheet))
        sheet_path = write_contact_sheet(video_path, scan, events, sheet_path, cfg)

    report = {
        "video": str(video_path),
        "output": None if args.dry_run else str(output_file),
        "faces_enabled": cfg["blur_faces"],
        "plates_enabled": cfg["blur_plates"],
        "sample_interval": cfg["sample_interval"],
        "detector": {
            "faces": scan.get("face_detector", "off"),
            "plates": "tiled " + plate_model_path(cfg).name if cfg["blur_plates"] else "off",
        },
        "events": events,
        "scan": {k: scan[k] for k in
                 ("width", "height", "fps", "frame_count", "sample_interval")
                 if k in scan},
        "analysed": _as_ranges(scan.get("analysed") or []),
        "contact_sheet": str(sheet_path) if sheet_path else None,
        **({"markers": scan["markers"]} if scan.get("markers") is not None else {}),
        "skipped": scan["skipped"],
        "summary": {
            "face_regions": sum(1 for e in events if e["kind"] == "face"),
            "plate_regions": sum(1 for e in events if e["kind"] == "plate"),
            "blurred_seconds": round(sum(e["duration"] for e in events), 2),
            "skipped_too_small": sum(1 for s in scan["skipped"]
                                     if "too small" in s.get("skip_reason", "")),
            "skipped_not_legible": sum(1 for s in scan["skipped"]
                                       if "not legible" in s.get("skip_reason", "")),
        },
    }

    if not args.dry_run and events and args.patch_into:
        targets = (spans or []) + (keep_spans or [])
        if not targets:
            raise SystemExit('--patch-into needs --recheck or --patch-spans to '
                             'say which spans to rebuild')
        patch_into(args.patch_into, video_path, scan, events, cfg, targets,
                   output_file)
    elif not args.dry_run and events:
        report["summary"]["blurred_frames"] = render(
            video_path, output_file, scan, events, cfg)
    elif not args.dry_run:
        print("\nNothing to blur - no copy written")

    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n📄 Report: {report_file}")


if __name__ == "__main__":
    main()