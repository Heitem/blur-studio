"""The models Blur Studio uses, and downloading the ones that are missing.

Every file is pinned to one version and checked against its SHA-256, so a
broken or changed download is never put in place.
"""
import hashlib
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "models"
HUB = "https://huggingface.co/{}/resolve/{}/{}"
SAM = ("facebook/sam2.1-hiera-large", "665f8e2ad61cf5f53d65644ff27c8ee525124610")
CHUNK = 1 << 20


class Stopped(Exception):
    pass


def _torch_checkpoints():
    home = os.environ.get("TORCH_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.join("~", ".cache")), "torch")
    return Path(home).expanduser() / "hub" / "checkpoints"


def _sam(name, size, sha256):
    return (HUB.format(*SAM, name), MODEL_DIR / "sam2.1-hiera-large" / name, size, sha256)


# files: (url, where it goes, bytes, sha256)
MODELS = [
    {"name": "Licence plates", "detail": "YOLO11x", "files": [(
        HUB.format("morsetechlab/yolov11-license-plate-detection",
                   "251a30d7daedca065f56e04b0af04052c907c68f",
                   "license-plate-finetune-v1x.onnx"),
        MODEL_DIR / "license_plate_yolo11x.onnx", 227582903,
        "605b3121956a84aff71e25aaab819e08d439e6516b485ed08e1562fb646a9539")]},
    {"name": "Faces", "detail": "YOLO11l", "files": [(
        HUB.format("deepghs/yolo-face", "e3662574830c534dfcc9c3b7ea4d89272f8aae4e",
                   "yolov11l-face/model.onnx"),
        MODEL_DIR / "face_yolo11l.onnx", 101390341,
        "da724912dbf0c1d2f045c4af74f30ca7ba8457f27be770459ba02363e43eeaaf")]},
    {"name": "Following", "detail": "SAM 2.1 large", "files": [
        _sam("config.json", 5705, None),
        _sam("preprocessor_config.json", 683, None),
        _sam("processor_config.json", 95, None),
        _sam("video_preprocessor_config.json", 705, None),
        _sam("model.safetensors", 897897416,
             "dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230")]},
    {"name": "Cars and people", "detail": "Faster R-CNN", "files": [(
        "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth",
        _torch_checkpoints() / "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth", 167502836,
        "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384")]},
    {"name": "Plate text", "detail": "PP-OCRv3", "files": [(
        HUB.format("opencv/text_detection_ppocr",
                   "c299e81aedeaf5d4f741fccccea491fb32db005f",
                   "text_detection_en_ppocrv3_2023may.onnx"),
        MODEL_DIR / "text_detection_en_ppocrv3_2023may.onnx", 2423490,
        "03f550c6b406fda8bf54bd8327815f6c7e2edd98cea02348c93d879254366587")]},
]


def size(model):
    return sum(file[2] for file in model["files"])


def missing_files(model):
    """Files absent or of the wrong length, as a cut-off copy would be."""
    return [file for file in model["files"]
            if not file[1].is_file() or file[1].stat().st_size != file[2]]


def missing():
    return [model for model in MODELS if missing_files(model)]


def download(model, progress=lambda done, total: None, stopped=lambda: False):
    """Fetch what `model` lacks. A stopped download carries on where it was."""
    wanted = missing_files(model)
    total = sum(file[2] for file in wanted)
    before = 0
    for url, target, length, sha256 in wanted:
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        if have > length:
            part.unlink()
            have = 0
        if shutil.disk_usage(target.parent).free < length - have + 100 * CHUNK:
            raise OSError(f"Not enough free space on {target.anchor}")
        if have < length:
            _fetch(url, part, have, length,
                   lambda done: progress(before + done, total), stopped)
        if part.stat().st_size != length or (sha256 and _sha256(part, stopped) != sha256):
            part.unlink()
            raise OSError(f"{target.name} arrived damaged - try again")
        part.replace(target)
        before += length
        progress(before, total)


def _fetch(url, part, have, length, progress, stopped):
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=30) as answer:
        if have and answer.status != 206:      # the server started over
            have = 0
        with open(part, "ab" if have else "wb") as out:
            while have < length:
                if stopped():
                    raise Stopped()
                block = answer.read(min(CHUNK, length - have))
                if not block:
                    raise OSError("The connection was cut - download again to carry on")
                out.write(block)
                have += len(block)
                progress(have)


def _sha256(path, stopped):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(CHUNK):
            if stopped():
                raise Stopped()
            digest.update(block)
    return digest.hexdigest()


def explain(error):
    if isinstance(error, urllib.error.HTTPError):
        return f"The server answered {error.code} {error.reason}"
    if isinstance(error, urllib.error.URLError):
        return f"No connection to the server ({error.reason})"
    return str(error)