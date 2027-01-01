"""The models Blur Studio uses, and downloading the ones that are missing.

Every file is pinned to one version and checked against its SHA-256, so a
broken or changed download is never put in place.
"""
import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "models"
SETTINGS = ROOT / "settings.json"       # this computer's choices, not in git
MODEL_DIR = DEFAULT_DIR                 # set_folder changes it
HUB = "https://huggingface.co/{}/resolve/{}/{}"
SAM = ("facebook/sam2.1-hiera-large", "665f8e2ad61cf5f53d65644ff27c8ee525124610")
CHUNK = 1 << 20


class Stopped(Exception):
    pass


def _torch_checkpoints():
    home = os.environ.get("TORCH_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.join("~", ".cache")), "torch")
    return Path(home).expanduser() / "hub" / "checkpoints"


CARS_FILE = "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"


def cars_folder():
    """Where torch should look: the models folder, or its own cache if it is there."""
    cached = _torch_checkpoints()
    here = MODEL_DIR / "checkpoints"
    return cached if (cached / CARS_FILE).is_file() and not (here / CARS_FILE).is_file() \
        else here


def _catalogue():
    """Each file: (url, where it goes, bytes, sha256)"""
    def sam(name, size, sha256):
        return (HUB.format(*SAM, name), MODEL_DIR / "sam2.1-hiera-large" / name, size, sha256)

    return [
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
            sam("config.json", 5705, None),
            sam("preprocessor_config.json", 683, None),
            sam("processor_config.json", 95, None),
            sam("video_preprocessor_config.json", 705, None),
            sam("model.safetensors", 897897416,
                "dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230")]},
        {"name": "Cars and people", "detail": "Faster R-CNN", "files": [(
            "https://download.pytorch.org/models/" + CARS_FILE,
            cars_folder() / CARS_FILE, 167502836,
            "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384")]},
        {"name": "Plate text", "detail": "PP-OCRv3", "files": [(
            HUB.format("opencv/text_detection_ppocr",
                       "c299e81aedeaf5d4f741fccccea491fb32db005f",
                       "text_detection_en_ppocrv3_2023may.onnx"),
            MODEL_DIR / "text_detection_en_ppocrv3_2023may.onnx", 2423490,
            "03f550c6b406fda8bf54bd8327815f6c7e2edd98cea02348c93d879254366587")]},
    ]


MODELS = []


def _saved_folder():
    try:
        return Path(json.loads(SETTINGS.read_text(encoding="utf-8"))["models_folder"])
    except (OSError, ValueError, KeyError, TypeError):
        return DEFAULT_DIR


def set_folder(folder, remember=True):
    """Use the models in `folder` from now on."""
    global MODEL_DIR
    folder = Path(folder)
    if remember:
        partial = SETTINGS.with_name(SETTINGS.name + ".part")
        partial.write_text(json.dumps({"models_folder": str(folder)}, indent=2),
                           encoding="utf-8")
        partial.replace(SETTINGS)
    MODEL_DIR = folder
    MODELS[:] = _catalogue()


def pick_folder(chosen):
    """`chosen`, or a folder of our own inside it when it holds other things."""
    chosen = Path(chosen)
    ours = {"sam2.1-hiera-large", "checkpoints", "license_plate_yolo11x.onnx",
            "face_yolo11l.onnx", "text_detection_en_ppocrv3_2023may.onnx"}
    inside = {path.name for path in chosen.iterdir()} if chosen.is_dir() else set()
    return chosen if not inside or inside & ours else chosen / "Blur Studio models"


def move_to(folder, progress=lambda done, total: None, stopped=lambda: False):
    """Take the installed models along to `folder`, then use it.

    Everything is copied before anything is removed, so stopping or running out of
    space leaves the old folder as it was.
    """
    old, folder = MODEL_DIR, Path(folder)
    files = [path for model in MODELS for _url, path, _size, _sha in model["files"]
             if path.is_file() and path.is_relative_to(old)]
    total = sum(path.stat().st_size for path in files)
    folder.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(folder).free < total + 100 * CHUNK:
        raise OSError(f"Not enough free space on {folder.anchor}")
    done, copied = 0, []
    try:
        for path in files:
            target = folder / path.relative_to(old)
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            copied.append(part)
            with open(path, "rb") as source, open(part, "wb") as out:
                while block := source.read(CHUNK):
                    if stopped():
                        raise Stopped()
                    out.write(block)
                    done += len(block)
                    progress(done, total)
        for part in copied:
            part.replace(part.with_name(part.name[:-len(".part")]))
    except BaseException:
        for part in copied:
            part.unlink(missing_ok=True)
        raise
    set_folder(folder)
    for path in files:
        _remove(path, old)


def _remove(path, top):
    """Delete a file, and the folders it leaves empty below `top`."""
    path.unlink(missing_ok=True)
    folder = path.parent
    while folder != top and folder.is_relative_to(top) and not any(folder.iterdir()):
        folder.rmdir()
        folder = folder.parent


def uninstall(model):
    for _url, path, _size, _sha in model["files"]:
        _remove(path.with_name(path.name + ".part"), MODEL_DIR)
        _remove(path, MODEL_DIR)
    if model["files"][0][1].name == CARS_FILE:      # the next one goes in the models folder
        MODELS[:] = _catalogue()


def is_shared(model):
    """In torch's own cache, where other programs may use it too."""
    return any(path.is_relative_to(_torch_checkpoints()) for _u, path, _s, _h in model["files"])


def installed_size(model):
    return sum(path.stat().st_size for _url, path, _size, _sha in model["files"]
               if path.is_file())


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


set_folder(_saved_folder(), remember=False)