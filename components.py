"""The libraries and tools Blur Studio runs on, installed from inside the app.

Only the window toolkit ships with a release. PyTorch with its CUDA files, the
detection and tracking libraries and ffmpeg are fetched on first start, beside
the models. This module must import nothing that could itself be missing.
"""
import importlib
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import model_store
from model_store import Stopped

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "tools"
DOWNLOADS = ROOT / "downloads"
# Names the component being unpacked, so one cut off half way is done again
UNFINISHED = ROOT / "installing.txt"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"

COMPONENTS = [
    {"name": "PyTorch and CUDA", "detail": "PyTorch 2.14.1, CUDA 13.0",
     "files": [("https://download.pytorch.org/whl/cu130/"
                "torch-2.14.1%2Bcu130-cp311-cp311-win_amd64.whl",
                DOWNLOADS / "torch-2.14.1+cu130-cp311-cp311-win_amd64.whl", 1990594787,
                "e98711737150b5a6451cbbfdb425abd5d1bea77f4a1a5d29c48d5ec41cd54949")],
     "packages": ["torch==2.14.1+cu130", "torchvision==0.29.1+cu130", "numpy==2.4.6",
                  "pillow==13.0.0"],
     "more": 38_000_000, "unpacked": 5_000_000_000},
    {"name": "Detection library", "detail": "ONNX Runtime 1.32, OpenCV 5.1", "files": [],
     "packages": ["onnxruntime-gpu==1.32.0", "opencv-python==5.1.0.95", "numpy==2.4.6"],
     "more": 207_000_000, "unpacked": 700_000_000},
    {"name": "Tracking library", "detail": "Transformers 5.27", "files": [],
     "packages": ["transformers==5.27.1"],
     "more": 31_000_000, "unpacked": 200_000_000},
    {"name": "Video tools", "detail": "ffmpeg 9.1",
     "files": [("https://github.com/GyanD/codexffmpeg/releases/download/9.1/"
                "ffmpeg-9.1-essentials_build.zip",
                DOWNLOADS / "ffmpeg-9.1-essentials_build.zip", 119467219,
                "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd")],
     "programs": ["ffmpeg", "ffprobe"], "more": 0, "unpacked": 250_000_000},
]


def use_tools():
    """Let ffmpeg be found when it was installed here."""
    if TOOLS.is_dir() and str(TOOLS) not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = str(TOOLS) + os.pathsep + os.environ.get("PATH", "")


def _numbers(version):
    return [int(part) for part in re.findall(r"\d+", version.split("+")[0])]


def _has_package(requirement):
    """Present, and at least the version asked for."""
    name, wanted = requirement.split("==")
    try:
        return _numbers(importlib.metadata.version(name)) >= _numbers(wanted)
    except (importlib.metadata.PackageNotFoundError, TypeError):
        return False


def is_installed(component):
    if UNFINISHED.exists() and UNFINISHED.read_text(encoding="utf-8") == component["name"]:
        return False
    importlib.invalidate_caches()
    use_tools()
    return (all(_has_package(one) for one in component.get("packages", []))
            and all(shutil.which(one) for one in component.get("programs", [])))


def _big_packages(component):
    """What to take out: the libraries themselves, not the small ones others share."""
    return [name for name in (one.split("==")[0] for one in component.get("packages", []))
            if name not in ("numpy", "pillow")]


def is_ours(component):
    """Installed by this app, rather than found elsewhere on the computer."""
    return all((TOOLS / f"{one}.exe").is_file() for one in component.get("programs", []))


def installed_size(component):
    """Bytes on disk, or 0 when that is not known."""
    total = 0
    for name in _big_packages(component):
        try:
            total += sum(file.size or 0
                         for file in importlib.metadata.files(name) or [])
        except importlib.metadata.PackageNotFoundError:
            pass
    for one in component.get("programs", []):
        if (TOOLS / f"{one}.exe").is_file():
            total += (TOOLS / f"{one}.exe").stat().st_size
    return total


def uninstall(component):
    """Only while nothing has loaded the library: Windows keeps files in use."""
    for _url, path, _size, _sha in component["files"]:
        path.unlink(missing_ok=True)
        path.with_name(path.name + ".part").unlink(missing_ok=True)
    for one in component.get("programs", []):
        (TOOLS / f"{one}.exe").unlink(missing_ok=True)
    names = _big_packages(component)
    if names:
        # A removal cut off half way must not pass for an installed library
        UNFINISHED.write_text(component["name"], encoding="utf-8")
        done = subprocess.run(
            [_python(), "-m", "pip", "uninstall", "-y", "--disable-pip-version-check", *names],
            capture_output=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if done.returncode:
            raise OSError("pip: " + (done.stderr.strip().splitlines() or ["failed"])[-1][:300])
        UNFINISHED.unlink(missing_ok=True)


def missing():
    return [component for component in COMPONENTS if not is_installed(component)]


def size(component):
    return sum(file[2] for file in component["files"]) + component["more"]


def install(component, progress=lambda done, total: None, stopped=lambda: False,
            say=lambda text: None):
    """Download and unpack one component. Large files carry on where they stopped."""
    total = size(component)
    DOWNLOADS.mkdir(exist_ok=True)
    free = shutil.disk_usage(ROOT).free
    if free < total + component["unpacked"]:
        raise OSError(f"{component['name']} needs "
                      f"{(total + component['unpacked']) / 1e9:.1f} GB free on {ROOT.anchor}, "
                      f"which has {free / 1e9:.1f} GB")
    have = total - component["more"]
    model_store.download(component, lambda done, _total: progress(
        have - _total + done, total), stopped)
    again = UNFINISHED.exists() and \
        UNFINISHED.read_text(encoding="utf-8") == component["name"]
    if component.get("programs"):
        say("Unpacking")
        UNFINISHED.write_text(component["name"], encoding="utf-8")
        _unpack_programs(component)
    if component.get("packages"):
        _pip(component, again, lambda done: progress(min(total, have + done), total),
             stopped, say)
    UNFINISHED.unlink(missing_ok=True)
    for _url, path, _size, _sha in component["files"]:
        path.unlink(missing_ok=True)
    if not is_installed(component):
        raise OSError(f"{component['name']} did not install")


def _unpack_programs(component):
    TOOLS.mkdir(exist_ok=True)
    wanted = {one + ".exe" for one in component["programs"]}
    with zipfile.ZipFile(component["files"][0][1]) as archive:
        for entry in archive.infolist():
            name = entry.filename.rsplit("/", 1)[-1]
            if name in wanted:
                with archive.open(entry) as source, open(TOOLS / name, "wb") as target:
                    shutil.copyfileobj(source, target)


def _python():
    """The console Python, since pythonw gives pip nowhere to print."""
    here = Path(sys.executable)
    console = here.with_name("python.exe")
    return str(console if console.exists() else here)


def _pip(component, again, progress, stopped, say):
    wheels = {path.name.split("-")[0]: str(path) for _url, path, _size, _sha
              in component["files"]}
    asked = [wheels.get(one.split("==")[0], one) for one in component["packages"]]
    command = [_python(), "-m", "pip", "install", "--progress-bar", "raw", "--no-input",
               "--disable-pip-version-check", "--no-warn-script-location",
               "--extra-index-url", TORCH_INDEX]
    if again:
        command.append("--force-reinstall")
    process = subprocess.Popen(
        command + asked, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
        errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    before, last, lines = 0, 0, []
    try:
        for line in process.stdout:
            if stopped():
                raise Stopped()
            part = re.match(r"Progress (\d+) of (\d+)", line)
            if part:
                now = int(part.group(1))
                if now < last:                   # the next file has begun
                    before += last
                last = now
                progress(before + now)
                continue
            lines.append(line.strip())
            if line.startswith("Installing collected"):
                UNFINISHED.write_text(component["name"], encoding="utf-8")
                say("Installing")
        if process.wait():
            errors = [one for one in lines if one.startswith("ERROR")] or lines[-1:]
            raise OSError("pip: " + " ".join(errors)[:300])
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()