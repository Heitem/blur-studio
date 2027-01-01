"""Build the package people download: dist/BlurStudio-<version>.zip

    .venv\\Scripts\\python make_release.py 1.1.0

Holds the app, its own Python and the window toolkit, and nothing else: the app
fetches PyTorch, CUDA, ffmpeg and the models itself on first start (components.py).
Only committed files go in.
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
TOOLKIT = "PySide6_Essentials==6.12.1"
# The parts of it the app imports, and the plugins that put a window on Windows
MODULES = ("QtCore", "QtGui", "QtWidgets", "QtSvg")
PLUGINS = ("platforms/qwindows.dll", "platforms/qoffscreen.dll")
LEFT_OUT = ("tests/", ".gitignore", "requirements.txt", "blur_studio.bat", "make_release.py",
            "train_plates.py")
CSC = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"

LAUNCHER = """
using System; using System.Diagnostics; using System.IO; using System.Windows.Forms;
static class Start {
    [STAThread] static void Main(string[] args) {
        string home = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(home, "python", "pythonw.exe");
        if (!File.Exists(python)) {
            MessageBox.Show("Unpack the whole zip first, then start Blur Studio from that folder.",
                            "Blur Studio");
            return;
        }
        var start = new ProcessStartInfo(python, "\\"" + Path.Combine(home, "blur_studio.py") + "\\"");
        start.WorkingDirectory = home; start.UseShellExecute = false;
        Process.Start(start);
    }
}
"""


def copy_python(target):
    """This Python without what the app never uses, closed off from any other on the PC."""
    base = Path(sys.base_prefix)
    target.mkdir(parents=True)
    for name in ("python.exe", "pythonw.exe", "python3.dll", "LICENSE.txt",
                 f"python{sys.version_info.major}{sys.version_info.minor}.dll",
                 "vcruntime140.dll", "vcruntime140_1.dll"):
        shutil.copy2(base / name, target / name)
    shutil.copytree(base / "DLLs", target / "DLLs", ignore=shutil.ignore_patterns(
        "_test*", "tcl*", "tk*", "_tkinter*", "*.ico", "*.cat"))
    shutil.copytree(base / "Lib", target / "Lib", ignore=shutil.ignore_patterns(
        "site-packages", "test", "tests", "idlelib", "tkinter", "turtledemo", "lib2to3",
        "__pycache__"))
    (target / "Lib" / "site-packages").mkdir()
    # With this file Python ignores PYTHONPATH, the registry and per-user packages
    (target / f"python{sys.version_info.major}{sys.version_info.minor}._pth").write_text(
        "DLLs\nLib\nLib\\site-packages\n..\nimport site\n")
    python = target / "python.exe"
    subprocess.run([python, "-m", "ensurepip", "--default-pip"], check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run([python, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                    "--no-warn-script-location", "--no-compile", "--upgrade", "pip", TOOLKIT],
                   check=True)
    # PyTorch needs the Visual C++ runtime, which a fresh Windows may lack
    for library in (target / "Lib/site-packages/PySide6").glob("*140*.dll"):
        if not (target / library.name).exists():
            shutil.copy2(library, target / library.name)
    trim_toolkit(target / "Lib/site-packages")
    shutil.rmtree(target / "Scripts", ignore_errors=True)    # holds this PC's paths
    for cache in list(target.rglob("__pycache__")):
        shutil.rmtree(cache)


def trim_toolkit(packages):
    """Keep only the Qt modules in use: the rest is for apps of other kinds."""
    toolkit = packages / "PySide6"
    keep = {"__init__.py", "_config.py", "_git_pyside_version.py", "pyside6.abi3.dll"}
    for module in MODULES:
        keep |= {f"{module}.pyd", f"Qt6{module[2:]}.dll"}
    keep |= {path.name for path in toolkit.glob("*140*.dll")}
    keep |= {"plugins/" + name for name in PLUGINS}
    for path in toolkit.rglob("*"):
        if path.is_file() and path.relative_to(toolkit).as_posix() not in keep:
            path.unlink()
    for folder in sorted((p for p in toolkit.rglob("*") if p.is_dir()), reverse=True):
        if not any(folder.iterdir()):
            folder.rmdir()
    for module in MODULES:
        if not (toolkit / f"{module}.pyd").exists():
            raise SystemExit(f"{module} is missing from the toolkit")


def build(version):
    name = f"BlurStudio-{version}"
    folder = DIST / name
    if folder.exists():
        shutil.rmtree(folder)
    copy_python(folder / "python")
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True,
                           text=True).stdout.split("\n")
    for file in filter(None, files):
        if not file.startswith(LEFT_OUT):
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / file, folder / file)
    source = DIST / "start.cs"
    source.write_text(LAUNCHER, encoding="utf-8")
    subprocess.run([CSC, "/nologo", "/target:winexe", "/r:System.Windows.Forms.dll",
                    f"/win32icon:{ROOT / 'blur_studio.ico'}",
                    f"/out:{folder / 'Blur Studio.exe'}", source], check=True)
    source.unlink()
    package = DIST / f"{name}.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, Path(name) / path.relative_to(folder))
    print(f"{package}  {package.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("version")
    build(parser.parse_args().version)