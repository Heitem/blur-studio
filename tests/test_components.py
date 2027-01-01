"""Installing libraries and tools from inside the app: wheel, zip, stop, half-done, failure."""
import hashlib
import http.server
import shutil
import subprocess
import sys
import threading
import time
import zipfile
import _support
from PySide6.QtWidgets import QApplication
import components as parts
import studio_models

fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

work = _support.WORK / "parts"
shutil.rmtree(work, ignore_errors=True); work.mkdir()

print("\n-- here")
check("everything is installed in this environment", parts.missing() == [],
      str([c["name"] for c in parts.missing()]))
check("an older version does not count", parts._has_package("numpy==1.0")
      and not parts._has_package("numpy==999.0") and not parts._has_package("no-such-one==1.0"))
light = subprocess.run([sys.executable, "-c",
    "import sys; sys.modules.update(cv2=None, torch=None, numpy=None, PIL=None, transformers=None);"
    "import studio_setup, components, studio_models, studio_theme"],
    cwd=_support.ROOT, capture_output=True, text=True)
check("the setup window needs none of the libraries", light.returncode == 0, light.stderr[-200:])

print("\n-- a zip of programs and a wheel, from a local server")
tool = "blurtool_for_test"
with zipfile.ZipFile(work / "tools.zip", "w") as archive:
    archive.writestr(f"build/bin/{tool}.exe", b"MZ" + b"0" * 100)
    archive.writestr("build/doc/readme.txt", "no")
wheel = "blurdummy-1.5-py3-none-any.whl"
with zipfile.ZipFile(work / wheel, "w") as archive:
    archive.writestr("blurdummy.py", "x = 1")
    archive.writestr("blurdummy-1.5.dist-info/METADATA",
                     "Metadata-Version: 2.1\nName: blurdummy\nVersion: 1.5\n")
    archive.writestr("blurdummy-1.5.dist-info/WHEEL",
                     "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
    archive.writestr("blurdummy-1.5.dist-info/RECORD", "")

class Server(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args): super().__init__(*args, directory=str(work))
    def log_message(self, *_): pass
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
threading.Thread(target=server.serve_forever, daemon=True).start()
parts.TOOLS, parts.DOWNLOADS = work / "installed tools", work / "downloads"
parts.UNFINISHED = work / "installing.txt"

def file(name):
    body = (work / name).read_bytes()
    return (f"http://127.0.0.1:{server.server_port}/{name}", parts.DOWNLOADS / name, len(body),
            hashlib.sha256(body).hexdigest())
programs = {"name": "Programs", "detail": "test", "files": [file("tools.zip")],
            "programs": [tool], "more": 0, "unpacked": 1000}
package = {"name": "Package", "detail": "test", "files": [file(wheel)],
           "packages": ["blurdummy==1.5"], "more": 10, "unpacked": 1000}
def uninstall():
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "blurdummy"],
                   capture_output=True)
try:
    check("neither there at first", not parts.is_installed(programs) and not parts.is_installed(package))
    parts.install(programs)
    check("program unpacked and found", parts.is_installed(programs)
          and [p.name for p in parts.TOOLS.iterdir()] == [tool + ".exe"])
    parts.install(package)
    check("package installed", parts.is_installed(package))
    check("downloads cleared away", list(parts.DOWNLOADS.iterdir()) == [] and not parts.UNFINISHED.exists())
    parts.UNFINISHED.write_text("Package")
    check("one cut off half way counts as missing", not parts.is_installed(package))
    parts.install(package)
    check("and is put right", parts.is_installed(package))

    print("\n-- problems")
    try:
        parts.install({**package, "name": "Bad", "files": [], "packages": ["blurdummy==99.0"]})
        check("a failed install says so", False)
    except OSError as error:
        check("a failed install says so", "99.0" in str(error), str(error)[:120])
    try:
        parts.install({**package, "unpacked": 10 ** 16}); check("a full disk is caught first", False)
    except OSError as error:
        check("a full disk is caught first", "GB free" in str(error), str(error))

    print("\n-- the window")
    uninstall(); shutil.rmtree(parts.TOOLS)
    parts.COMPONENTS[:] = [programs, package]
    app = QApplication.instance() or QApplication(sys.argv)
    window = studio_models.ModelsDialog(first_start=True); window.show(); app.processEvents()
    check("cannot start yet", window.open_button.isHidden() and not window.download_button.isHidden())
    window.download_button.click()
    until = time.time() + 60
    while window.worker and time.time() < until:
        app.processEvents(); time.sleep(0.01)
    check("all installed, and can start", parts.missing() == [] and not window.open_button.isHidden(),
          window.message.text())
    studio_models.QMessageBox.question = staticmethod(lambda *a, **k: studio_models.QMessageBox.Yes)
    for name in ("Package", "Programs"):
        window.buttons[name].click()
        until = time.time() + 60
        while window.worker and time.time() < until:
            app.processEvents(); time.sleep(0.01)
    check("each can be uninstalled again", [c["name"] for c in parts.missing()] == ["Programs", "Package"]
          and not list(parts.TOOLS.iterdir()) and window.open_button.isHidden(), window.message.text())
finally:
    uninstall(); server.shutdown(); shutil.rmtree(work, ignore_errors=True)

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)