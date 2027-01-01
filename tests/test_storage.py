"""Where the models are kept, moving them, and uninstalling - on small stand-in files."""
import json
import shutil
import sys
import time
import _support
from pathlib import Path
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
import blur_studio as bs
import model_store as store
import studio_models

fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

work = _support.WORK / "storage"
shutil.rmtree(work, ignore_errors=True); work.mkdir()
real = {path: path.stat().st_size for path in store.DEFAULT_DIR.rglob("*") if path.is_file()}
cache = store._torch_checkpoints() / store.CARS_FILE
had_cache = cache.exists()

# the real list, with every file shrunk to ten bytes and no look at torch's cache
store.SETTINGS = work / "settings.json"
store._torch_checkpoints = lambda: work / "torch cache"
full = store._catalogue
store._catalogue = lambda: [{**m, "files": [(u, p, 10, None) for u, p, _s, _h in m["files"]]}
                            for m in full()]
def fill():
    for model in store.MODELS:
        for _url, path, _size, _sha in model["files"]:
            path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"0123456789")
old, new = work / "old", work / "new place"
store.set_folder(old); fill()
(old / "my own plates.onnx").write_bytes(b"mine")
check("installed in the chosen folder", store.missing() == [] and
      (old / "checkpoints" / store.CARS_FILE).exists())
check("the detector and follower look there", bs.bp.plate_model_path({}).parent == old
      and bs.sam_follow.model_dir().parent == old and store.cars_folder().parent == old)

print("\n-- choosing a folder")
busy = work / "holiday photos"; busy.mkdir(); (busy / "a.jpg").write_bytes(b"x")
check("an empty or new one is used as it is", store.pick_folder(new) == new)
check("one with other things gets a folder inside", store.pick_folder(busy).parent == busy)
check("one that already has the models is used", store.pick_folder(old) == old)

print("\n-- moving")
try:
    store.move_to(new, stopped=lambda: True); check("stopping leaves the old folder", False)
except store.Stopped:
    check("stopping leaves the old folder", store.MODEL_DIR == old and store.missing() == []
          and not [p for p in new.rglob("*") if p.is_file()])
app = QApplication.instance() or QApplication(sys.argv)
w = bs.Studio(); w.show(); w.show_models(); dialog = w.models_window
def finish():
    until = time.time() + 20
    while dialog.worker and time.time() < until:
        app.processEvents(); time.sleep(0.01)
answers = []
QMessageBox.question = staticmethod(lambda *a, **k: answers.append(a[2]) or reply)
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: str(target))
target, reply = new, QMessageBox.Cancel
dialog.choose_folder()
check("Cancel changes nothing", store.MODEL_DIR == old and store.missing() == [])
bs.Snap.detectors = "loaded"; reply = QMessageBox.Yes
dialog.choose_folder(); finish()
check("moved, and used from there", store.MODEL_DIR == new and store.missing() == [],
      dialog.message.text())
check("nothing of ours left behind, your own file untouched",
      [p.name for p in old.rglob("*") if p.is_file()] == ["my own plates.onnx"])
check("your own model is still found in the app's folder",
      bs.bp.model_path("no such model").parent == new)
check("remembered", json.loads(store.SETTINGS.read_text())["models_folder"] == str(new)
      and store._saved_folder() == new)
check("shown, and loaded models let go", str(new) in dialog.folder_label.text()
      and bs.Snap.detectors is None)
target = new / "inside"; dialog.choose_folder()
check("a folder inside itself is refused", store.MODEL_DIR == new and "inside" in dialog.message.text())
target, reply = work / "third", QMessageBox.No
dialog.choose_folder()
check("No: new folder, models stay", store.MODEL_DIR == target and len(store.missing()) == 5
      and (new / "face_yolo11l.onnx").exists())
store.set_folder(new); dialog.refresh()

print("\n-- uninstalling")
reply = QMessageBox.No; dialog.buttons["Faces"].click()
check("asked first", store.missing() == [] and "Faces" in answers[-1])
reply = QMessageBox.Yes; dialog.buttons["Following"].click(); finish()
check("only that one goes, with its folder", [m["name"] for m in store.missing()] == ["Following"]
      and not (new / "sam2.1-hiera-large").exists())
check("row says missing, with the size", dialog.rows["Following"][0].text().startswith("Missing, ")
      and dialog.rows["Faces"][0].text().startswith("Installed, "), dialog.rows["Following"][0].text())
w.job = True; dialog.buttons["Faces"].click()
check("not while a job runs", len(store.missing()) == 1 and "running" in dialog.message.text())
w.job = None
opened = []
bs.studio_setup.reopen = lambda arguments=(): opened.append(list(arguments))
dialog.buttons["PyTorch and CUDA"].click(); app.processEvents()
check("a library: closes, and a new window does it", not w.isVisible() and
      opened and opened[0][:2] == ["--uninstall", "PyTorch and CUDA"], str(opened))
check("told so first", "close" in answers[-1])

(work / "torch cache").mkdir(); (work / "torch cache" / store.CARS_FILE).write_bytes(b"0123456789")
store.uninstall(store.MODELS[3])
check("torch's own copy is used once ours is gone", store.is_shared(store.MODELS[3])
      and store.missing_files(store.MODELS[3]) == [])

check("your real models were not touched",
      real == {path: path.stat().st_size for path in real if path.exists()}
      and cache.exists() == had_cache)
shutil.rmtree(work, ignore_errors=True)
print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)