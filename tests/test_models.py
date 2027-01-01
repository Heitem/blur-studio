"""Downloading models: complete, resumed, damaged, refused, and from the window."""
import hashlib
import http.server
import shutil
import sys
import threading
import time
import _support
from PySide6.QtWidgets import QApplication
import blur_studio as bs
import model_store as store

fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

DATA = {"/a.onnx": bytes(range(256)) * 20000, "/b.onnx": b"b" * 3_000_000}
asked = []

class Server(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        asked.append((self.path, self.headers.get("Range")))
        body = DATA.get(self.path)
        if body is None:
            return self.send_error(404)
        start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        try:
            self.wfile.write(body[start:])
        except OSError:                  # the client stopped, as the test asks
            pass
    def log_message(self, *_): pass

server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
threading.Thread(target=server.serve_forever, daemon=True).start()
folder = _support.WORK / "store"
shutil.rmtree(folder, ignore_errors=True)

def model(name, path, sha=None):
    body = DATA.get(path, b"x" * 10)
    return {"name": name, "detail": "test", "files": [(
        f"http://127.0.0.1:{server.server_port}{path}", folder / path[1:], len(body),
        sha or hashlib.sha256(body).hexdigest())]}

print("\n-- the real list")
check("all in use here are installed", store.missing() == [],
      str([m["name"] for m in store.missing()]))
check("plates and faces are the ones the detector loads",
      bs.bp.plate_model_path({}) == store.MODELS[0]["files"][0][1]
      and bs.bp._first_existing(bs.bp.FACE_MODELS) == store.MODELS[1]["files"][0][1])
check("SAM goes where the follower looks",
      store.MODELS[2]["files"][0][1].parent == bs.sam_follow.model_dir())

print("\n-- downloading")
a = model("A", "/a.onnx")
target = folder / "a.onnx"
check("missing before", store.missing_files(a) != [])
seen = []
try:
    store.download(a, lambda done, total: seen.append(done), lambda: len(seen) >= 2)
    check("stops when asked", False)
except store.Stopped:
    check("stops when asked", not target.exists())
kept = (folder / "a.onnx.part").stat().st_size
asked.clear(); store.download(a)
check("carries on where it stopped", asked == [("/a.onnx", f"bytes={kept}-")], str(asked))
check("complete and correct", target.read_bytes() == DATA["/a.onnx"] and not store.missing_files(a))
target.write_bytes(b"short")
check("a cut-off file counts as missing", store.missing_files(a) != [])

bad = model("Bad", "/b.onnx", sha="0" * 64)
try:
    store.download(bad); check("damaged file refused", False)
except OSError as error:
    check("damaged file refused", "damaged" in str(error)
          and not (folder / "b.onnx").exists() and not (folder / "b.onnx.part").exists())
try:
    store.download(model("Gone", "/gone.onnx")); check("server error explained", False)
except Exception as error:
    check("server error explained", "404" in store.explain(error), store.explain(error))

print("\n-- the window")
app = QApplication.instance() or QApplication(sys.argv)
b = model("B", "/b.onnx")
store.MODELS[:] = [a, b]                 # a.onnx is cut off, b.onnx is absent
w = bs.Studio(); w.show()
w.video = bs.Video(_support.clip()); w.regions.blank(w.video)
bs.Snap.detectors = "old"
w.snap_at(100, 100)
dialog = w.models_window
check("adding a blur offers the download", w.snapper is None and dialog.isVisible())
check("says what is missing", "a, b" in w.log.text(), w.log.text())
check("both marked missing, with the size", dialog.rows["B"][0].text() == "Missing, 3 MB"
      and dialog.rows["A"][0].text().startswith("Missing"), dialog.rows["B"][0].text())
def run():
    dialog.download_button.click()
    until = time.time() + 20
    while dialog.worker and time.time() < until:
        app.processEvents(); time.sleep(0.01)
run()
check("both installed", store.missing() == [] and
      [dialog.rows[n][0].text() for n in "AB"] == ["Installed, 5 MB", "Installed, 3 MB"],
      dialog.rows["A"][0].text())
check("download button gone", dialog.download_button.isHidden())
check("detectors load again", bs.Snap.detectors is None)
store.MODELS.append(model("C", "/gone.onnx"))
dialog.rows["C"], dialog.buttons["C"] = dialog.rows["B"], dialog.buttons["B"]
dialog.refresh(); run()
check("an error is shown and can be retried", "404" in dialog.message.text()
      and not dialog.download_button.isHidden(), dialog.message.text())
w.close(); server.shutdown()
shutil.rmtree(folder, ignore_errors=True)

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)