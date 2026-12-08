import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import _support
from PySide6.QtWidgets import QApplication
import blur_studio as bs

T = _support.WORK
fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

app = QApplication.instance() or QApplication(sys.argv)
w = bs.Studio(); w.resize(1400, 880); w.show()
w.video = bs.Video(T / "clip.mp4"); w.regions.blank(w.video)
w.slider.setEnabled(True); w.slider.setRange(0, w.video.count - 1)

csv_path = T / "markers.csv"
csv_path.write_text("#,Color,Record In,Notes\n"
                    "1,Yellow,01:00:02:00,first plate\n"
                    "2,Purple,01:00:05:00,a face\n"
                    "3,Yellow,02:00:00:00,past the end\n")
bs.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (str(csv_path), ""))

print("\n-- loading markers with a video open")
w.load_markers()
check("markers loaded", len(w.markers) == 2, f"{len(w.markers)} markers")

print("\n-- stepping through them")
w.show_index(0)
w.goto_marker(1)
check("next goes to the first marker", w.video.index == 60, f"frame {w.video.index}")
check("plate set from yellow", w.kind.currentText() == "plate")
w.goto_marker(1)
check("next again goes to the second", w.video.index == 150, f"frame {w.video.index}")
check("face set from purple", w.kind.currentText() == "face")
w.goto_marker(-1)
check("previous goes back", w.video.index == 60, f"frame {w.video.index}")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)