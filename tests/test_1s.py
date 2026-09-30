import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import _support
from pathlib import Path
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
fps = w.video.fps
one = int(round(fps))

print(f"\n-- one-second buttons ({fps:.2f} fps)")
w.show_index(150)
w.forward_1s.click()
check("+1s", w.video.index == 150 + one, f"index={w.video.index} (+{one})")
w.back_1s.click()
check("-1s", w.video.index == 150, f"index={w.video.index}")

print("\n-- the whole row, in order")
w.show_index(150)
for button, expected in [(w.back_5s, 150 - 5 * one), (w.forward_5s, 150),
                         (w.back_1s, 150 - one), (w.forward_1s, 150),
                         (w.back_frame, 149), (w.next_frame_button, 150)]:
    button.click()
    check(f"{button.text():<8} -> {expected}", w.video.index == expected,
          f"index={w.video.index}")

print("\n-- clamping")
w.show_index(10); w.back_1s.click()
check("-1s stops at the start", w.video.index == 0, f"index={w.video.index}")
w.show_index(w.video.count - 10); w.forward_1s.click()
check("+1s stops at the end", w.video.index == w.video.count - 1, f"index={w.video.index}")

print("\n-- pausing and syncing")
w.show_index(100); w.toggle_play()
w.forward_1s.click()
check("stepping pauses playback", not w.timer.isActive())
check("slider agrees", w.slider.value() == w.video.index, f"{w.slider.value()}")

print("\n-- no video is harmless")
bs.Studio().forward_1s.click()
check("safe with no video", True)

w.show_index(165)
app.processEvents()
w.grab().save(str(T / "studio_1s.png"))
print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)