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
w.video = bs.Video(T / "clip.mp4")
w.regions.blank(w.video)
w.slider.setEnabled(True); w.slider.setRange(0, w.video.count - 1)
w.show_index(150)
fps = w.video.fps
print(f"\n-- transport buttons ({fps:.2f} fps, {w.video.count} frames)")

w.next_frame_button.click()
check("next frame", w.video.index == 151, f"index={w.video.index}")
w.back_frame.click()
check("previous frame", w.video.index == 150, f"index={w.video.index}")
w.show_index(60)
w.forward_5s.click()
check("+5s", w.video.index == 60 + int(round(5 * fps)), f"index={w.video.index}")
w.back_5s.click()
check("-5s", w.video.index == 60, f"index={w.video.index}")

print("\n-- clamping at the ends")
w.show_index(2); w.back_5s.click()
check("-5s stops at the start", w.video.index == 0, f"index={w.video.index}")
w.show_index(w.video.count - 3); w.forward_5s.click()
check("+5s stops at the end", w.video.index == w.video.count - 1, f"index={w.video.index}")

print("\n-- playback stops when stepping")
w.show_index(100); w.toggle_play()
check("playing", w.timer.isActive())
w.next_frame_button.click()
check("stepping pauses playback", not w.timer.isActive() and w.play_button.text() == "Play")

print("\n-- clock and slider follow")
w.show_index(90)
check("slider follows", w.slider.value() == 90, f"slider={w.slider.value()}")
check("clock shows the frame", "frame 90" in w.clock.text(), w.clock.text())

print("\n-- no video loaded is harmless")
empty = bs.Studio()
empty.forward_5s.click(); empty.back_frame.click()
check("buttons safe with no video", True)

w.mode.setCurrentIndex(1)
w.show_index(165)
w._read_report(T / "blur_report_clip.json")
w.selected = 0; w.refresh_list(); w.redraw()
app.processEvents()
w.grab().save(str(T / "studio_transport.png"))
print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)