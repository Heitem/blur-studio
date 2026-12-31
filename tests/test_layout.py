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
w.show_index(165)
app.processEvents()

print("\n-- two rows, not one")
slider_y = w.slider.mapTo(w, w.slider.rect().topLeft()).y()
button_y = w.play_button.mapTo(w, w.play_button.rect().topLeft()).y()
canvas_bottom = w.canvas.mapTo(w, w.canvas.rect().bottomLeft()).y()
check("seekbar is below the picture", slider_y >= canvas_bottom - 2,
      f"canvas ends {canvas_bottom}, slider at {slider_y}")
check("buttons are on their own row under it", button_y > slider_y + 5,
      f"slider y={slider_y}, buttons y={button_y}")
rows = {}
for name, widget in [("back_5s", w.back_5s), ("back_1s", w.back_1s),
                     ("back_frame", w.back_frame), ("play", w.play_button),
                     ("next_frame", w.next_frame_button),
                     ("forward_1s", w.forward_1s), ("forward_5s", w.forward_5s)]:
    rows[name] = widget.mapTo(w, widget.rect().topLeft()).y()
check("all seven buttons share one row", len(set(rows.values())) == 1, str(sorted(set(rows.values()))))

print("\n-- order left to right")
xs = [(name, widget.mapTo(w, widget.rect().topLeft()).x()) for name, widget in
      [("<< 5s", w.back_5s), ("< 1s", w.back_1s), ("< Frame", w.back_frame),
       ("Play", w.play_button), ("Frame >", w.next_frame_button),
       ("1s >", w.forward_1s), ("5s >>", w.forward_5s)]]
check("buttons run in playback order", [n for n, _ in sorted(xs, key=lambda p: p[1])] ==
      [n for n, _ in xs], str([n for n, _ in sorted(xs, key=lambda p: p[1])]))
left_edge = w.canvas.mapTo(w, w.canvas.rect().topLeft()).x()
left_gap = xs[0][1] - left_edge
right_gap = left_edge + w.canvas.width() - (xs[-1][1] + w.forward_5s.width())
check("buttons are centred under the picture", abs(left_gap - right_gap) < 40,
      f"left gap {left_gap}, right gap {right_gap}")

print("\n-- regions on the left, and out of the way when asked")
check("panel left of the picture", w.panel.geometry().right() < left_edge)
width = w.canvas.width()
w.toggle_panel(); app.processEvents()
check("hidden, the picture takes its room", w.panel.isHidden() and w.canvas.width() >= width + 295,
      f"{width} -> {w.canvas.width()}")
w.toggle_panel(); app.processEvents()
check("shown again", not w.panel.isHidden() and w.canvas.width() == width)
check("bottom bar is slim", w.statusBar().height() <= 20, f"{w.statusBar().height()}")

print("\n-- the seekbar still takes the width, clock still on its right")
check("slider takes what the clock leaves", 
      abs((w.slider.width() + w.clock.width()) - w.canvas.width()) < 12,
      f"slider {w.slider.width()} + clock {w.clock.width()} vs column {w.canvas.width()}")
wide_before = w.slider.width()
w.resize(1920, 880); app.processEvents()
check("slider grows with the window", w.slider.width() > wide_before + 400,
      f"{wide_before} -> {w.slider.width()}")
w.resize(1400, 880); app.processEvents()
clock_x = w.clock.mapTo(w, w.clock.rect().topLeft()).x()
check("clock right of slider", clock_x > w.slider.mapTo(w, w.slider.rect().topLeft()).x(),
      f"clock x={clock_x}")
check("clock shares the seekbar row",
      abs(w.clock.mapTo(w, w.clock.rect().topLeft()).y() - slider_y) < 25)

print("\n-- still works after resizing")
w.resize(1000, 700); app.processEvents()
check("buttons still one row when narrower",
      len({widget.mapTo(w, widget.rect().topLeft()).y()
           for widget in (w.back_5s, w.play_button, w.forward_5s)}) == 1)

print("\n-- controls still function")
w.resize(1400, 880); app.processEvents()
w.show_index(150); w.forward_1s.click()
check("+1s still works", w.video.index == 150 + int(round(w.video.fps)), f"{w.video.index}")
w.slider.setValue(60)
check("slider still seeks", w.video.index == 60, f"{w.video.index}")

w.show_index(165); app.processEvents()
w.grab().save(str(T / "studio_rows.png"))
print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)