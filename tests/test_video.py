"""The display reader lands on the asked frame however it gets there."""
import sys
import _support
import cv2
import numpy as np
import blur_studio as bs

fails = []
def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

clip = str(_support.clip())
cpu = cv2.VideoCapture(clip)
truth = []
while True:
    ok, frame = cpu.read()
    if not ok:
        break
    truth.append(frame)

video = bs.Video(clip)
check("frame count", video.count == len(truth), f"{video.count} vs {len(truth)}")

def same(index, frame):
    diff = float(np.abs(frame.astype(int) - truth[index].astype(int)).mean())
    nearest = min(range(max(0, index - 2), min(len(truth), index + 3)),
                  key=lambda i: np.abs(frame.astype(int) - truth[i].astype(int)).mean())
    return diff < 3 and nearest == index, f"frame {index}: diff {diff:.2f}, closest {nearest}"

print("\n-- moves of every kind")
moves = ([150, 151, 152, 149, 148] + list(range(147, 115, -1))  # steps back past the block
         + [116, 117, 200, 170, 260, 10, 299, 0, 1, 2, 31, 90, 89])
bad = []
for index in moves:
    frame = video.at(index)
    ok, detail = same(index, frame)
    if video.index != index or not ok:
        bad.append(detail + f", index {video.index}")
check("every move shows the right frame", not bad, "; ".join(bad[:3]))

print("\n-- playing through cached and new frames")
video.at(120)
bad = []
for expected in range(121, 160):
    frame = video.advance()
    ok, detail = same(expected, frame)
    if video.index != expected or not ok:
        bad.append(detail)
check("advance plays in order", not bad, "; ".join(bad[:3]))

print("\n-- a GPU decoder that slips or fails")
class Broken:
    """The real capture, but off by two frames or giving nothing after a seek."""
    def __init__(self, real, mode): self.real, self.mode, self.sought = real, mode, False
    def set(self, prop, value):
        self.sought = True
        return self.real.set(prop, value - 2 if self.mode == "slips" else value)
    def read(self):
        return (False, None) if self.sought and self.mode == "fails" else self.real.read()
    def __getattr__(self, name): return getattr(self.real, name)

for mode in ("slips", "fails"):
    broken = bs.Video(clip)
    broken.gpu, broken.capture = True, Broken(broken.capture, mode)
    bad = []
    for index in (200, 199, 198, 30, 31, 250):
        ok, detail = same(index, broken.at(index))
        if broken.index != index or not ok:
            bad.append(detail)
    check(f"{mode}: still the right frames, from the CPU", not bad and not broken.gpu,
          "; ".join(bad[:3]))
    broken.release()

video.at(len(truth) - 1)
check("advance stops at the end", video.advance() is None and video.index == len(truth) - 1)
check("cache stays bounded", len(video.cache) <= video.limit, f"{len(video.cache)}/{video.limit}")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)