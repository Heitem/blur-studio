"""A worker that lingers after reporting must not take the app down with it.

The studio used to abort when the UI dropped a QThread whose run() had reported but
not yet returned. That is a race, so each case makes run() linger 200ms to force the
bad ordering, and runs in its own process because the failure is an abort.
"""
import subprocess
import sys
import time

import _support

BOX = [500.0, 500.0, 620.0, 540.0]


def child(case):
    from PySide6.QtCore import qInstallMessageHandler
    from PySide6.QtWidgets import QApplication
    import blur_studio as bs

    qInstallMessageHandler(
        lambda mode, context, message: "QThread" in message and print("Qt:", message, flush=True))
    for cls in (bs.Snap, bs.Command):
        def lingering(self, _original=cls.run):
            _original(self)
            time.sleep(0.2)
        cls.run = lingering

    app = QApplication.instance() or QApplication(sys.argv)
    w = bs.Studio()
    w.video = bs.Video(_support.clip())
    w.regions.blank(w.video)
    w.show_index(100)
    if case == "close":                 # close while a mark is still being followed
        w.snap_at(0, 0, box=BOX)
        w.close()
        busy = lambda: False
    elif case == "snap":
        w.snap_at(0, 0, box=BOX)
        busy = lambda: w.snapper is not None
    else:
        w._start(["--help"], "Help")
        busy = lambda: w.job is not None
    deadline = time.time() + 120
    while busy() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    for _ in range(50):                 # outlive the lingering run()
        app.processEvents()
        time.sleep(0.01)
    print("SURVIVED", flush=True)


if len(sys.argv) > 1:
    child(sys.argv[1])
    sys.exit(0)

fails = []
for case in ("snap", "job", "close"):
    run = subprocess.run([sys.executable, __file__, case], capture_output=True, text=True,
                         timeout=300)
    ok = run.returncode == 0 and "SURVIVED" in run.stdout
    said = " ".join(line for line in run.stdout.splitlines() if line.startswith("Qt:"))
    print(f"  {'PASS' if ok else 'FAIL'}  {case} finishes without aborting  "
          f"exit 0x{run.returncode & 0xFFFFFFFF:08X} {said}")
    if not ok:
        fails.append(case)

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)