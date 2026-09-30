"""A crash under pythonw has no console, so the log is the only witness.

Each case runs in its own process: one raises in a slot, one dies the way the studio
used to (a running QThread destroyed), and the next start has to notice.
"""
import subprocess
import sys
import time

import _support

LOG = _support.WORK / "crash_test.log"


def child(case):
    from PySide6.QtCore import QThread, QTimer
    from PySide6.QtWidgets import QApplication
    import blur_studio as bs

    stream, crashed = bs.open_crash_log(LOG)
    print("CRASHED_BEFORE", crashed, flush=True)
    if case == "reopen":
        stream.write("=== closed\n")
        return
    bs.log_qt_messages(stream)
    app = QApplication.instance() or QApplication(sys.argv)
    QTimer.singleShot(0, lambda: 1 / 0)          # an exception inside a Qt slot
    for _ in range(20):
        app.processEvents()
        time.sleep(0.01)

    class Sleeper(QThread):
        def run(self):
            time.sleep(5)
    # PySide holds a running thread itself, so it is destroyed - and Qt aborts -
    # when the interpreter exits under it
    Sleeper().start()
    time.sleep(0.1)


if len(sys.argv) > 1:
    child(sys.argv[1])
    sys.exit(0)

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def run(case):
    return subprocess.run([sys.executable, __file__, case], capture_output=True, text=True,
                          timeout=120)


for stale in (LOG, LOG.with_name(LOG.name + ".old")):
    stale.unlink(missing_ok=True)

print("\n-- a session that dies")
first = run("crash")
text = LOG.read_text(encoding="utf-8") if LOG.exists() else ""
check("a fresh log does not report an earlier crash", "CRASHED_BEFORE False" in first.stdout)
check("the process died the way the studio did", first.returncode & 0xFFFFFFFF == 0xC0000409,
      f"exit 0x{first.returncode & 0xFFFFFFFF:08X}")
check("the session start is logged", "=== started" in text)
check("an exception in a slot is logged with its traceback",
      "unhandled ZeroDivisionError" in text and "Traceback" in text)
check("Qt's fatal message is logged before the abort",
      "Qt FATAL: QThread: Destroyed while thread" in text)

print("\n-- the next start")
second = run("reopen")
check("notices the previous session never closed", "CRASHED_BEFORE True" in second.stdout)
third = run("reopen")
check("a session that closed properly is not reported", "CRASHED_BEFORE False" in third.stdout)

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)