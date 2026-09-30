"""Run every test suite, each in its own process, and summarise.

    .venv\Scripts\python.exe tests\run_all.py [name ...]

test_studio goes first: it writes the report that test_transport and test_undo read.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = 77

suites = sorted(HERE.glob("test_*.py"), key=lambda p: (p.stem != "test_studio", p.stem))
if len(sys.argv) > 1:
    suites = [p for p in suites if any(name in p.stem for name in sys.argv[1:])]

results = []
for path in suites:
    started = time.time()
    try:
        run = subprocess.run([sys.executable, str(path)], cwd=HERE.parent, capture_output=True,
                             text=True, encoding="utf-8", errors="replace", timeout=900)
        code, output = run.returncode, run.stdout + run.stderr
    except subprocess.TimeoutExpired:
        code, output = -1, "timed out after 900s"
    state = "PASS" if code == 0 else "SKIP" if code == SKIP else "FAIL"
    results.append((path.stem, state))
    print(f"{state}  {path.stem:<16} {time.time() - started:5.1f}s", flush=True)
    if state != "PASS":
        shown = [line for line in output.splitlines()
                 if "FAIL" in line or "SKIP" in line or "Error" in line or "Traceback" in line]
        for line in (shown or output.splitlines())[-12:]:
            print("        " + line)

failed = [name for name, state in results if state == "FAIL"]
skipped = [name for name, state in results if state == "SKIP"]
print(f"\n{len(results) - len(failed) - len(skipped)} passed, {len(failed)} failed, "
      f"{len(skipped)} skipped")
sys.exit(1 if failed else 0)