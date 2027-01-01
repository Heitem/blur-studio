"""First start: when a library or tool is missing, open only the Downloads window.

Runs before anything heavy is imported, so it needs nothing but the window toolkit.
Uninstalling a library happens here too, as Windows will not delete one in use.
"""
import ctypes
import subprocess
import sys
from pathlib import Path


def reopen(arguments=()):
    script = Path(__file__).resolve().with_name("blur_studio.py")
    subprocess.Popen([sys.executable, str(script), *arguments], cwd=str(script.parent))


def _wait_for(process_id):
    """Until that Blur Studio has closed and let go of its files."""
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x00100000, False, process_id)      # SYNCHRONIZE
    if handle:
        closed = kernel.WaitForSingleObject(handle, 120_000) == 0
        kernel.CloseHandle(handle)
        if not closed:
            raise OSError("The other Blur Studio window is still open - close it first")


def _argument(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv[:-1] else None


def run_if_needed():
    import components
    components.use_tools()
    going = next((one for one in components.COMPONENTS
                  if one["name"] == _argument("--uninstall")), None)
    if not going and not components.missing():
        return
    from PySide6.QtWidgets import QApplication
    import studio_theme as theme
    from studio_models import ModelsDialog

    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName("Blur Studio")
    theme.apply(application)
    window = ModelsDialog(first_start=True)
    if going:
        other = _argument("--after")
        window.uninstall(going, after=lambda: _wait_for(int(other)) if other else None,
                         ask=False)
    accepted = window.exec()
    window.shut_down()
    if accepted:
        reopen()        # a fresh process, to import what was installed just now
    sys.exit(0)