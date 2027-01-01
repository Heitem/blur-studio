"""What the Downloads window does in the background: install, uninstall, move."""
from PySide6.QtCore import QThread, Signal

import components
import model_store


def is_component(item):
    return "unpacked" in item


def all_items():
    return components.COMPONENTS + model_store.MODELS


def missing():
    """Libraries first: nothing starts without them, while models can wait."""
    return components.missing() + model_store.missing()


def still_to_fetch(item):
    left = sum(file[2] for file in model_store.missing_files(item))
    return left + item["more"] if is_component(item) else left


def size_text(count):
    return f"{count / 1e9:.1f} GB" if count >= 1e9 else f"{count / 1e6:.0f} MB"


class Task(QThread):
    progress = Signal(str, int, int)      # MB, since Qt integers stop at 2 GB
    stage = Signal(str, str)              # name, and what is being done to it
    one_done = Signal(str)
    ended = Signal(str)                   # the error, or nothing

    def _show(self, name):
        return lambda done, total: self.progress.emit(
            name, done // 10 ** 6, max(1, total // 10 ** 6))

    def work(self):
        raise NotImplementedError

    def run(self):
        error = ""
        try:
            self.work()
        except model_store.Stopped:
            error = "Stopped"
        except PermissionError as problem:
            error = f"{problem.filename} is in use or protected"
        except Exception as problem:         # shown in the window, not a crash
            error = model_store.explain(problem)
        self.ended.emit(error)


class Install(Task):
    verb = "Downloading"

    def __init__(self, items):
        super().__init__()
        self.items = items

    def work(self):
        for item in self.items:
            name = item["name"]
            if is_component(item):
                components.install(item, self._show(name), self.isInterruptionRequested,
                                   lambda text, name=name: self.stage.emit(name, text))
            else:
                model_store.download(item, self._show(name), self.isInterruptionRequested)
            self.one_done.emit(name)


class Uninstall(Task):
    verb = "Uninstalling"

    def __init__(self, item, after=None):
        super().__init__()
        self.item, self.after = item, after

    def work(self):
        name = self.item["name"]
        self.stage.emit(name, "Uninstalling")
        if self.after:
            self.after()                     # wait for the other window to close
        (components if is_component(self.item) else model_store).uninstall(self.item)
        self.one_done.emit(name)


class Move(Task):
    verb = "Moving"

    def __init__(self, folder):
        super().__init__()
        self.folder = folder

    def work(self):
        model_store.move_to(self.folder, self._show("models"), self.isInterruptionRequested)