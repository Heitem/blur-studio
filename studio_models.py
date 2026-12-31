"""The Models window: what Blur Studio needs, and a button to fetch what is missing."""
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout

import model_store
from studio_widgets import tool_button


def megabytes(count):
    return f"{count / 1e6:.0f} MB"


class Download(QThread):
    progress = Signal(str, int, int)      # MB, since Qt integers stop at 2 GB
    installed = Signal(str)
    ended = Signal(str)                   # the error, or nothing

    def __init__(self, models):
        super().__init__()
        self.models = models

    def run(self):
        error = ""
        try:
            for model in self.models:
                name = model["name"]
                model_store.download(
                    model, lambda done, total: self.progress.emit(
                        name, done // 10 ** 6, max(1, total // 10 ** 6)),
                    self.isInterruptionRequested)
                self.installed.emit(name)
        except model_store.Stopped:
            error = "Stopped - download again to carry on"
        except Exception as problem:         # shown in the window, not a crash
            error = model_store.explain(problem)
        self.ended.emit(error)


class ModelsDialog(QDialog):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Models")
        self.setMinimumWidth(520)
        self.worker = None
        self.rows = {}
        whole = QVBoxLayout(self)
        whole.setContentsMargins(18, 16, 18, 14)
        whole.setSpacing(12)
        intro = QLabel("The models Blur Studio uses.")
        intro.setObjectName("dim")
        whole.addWidget(intro)

        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(12)
        grid.setColumnStretch(1, 1)
        for row, model in enumerate(model_store.MODELS):
            name = QLabel(model["name"])
            name.setObjectName("heading")
            detail = QLabel(f"{model['detail']}, {megabytes(model_store.size(model))}")
            detail.setObjectName("dim")
            state = QLabel()
            bar = QProgressBar()
            bar.setFixedSize(150, 14)
            bar.setVisible(False)
            grid.addWidget(name, row, 0)
            grid.addWidget(detail, row, 1)
            grid.addWidget(state, row, 2, Qt.AlignRight)
            grid.addWidget(bar, row, 2, Qt.AlignRight)
            self.rows[model["name"]] = (state, bar)
        whole.addLayout(grid)

        line = QFrame()
        line.setObjectName("divider")
        line.setFixedHeight(1)
        whole.addWidget(line)
        self.message = QLabel()
        self.message.setObjectName("dim")
        self.message.setWordWrap(True)
        self.download_button = tool_button("Download", slot=self.start, name="primary")
        self.stop_button = tool_button("Stop", "stop", slot=self.stop)
        bottom = QHBoxLayout()
        bottom.addWidget(self.message, 1)
        bottom.addWidget(self.stop_button)
        bottom.addWidget(self.download_button)
        whole.addLayout(bottom)
        self.refresh()

    def refresh(self):
        lacking = model_store.missing()
        names = {model["name"] for model in lacking}
        for name, (state, bar) in self.rows.items():
            bar.setVisible(False)
            state.setVisible(True)
            state.setText("Missing" if name in names else "Installed")
            state.setStyleSheet("color: #ffaa3c;" if name in names else "color: #6fd98a;")
        busy = self.worker is not None
        self.stop_button.setVisible(busy)
        self.download_button.setVisible(bool(lacking) and not busy)
        need = sum(file[2] for model in lacking for file in model_store.missing_files(model))
        self.download_button.setText(f"Download missing ({megabytes(need)})")
        self.message.setText("" if lacking else "Everything is installed.")

    def start(self):
        if self.worker:
            return
        self.worker = Download(model_store.missing())
        self.worker.progress.connect(self.show_progress)
        self.worker.installed.connect(self.one_installed)
        self.worker.ended.connect(self.finished_all)
        self.worker.start()
        self.refresh()

    def stop(self):
        if self.worker:
            self.message.setText("Stopping...")
            self.worker.requestInterruption()

    def show_progress(self, name, done, total):
        state, bar = self.rows[name]
        state.setVisible(False)
        bar.setVisible(True)
        bar.setRange(0, total)
        bar.setValue(done)
        self.message.setText(f"Downloading {name.lower()}: {done} of {total} MB")

    def one_installed(self, _name):
        self.refresh()
        self.changed.emit()

    def finished_all(self, error):
        self.worker.wait()
        self.worker = None
        self.refresh()
        if error:
            self.message.setText(error)

    def shut_down(self):
        """Stop a download before the app closes; it carries on next time."""
        if self.worker:
            self.worker.requestInterruption()
            self.worker.wait()