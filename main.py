"""Image Enchanter — entry point."""
import sys
import os
import traceback


def main():
    try:
        from app.model_manifest import ensure_required_models
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt
        from ui.main_window import MainWindow

        ensure_required_models(auto_download=True)

        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        app = QApplication(sys.argv)
        app.setApplicationName("Image Enchanter")
        app.setApplicationVersion("0.1.0")

        window = MainWindow()
        window.show()
        window.raise_()
        window.activateWindow()

        sys.exit(app.exec())

    except Exception:
        err = traceback.format_exc()
        log_path = os.path.join(os.path.dirname(sys.executable), "crash.log")
        with open(log_path, "w") as f:
            f.write(err)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            if not QApplication.instance():
                _a = QApplication(sys.argv)
            QMessageBox.critical(None, "Startup Error", err[:2000])
        except Exception:
            pass
        sys.exit(1)


main()
