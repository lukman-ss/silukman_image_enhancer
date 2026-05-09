"""SettingsPanel - backend, scale, enhancement mode, preset, tile, export config.

Task 5.4:
  - Backend: QComboBox (ONNX CPU, ONNX DirectML, PyTorch CUDA)
  - Scale Factor: QComboBox (1x, 2x, 4x, 8x)
  - Enhancement Mode: QComboBox (all EnhancementMode values)
  - Preset: QComboBox (all 9 presets from PresetRegistry)
  - Tile Config: QCheckBox (Auto Tile), QSpinBox (Tile Size), QSpinBox (Overlap)
  - Export: QComboBox (format), QLineEdit (output folder), QComboBox (naming mode)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from app.models import (
    EnhancementMode,
    ExportConfig,
    NamingMode,
    OutputFormat,
    ProcessingMode,
    TileConfig,
)
from app.preset_registry import PresetRegistry

if True:
    from PySide6.QtWidgets import (
        QWidget,
        QVBoxLayout,
        QHBoxLayout,
        QFormLayout,
        QGroupBox,
        QComboBox,
        QCheckBox,
        QSpinBox,
        QLineEdit,
        QPushButton,
        QLabel,
        QFileDialog,
        QSizePolicy,
        QScrollArea,
        QFrame,
    )
    from PySide6.QtCore import Qt, Signal, QProcess

    _PYSIDE6_AVAILABLE = True  # always True
if False:
    _PYSIDE6_AVAILABLE = False

    class Signal:  # type: ignore[no-redef]
        def __init__(self, *args: object) -> None:
            self._callbacks: list = []

        def emit(self, *args: object) -> None:
            for cb in self._callbacks:
                try:
                    cb(*args)
                except Exception:
                    pass

        def connect(self, callback: object) -> None:
            self._callbacks.append(callback)

    class QWidget:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            pass


_BACKEND_OPTIONS = [
    ("OpenCV SR (EDSR)", "opencv_sr"),
    ("AMD GPU (DirectML)", "onnx_directml"),
    ("ONNX CPU", "onnx_cpu"),
    ("PyTorch CUDA", "pytorch_cuda"),
]

_DISABLED_BACKEND_REASONS = {
    "pytorch_cuda": "Disabled for release: backend was SKIP in the backend-preset matrix.",
}

_DISABLED_PRESET_REASONS = {
    "Product HD": "Disabled for manual selection: incompatible with the release general-photo matrix.",
    "Portrait HD": "Disabled for manual selection: incompatible with the release general-photo matrix.",
    "Text Safe": "Disabled for manual selection: incompatible with the release general-photo matrix.",
    "Text Sharp": "Disabled for manual selection: incompatible with the release general-photo matrix.",
    "Anime Clean": "Disabled for manual selection: incompatible with the release general-photo matrix.",
    "Portrait Natural": "Disabled for manual selection: incompatible with the release general-photo matrix.",
    "Portrait Beautify": "Disabled for manual selection: incompatible with the release general-photo matrix.",
    "Product Detail": "Disabled for manual selection: incompatible with the release general-photo matrix.",
    "Text/Object Sharp": "Disabled for manual selection: incompatible with the release general-photo matrix.",
}

_SCALE_OPTIONS = [("1x", 1), ("2x", 2), ("4x", 4), ("8x", 8)]

_FORMAT_OPTIONS = [
    ("JPG", OutputFormat.JPG),
    ("PNG", OutputFormat.PNG),
    ("WEBP", OutputFormat.WEBP),
    ("TIFF", OutputFormat.TIFF),
]

_PROCESSING_MODE_OPTIONS = [
    ("AI Enhance", ProcessingMode.AI_ENHANCE),
    ("AI Denoise + Upscale", ProcessingMode.AI_DENOISE_UPSCALE),
    ("AI Face Restore", ProcessingMode.AI_FACE_RESTORE),
    ("AI Photo Restore", ProcessingMode.AI_PHOTO_RESTORE),
    ("Resize Only", ProcessingMode.RESIZE_ONLY),
    ("Preview", ProcessingMode.PREVIEW),
]

_NAMING_OPTIONS = [
    ("Original + Suffix", NamingMode.SUFFIX),
    ("Original + Timestamp", NamingMode.TIMESTAMP),
    ("Custom Pattern", NamingMode.CUSTOM_PATTERN),
]


if _PYSIDE6_AVAILABLE:
    def _disable_combo_item(combo: QComboBox, index: int, reason: str) -> None:
        combo.setItemData(index, reason, Qt.ItemDataRole.ToolTipRole)
        item = combo.model().item(index)
        if item is not None:
            item.setEnabled(False)
            item.setToolTip(reason)


    class SettingsPanel(QWidget):
        """Settings panel for all processing and export configuration.

        Signals:
            backend_changed(str): backend_type string
            scale_changed(int): scale factor value
            mode_changed(EnhancementMode)
            preset_changed(str): preset name
            tile_config_changed(TileConfig)
            export_config_changed(ExportConfig)
            scale_8x_selected(): emitted when user selects 8x scale (Req 5.4)
        """

        backend_changed = Signal(str)
        scale_changed = Signal(int)
        mode_changed = Signal(object)
        processing_mode_changed = Signal(object)
        strict_ai_mode_changed = Signal(bool)
        preset_changed = Signal(str)
        tile_config_changed = Signal(object)
        export_config_changed = Signal(object)
        scale_8x_selected = Signal()

        def __init__(self, preset_registry: Optional[PresetRegistry] = None, parent=None):
            super().__init__(parent)
            self._preset_registry = preset_registry or PresetRegistry()
            self._setup_ui()

        def _setup_ui(self) -> None:
            outer = QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)

            # Scrollable content
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)

            content = QWidget()
            layout = QVBoxLayout(content)
            layout.setContentsMargins(8, 8, 8, 8)
            layout.setSpacing(8)

            layout.addWidget(self._build_processing_group())
            layout.addWidget(self._build_tile_group())
            layout.addWidget(self._build_export_group())
            layout.addStretch()

            scroll.setWidget(content)
            outer.addWidget(scroll)

        # ------------------------------------------------------------------
        # Group builders
        # ------------------------------------------------------------------

        def _build_processing_group(self) -> QGroupBox:
            group = QGroupBox("Processing")
            form = QFormLayout(group)
            form.setSpacing(6)

            # Backend
            self._backend_combo = QComboBox()
            for label, value in _BACKEND_OPTIONS:
                self._backend_combo.addItem(label, value)
                reason = _DISABLED_BACKEND_REASONS.get(value)
                if reason:
                    _disable_combo_item(self._backend_combo, self._backend_combo.count() - 1, reason)
            self._backend_combo.currentIndexChanged.connect(self._on_backend_changed)
            form.addRow("Backend:", self._backend_combo)

            # Scale Factor
            self._scale_combo = QComboBox()
            for label, value in _SCALE_OPTIONS:
                self._scale_combo.addItem(label, value)
            self._scale_combo.setCurrentIndex(1)  # default 2x
            self._scale_combo.currentIndexChanged.connect(self._on_scale_changed)
            form.addRow("Scale Factor:", self._scale_combo)

            # Enhancement Mode
            self._mode_combo = QComboBox()
            for mode in EnhancementMode:
                self._mode_combo.addItem(mode.value.replace("_", " ").title(), mode)
            self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
            form.addRow("Enhancement Mode:", self._mode_combo)

            # Processing Mode
            self._processing_mode_combo = QComboBox()
            for label, value in _PROCESSING_MODE_OPTIONS:
                self._processing_mode_combo.addItem(label, value)
            self._processing_mode_combo.currentIndexChanged.connect(self._on_processing_mode_changed)
            form.addRow("Processing Mode:", self._processing_mode_combo)

            # Strict AI Mode
            self._strict_ai_check = QCheckBox("Strict AI Mode")
            self._strict_ai_check.setChecked(True)
            self._strict_ai_check.toggled.connect(self._on_strict_ai_mode_changed)
            form.addRow("", self._strict_ai_check)

            # Preset
            self._preset_combo = QComboBox()
            for preset in self._preset_registry.list_all():
                self._preset_combo.addItem(preset.name, preset.name)
                reason = _DISABLED_PRESET_REASONS.get(preset.name)
                if reason:
                    _disable_combo_item(self._preset_combo, self._preset_combo.count() - 1, reason)
            self._preset_combo.currentIndexChanged.connect(self._on_preset_changed)
            form.addRow("Preset:", self._preset_combo)

            self._model_status_label = QLabel()
            self._model_status_label.setWordWrap(True)
            self._model_status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            form.addRow("Model Status:", self._model_status_label)

            model_buttons = QHBoxLayout()
            self._refresh_models_btn = QPushButton("Refresh Model Status")
            self._download_models_btn = QPushButton("Download Missing Models")
            self._force_models_btn = QPushButton("Force Redownload Models")
            self._refresh_models_btn.clicked.connect(self._refresh_model_status)
            self._download_models_btn.clicked.connect(self._on_download_missing_models)
            self._force_models_btn.clicked.connect(self._on_force_redownload_models)
            model_buttons.addWidget(self._refresh_models_btn)
            model_buttons.addWidget(self._download_models_btn)
            model_buttons.addWidget(self._force_models_btn)
            form.addRow("", model_buttons)
            self._model_download_process: QProcess | None = None
            self._refresh_model_status()

            return group

        def _build_tile_group(self) -> QGroupBox:
            group = QGroupBox("Tile Configuration")
            form = QFormLayout(group)
            form.setSpacing(6)

            # Auto Tile
            self._auto_tile_check = QCheckBox("Auto Tile")
            self._auto_tile_check.setChecked(True)
            self._auto_tile_check.toggled.connect(self._on_tile_config_changed)
            self._auto_tile_check.toggled.connect(self._update_tile_controls_state)
            form.addRow("", self._auto_tile_check)

            # Tile Size
            self._tile_size_spin = QSpinBox()
            self._tile_size_spin.setRange(128, 2048)
            self._tile_size_spin.setSingleStep(64)
            self._tile_size_spin.setValue(512)
            self._tile_size_spin.setSuffix(" px")
            self._tile_size_spin.setEnabled(False)
            self._tile_size_spin.valueChanged.connect(self._on_tile_config_changed)
            form.addRow("Tile Size:", self._tile_size_spin)

            # Overlap
            self._overlap_spin = QSpinBox()
            self._overlap_spin.setRange(16, 256)
            self._overlap_spin.setSingleStep(8)
            self._overlap_spin.setValue(32)
            self._overlap_spin.setSuffix(" px")
            self._overlap_spin.setEnabled(False)
            self._overlap_spin.valueChanged.connect(self._on_tile_config_changed)
            form.addRow("Overlap:", self._overlap_spin)

            return group

        def _build_export_group(self) -> QGroupBox:
            group = QGroupBox("Export")
            form = QFormLayout(group)
            form.setSpacing(6)

            # Output Format
            self._format_combo = QComboBox()
            for label, value in _FORMAT_OPTIONS:
                self._format_combo.addItem(label, value)
            self._format_combo.currentIndexChanged.connect(self._on_export_config_changed)
            form.addRow("Format:", self._format_combo)

            # Output Folder
            folder_row = QHBoxLayout()
            self._output_folder_edit = QLineEdit()
            self._output_folder_edit.setPlaceholderText("Same as input folder (leave blank)")
            self._output_folder_edit.textChanged.connect(self._on_export_config_changed)
            self._browse_btn = QPushButton("Browse...")
            self._browse_btn.setFixedWidth(70)
            self._browse_btn.clicked.connect(self._on_browse_folder)
            self._same_input_btn = QPushButton("Same Input")
            self._same_input_btn.setFixedWidth(90)
            self._same_input_btn.clicked.connect(self._on_same_input_folder)
            folder_row.addWidget(self._output_folder_edit)
            folder_row.addWidget(self._browse_btn)
            folder_row.addWidget(self._same_input_btn)
            form.addRow("Output Folder:", folder_row)

            # Naming Mode
            self._naming_combo = QComboBox()
            for label, value in _NAMING_OPTIONS:
                self._naming_combo.addItem(label, value)
            self._naming_combo.currentIndexChanged.connect(self._on_export_config_changed)
            form.addRow("Naming Mode:", self._naming_combo)

            return group

        # ------------------------------------------------------------------
        # Public API - read current config
        # ------------------------------------------------------------------

        def get_backend_type(self) -> str:
            return self._backend_combo.currentData() or "onnx_cpu"

        def get_scale_factor(self) -> int:
            return self._scale_combo.currentData() or 2

        def get_enhancement_mode(self) -> EnhancementMode:
            return self._mode_combo.currentData() or EnhancementMode.PHOTO

        def get_processing_mode(self) -> ProcessingMode:
            return self._processing_mode_combo.currentData() or ProcessingMode.AI_ENHANCE

        def get_strict_ai_mode(self) -> bool:
            return self._strict_ai_check.isChecked()

        def get_preset_name(self) -> str:
            return self._preset_combo.currentData() or "Fast Upscale"

        def get_tile_config(self) -> TileConfig:
            return TileConfig(
                auto_tile=self._auto_tile_check.isChecked(),
                tile_size=self._tile_size_spin.value(),
                overlap=self._overlap_spin.value(),
            )

        def get_export_config(self) -> ExportConfig:
            folder_text = self._output_folder_edit.text().strip()
            output_folder = Path(folder_text) if folder_text else None
            return ExportConfig(
                output_format=self._format_combo.currentData() or OutputFormat.JPG,
                output_folder=output_folder,
                naming_mode=self._naming_combo.currentData() or NamingMode.SUFFIX,
            )

        # ------------------------------------------------------------------
        # Signal handlers
        # ------------------------------------------------------------------

        def _on_backend_changed(self) -> None:
            self.backend_changed.emit(self.get_backend_type())

        def _on_scale_changed(self) -> None:
            scale = self.get_scale_factor()
            self.scale_changed.emit(scale)
            if scale == 8:
                self.scale_8x_selected.emit()

        def _on_mode_changed(self) -> None:
            self.mode_changed.emit(self.get_enhancement_mode())

        def _on_processing_mode_changed(self) -> None:
            self.processing_mode_changed.emit(self.get_processing_mode())

        def _on_strict_ai_mode_changed(self, checked: bool) -> None:
            self.strict_ai_mode_changed.emit(checked)

        def _on_preset_changed(self) -> None:
            self.preset_changed.emit(self.get_preset_name())

        def _on_tile_config_changed(self) -> None:
            self.tile_config_changed.emit(self.get_tile_config())

        def _on_export_config_changed(self) -> None:
            self.export_config_changed.emit(self.get_export_config())

        def _update_tile_controls_state(self, auto: bool) -> None:
            self._tile_size_spin.setEnabled(not auto)
            self._overlap_spin.setEnabled(not auto)

        def _on_browse_folder(self) -> None:
            folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
            if folder:
                self._output_folder_edit.setText(folder)

        def _on_same_input_folder(self) -> None:
            self._output_folder_edit.clear()

        def _refresh_model_status(self) -> None:
            try:
                from app.model_manifest import model_readiness_summary

                summary = model_readiness_summary()
                important = [
                    "swinir_realworld_x2_onnx",
                    "realesrgan_general_x2_via_x4_onnx",
                    "realesrgan_photo_x2_via_x4_onnx",
                    "realesrgan_anime_x4_onnx",
                    "opencv_edsr_x2",
                    "opencv_edsr_x4",
                ]
                lines = []
                for model_id in important:
                    item = summary.get(model_id)
                    if not item:
                        continue
                    status = "Ready" if item["valid"] else "Missing"
                    required = " required" if item["required"] else ""
                    lines.append(f"- {item['name']}: {status}{required}")
                self._model_status_label.setText("\n".join(lines) if lines else "No model manifest entries found.")
            except Exception as exc:  # noqa: BLE001
                self._model_status_label.setText(f"Model status unavailable: {exc}")

        def _on_download_missing_models(self) -> None:
            self._run_model_downloader(["--required-only"])

        def _on_force_redownload_models(self) -> None:
            self._run_model_downloader(["--force"])

        def _run_model_downloader(self, args: list[str]) -> None:
            if self._model_download_process is not None:
                state = self._model_download_process.state()
                if state != QProcess.ProcessState.NotRunning:
                    self._model_status_label.setText("Model download is already running.")
                    return

            from app.model_manifest import PROJECT_ROOT

            script = PROJECT_ROOT / "app" / "scripts" / "download_models.py"
            process = QProcess(self)
            process.setProgram(sys.executable)
            process.setArguments([str(script), *args])
            process.setWorkingDirectory(str(PROJECT_ROOT))
            process.finished.connect(self._on_model_download_finished)
            process.errorOccurred.connect(self._on_model_download_error)
            self._model_download_process = process
            self._model_status_label.setText("Model download started...")
            process.start()

        def _on_model_download_finished(self, *args) -> None:
            self._model_download_process = None
            self._refresh_model_status()

        def _on_model_download_error(self, error) -> None:
            self._model_status_label.setText(f"Model download failed to start: {error}")
            self._model_download_process = None

else:
    class SettingsPanel:  # type: ignore[no-redef]
        """Stub SettingsPanel for environments without PySide6."""

        backend_changed = Signal(str)
        scale_changed = Signal(int)
        mode_changed = Signal(object)
        processing_mode_changed = Signal(object)
        strict_ai_mode_changed = Signal(bool)
        preset_changed = Signal(str)
        tile_config_changed = Signal(object)
        export_config_changed = Signal(object)
        scale_8x_selected = Signal()

        def __init__(self, preset_registry=None, parent=None):
            self._preset_registry = preset_registry or PresetRegistry()

        def get_backend_type(self) -> str:
            return "opencv_sr"

        def get_scale_factor(self) -> int:
            return 2

        def get_enhancement_mode(self) -> EnhancementMode:
            return EnhancementMode.PHOTO

        def get_preset_name(self) -> str:
            return "Fast Upscale"

        def get_tile_config(self) -> TileConfig:
            return TileConfig()

        def get_processing_mode(self) -> ProcessingMode:
            return ProcessingMode.AI_ENHANCE

        def get_strict_ai_mode(self) -> bool:
            return True

        def get_export_config(self) -> ExportConfig:
            return ExportConfig(
                output_format=OutputFormat.JPG,
                output_folder=None,
                naming_mode=NamingMode.SUFFIX,
            )
