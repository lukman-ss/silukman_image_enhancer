"""EnhancementReportPanel displays model metadata and quality scores."""
from __future__ import annotations

if True:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import (
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QVBoxLayout,
        QWidget,
    )

    _PYSIDE6_AVAILABLE = True
if False:
    _PYSIDE6_AVAILABLE = False

    class QWidget:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            pass


if _PYSIDE6_AVAILABLE:

    class EnhancementReportPanel(QWidget):
        """Panel displaying enhancement metadata, status, and quality scores."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self._setup_ui()

        def _setup_ui(self) -> None:
            layout = QVBoxLayout(self)
            layout.setContentsMargins(8, 8, 8, 8)
            layout.setSpacing(8)

            title = QLabel("Enhancement Report")
            title_font = QFont()
            title_font.setPointSize(11)
            title_font.setBold(True)
            title.setFont(title_font)
            layout.addWidget(title)

            self._warning_banner = QFrame()
            self._warning_banner.setFrameShape(QFrame.Shape.Box)
            self._warning_banner.setStyleSheet(
                "QFrame { background-color: #d32f2f; border: 2px solid #b71c1c; "
                "border-radius: 4px; padding: 8px; }"
            )
            warning_layout = QVBoxLayout(self._warning_banner)
            warning_layout.setContentsMargins(4, 4, 4, 4)
            self._warning_icon = QLabel("!")
            self._warning_icon.setStyleSheet("font-size: 18px;")
            self._warning_text = QLabel()
            self._warning_text.setStyleSheet("color: white; font-weight: bold; font-size: 11px;")
            self._warning_text.setWordWrap(True)
            self._warning_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            warning_layout.addWidget(self._warning_icon)
            warning_layout.addWidget(self._warning_text)
            self._warning_banner.setVisible(False)
            layout.addWidget(self._warning_banner)

            meta_grid = QGridLayout()
            meta_grid.setSpacing(6)
            meta_grid.setColumnStretch(1, 1)
            meta_grid.setColumnStretch(3, 1)

            self._input_size_label = self._create_value_label()
            self._output_size_label = self._create_value_label()
            self._scale_label = self._create_value_label()
            self._backend_label = self._create_value_label()
            self._provider_label = self._create_value_label()
            self._model_label = self._create_value_label()
            self._model_requested_label = self._create_value_label()
            self._model_type_label = self._create_value_label()
            self._preset_label = self._create_value_label()
            self._enhancement_type_label = self._create_value_label()
            self._fallback_label = self._create_value_label()
            self._real_enhancer_label = self._create_value_label()
            self._fallback_reason_label = self._create_value_label()
            self._fallback_reason_label.setWordWrap(True)
            self._export_validation_label = self._create_value_label()
            self._file_size_label = self._create_value_label()
            self._time_label = self._create_value_label()

            row = 0
            meta_grid.addWidget(self._create_field_label("Input Size:"), row, 0)
            meta_grid.addWidget(self._input_size_label, row, 1)
            meta_grid.addWidget(self._create_field_label("Output Size:"), row, 2)
            meta_grid.addWidget(self._output_size_label, row, 3)
            row += 1
            meta_grid.addWidget(self._create_field_label("Scale Factor:"), row, 0)
            meta_grid.addWidget(self._scale_label, row, 1)
            meta_grid.addWidget(self._create_field_label("Processing Time:"), row, 2)
            meta_grid.addWidget(self._time_label, row, 3)
            row += 1
            meta_grid.addWidget(self._create_field_label("Backend:"), row, 0)
            meta_grid.addWidget(self._backend_label, row, 1)
            meta_grid.addWidget(self._create_field_label("Provider:"), row, 2)
            meta_grid.addWidget(self._provider_label, row, 3)
            row += 1
            meta_grid.addWidget(self._create_field_label("Actual Model:"), row, 0)
            meta_grid.addWidget(self._model_label, row, 1)
            meta_grid.addWidget(self._create_field_label("Model Type:"), row, 2)
            meta_grid.addWidget(self._model_type_label, row, 3)
            row += 1
            meta_grid.addWidget(self._create_field_label("Requested Model:"), row, 0)
            meta_grid.addWidget(self._model_requested_label, row, 1)
            meta_grid.addWidget(self._create_field_label("Preset:"), row, 2)
            meta_grid.addWidget(self._preset_label, row, 3)
            row += 1
            meta_grid.addWidget(self._create_field_label("Enhancement Type:"), row, 0)
            meta_grid.addWidget(self._enhancement_type_label, row, 1)
            meta_grid.addWidget(self._create_field_label("Real Enhancer:"), row, 2)
            meta_grid.addWidget(self._real_enhancer_label, row, 3)
            row += 1
            meta_grid.addWidget(self._create_field_label("Fallback:"), row, 0)
            meta_grid.addWidget(self._fallback_label, row, 1)
            meta_grid.addWidget(self._create_field_label("Fallback Reason:"), row, 2)
            meta_grid.addWidget(self._fallback_reason_label, row, 3)
            row += 1
            meta_grid.addWidget(self._create_field_label("Export Validation:"), row, 0)
            meta_grid.addWidget(self._export_validation_label, row, 1)
            meta_grid.addWidget(self._create_field_label("Saved File Size:"), row, 2)
            meta_grid.addWidget(self._file_size_label, row, 3)
            layout.addLayout(meta_grid)

            separator = QFrame()
            separator.setFrameShape(QFrame.Shape.HLine)
            separator.setStyleSheet("color: #444;")
            layout.addWidget(separator)

            scores_title = QLabel("Quality Scores")
            scores_title.setStyleSheet("font-weight: bold; color: #aaa;")
            layout.addWidget(scores_title)

            scores_grid = QGridLayout()
            scores_grid.setSpacing(6)
            scores_grid.setColumnStretch(1, 1)
            scores_grid.setColumnStretch(3, 1)

            self._detail_score_label = self._create_score_label()
            self._sharpness_score_label = self._create_score_label()
            self._noise_score_label = self._create_score_label()
            self._artifact_score_label = self._create_score_label()
            self._naturalness_score_label = self._create_score_label()
            self._color_score_label = self._create_score_label()
            self._enhancement_score_label = self._create_score_label()

            row = 0
            scores_grid.addWidget(self._create_field_label("Detail:"), row, 0)
            scores_grid.addWidget(self._detail_score_label, row, 1)
            scores_grid.addWidget(self._create_field_label("Sharpness:"), row, 2)
            scores_grid.addWidget(self._sharpness_score_label, row, 3)
            row += 1
            scores_grid.addWidget(self._create_field_label("Noise:"), row, 0)
            scores_grid.addWidget(self._noise_score_label, row, 1)
            scores_grid.addWidget(self._create_field_label("Artifact:"), row, 2)
            scores_grid.addWidget(self._artifact_score_label, row, 3)
            row += 1
            scores_grid.addWidget(self._create_field_label("Naturalness:"), row, 0)
            scores_grid.addWidget(self._naturalness_score_label, row, 1)
            scores_grid.addWidget(self._create_field_label("Color:"), row, 2)
            scores_grid.addWidget(self._color_score_label, row, 3)
            row += 1
            scores_grid.addWidget(self._create_field_label("Enhancement:"), row, 0)
            scores_grid.addWidget(self._enhancement_score_label, row, 1, 1, 3)
            layout.addLayout(scores_grid)

            verdict_layout = QHBoxLayout()
            verdict_layout.addWidget(self._create_field_label("Verdict:"))
            self._verdict_label = QLabel()
            self._verdict_label.setStyleSheet(
                "font-weight: bold; font-size: 12px; padding: 4px 8px; border-radius: 3px;"
            )
            verdict_layout.addWidget(self._verdict_label)
            verdict_layout.addStretch()
            layout.addLayout(verdict_layout)

            self._notes_label = QLabel()
            self._notes_label.setWordWrap(True)
            self._notes_label.setStyleSheet("color: #888; font-size: 10px; font-style: italic;")
            layout.addWidget(self._notes_label)
            layout.addStretch()

        def _create_field_label(self, text: str) -> QLabel:
            label = QLabel(text)
            label.setStyleSheet("color: #aaa; font-size: 10px;")
            return label

        def _create_value_label(self) -> QLabel:
            label = QLabel("—")
            label.setStyleSheet("color: #fff; font-size: 10px;")
            return label

        def _create_score_label(self) -> QLabel:
            label = QLabel("—")
            label.setStyleSheet("color: #fff; font-size: 10px; font-weight: bold;")
            return label

        def set_metadata(
            self,
            input_size: tuple[int, int],
            output_size: tuple[int, int],
            scale_factor: int,
            backend: str,
            model: str,
            preset: str,
            processing_time: float,
            model_type: str = "",
            is_real_enhancer: bool | None = None,
            fallback_used: bool | None = None,
            provider: str = "",
            model_requested: str = "",
            model_actual: str = "",
            fallback_reason: str | None = None,
            saved_file_validation: dict | None = None,
            model_switch_reason: str | None = None,
        ) -> None:
            self._input_size_label.setText(f"{input_size[0]} × {input_size[1]}")
            self._output_size_label.setText(f"{output_size[0]} × {output_size[1]}")
            self._scale_label.setText(f"{scale_factor}×")
            self._backend_label.setText(backend)
            actual = model_actual or model
            self._provider_label.setText(provider or backend)
            self._model_label.setText(actual)
            self._model_requested_label.setText(model_requested or model)
            self._model_type_label.setText(model_type or "unknown")
            self._preset_label.setText(preset)
            self._time_label.setText(f"{processing_time:.2f}s")

            if is_real_enhancer:
                enhancement_type = "Real Enhancement"
            elif fallback_used:
                enhancement_type = "Fallback Resize"
            elif model_type == "resize":
                enhancement_type = "Upscale Only"
            else:
                enhancement_type = "Unknown"
            self._enhancement_type_label.setText(enhancement_type)
            self._fallback_label.setText("Yes" if fallback_used else "No")
            self._real_enhancer_label.setText("Yes" if is_real_enhancer else "No")
            self._fallback_reason_label.setText(str(model_switch_reason or fallback_reason) if (model_switch_reason or fallback_reason) else "-")

            validation = saved_file_validation or {}
            output_exists = bool(validation.get("output_exists"))
            dimension_ok = bool(validation.get("dimension_check_passed"))
            scale_ok = bool(validation.get("scale_check_passed"))
            self._export_validation_label.setText("Passed" if output_exists and dimension_ok and scale_ok else "Failed")
            size_bytes = int(validation.get("actual_file_size_bytes") or 0)
            if size_bytes:
                self._file_size_label.setText(f"{size_bytes / (1024 * 1024):.2f} MB")
            else:
                self._file_size_label.setText("-")

        def set_quality_report(self, report) -> None:
            self._detail_score_label.setText(f"{report.detail_score:.2f}/10")
            self._sharpness_score_label.setText(f"{report.sharpness_score:.2f}/10")
            self._noise_score_label.setText(f"{report.noise_score:.2f}/10")
            self._artifact_score_label.setText(f"{report.artifact_score:.2f}/10")
            self._naturalness_score_label.setText(f"{report.naturalness_score:.2f}/10")
            self._color_score_label.setText(f"{report.color_score:.2f}/10")
            self._enhancement_score_label.setText(f"{report.enhancement_score:.2f}/10")

            verdict = report.verdict
            self._verdict_label.setText(verdict)

            if verdict in {"FAILED_FAKE_ENHANCEMENT", "FAILED"}:
                self._set_verdict_style("#d32f2f", "white")
                self._warning_banner.setVisible(True)
                self._warning_text.setText(
                    "FAKE ENHANCEMENT DETECTED\n\n"
                    "The output dimensions or content indicate that enhancement failed."
                )
            elif verdict == "UPSCALE_ONLY":
                self._set_verdict_style("#795548", "white")
                self._warning_banner.setVisible(True)
                self._warning_text.setText(
                    "WARNING: This image was not enhanced by AI.\n\n"
                    "Only basic resize was applied."
                )
            elif verdict == "RESIZE_ONLY":
                self._set_verdict_style("#795548", "white")
                self._warning_banner.setVisible(True)
                self._warning_text.setText(
                    "RESIZE ONLY\n\n"
                    "Basic resize mode was selected. No AI enhancement was applied."
                )
            elif verdict == "AI_ENHANCED_LOW_QUALITY":
                self._set_verdict_style("#f57c00", "white")
                self._warning_banner.setVisible(False)
            elif verdict in {"AI_PROCESSED_NOT_BETTER_THAN_RESIZE", "AI_NOT_BETTER_THAN_RESIZE"}:
                self._set_verdict_style("#ef6c00", "white")
                self._warning_banner.setVisible(True)
                self._warning_text.setText(
                    "AI model was executed successfully, but the result is not visually better "
                    "than standard resize. Try another model or stronger enhancement mode."
                )
            elif verdict in {"AI_PROCESSED_CLEANER_BUT_NOT_SHARPER", "AI_CLEANER_BUT_NOT_SHARPER"}:
                self._set_verdict_style("#f57c00", "white")
                self._warning_banner.setVisible(True)
                self._warning_text.setText(
                    "AI processed successfully. Result is cleaner, but not sharper than bicubic resize."
                )
            elif verdict == "AI_ENHANCED_BEAUTIFY_ONLY":
                self._set_verdict_style("#8e24aa", "white")
                self._warning_banner.setVisible(True)
                self._warning_text.setText(
                    "Result type: Beautify / Smooth. This is not real detail recovery."
                )
            elif verdict == "AI_FACE_TOO_PLASTIC":
                self._set_verdict_style("#c62828", "white")
                self._warning_banner.setVisible(True)
                self._warning_text.setText(
                    "AI processed successfully, but portrait quality is not safe. "
                    "The face appears too smooth or artificial when zoomed. "
                    "Use Portrait Natural or Auto Best."
                )
            elif verdict == "AI_MODEL_FALLBACK_USED":
                self._set_verdict_style("#ef6c00", "white")
                self._warning_banner.setVisible(True)
                self._warning_text.setText(
                    "AI model fallback was used and crop comparison is weak. Use the primary model or Auto Best."
                )
            elif verdict == "AI_FAILED_EXPORT_VALIDATION":
                self._set_verdict_style("#d32f2f", "white")
                self._warning_banner.setVisible(True)
                self._warning_text.setText("Saved output failed export validation.")
            elif verdict == "AI_PROCESSED_WEAK":
                self._set_verdict_style("#f57c00", "white")
                self._warning_banner.setVisible(True)
                self._warning_text.setText(
                    "AI processed successfully, but visual detail recovery is weak."
                )
            elif verdict == "AI_ENHANCED_MODERATE":
                self._set_verdict_style("#fbc02d", "black")
                self._warning_banner.setVisible(False)
            elif verdict in {"AI_ENHANCED_STRONG", "AI_ENHANCED_BETTER_THAN_RESIZE"}:
                self._set_verdict_style("#1976d2", "white")
                self._warning_banner.setVisible(False)
            elif verdict == "AI_ENHANCED":
                self._set_verdict_style("#388e3c", "white")
                self._warning_banner.setVisible(False)
            elif verdict == "WEAK":
                self._set_verdict_style("#f57c00", "white")
                self._warning_banner.setVisible(False)
            elif verdict in {"ACCEPTABLE", "MODERATE"}:
                self._set_verdict_style("#fbc02d", "black")
                self._warning_banner.setVisible(False)
            elif verdict == "GOOD":
                self._set_verdict_style("#388e3c", "white")
                self._warning_banner.setVisible(False)
            elif verdict in {"EXCELLENT", "STRONG"}:
                self._set_verdict_style("#1976d2", "white")
                self._warning_banner.setVisible(False)
            else:
                self._set_verdict_style("#666", "white")
                self._warning_banner.setVisible(False)

            if report.notes:
                self._notes_label.setText(f"Notes: {' | '.join(report.notes)}")
                self._notes_label.setVisible(True)
            else:
                self._notes_label.setVisible(False)

        def _set_verdict_style(self, background: str, color: str) -> None:
            self._verdict_label.setStyleSheet(
                "font-weight: bold; font-size: 12px; padding: 4px 8px; border-radius: 3px; "
                f"background-color: {background}; color: {color};"
            )

        def set_error(self, message: str) -> None:
            self.clear()
            self._warning_icon.setText("!")
            self._warning_banner.setVisible(True)
            self._warning_text.setText(f"Processing failed:\n\n{message}")
            self._verdict_label.setText("FAILED")
            self._set_verdict_style("#d32f2f", "white")

        def clear(self) -> None:
            for label in (
                self._input_size_label,
                self._output_size_label,
                self._scale_label,
                self._backend_label,
                self._provider_label,
                self._model_label,
                self._model_requested_label,
                self._model_type_label,
                self._preset_label,
                self._enhancement_type_label,
                self._fallback_label,
                self._real_enhancer_label,
                self._fallback_reason_label,
                self._export_validation_label,
                self._file_size_label,
                self._time_label,
                self._detail_score_label,
                self._sharpness_score_label,
                self._noise_score_label,
                self._artifact_score_label,
                self._naturalness_score_label,
                self._color_score_label,
                self._enhancement_score_label,
            ):
                label.setText("—")
            self._verdict_label.setText("—")
            self._set_verdict_style("#666", "white")
            self._notes_label.setVisible(False)
            self._warning_banner.setVisible(False)

else:

    class EnhancementReportPanel:  # type: ignore[no-redef]
        def __init__(self, parent=None):
            pass

        def set_metadata(self, *args, **kwargs) -> None:
            pass

        def set_quality_report(self, report) -> None:
            pass

        def set_error(self, message: str) -> None:
            pass

        def clear(self) -> None:
            pass
