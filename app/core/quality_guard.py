"""Portrait quality guard helpers."""
from __future__ import annotations


def anti_plastic_face_guard(metrics: dict) -> tuple[bool, list[str]]:
    """Reject portrait output that looks too smooth, flat, or artificial."""
    reasons: list[str] = []

    skin_texture_loss = float(metrics.get("skin_texture_loss_score", 0) or 0)
    face_flatness = float(metrics.get("face_flatness_score", 0) or 0)
    skin_smoothing = float(metrics.get("skin_smoothing_score", 0) or 0)
    eye_sharpness = float(metrics.get("eye_sharpness_score", 0) or 0)
    face_naturalness = float(metrics.get("face_naturalness_score", 10) or 10)

    if skin_texture_loss > 5.5:
        reasons.append("skin texture loss is too high")
    if face_flatness > 5.0:
        reasons.append("face looks too flat")
    if skin_smoothing > 5.0:
        reasons.append("skin smoothing is too high")
    if eye_sharpness < 5.0:
        reasons.append("eye sharpness is too low")
    if face_naturalness < 7.5:
        reasons.append("face naturalness is too low")

    return len(reasons) == 0, reasons
