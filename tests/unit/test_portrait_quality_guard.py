from app.core.quality_guard import anti_plastic_face_guard


def test_anti_plastic_guard_rejects_bad_face_metrics():
    metrics = {
        "skin_texture_loss_score": 6.6224,
        "face_flatness_score": 5.655,
        "skin_smoothing_score": 5.5418,
        "eye_sharpness_score": 4.1871,
        "face_naturalness_score": 6.3012,
    }

    passed, reasons = anti_plastic_face_guard(metrics)

    assert passed is False
    assert "skin texture loss is too high" in reasons
    assert "face looks too flat" in reasons
    assert "skin smoothing is too high" in reasons
    assert "eye sharpness is too low" in reasons
    assert "face naturalness is too low" in reasons
