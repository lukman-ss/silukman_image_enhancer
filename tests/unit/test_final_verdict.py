from app.core.verdict import get_final_verdict


def test_internal_downscale_returns_failed_verdict():
    report = {
        "performance_adapter": {
            "used": True
        },
        "comparison_to_bicubic": {
            "detail_gain_score": -37.4,
            "face_naturalness_score": 8.0,
            "perceptual_quality_score": 4.4,
            "crop_comparison": {
                "crop_pass_ratio": 0.25
            }
        }
    }

    verdict = get_final_verdict(report)

    assert verdict == "AI_FAILED_DUE_TO_INTERNAL_DOWNSCALE"


def test_low_crop_ratio_not_enhanced():
    report = {
        "performance_adapter": {
            "used": False
        },
        "comparison_to_bicubic": {
            "detail_gain_score": -20,
            "face_naturalness_score": 8.0,
            "perceptual_quality_score": 4.5,
            "crop_comparison": {
                "crop_pass_ratio": 0.25
            }
        }
    }

    verdict = get_final_verdict(report)

    assert verdict == "AI_CLEANER_BUT_NOT_SHARPER"
