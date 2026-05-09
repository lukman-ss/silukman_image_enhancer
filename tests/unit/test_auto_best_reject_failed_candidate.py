from app.core.auto_best import select_auto_best


def test_auto_best_rejects_candidate_with_low_crop_pass_ratio():
    candidates = [
        {
            "preset": "Portrait Natural",
            "report": {
                "performance_adapter": {
                    "used": False
                },
                "comparison_to_bicubic": {
                    "perceptual_quality_score": 4.4,
                    "crop_comparison": {
                        "crop_pass_ratio": 0.25
                    },
                    "anti_plastic_face_guard": {
                        "passed": True
                    }
                }
            }
        }
    ]

    result = select_auto_best(candidates)

    assert result["selected"] is None
    assert result["status"] == "no_candidate_better_than_resize"
