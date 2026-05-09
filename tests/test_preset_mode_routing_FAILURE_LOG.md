# Bug Condition Exploration Test — Failure Log

**Date**: 2025-01-XX  
**Test File**: `tests/test_preset_mode_routing.py`  
**Status**: ✅ ALL TESTS FAILED AS EXPECTED (Bug Confirmed)

---

## Summary

All 3 bug condition exploration tests **FAILED on unfixed code**, which is the **correct outcome**. The failures confirm that the bug exists and surface the exact counterexamples that demonstrate the bug.

---

## Test Results

### Test 1: `test_real_photo_high_quality_never_gets_anime_mode` (Property-Based)

**Status**: ❌ FAILED (Expected)

**Failure Message**:
```
Failed: EnhancementModeResolver not found at app/core/enhancement_mode_resolver.py. 
Bug confirmed: no resolver exists to prevent anime mode for real photos. 
Counterexample: image_type='portrait' + preset='High Quality' → enhancement_mode stays 'anime' instead of 'photo'.

Falsifying example: test_real_photo_high_quality_never_gets_anime_mode(
    image_type='portrait',
)
```

**Bug Confirmed**:
- The `EnhancementModeResolver` module does NOT exist at `app/core/enhancement_mode_resolver.py`
- No mechanism exists to prevent `enhancement_mode: anime` from being used on real photos with preset "High Quality"
- Counterexample: `image_type='portrait'` + preset `"High Quality"` → mode stays `'anime'` instead of being corrected to `'photo'`

**Validates**: Requirements 1.1, 1.4, 1.5

---

### Test 2: `test_anti_plastic_guard_produces_correct_verdict`

**Status**: ❌ FAILED (Expected)

**Failure Message**:
```
Failed: Bug confirmed: QualityReport does not have 'face_naturalness' or 'skin_texture_loss' fields yet. 
Counterexample: face_naturalness=6.30, skin_texture_loss=6.62 cannot be stored in report. 
Error: QualityReport.__init__() got an unexpected keyword argument 'face_naturalness'
```

**Bug Confirmed**:
- `QualityReport` in `app/models.py` does NOT have `face_naturalness` field
- `QualityReport` in `app/models.py` does NOT have `skin_texture_loss` field
- Cannot store quality metrics needed to detect plastic faces: `face_naturalness=6.30` (below threshold 7.5), `skin_texture_loss=6.62` (above threshold 5.5)
- The anti-plastic face guard does NOT exist in `app/quality_scorer.py`
- The verdict `AI_FACE_TOO_PLASTIC` does NOT exist in `_VERDICT_RANK`

**Validates**: Requirements 1.3, 1.6, 1.7

---

### Test 3: `test_quality_report_has_required_routing_fields`

**Status**: ❌ FAILED (Expected)

**Failure Message**:
```
AssertionError: Bug confirmed: QualityReport is missing required routing fields: ['detected_image_type', 'mode_override_applied']. 
These fields are needed to surface mode mismatch in the report. 
Current fields: ['artifact_score', 'color_score', 'detail_score', 'edge_detail_delta', 'enhancement_score', 
'naturalness_score', 'noise_score', 'notes', 'sharpness_delta', 'sharpness_score', 'texture_delta', 'verdict']
```

**Bug Confirmed**:
- `QualityReport` is missing field: `detected_image_type`
- `QualityReport` is missing field: `mode_override_applied`
- These fields are needed to surface mode mismatch and routing decisions in the report
- Current fields do NOT include any routing or override information

**Validates**: Requirements 1.10

---

## Counterexamples Found

### Counterexample 1: Real Photo Gets Anime Mode
- **Input**: `image_type='portrait'`, `preset='High Quality'`, `requested_mode='anime'`
- **Expected**: `resolved_mode='photo'`, `override_applied=True`
- **Actual**: No resolver exists — mode stays `'anime'`
- **Impact**: AI runs with wrong mode, produces plastic faces and lost detail

### Counterexample 2: Plastic Face Not Detected
- **Input**: `face_naturalness=6.30` (< 7.5), `skin_texture_loss=6.62` (> 5.5)
- **Expected**: `verdict='AI_FACE_TOO_PLASTIC'`, output blocked
- **Actual**: Fields don't exist, guard doesn't exist, verdict doesn't exist
- **Impact**: Bad output accepted as valid

### Counterexample 3: No Diagnostic Fields
- **Input**: Any enhancement request
- **Expected**: Report includes `detected_image_type`, `mode_override_applied`
- **Actual**: Fields don't exist in `QualityReport`
- **Impact**: Cannot diagnose mode mismatch from report

---

## Conclusion

✅ **Bug Exploration Complete**

All tests failed as expected, confirming:
1. No `EnhancementModeResolver` exists to prevent anime mode on real photos
2. No anti-plastic face guard exists to block bad output
3. No diagnostic fields exist in `QualityReport` to surface routing decisions

The bug is **confirmed** and the counterexamples are **documented**.

**Next Step**: Implement the fix (Task 3) and verify these tests pass after implementation.
