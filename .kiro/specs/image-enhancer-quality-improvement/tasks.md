# Implementation Plan

## Overview

This task list implements the comprehensive fix for AI enhancement quality issues. The workflow follows the exploratory bugfix methodology: first write tests to understand the bug (Bug Condition), then write tests to preserve existing behavior (Preservation), then implement the fix with validation.

**Total Root Causes Addressed**: 10
**Files Modified**: 6 (pipeline.py, exporter.py, quality_scorer.py, model_resolver.py, debug_artifacts.py, preset_registry.py)

---

## Phase 1: Exploratory Testing (BEFORE Fix)

- [x] 1. Write bug condition exploration tests (BEFORE implementing fix)
  - **Property 1: Bug Condition** - AI Enhancement Produces No Visible Quality Improvement
  - **CRITICAL**: Write these tests BEFORE implementing the fix
  - **GOAL**: Surface counterexamples that demonstrate the bug exists on unfixed code
  - **DO NOT attempt to fix the test or the code when tests fail**
  - **NOTE**: These tests encode the expected behavior - they will validate the fix when they pass after implementation
  - Test Case 1: Output dimension validation - Run AI 2x upscale on 512×512 image, assert output is 1024×1024
  - Test Case 2: Quality delta metrics - Run AI enhancement, assert sharpness_delta >= 10% and detail_delta >= 10%
  - Test Case 3: Model switch transparency - Request opencv_edsr_x4 on DirectML backend, assert fallback_reason explains model switch
  - Test Case 4: Post-processing pipeline - Run AI enhancement, assert post-processing operations are applied after inference
  - Test Case 5: Dual output system - Export final output and preview, assert final output has higher quality than preview
  - Test Case 6: Crop comparison - Run AI enhancement, assert crop comparison file is generated in debug artifacts
  - Run tests on UNFIXED code
  - **EXPECTED OUTCOME**: Tests FAIL (this is correct - it proves the bug exists)
  - Document counterexamples found:
    - Output dimensions do not match expected scale factor when model inference fails
    - Quality delta metrics show < 5% improvement despite AI model running
    - Model switch from opencv_edsr_x4 to realesrgan occurs without explanation in report
    - No post-processing operations are applied after AI inference
    - Final output and preview have identical compression settings
    - No crop comparison file is generated in debug artifacts
  - Mark task complete when tests are written, run, and failures are documented
  - _Requirements: 2.1, 2.3, 2.6, 2.7, 2.8_

- [x] 2. Write preservation property tests (BEFORE implementing fix)
  - **Property 2: Preservation** - Non-AI Processing Behavior Unchanged
  - **IMPORTANT**: Follow observation-first methodology
  - Observe behavior on UNFIXED code for non-buggy inputs (resize-only mode, preview mode, non-AI operations)
  - Test Case 1: Resize-only mode - Observe that resize-only mode produces simple interpolation on unfixed code
  - Test Case 2: Denoise operation - Observe that denoise operation works correctly on unfixed code
  - Test Case 3: Artifact reduction - Observe that artifact reduction works correctly on unfixed code
  - Test Case 4: EXIF preservation - Observe that EXIF metadata is preserved on unfixed code
  - Test Case 5: PNG lossless - Observe that PNG output is lossless on unfixed code
  - Test Case 6: Tiling - Observe that tiling with overlap blending works correctly on unfixed code
  - Write property-based tests capturing observed behavior patterns
  - Property-based testing generates many test cases for stronger guarantees
  - Run tests on UNFIXED code
  - **EXPECTED OUTCOME**: Tests PASS (this confirms baseline behavior to preserve)
  - Mark task complete when tests are written, run, and passing on unfixed code
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 3.10, 3.11, 3.12_

---

## Phase 2: Implementation (WITH Fix)

- [x] 3. Fix Root Cause 1: Missing Output Validation

  - [x] 3.1 Add output dimension validation in Pipeline.process()
    - Location: `pipeline/pipeline.py`, `Pipeline.process()` method
    - After `result = self.backend.run(result)`, validate output dimensions match expected scale factor
    - Add validation: `assert result.shape[:2] == (input_h * scale, input_w * scale)`
    - If validation fails, raise `ValueError` with clear message including expected vs actual dimensions
    - Log validation result to help diagnose model inference issues
    - _Bug_Condition: isBugCondition(input) where AI model runs but output dimensions incorrect_
    - _Expected_Behavior: Output dimensions SHALL match expected scale factor (input_h * scale, input_w * scale)_
    - _Preservation: Non-AI operations (resize-only, preview) SHALL continue to work unchanged_
    - _Requirements: 2.1, 2.3_

  - [x] 3.2 Add dimension validation in _process_image_directml_fast()
    - Location: `pipeline/pipeline.py`, `Pipeline._process_image_directml_fast()` method
    - Add same validation after `result = self.backend.run(result)`
    - Ensure validation works for both tiled and non-tiled processing
    - _Requirements: 2.1, 2.3_

  - [x] 3.3 Add dimension validation in _process_directml_tiled()
    - Location: `pipeline/pipeline.py`, `Pipeline._process_directml_tiled()` method
    - Validate final merged result dimensions
    - _Requirements: 2.1, 2.3_

- [x] 4. Fix Root Cause 2: Aggressive Re-Compression

  - [x] 4.1 Implement dual output system in Exporter
    - Location: `pipeline/exporter.py`, `Exporter.export()` method
    - Add `is_preview` parameter to `export()` method (default: False)
    - For final output (is_preview=False): use full quality, no re-compression for PNG, respect jpg_quality setting
    - For preview output (is_preview=True): apply compression for UI display, smaller file size
    - _Bug_Condition: isBugCondition(input) where final output is re-compressed aggressively, destroying AI detail_
    - _Expected_Behavior: Final output SHALL preserve full AI-generated detail without aggressive re-compression_
    - _Preservation: PNG lossless compression SHALL continue to work, JPG quality setting SHALL continue to be respected_
    - _Requirements: 2.4, 2.5, 3.4, 3.5_

  - [x] 4.2 Update _save() method to handle dual output
    - Location: `pipeline/exporter.py`, `Exporter._save()` method
    - PNG final output: verify compress_level=6 with optimize=True (already implemented, ensure no aggressive re-compression)
    - JPG final output: use config.jpg_quality (90 by default), not preview quality
    - PNG preview output: use higher compression for smaller file size
    - JPG preview output: use lower quality (e.g., 75) for faster loading
    - _Requirements: 2.4, 2.5_

- [x] 5. Fix Root Cause 3: Missing Post-Processing Pipeline

  - [x] 5.1 Extend _apply_directml_postprocess() with comprehensive post-AI enhancement
    - Location: `pipeline/pipeline.py`, `Pipeline._apply_directml_postprocess()` method
    - Add detail enhancement step: mild unsharp mask with edge-aware weighting
    - Add adaptive sharpening: stronger on edges, weaker on smooth regions
    - Add noise control: mild bilateral filter to remove AI-generated noise artifacts
    - Make post-processing strength configurable via backend attributes (post_detail_strength, post_sharpen_strength, post_noise_control)
    - _Bug_Condition: isBugCondition(input) where no post-processing is applied after AI inference_
    - _Expected_Behavior: Post-processing SHALL be applied after AI inference to enhance perceived quality_
    - _Preservation: Existing mild sharpening SHALL continue to work, new enhancements SHALL be additive_
    - _Requirements: 2.6, 2.7_

  - [x] 5.2 Add _apply_mode_specific_postprocess() method
    - Location: `pipeline/pipeline.py`, new method
    - Implement mode-specific post-processing based on EnhancementMode
    - PHOTO mode: balanced detail + sharpening + noise control
    - ANIME mode: edge preservation + color cleanup, minimal sharpening
    - TEXT_UI mode: aggressive sharpening + edge enhancement, no noise reduction
    - COMPRESSED_RECOVERY mode: artifact reduction + texture recovery + mild sharpening
    - _Requirements: 2.6, 2.7_

  - [x] 5.3 Integrate mode-specific post-processing into pipeline
    - Call _apply_mode_specific_postprocess() after _apply_directml_postprocess()
    - Ensure post-processing is only applied for AI enhancement, not resize-only mode
    - _Requirements: 2.6, 2.7_

- [x] 6. Fix Root Cause 4: No Delta Metrics

  - [x] 6.1 Add delta metrics calculation functions in QualityScorer
    - Location: `app/quality_scorer.py`, new helper functions
    - Add `_calculate_sharpness_delta()`: compare sharpness before and after, return percentage improvement
    - Add `_calculate_edge_detail_delta()`: compare edge density and edge strength, return percentage improvement
    - Add `_calculate_texture_delta()`: compare texture complexity (Laplacian variance), return percentage improvement
    - _Bug_Condition: isBugCondition(input) where no delta metrics are computed to show improvement_
    - _Expected_Behavior: Delta metrics SHALL be computed and included in QualityReport_
    - _Preservation: Existing absolute scores SHALL continue to work unchanged_
    - _Requirements: 2.8_

  - [x] 6.2 Update QualityReport model to include delta metrics
    - Location: `app/models.py`, `QualityReport` class
    - Add fields: sharpness_delta, edge_detail_delta, texture_delta (all float, optional)
    - _Requirements: 2.8_

  - [x] 6.3 Update QualityScorer.score() to compute and return delta metrics
    - Location: `app/quality_scorer.py`, `QualityScorer.score()` method
    - Compute delta metrics using new helper functions
    - Include delta metrics in returned QualityReport
    - _Requirements: 2.8_

  - [x] 6.4 Update verdict logic to consider delta metrics
    - Location: `app/quality_scorer.py`, `_assign_gated_verdict()` function
    - If all deltas < 5%, cap verdict at "WEAK" regardless of model claims
    - If all deltas >= 20%, verdict can be "GOOD" or "STRONG" based on absolute scores
    - _Requirements: 2.3, 2.8_

- [x] 7. Fix Root Cause 5: Model Selection Opacity

  - [x] 7.1 Add detailed logging for model selection decisions
    - Location: `app/model_resolver.py`, `select_model()` and `resolve_model()` functions
    - When model_requested != model_actual, set fallback_reason with clear explanation
    - Log model selection decision tree: why each candidate was rejected, why final model was chosen
    - Include model compatibility matrix in error messages: show which models are available for selected backend
    - _Bug_Condition: isBugCondition(input) where model_requested != model_actual but no explanation provided_
    - _Expected_Behavior: Model switch SHALL be explained with clear fallback_reason in report_
    - _Preservation: Existing model selection logic SHALL continue to work, logging SHALL be additive_
    - _Requirements: 2.2_

  - [x] 7.2 Add model_switch_type field to distinguish AI model switch from resize fallback
    - Location: `app/model_resolver.py`, `_resolved()` function
    - Add model_switch_type field: "ai_model_switch" | "resize_fallback" | None
    - Set "ai_model_switch" when AI model changed but still using AI
    - Set "resize_fallback" when resize fallback is used (no AI)
    - _Requirements: 2.2, 2.9_

- [-] 8. Fix Root Cause 6: Fallback Ambiguity

  - [x] 8.1 Add ai_model_switched boolean flag
    - Location: `app/model_resolver.py`, `_resolved()` function
    - Add `ai_model_switched` boolean flag (true when AI model changed but still using AI)
    - Keep `fallback_used` boolean flag (true only when resize fallback is used, no AI)
    - Update config dict returned by `_resolved()` to include both flags
    - _Bug_Condition: isBugCondition(input) where AI model switch is confused with resize fallback_
    - _Expected_Behavior: System SHALL distinguish AI model switch from resize fallback with separate flags_
    - _Preservation: Existing fallback_used flag SHALL continue to work for resize fallback_
    - _Requirements: 2.9_

  - [x] 8.2 Update QualityScorer to use both flags for accurate verdict
    - Location: `app/quality_scorer.py`, `QualityScorer.score()` method
    - Use ai_model_switched flag to detect AI model changes
    - Use fallback_used flag to detect resize fallback
    - Adjust verdict logic accordingly
    - _Requirements: 2.9_

- [x] 9. Fix Root Cause 7: Incomplete Debug Reporting

  - [x] 9.1 Extend _write_sidecar_json() with validation and comparison data
    - Location: `pipeline/exporter.py`, `Exporter._write_sidecar_json()` method
    - Add expected_output_size field: `{"width": expected_w, "height": expected_h}`
    - Add actual_output_size field: `{"width": actual_w, "height": actual_h}`
    - Add dimension_validation field: `{"passed": bool, "message": str}`
    - Add model_switch_reason field: explanation when model_requested != model_actual
    - Add delta_metrics field: `{"sharpness_delta": float, "edge_detail_delta": float, "texture_delta": float}`
    - _Bug_Condition: isBugCondition(input) where debug report lacks critical validation information_
    - _Expected_Behavior: Debug report SHALL include complete validation and comparison data_
    - _Preservation: Existing sidecar JSON fields SHALL continue to work unchanged_
    - _Requirements: 2.10_

- [x] 10. Fix Root Cause 8: No Enhancement Modes Implementation

  - [x] 10.1 Create or extend preset_registry.py with enhancement mode presets
    - Location: `app/preset_registry.py` (new or extended)
    - Add preset definitions for each EnhancementMode:
      - Photo Natural: balanced detail + sharpening + noise control
      - Photo Sharp: aggressive sharpening + edge enhancement
      - Face Friendly: mild enhancement + skin texture preservation
      - High Detail: maximum detail enhancement + texture recovery
      - Anime Clean: edge preservation + color cleanup, minimal sharpening
      - Text Safe: aggressive sharpening + edge enhancement, no noise reduction
      - Restore Compressed: artifact reduction + texture recovery + mild sharpening
    - Each preset includes: operations list, model_id, enhancement_mode, post_processing_config
    - Post-processing config includes: detail_strength, sharpen_strength, noise_control_strength, edge_enhancement_strength
    - _Bug_Condition: isBugCondition(input) where EnhancementMode exists but no preset system implemented_
    - _Expected_Behavior: Enhancement mode presets SHALL be implemented and selectable_
    - _Preservation: Existing preset system SHALL continue to work, new presets SHALL be additive_
    - _Requirements: 2.6, 2.7_

  - [x] 10.2 Integrate preset selection with Analyzer recommendations
    - Location: `app/analyzer.py` (if exists) or `app/preset_registry.py`
    - Add logic to recommend preset based on image analysis
    - Consider image type (photo, anime, text), content (faces, landscapes), and quality issues (compression, noise)
    - _Requirements: 2.6, 2.7_

- [x] 11. Fix Root Cause 9: Weak AI Detection

  - [x] 11.1 Refactor _assign_gated_verdict() to prioritize measured quality
    - Location: `app/quality_scorer.py`, `_assign_gated_verdict()` function
    - Primary criterion: delta metrics (sharpness_delta, edge_detail_delta, texture_delta)
    - Secondary criterion: absolute scores (detail_score, sharpness_score)
    - Tertiary criterion: model metadata (is_real_enhancer, fallback_used)
    - If delta metrics show < 5% improvement, verdict = "WEAK" regardless of model claims
    - If delta metrics show >= 20% improvement, verdict = "GOOD" or "STRONG" based on absolute scores
    - _Bug_Condition: isBugCondition(input) where verdict relies on model claims instead of measured improvement_
    - _Expected_Behavior: Verdict SHALL be based on measured quality improvement, not model metadata_
    - _Preservation: Existing verdict logic SHALL be enhanced, not replaced_
    - _Requirements: 2.3, 2.8_

- [x] 12. Fix Root Cause 10: No Crop Comparison

  - [x] 12.1 Add _generate_crop_comparison() function
    - Location: `app/debug_artifacts.py`, new helper function
    - Extract 512×512 center crop from original and enhanced
    - Save side-by-side comparison: `crop_comparison.png` with original (left) and enhanced (right)
    - _Bug_Condition: isBugCondition(input) where no 1:1 crop comparison is generated for validation_
    - _Expected_Behavior: Crop comparison SHALL be generated for detailed validation_
    - _Preservation: Existing debug artifacts SHALL continue to work, crop comparison SHALL be additive_
    - _Requirements: 2.10_

  - [x] 12.2 Add _generate_visual_diff() function
    - Location: `app/debug_artifacts.py`, new helper function
    - Create color-coded difference map (green=improvement, red=degradation)
    - _Requirements: 2.10_

  - [x] 12.3 Add _calculate_local_metrics() function
    - Location: `app/debug_artifacts.py`, new helper function
    - Compute quality metrics on crop region for focused validation
    - Include crop metrics in debug report: crop_sharpness_delta, crop_detail_delta
    - _Requirements: 2.10_

  - [x] 12.4 Update write_debug_artifacts() to generate crop comparison
    - Location: `app/debug_artifacts.py`, `write_debug_artifacts()` function
    - Call _generate_crop_comparison() to create side-by-side comparison
    - Call _generate_visual_diff() to create difference map
    - Call _calculate_local_metrics() to compute crop-specific metrics
    - _Requirements: 2.10_

---

## Phase 3: Validation (AFTER Fix)

- [x] 13. Verify bug condition exploration tests now pass

  - [x] 13.1 Re-run bug condition exploration tests from Task 1
    - **Property 1: Expected Behavior** - AI Enhancement Produces Measurable Quality Improvement
    - **IMPORTANT**: Re-run the SAME tests from task 1 - do NOT write new tests
    - The tests from task 1 encode the expected behavior
    - When these tests pass, it confirms the expected behavior is satisfied
    - Test Case 1: Output dimension validation - Verify output dimensions match expected scale factor
    - Test Case 2: Quality delta metrics - Verify sharpness_delta >= 10% and detail_delta >= 10%
    - Test Case 3: Model switch transparency - Verify fallback_reason explains model switch
    - Test Case 4: Post-processing pipeline - Verify post-processing operations are applied
    - Test Case 5: Dual output system - Verify final output has higher quality than preview
    - Test Case 6: Crop comparison - Verify crop comparison file is generated
    - **EXPECTED OUTCOME**: Tests PASS (confirms bug is fixed)
    - _Requirements: 2.1, 2.3, 2.6, 2.7, 2.8_

- [x] 14. Verify preservation tests still pass

  - [x] 14.1 Re-run preservation property tests from Task 2
    - **Property 2: Preservation** - Non-AI Processing Behavior Unchanged
    - **IMPORTANT**: Re-run the SAME tests from task 2 - do NOT write new tests
    - Test Case 1: Resize-only mode - Verify resize-only mode still produces simple interpolation
    - Test Case 2: Denoise operation - Verify denoise operation still works correctly
    - Test Case 3: Artifact reduction - Verify artifact reduction still works correctly
    - Test Case 4: EXIF preservation - Verify EXIF metadata is still preserved
    - Test Case 5: PNG lossless - Verify PNG output is still lossless
    - Test Case 6: Tiling - Verify tiling with overlap blending still works correctly
    - **EXPECTED OUTCOME**: Tests PASS (confirms no regressions)
    - Confirm all tests still pass after fix (no regressions)
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 3.10, 3.11, 3.12_

---

## Phase 4: Integration Testing

- [x] 15. Integration test: Full enhancement pipeline with quality validation
  - Test full pipeline from input to final output
  - Verify all 10 root causes are addressed
  - Verify quality metrics show measurable improvement
  - Verify debug artifacts are complete
  - _Requirements: All_

- [x] 16. Integration test: Model switching scenarios
  - Test OpenCV → DirectML model switch
  - Test EDSR → Real-ESRGAN model switch
  - Verify model switch is explained in report
  - Verify ai_model_switched flag is set correctly
  - _Requirements: 2.2, 2.9_

- [x] 17. Integration test: Enhancement mode presets
  - Test Photo Natural preset on portrait image
  - Test Photo Sharp preset on landscape image
  - Test Anime Clean preset on anime image
  - Test Text Safe preset on text/UI image
  - Verify mode-specific post-processing is applied
  - _Requirements: 2.6, 2.7_

- [x] 18. Integration test: Dual output system
  - Test final output vs preview output
  - Verify final output has higher quality
  - Verify preview output has smaller file size
  - Verify PNG final output is lossless
  - Verify JPG final output uses correct quality setting
  - _Requirements: 2.4, 2.5_

- [x] 19. Integration test: Debug artifacts generation
  - Test crop comparison generation
  - Test visual diff generation
  - Test local metrics calculation
  - Verify all debug artifacts are saved correctly
  - _Requirements: 2.10_

---

## Phase 5: Final Checkpoint

- [-] 20. Checkpoint - Ensure all tests pass
  - Ensure all bug condition exploration tests pass (Task 13)
  - Ensure all preservation tests pass (Task 14)
  - Ensure all integration tests pass (Tasks 15-19)
  - Verify no regressions in existing functionality
  - Ask the user if questions arise

---

## Notes

- **Total Tasks**: 20 (2 exploratory + 10 implementation + 2 validation + 5 integration + 1 checkpoint)
- **Estimated Complexity**: High (10 root causes, 6 files, comprehensive testing)
- **Risk Level**: Medium (changes core pipeline and quality scoring, but well-tested)
- **Testing Strategy**: Exploratory → Implementation → Validation → Integration
- **Key Success Criteria**:
  - All bug condition tests pass after fix
  - All preservation tests pass after fix
  - Quality metrics show >= 10% improvement for AI enhancement
  - Model switching is transparent with clear explanations
  - Debug artifacts are complete with crop comparison and visual diff
