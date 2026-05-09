# Image Enhancer Quality Improvement Bugfix Design

## Overview

This design addresses a critical quality issue where AI super-resolution models run successfully (is_real_enhancer: true, fallback_used: false) but produce output with minimal visible quality improvement. Despite correct dimensional scaling (e.g., 3024×4032 → 6048×8064), detail scores and sharpness scores remain low, and visual inspection reveals no significant enhancement of faces, hair, fabric textures, or small objects.

The root cause is multi-faceted: (1) missing output dimension validation, (2) aggressive re-compression destroying AI-generated detail, (3) absence of post-AI processing pipeline, (4) lack of quality delta metrics, (5) insufficient model selection transparency, and (6) incomplete debug reporting. This design provides a comprehensive fix addressing all 10 bug conditions identified in the requirements.

## Glossary

- **Bug_Condition (C)**: The condition that triggers quality degradation - when AI enhancer runs but output shows no visible improvement
- **Property (P)**: The desired behavior - AI enhancement SHALL produce measurable and visible quality improvement
- **Preservation**: Existing non-AI behaviors (resize_only mode, denoise, artifact reduction, EXIF handling) that must remain unchanged
- **Pipeline**: The `Pipeline` class in `pipeline/pipeline.py` that orchestrates enhancement operations
- **Backend**: The inference engine (onnx_directml, onnx_cpu, opencv_sr) that runs AI models
- **QualityScorer**: The `QualityScorer` class in `app/quality_scorer.py` that calculates quality metrics
- **Exporter**: The `Exporter` class in `pipeline/exporter.py` that saves final output
- **Post-Processing**: Enhancement operations applied AFTER AI inference (sharpening, detail enhancement, noise control)
- **Delta Metrics**: Comparison metrics showing improvement (sharpness_delta, edge_detail_delta, texture_delta)
- **Model Switch**: When model_actual differs from model_requested due to backend compatibility or availability
- **Fallback**: When resize is used instead of AI model (fallback_used: true)

## Bug Details

### Bug Condition

The bug manifests when AI super-resolution models execute successfully but fail to produce visible quality improvement. The system reports AI enhancement as successful (is_real_enhancer: true, model_type: super_resolution, fallback_used: false, verdict: AI_ENHANCED), but visual inspection and quality metrics reveal minimal or no enhancement.

**Formal Specification:**
```
FUNCTION isBugCondition(input)
  INPUT: input of type EnhancementResult
  OUTPUT: boolean
  
  RETURN input.is_real_enhancer == true
         AND input.model_type == "super_resolution"
         AND input.fallback_used == false
         AND input.verdict IN ["AI_ENHANCED", "AI_ENHANCED_LOW_QUALITY"]
         AND (input.detail_score < 2.0 OR input.sharpness_score < 2.0)
         AND input.output_dimensions == input.expected_dimensions
         AND visualInspectionShowsNoImprovement(input.output)
END FUNCTION
```

### Examples

- **Example 1**: Input 3024×4032 photo, scale 2x, model realesrgan_photo_x2_via_x4_onnx
  - Expected: 6048×8064 output with sharp facial features, detailed hair texture, clear fabric weave
  - Actual: 6048×8064 output (correct size) but faces remain soft, hair lacks detail, fabric texture unchanged
  - Metrics: detail_score=0.8, sharpness_score=1.2 (both below threshold 2.0)

- **Example 2**: Input 1920×1080 landscape, scale 4x, model opencv_edsr_x4 requested but realesrgan_photo_x2_via_x4_onnx used
  - Expected: 7680×4320 output with model switch explanation in report
  - Actual: 7680×4320 output but no explanation why model switched, user confused about which model ran

- **Example 3**: Input 2000×3000 portrait, scale 2x, PNG output format
  - Expected: 4000×6000 PNG with full AI-generated detail preserved
  - Actual: 4000×6000 PNG but aggressively re-compressed, AI detail lost in compression

- **Edge Case**: Input 512×512 small image, scale 2x, expected 1024×1024
  - Expected: Output validation catches dimension mismatch if AI inference fails
  - Actual: No validation, incorrect dimensions silently accepted

## Expected Behavior

### Preservation Requirements

**Unchanged Behaviors:**
- Resize-only mode (ProcessingMode.RESIZE_ONLY) must continue to work without AI processing
- Denoise operation (OperationType.DENOISE) must continue to run before upscale when specified in preset
- Artifact reduction (OperationType.ARTIFACT_REDUCTION) must continue to work for JPEG artifact removal
- PNG output format must continue to use lossless compression
- JPG output format must continue to respect quality setting for final output (not preview)
- EXIF metadata preservation must continue to work when enabled
- Tiling for large images must continue to work with overlap blending
- ONNX DirectML backend must continue to use DmlExecutionProvider for GPU inference
- Super-resolution models must continue to produce output at correct scale factor (2x, 4x, etc.)
- Natural color preservation must continue (no oversaturation or color shift)
- Artifact-free inputs must continue to produce artifact-free outputs
- Face detection and face-specific enhancement must continue to work when preset supports it

**Scope:**
All inputs that do NOT involve AI super-resolution enhancement (resize_only mode, preview mode) should be completely unaffected by this fix. This includes:
- Manual resize operations without AI
- Preview generation for UI display
- Non-enhancement operations (crop, rotate, format conversion)

## Hypothesized Root Cause

Based on the bug description and codebase analysis, the most likely issues are:

1. **Missing Output Validation**: The `Pipeline.process()` method does not validate that output dimensions match expected scale factor after AI inference. If the model fails silently or returns incorrect dimensions, the system accepts it without error.
   - Location: `pipeline/pipeline.py`, `Pipeline.process()` method
   - Evidence: No dimension validation code found in pipeline or backend interfaces

2. **Aggressive Re-Compression**: The `Exporter._save()` method does not distinguish between final output and preview. PNG files may be re-compressed, and JPG files may use preview quality settings instead of preserving full AI-generated detail.
   - Location: `pipeline/exporter.py`, `Exporter._save()` method
   - Evidence: No separate handling for final vs preview output, PNG compression settings not optimized

3. **Missing Post-Processing Pipeline**: After AI inference, no additional enhancement is applied. Real-world AI SR models benefit from mild post-processing (detail enhancement, sharpening, noise control) to maximize perceived quality.
   - Location: `pipeline/pipeline.py`, `Pipeline._process_image_directml_fast()` method
   - Evidence: Only `_apply_directml_postprocess()` exists with mild sharpening, but no comprehensive post-processing pipeline

4. **No Delta Metrics**: The `QualityScorer.score()` method calculates absolute scores but does not compute delta metrics (improvement over baseline). Users cannot see measurable improvement.
   - Location: `app/quality_scorer.py`, `QualityScorer.score()` method
   - Evidence: Scores are calculated but no delta (before vs after) metrics are computed or reported

5. **Model Selection Opacity**: The `ModelResolver.select_model()` and `resolve_model()` functions switch models without clear explanation. When model_requested differs from model_actual, the reason is not logged or reported to the user.
   - Location: `app/model_resolver.py`, `select_model()` and `resolve_model()` functions
   - Evidence: Model switching logic exists but fallback_reason is only set for resize fallback, not for AI model switches

6. **Fallback Ambiguity**: The system does not clearly distinguish between AI model switch (still using AI, just different model) and resize fallback (no AI at all). Both set fallback_used flag, causing confusion.
   - Location: `app/model_resolver.py`, fallback handling logic
   - Evidence: `fallback_used` flag is set for both AI fallback and resize fallback

7. **Incomplete Debug Reporting**: The `Exporter._write_sidecar_json()` method writes basic metadata but lacks critical information: expected output size, actual output size, model switch reason, visual diff, crop comparison.
   - Location: `pipeline/exporter.py`, `Exporter._write_sidecar_json()` method
   - Evidence: Sidecar JSON exists but missing validation fields and visual comparison data

8. **No Enhancement Modes Implementation**: The `EnhancementMode` enum exists (PHOTO, ANIME, TEXT_UI, etc.) but no corresponding preset system or post-processing pipeline is implemented to apply mode-specific enhancements.
   - Location: `app/models.py` (EnhancementMode enum), `app/preset_registry.py` (preset system)
   - Evidence: EnhancementMode is defined but not fully utilized in pipeline processing

9. **Weak AI Detection**: The `QualityScorer._assign_gated_verdict()` method uses is_real_enhancer flag from model metadata, but this can be misleading if the model runs but produces poor output. Verdict should be based on actual measured improvement, not model claims.
   - Location: `app/quality_scorer.py`, `_assign_gated_verdict()` function
   - Evidence: Verdict logic relies heavily on is_real_enhancer flag rather than measured quality delta

10. **No Crop Comparison**: Debug artifacts include difference maps and edge maps, but no 1:1 crop comparison is generated to allow pixel-level validation of enhancement quality.
    - Location: `app/debug_artifacts.py`, `write_debug_artifacts()` function
    - Evidence: Difference maps exist but no side-by-side crop comparison for detailed inspection

## Correctness Properties

Property 1: Bug Condition - AI Enhancement Produces Measurable Quality Improvement

_For any_ input where AI super-resolution model runs successfully (is_real_enhancer: true, fallback_used: false), the fixed system SHALL produce output with measurable quality improvement: detail_score >= 2.0 AND sharpness_score >= 2.0 AND output dimensions match expected scale factor AND visual inspection shows clear enhancement of faces, hair, textures, and small objects.

**Validates: Requirements 2.1, 2.3, 2.6, 2.7, 2.8**

Property 2: Preservation - Non-AI Processing Behavior

_For any_ input where AI enhancement is NOT used (resize_only mode, preview mode, or fallback to resize), the fixed system SHALL produce exactly the same behavior as the original system, preserving all existing functionality for non-AI operations including resize, denoise, artifact reduction, EXIF handling, and format conversion.

**Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 3.10, 3.11, 3.12**

## Fix Implementation

### Changes Required

Assuming our root cause analysis is correct, the following changes are required:

**File**: `pipeline/pipeline.py`

**Function**: `Pipeline.process()`, `Pipeline._process_image_directml_fast()`, `Pipeline._process_directml_tiled()`

**Specific Changes**:

1. **Output Dimension Validation**: Add validation after AI inference to ensure output dimensions match expected scale factor
   - After `result = self.backend.run(result)`, validate: `assert result.shape[:2] == (input_h * scale, input_w * scale)`
   - If validation fails, raise `ValueError` with clear message including expected vs actual dimensions
   - Log validation result to help diagnose model inference issues

2. **Post-Processing Pipeline Enhancement**: Extend `_apply_directml_postprocess()` to include comprehensive post-AI enhancement
   - Add detail enhancement step: mild unsharp mask with edge-aware weighting
   - Add adaptive sharpening: stronger on edges, weaker on smooth regions
   - Add noise control: mild bilateral filter to remove AI-generated noise artifacts
   - Make post-processing strength configurable via backend attributes (post_detail_strength, post_sharpen_strength, post_noise_control)

3. **Enhancement Mode Support**: Implement mode-specific post-processing in pipeline
   - Add `_apply_mode_specific_postprocess()` method that applies different enhancement based on EnhancementMode
   - PHOTO mode: balanced detail + sharpening + noise control
   - ANIME mode: edge preservation + color cleanup, minimal sharpening
   - TEXT_UI mode: aggressive sharpening + edge enhancement, no noise reduction
   - COMPRESSED_RECOVERY mode: artifact reduction + texture recovery + mild sharpening

**File**: `pipeline/exporter.py`

**Function**: `Exporter._save()`, `Exporter.export()`

**Specific Changes**:

4. **Dual Output System**: Separate final output from preview output
   - Add `is_preview` parameter to `export()` method
   - For final output (is_preview=False): use full quality, no re-compression for PNG, respect jpg_quality setting
   - For preview output (is_preview=True): apply compression for UI display, smaller file size
   - PNG final output: use compress_level=6 with optimize=True (already implemented, verify no aggressive re-compression)
   - JPG final output: use config.jpg_quality (90 by default), not preview quality

5. **Enhanced Sidecar JSON**: Extend `_write_sidecar_json()` to include validation and comparison data
   - Add expected_output_size field: `{"width": expected_w, "height": expected_h}`
   - Add actual_output_size field: `{"width": actual_w, "height": actual_h}`
   - Add dimension_validation field: `{"passed": bool, "message": str}`
   - Add model_switch_reason field: explanation when model_requested != model_actual
   - Add delta_metrics field: `{"sharpness_delta": float, "edge_detail_delta": float, "texture_delta": float}`

**File**: `app/quality_scorer.py`

**Function**: `QualityScorer.score()`, new helper functions

**Specific Changes**:

6. **Delta Metrics Calculation**: Add functions to compute improvement metrics
   - Add `_calculate_sharpness_delta()`: compare sharpness before and after, return percentage improvement
   - Add `_calculate_edge_detail_delta()`: compare edge density and edge strength, return percentage improvement
   - Add `_calculate_texture_delta()`: compare texture complexity (Laplacian variance), return percentage improvement
   - Include delta metrics in QualityReport: add fields sharpness_delta, edge_detail_delta, texture_delta
   - Update verdict logic to consider delta metrics: if all deltas < 5%, cap verdict at "WEAK"

7. **Verdict Based on Measured Improvement**: Refactor `_assign_gated_verdict()` to prioritize measured quality over model claims
   - Primary criterion: delta metrics (sharpness_delta, edge_detail_delta, texture_delta)
   - Secondary criterion: absolute scores (detail_score, sharpness_score)
   - Tertiary criterion: model metadata (is_real_enhancer, fallback_used)
   - If delta metrics show < 5% improvement, verdict = "WEAK" regardless of model claims
   - If delta metrics show >= 20% improvement, verdict = "GOOD" or "STRONG" based on absolute scores

**File**: `app/model_resolver.py`

**Function**: `select_model()`, `resolve_model()`, `_resolved()`

**Specific Changes**:

8. **Model Selection Transparency**: Add detailed logging and reporting for model selection decisions
   - When model_requested != model_actual, set fallback_reason with clear explanation
   - Distinguish AI model switch from resize fallback: add model_switch_type field ("ai_model_switch" | "resize_fallback")
   - Log model selection decision tree: why each candidate was rejected, why final model was chosen
   - Include model compatibility matrix in error messages: show which models are available for selected backend

9. **Fallback Differentiation**: Separate AI model switch from resize fallback
   - Add `ai_model_switched` boolean flag (true when AI model changed but still using AI)
   - Keep `fallback_used` boolean flag (true only when resize fallback is used, no AI)
   - Update config dict returned by `_resolved()` to include both flags
   - Update QualityScorer to use both flags for accurate verdict assignment

**File**: `app/debug_artifacts.py`

**Function**: `write_debug_artifacts()`, new helper functions

**Specific Changes**:

10. **Visual Comparison and Crop Generation**: Add 1:1 crop comparison for detailed validation
    - Add `_generate_crop_comparison()`: extract 512×512 center crop from original and enhanced
    - Save side-by-side comparison: `crop_comparison.png` with original (left) and enhanced (right)
    - Add `_generate_visual_diff()`: create color-coded difference map (green=improvement, red=degradation)
    - Add `_calculate_local_metrics()`: compute quality metrics on crop region for focused validation
    - Include crop metrics in debug report: crop_sharpness_delta, crop_detail_delta

**File**: `app/preset_registry.py` (new or extended)

**Function**: Preset system enhancement

**Specific Changes**:

11. **Enhancement Mode Presets**: Implement mode-specific preset configurations
    - Add preset definitions for each EnhancementMode: Photo Natural, Photo Sharp, Face Friendly, High Detail, Anime Clean, Text Safe, Restore Compressed
    - Each preset includes: operations list, model_id, enhancement_mode, post_processing_config
    - Post-processing config includes: detail_strength, sharpen_strength, noise_control_strength, edge_enhancement_strength
    - Integrate preset selection with Analyzer recommendations

## Testing Strategy

### Validation Approach

The testing strategy follows a two-phase approach: first, surface counterexamples that demonstrate the bug on unfixed code, then verify the fix works correctly and preserves existing behavior.

### Exploratory Bug Condition Checking

**Goal**: Surface counterexamples that demonstrate the bug BEFORE implementing the fix. Confirm or refute the root cause analysis. If we refute, we will need to re-hypothesize.

**Test Plan**: Write tests that run AI enhancement on sample images and assert that quality metrics show improvement. Run these tests on the UNFIXED code to observe failures and understand the root cause.

**Test Cases**:
1. **Output Dimension Validation Test**: Run AI 2x upscale on 512×512 image, assert output is 1024×1024 (will fail on unfixed code if model returns wrong dimensions)
2. **Quality Delta Metrics Test**: Run AI enhancement, assert sharpness_delta >= 10% and detail_delta >= 10% (will fail on unfixed code with low deltas)
3. **Model Switch Transparency Test**: Request opencv_edsr_x4 on DirectML backend, assert fallback_reason explains model switch (will fail on unfixed code with no explanation)
4. **Post-Processing Pipeline Test**: Run AI enhancement, assert post-processing operations are applied after inference (will fail on unfixed code with no post-processing)
5. **Dual Output System Test**: Export final output and preview, assert final output has higher quality than preview (will fail on unfixed code if both use same compression)
6. **Crop Comparison Test**: Run AI enhancement, assert crop comparison file is generated in debug artifacts (will fail on unfixed code with no crop comparison)

**Expected Counterexamples**:
- Output dimensions do not match expected scale factor when model inference fails
- Quality delta metrics show < 5% improvement despite AI model running
- Model switch from opencv_edsr_x4 to realesrgan occurs without explanation in report
- No post-processing operations are applied after AI inference
- Final output and preview have identical compression settings
- No crop comparison file is generated in debug artifacts

### Fix Checking

**Goal**: Verify that for all inputs where the bug condition holds, the fixed function produces the expected behavior.

**Pseudocode:**
```
FOR ALL input WHERE isBugCondition(input) DO
  result := enhanceWithFix(input)
  ASSERT result.detail_score >= 2.0
  ASSERT result.sharpness_score >= 2.0
  ASSERT result.output_dimensions == result.expected_dimensions
  ASSERT result.sharpness_delta >= 10.0
  ASSERT result.edge_detail_delta >= 10.0
  ASSERT result.model_switch_reason IS NOT NULL IF result.model_requested != result.model_actual
  ASSERT result.crop_comparison_file EXISTS
END FOR
```

### Preservation Checking

**Goal**: Verify that for all inputs where the bug condition does NOT hold, the fixed function produces the same result as the original function.

**Pseudocode:**
```
FOR ALL input WHERE NOT isBugCondition(input) DO
  ASSERT enhanceOriginal(input) = enhanceFixed(input)
END FOR
```

**Testing Approach**: Property-based testing is recommended for preservation checking because:
- It generates many test cases automatically across the input domain
- It catches edge cases that manual unit tests might miss
- It provides strong guarantees that behavior is unchanged for all non-buggy inputs

**Test Plan**: Observe behavior on UNFIXED code first for resize-only mode, denoise operations, and artifact reduction, then write property-based tests capturing that behavior.

**Test Cases**:
1. **Resize-Only Preservation**: Observe that resize-only mode produces simple interpolation on unfixed code, then write test to verify this continues after fix
2. **Denoise Preservation**: Observe that denoise operation works correctly on unfixed code, then write test to verify this continues after fix
3. **Artifact Reduction Preservation**: Observe that artifact reduction works correctly on unfixed code, then write test to verify this continues after fix
4. **EXIF Preservation**: Observe that EXIF metadata is preserved on unfixed code, then write test to verify this continues after fix
5. **PNG Lossless Preservation**: Observe that PNG output is lossless on unfixed code, then write test to verify this continues after fix
6. **Tiling Preservation**: Observe that tiling with overlap blending works correctly on unfixed code, then write test to verify this continues after fix

### Unit Tests

- Test output dimension validation with various scale factors (1x, 2x, 4x, 8x)
- Test post-processing pipeline with different enhancement modes (PHOTO, ANIME, TEXT_UI)
- Test delta metrics calculation with synthetic before/after images
- Test model selection transparency with various backend/model combinations
- Test dual output system with PNG and JPG formats
- Test crop comparison generation with various image sizes
- Test enhancement mode preset selection based on image analysis

### Property-Based Tests

- Generate random images (various sizes, channels, content types) and verify AI enhancement produces measurable improvement
- Generate random scale factors and verify output dimensions always match expected dimensions
- Generate random model requests and verify model selection always provides clear explanation
- Generate random enhancement modes and verify mode-specific post-processing is applied
- Test that all non-AI inputs (resize-only, preview) continue to work across many scenarios

### Integration Tests

- Test full enhancement pipeline from input to final output with quality validation
- Test model switching scenarios (OpenCV → DirectML, EDSR → Real-ESRGAN)
- Test debug artifact generation including crop comparison and visual diff
- Test sidecar JSON generation with complete metadata and validation results
- Test enhancement mode presets with real-world images (portraits, landscapes, anime, text)
- Test preservation of existing behavior for resize-only, denoise, artifact reduction
