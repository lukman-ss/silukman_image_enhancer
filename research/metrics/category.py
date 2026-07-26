import numpy as np
from typing import Optional

from research.metrics.common import MetricResult, MetricStatus, validate_and_prepare_images, extract_color_channels
from research.metrics.registry import MetricLabel, MetricType, MetricRegistry
from research.metrics.psnr import calculate_psnr
from research.metrics.ssim import calculate_ssim

class OCRCharacterErrorRateMetric:
    @property
    def name(self) -> str:
        return "ocr_cer"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.CATEGORY

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        category = kwargs.get("category", "")
        if category != "text_document":
            return MetricResult(self.name, MetricStatus.NOT_APPLICABLE, None, "")
            
        if ref is None:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Reference required")
            
        try:
            import pytesseract
            import editdistance
            
            # Use Tesseract to extract string, then compute Levenshtein distance
            ref_text = pytesseract.image_to_string(ref)
            out_text = pytesseract.image_to_string(out)
            
            if not ref_text.strip():
                return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Reference contains no text")
                
            dist = editdistance.eval(ref_text, out_text)
            cer = dist / max(len(ref_text), 1)
            
            return MetricResult(self.name, MetricStatus.OK, float(cer), "")
        except ImportError:
            return MetricResult(self.name, MetricStatus.NOT_APPLICABLE, None, "", error="pytesseract/editdistance not installed")
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))


class DeltaEMetric:
    @property
    def name(self) -> str:
        return "delta_e"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.CATEGORY

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        category = kwargs.get("category", "")
        if category != "product":
            return MetricResult(self.name, MetricStatus.NOT_APPLICABLE, None, "")
            
        if ref is None:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Reference required")
            
        try:
            from skimage.color import deltaE_ciede2000, rgb2lab
            ref_prep, out_prep = validate_and_prepare_images(ref, out, allow_alignment=kwargs.get("allow_alignment", False))
            
            # CIEDE2000 expects LAB color space
            # rgb2lab expects RGB images with values in [0, 1] or [0, 255]
            ref_color, _ = extract_color_channels(ref_prep)
            out_color, _ = extract_color_channels(out_prep)
            
            if ref_color.ndim == 2:
                # Grayscale to RGB
                ref_color = np.stack((ref_color,)*3, axis=-1)
                out_color = np.stack((out_color,)*3, axis=-1)
                
            # If dtype is uint8, scikit-image handles it, but let's normalize to float 0-1
            if ref_color.dtype == np.uint8:
                ref_color = ref_color.astype(np.float32) / 255.0
                out_color = out_color.astype(np.float32) / 255.0
                
            ref_lab = rgb2lab(ref_color)
            out_lab = rgb2lab(out_color)
            
            de = deltaE_ciede2000(ref_lab, out_lab)
            
            return MetricResult(self.name, MetricStatus.OK, float(np.mean(de)), "")
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))


class AlphaEdgeErrorMetric:
    @property
    def name(self) -> str:
        return "alpha_edge_error"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.CATEGORY

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        category = kwargs.get("category", "")
        if category != "transparent_asset":
            return MetricResult(self.name, MetricStatus.NOT_APPLICABLE, None, "")
            
        if ref is None:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Reference required")
            
        try:
            import cv2
            ref_prep, out_prep = validate_and_prepare_images(ref, out, allow_alignment=kwargs.get("allow_alignment", False))
            
            _, ref_alpha = extract_color_channels(ref_prep)
            _, out_alpha = extract_color_channels(out_prep)
            
            if ref_alpha is None or out_alpha is None:
                return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Images must have an alpha channel")
                
            # Find edges in alpha mask
            ref_alpha_cv = (ref_alpha if ref_alpha.dtype == np.uint8 else (ref_alpha * 255).astype(np.uint8))
            edges = cv2.Canny(ref_alpha_cv, 100, 200)
            
            # Dilate edges to create a mask region
            kernel = np.ones((5,5), np.uint8)
            edge_mask = cv2.dilate(edges, kernel, iterations=1) > 0
            
            if not np.any(edge_mask):
                return MetricResult(self.name, MetricStatus.ERROR, None, "", error="No alpha edges found")
                
            out_alpha_cv = (out_alpha if out_alpha.dtype == np.uint8 else (out_alpha * 255).astype(np.uint8))
            
            # Calculate Mean Absolute Error only in the edge mask
            diff = np.abs(ref_alpha_cv.astype(np.float32) - out_alpha_cv.astype(np.float32))
            edge_error = np.mean(diff[edge_mask])
            
            return MetricResult(self.name, MetricStatus.OK, float(edge_error), "")
            
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))


class FaceRegionMetric:
    @property
    def name(self) -> str:
        return "face_region_psnr"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.CATEGORY

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        category = kwargs.get("category", "")
        if category != "portrait":
            return MetricResult(self.name, MetricStatus.NOT_APPLICABLE, None, "")
            
        if ref is None:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Reference required")
            
        try:
            import cv2
            ref_prep, out_prep = validate_and_prepare_images(ref, out, allow_alignment=kwargs.get("allow_alignment", False))
            
            # Simple Haar cascade based face crop for metrics
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            face_cascade = cv2.CascadeClassifier(cascade_path)
            
            if ref_prep.dtype != np.uint8:
                ref_cv = (np.clip(ref_prep, 0.0, 1.0) * 255.0).astype(np.uint8)
                out_cv = (np.clip(out_prep, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                ref_cv = ref_prep
                out_cv = out_prep
                
            gray = cv2.cvtColor(ref_cv, cv2.COLOR_RGB2GRAY) if ref_cv.ndim == 3 else ref_cv
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) == 0:
                return MetricResult(self.name, MetricStatus.NOT_APPLICABLE, None, "", error="No faces detected in reference")
                
            # Use largest face
            x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
            
            ref_face = ref_prep[y:y+h, x:x+w]
            out_face = out_prep[y:y+h, x:x+w]
            
            res = calculate_psnr(ref_face, out_face)
            return MetricResult(self.name, res.status, res.value, res.unit, error=res.error)
            
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))


MetricRegistry.register(OCRCharacterErrorRateMetric())
MetricRegistry.register(DeltaEMetric())
MetricRegistry.register(AlphaEdgeErrorMetric())
MetricRegistry.register(FaceRegionMetric())

class EdgePreservationMetric:
    @property
    def name(self) -> str:
        return "edge_preservation"

    @property
    def label(self) -> MetricLabel:
        return MetricLabel.INDEPENDENT_RESEARCH

    @property
    def metric_type(self) -> MetricType:
        return MetricType.CATEGORY

    def calculate(self, ref: Optional[np.ndarray], out: np.ndarray, **kwargs) -> MetricResult:
        category = kwargs.get("category", "")
        if category not in ("anime", "architecture"):
            return MetricResult(self.name, MetricStatus.NOT_APPLICABLE, None, "")
            
        if ref is None:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error="Reference required")
            
        try:
            import cv2
            ref_prep, out_prep = validate_and_prepare_images(ref, out, allow_alignment=kwargs.get("allow_alignment", False))
            
            if ref_prep.dtype != np.uint8:
                ref_cv = (np.clip(ref_prep, 0.0, 1.0) * 255.0).astype(np.uint8)
                out_cv = (np.clip(out_prep, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                ref_cv = ref_prep
                out_cv = out_prep
                
            gray_ref = cv2.cvtColor(ref_cv, cv2.COLOR_RGB2GRAY) if ref_cv.ndim == 3 else ref_cv
            gray_out = cv2.cvtColor(out_cv, cv2.COLOR_RGB2GRAY) if out_cv.ndim == 3 else out_cv
            
            # Canny edge on reference
            edges_ref = cv2.Canny(gray_ref, 100, 200)
            
            # Mask SSIM to only care about edges (using dilate to grab regions near edges)
            kernel = np.ones((3,3), np.uint8)
            edge_mask = cv2.dilate(edges_ref, kernel, iterations=1) > 0
            
            if not np.any(edge_mask):
                return MetricResult(self.name, MetricStatus.NOT_APPLICABLE, None, "", error="No edges found in reference")
                
            # Compute SSIM on the whole image, but we want the full SSIM map
            from skimage.metrics import structural_similarity
            score, diff = structural_similarity(gray_ref, gray_out, full=True)
            
            # SSIM on edges
            edge_ssim = np.mean(diff[edge_mask])
            return MetricResult(self.name, MetricStatus.OK, float(edge_ssim), "")
            
        except Exception as e:
            return MetricResult(self.name, MetricStatus.ERROR, None, "", error=str(e))

MetricRegistry.register(EdgePreservationMetric())
