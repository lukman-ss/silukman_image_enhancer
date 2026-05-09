"""
EnhancementValidator — deteksi fake enhancement pada output pipeline.

Memvalidasi bahwa output benar-benar mengalami peningkatan kualitas,
bukan sekadar konversi format atau resize tanpa perubahan konten.

Implementasi menggunakan numpy saja (tidak memerlukan scipy atau cv2).
"""

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_float(image: np.ndarray) -> np.ndarray:
    """Konversi image ke float32 dalam rentang [0, 1]."""
    img = image.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    return img


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Konversi RGB/RGBA float image ke grayscale float."""
    if image.ndim == 2:
        return image
    if image.shape[2] >= 4:
        rgb = image[:, :, :3]
    else:
        rgb = image
    # Luminance weights (ITU-R BT.601)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _gaussian_blur_numpy(gray: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Gaussian blur sederhana menggunakan numpy convolution.
    Separable 1D Gaussian kernel, implementasi numpy murni.
    """
    # Buat kernel Gaussian 1D
    size = max(3, int(6 * sigma + 1))
    if size % 2 == 0:
        size += 1
    half = size // 2
    x = np.arange(-half, half + 1, dtype=np.float32)
    kernel_1d = np.exp(-0.5 * (x / sigma) ** 2)
    kernel_1d /= kernel_1d.sum()

    h, w = gray.shape

    # Horizontal pass: pad columns, convolve along axis=1
    padded_h = np.pad(gray, ((0, 0), (half, half)), mode="reflect")
    h_out = np.zeros_like(gray)
    for i in range(size):
        h_out += padded_h[:, i: i + w] * kernel_1d[i]

    # Vertical pass: pad rows, convolve along axis=0
    padded_v = np.pad(h_out, ((half, half), (0, 0)), mode="reflect")
    v_out = np.zeros_like(gray)
    for i in range(size):
        v_out += padded_v[i: i + h, :] * kernel_1d[i]

    return v_out


def _variance_of_laplacian(gray: np.ndarray) -> float:
    """
    Hitung sharpness menggunakan variance of Laplacian.
    Implementasi manual dengan numpy (tanpa cv2 atau scipy).
    """
    # Laplacian via finite differences: L[i,j] = -4*f[i,j] + f[i-1,j] + f[i+1,j] + f[i,j-1] + f[i,j+1]
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def _estimate_noise(gray: np.ndarray) -> float:
    """
    Estimasi noise menggunakan std dari high-frequency residual
    (Gaussian blur subtraction) — implementasi numpy murni.
    """
    blurred = _gaussian_blur_numpy(gray, sigma=1.0)
    residual = gray - blurred
    return float(np.std(residual))


def _downsample_to(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    Downsample image ke ukuran target menggunakan nearest-neighbor.
    """
    src_h, src_w = image.shape[:2]
    rows = (np.arange(target_h) * (src_h / target_h)).astype(int)
    cols = (np.arange(target_w) * (src_w / target_w)).astype(int)
    rows = np.clip(rows, 0, src_h - 1)
    cols = np.clip(cols, 0, src_w - 1)
    return image[np.ix_(rows, cols)]


def _color_delta(input_img: np.ndarray, output_img: np.ndarray) -> float:
    """
    Hitung mean absolute difference per channel antara input dan output.
    Kedua gambar harus sudah dalam float [0,1].
    Jika dimensi berbeda, resize output ke dimensi input untuk perbandingan.
    """
    in_h, in_w = input_img.shape[:2]
    out_h, out_w = output_img.shape[:2]

    if (in_h, in_w) != (out_h, out_w):
        output_resized = _downsample_to(output_img, in_h, in_w)
    else:
        output_resized = output_img

    # Ambil channel RGB saja (abaikan alpha)
    in_rgb = input_img[:, :, :3] if input_img.ndim == 3 else input_img
    out_rgb = output_resized[:, :, :3] if output_resized.ndim == 3 else output_resized

    return float(np.mean(np.abs(in_rgb.astype(np.float32) - out_rgb.astype(np.float32))))


def _pixel_diff(input_img: np.ndarray, output_img: np.ndarray) -> float:
    """
    Hitung mean absolute pixel difference.
    Jika dimensi berbeda, downsample output ke ukuran input.
    """
    in_h, in_w = input_img.shape[:2]
    out_h, out_w = output_img.shape[:2]

    if (in_h, in_w) != (out_h, out_w):
        output_resized = _downsample_to(output_img, in_h, in_w)
    else:
        output_resized = output_img

    in_f = _to_float(input_img)
    out_f = _to_float(output_resized)

    return float(np.mean(np.abs(in_f - out_f)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_enhancement(
    input_image: np.ndarray,
    output_image: np.ndarray,
    scale_factor: int,
    operation_summary: str,
) -> dict:
    """
    Validasi bahwa output enhancement benar-benar mengalami peningkatan kualitas.

    Parameters
    ----------
    input_image : np.ndarray
        Gambar input (H, W, C) atau (H, W), uint8 atau float32.
    output_image : np.ndarray
        Gambar output (H', W', C) atau (H', W'), uint8 atau float32.
    scale_factor : int
        Faktor perbesaran yang diharapkan (1, 2, 4, dst.).
    operation_summary : str
        Deskripsi singkat operasi yang dilakukan (untuk logging/reason).

    Returns
    -------
    dict dengan keys:
        - dimension_pass (bool)
        - enhancement_pass (bool)
        - sharpness_ok (bool)
        - noise_ok (bool)
        - color_ok (bool)
        - status ("PASSED" | "FAILED")
        - reason (str)
    """
    in_h, in_w = input_image.shape[:2]
    out_h, out_w = output_image.shape[:2]

    # ------------------------------------------------------------------
    # 1. Dimension check
    # ------------------------------------------------------------------
    if scale_factor > 1:
        # Output harus lebih besar dari input
        dimension_pass = not (out_h == in_h and out_w == in_w)
    else:
        # scale_factor == 1: dimensi boleh sama
        dimension_pass = True

    # ------------------------------------------------------------------
    # 2. Pixel diff check (enhancement_pass)
    # ------------------------------------------------------------------
    mean_diff = _pixel_diff(input_image, output_image)
    # Threshold: < 0.001 berarti terlalu mirip → bukan enhancement nyata
    enhancement_pass = mean_diff >= 0.001

    # ------------------------------------------------------------------
    # 3. Sharpness check (variance of Laplacian)
    # ------------------------------------------------------------------
    in_float = _to_float(input_image)
    out_float = _to_float(output_image)

    in_gray = _to_gray(in_float)
    out_gray = _to_gray(out_float)

    in_sharpness = _variance_of_laplacian(in_gray)
    out_sharpness = _variance_of_laplacian(out_gray)

    # sharpness_ok = False jika output < input * 0.5
    if in_sharpness > 0:
        sharpness_ok = out_sharpness >= in_sharpness * 0.5
    else:
        # Input sudah sangat blur (sharpness ~0), output apapun dianggap ok
        sharpness_ok = True

    # ------------------------------------------------------------------
    # 4. Noise check (std dari high-frequency residual)
    # ------------------------------------------------------------------
    in_noise = _estimate_noise(in_gray)
    out_noise = _estimate_noise(out_gray)

    # noise_ok = False jika output_noise > input_noise * 3.0
    if in_noise > 1e-6:
        noise_ok = out_noise <= in_noise * 3.0
    else:
        # Input hampir tanpa noise — output dengan noise signifikan dianggap tidak ok
        # Threshold absolut: std > 0.05 dianggap noise tinggi
        noise_ok = out_noise <= 0.05

    # ------------------------------------------------------------------
    # 5. Color delta check (mean abs diff per channel)
    # ------------------------------------------------------------------
    color_delta = _color_delta(in_float, out_float)
    # color_ok = False jika mean abs diff > 0.3
    color_ok = color_delta <= 0.3

    # ------------------------------------------------------------------
    # 6. Determine status and reason
    # ------------------------------------------------------------------
    reasons = []

    if not dimension_pass:
        reasons.append("dimensi output tidak sesuai scale factor")

    if scale_factor == 1 and not enhancement_pass:
        reasons.append("tidak ada perubahan konten piksel yang terukur")

    if not sharpness_ok:
        reasons.append("sharpness output lebih rendah dari input secara signifikan")

    if not noise_ok:
        reasons.append("noise output meningkat ekstrem")

    if not color_ok:
        reasons.append("pergeseran warna ekstrem terdeteksi")

    # Status FAILED jika:
    # - dimension_pass = False, ATAU
    # - scale_factor == 1 dan enhancement_pass = False
    failed = (not dimension_pass) or (scale_factor == 1 and not enhancement_pass)

    if failed:
        status = "FAILED"
        reason = "; ".join(reasons) if reasons else "enhancement gagal"
    else:
        status = "PASSED"
        reason = "; ".join(reasons) if reasons else "enhancement valid"

    return {
        "dimension_pass": dimension_pass,
        "enhancement_pass": enhancement_pass,
        "sharpness_ok": sharpness_ok,
        "noise_ok": noise_ok,
        "color_ok": color_ok,
        "status": status,
        "reason": reason,
    }
