# Image Enchanter CLI Tools

Koleksi CLI utilities untuk Image Enchanter.

## compare_images.py

Tool untuk membandingkan gambar sebelum dan sesudah enhancement secara kuantitatif.

### Usage

```bash
# Basic comparison
python tools/compare_images.py input.jpg output.jpg --scale 4

# Dengan detailed JSON report
python tools/compare_images.py input.jpg output.jpg --scale 4 --report

# Dengan crop comparison export
python tools/compare_images.py input.jpg output.jpg --scale 4 --crops face,eye,hair,clothing,object,background,edge

# Kombinasi semua opsi
python tools/compare_images.py input.jpg output.jpg --scale 4 --report --crops face,eye,hair,clothing,object,background,edge
```

### Arguments

- `before`: Path ke gambar input (sebelum enhancement)
- `after`: Path ke gambar output (setelah enhancement)
- `--scale`: Scale factor yang diharapkan (1, 2, 4, 8) - **required**
- `--report`: Simpan detailed JSON report ke file (optional)
- `--crops`: Comma-separated list crop regions untuk ekspor (face, eye, hair, clothing, object, background, edge, text, center, detail) (optional)

### Output

Tool akan menampilkan:
- **Scale Pass**: YES/NO - apakah dimensi output sesuai scale factor
- **Sharpness Before/After**: Nilai ketajaman sebelum dan sesudah
- **Noise Before/After**: Nilai noise sebelum dan sesudah
- **Enhancement Score**: Skor agregat enhancement (0-10)
- **Verdict**: Penilaian kualitas (FAILED_FAKE_ENHANCEMENT, WEAK, ACCEPTABLE, GOOD, EXCELLENT)

### JSON Report

Jika opsi `--report` digunakan, tool akan menyimpan file JSON dengan nama `{output}_comparison_report.json` yang berisi:
- Path file before dan after
- Scale factor
- Dimensi before, after, dan expected
- Scale pass status
- Semua metrik (sharpness, noise)
- Quality report lengkap dengan semua skor

### Crop Comparisons

Jika opsi `--crops` digunakan, tool akan mengekspor crop comparison 3 panel untuk region yang dipilih:

- Original
- Bicubic resize baseline
- AI enhanced

Region yang tersedia:

- **face**: Region 30% dari tengah atas (posisi wajah umum)
- **eye**: Region mata/perincian wajah atas
- **hair**: Region rambut
- **clothing**: Region tekstur pakaian
- **object**: Region objek kanan bawah
- **background**: Region latar
- **edge**: Region tepi/detail kontras
- **text**: Region teks/logo bawah
- **center**: Region 25% dari tengah gambar
- **detail**: Region 20% dari kanan atas (area detail lama)

Crop comparisons disimpan di folder `crop_comparisons/` dengan format `crop_comparison_{type}.png`.

### Examples

```bash
# Verifikasi enhancement berhasil
$ python tools/compare_images.py photo.jpg photo_enhanced.png --scale 4

Scale Pass:        YES
Sharpness Before:  2.34  |  After: 6.78
Noise Before:      0.45  |  After: 0.21
Enhancement Score: 6.82
Verdict:           GOOD

# Generate report untuk dokumentasi
$ python tools/compare_images.py photo.jpg photo_enhanced.png --scale 4 --report
...
Detailed report saved: photo_enhanced_comparison_report.json

# Ekspor crop untuk visual inspection
$ python tools/compare_images.py portrait.jpg portrait_enhanced.png --scale 4 --crops face,eye,hair,clothing
...
Crop comparison saved: crop_comparisons/crop_comparison_face.png
Crop comparison saved: crop_comparisons/crop_comparison_eye.png
```

## preset_ab_test.py

Tool development untuk menjalankan beberapa preset secara berurutan, membandingkan hasil dengan bicubic resize, lalu memilih preset terbaik berdasarkan final verdict, crop/global bicubic comparison, detail gain, sharpness, dan export validation.

Default-nya aman untuk PC: input besar dibuatkan working copy dengan sisi terpanjang 768 px. Gunakan `--full-size` hanya jika memang ingin menjalankan semua preset pada file asli penuh.

### Usage

```bash
# Safe preview-sized A/B run
python app/scripts/test_presets.py samples/IMG-20250403-WA0062.jpg --output-dir preset_ab_results --scale 2 --backend onnx_directml

# Full-resolution A/B run, lebih berat
python app/scripts/test_presets.py samples/IMG-20250403-WA0062.jpg --output-dir preset_ab_full --scale 2 --backend onnx_directml --full-size

# Pilih preset yang ingin dibandingkan
python app/scripts/test_presets.py input.jpg --presets "Portrait Natural,Balanced HD,Strong Detail,Product HD,Compressed WhatsApp Repair"
```

### Output

Tool akan membuat:

- `preset_ab_test_report.json`
- `preset_ab_comparison_sheet.jpg`
- output bicubic baseline
- output dan report untuk setiap preset

Report berisi:

- `best_result.preset`
- `best_result.model`
- `best_result.score`
- `best_result.reason`
- `results[].model_requested`
- `results[].model_actual`
- `results[].is_better_than_resize`
- `results[].detail_gain_score`
- `results[].model_routing_reason`

### Integration dengan Testing

Tool ini dapat digunakan dalam automated testing:

```python
import subprocess
import json

result = subprocess.run(
    ["python", "tools/compare_images.py", "input.jpg", "output.jpg", 
     "--scale", "4", "--report"],
    capture_output=True,
    text=True
)

# Parse output untuk assertion
assert "Scale Pass:        YES" in result.stdout
assert result.returncode == 0

# Load JSON report untuk detailed checks
with open("output_comparison_report.json") as f:
    report = json.load(f)
    assert report["scale_pass"] == True
    assert report["quality_report"]["verdict"] != "FAILED_FAKE_ENHANCEMENT"
```

## Requirements

Tool ini memerlukan:
- `numpy`
- `pillow`
- `app.quality_scorer` (dari Image Enchanter)

Semua dependencies sudah terinstall jika Anda menginstall Image Enchanter dengan `pip install -r requirements.txt`.
