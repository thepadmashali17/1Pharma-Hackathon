## Multi-QR Code Recognition for Medicine Packs

Robust end-to-end pipeline to detect multiple QR codes on medicine pack images (Stage 1) and optionally decode each detected QR's content (Stage 2). Built with YOLOv8, OpenCV/Pillow, and pyzbar. No external/paid APIs.

### Repository Structure
```
multiqr-hackathon/
├── README.md
├── requirements.txt
├── qr_dataset.yaml
├── train.py
├── infer.py
├── evaluate.py
├── data/
│   └── (Place dataset here)
│   └── demo_images/
├── outputs/
│   └── (Final JSON files will be saved here)
└── src/
    ├── __init__.py
    ├── models/
    ├── datasets/
    ├── utils/
    └── prepare_data.py
```

### Dataset Expectation
- Place training data under `data/train/images` and the annotations JSON at `data/train/labels/_annotations.json`.
- Expected JSON structure example:
```json
{
  "images": [
    {
      "image_id": "img001",
      "file_name": "img001.jpg",
      "width": 1280,
      "height": 720,
      "bboxes": [[x_min, y_min, x_max, y_max], ...]
    }
  ]
}
```

### Setup
1. Create and activate a virtual environment
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

Notes:
- If you use GPU, consider installing the CUDA-specific `torch` build from PyTorch instructions.
- `pyzbar` may require the ZBar shared library:
  - Windows: install `zbar` via prebuilt binaries (e.g., include DLL in PATH). If not available, decoding still runs but may fail; detection remains unaffected.
  - macOS: `brew install zbar`
  - Ubuntu/Debian: `sudo apt-get install libzbar0`

### Data Preparation (YOLOv8 labels)
Dataset download link (organizers): `https://drive.google.com/file/d/1YCQggB6DdBEeIeBJy_odCW8ma_dq6Fg9/view?usp=sharing`
Place files as:
- Images: `data/train/images`
- Optional ground-truth annotations: `data/train/labels/_annotations.json`

Convert the annotation JSON into YOLOv8 text label files under `data/yolo_labels`:
```powershell
python -m src.prepare_data
```
This creates one `.txt` per image with lines:
```
0 <x_center_norm> <y_center_norm> <width_norm> <height_norm>
```

If `_annotations.json` is missing, the script will auto-annotate by scanning QR codes in `data/train/images` using OpenCV's QRCodeDetector and generate labels from the detected bounding boxes. This is a convenient bootstrap but not a replacement for curated annotations.

**Note:** Annotation was performed using OpenCV, not pyzbar.

Annotation flow summary:
- With GT JSON: XYXY → YOLO normalized labels (class `0: qr`).
- Without GT JSON: OpenCV QRCodeDetector is used to bootstrap labels; you can manually review or refine.

Self-evaluation (optional): given a ground-truth JSON in the same schema as the detection submission, you can compute IoU-based precision/recall/F1.
```bash
python evaluate.py --gt path/to/gt.json --pred outputs/submission_detection_1.json --iou 0.5
```

### Training
Trains YOLOv8n using `qr_dataset.yaml`.
```bash
python train.py
```
Outputs are written to `runs/detect/...` and the best model to `runs/detect/weights/best.pt` (path printed at the end of training).

### Inference and Submissions
Generates both required JSON files for the test images.
```bash
python infer.py \
  --model runs/detect/weights/best.pt \
  --input path/to/test_images \
  --output_detection outputs/submission_detection_1.json \
  --output_decoding outputs/submission_decoding_2.json
```

Output formats:
- Detection JSON (`submission_detection_1.json`):
```json
[{"image_id": "img001", "qrs": [{"bbox": [x_min, y_min, x_max, y_max]}]}]
```
- Decoding JSON (`submission_decoding_2.json`):
```json
[{"image_id": "img001", "qrs": [{"bbox": [...], "value": "B12345", "type": "batch"}]}]
```

Decoding is best-effort. If decoding fails for a box, `value` is set to `null` in JSON.

### Reproducibility
End-to-end reproducible from a clean clone:
1. Create venv and `pip install -r requirements.txt`
2. Place dataset in `data/train/images` and `data/train/labels/_annotations.json`
3. `python -m src.prepare_data`
4. `python train.py`
5. `python infer.py --model runs/detect/weights/best.pt --input <test_images_dir> --output_detection outputs/submission_detection_1.json --output_decoding outputs/submission_decoding_2.json`

### Notes and Tips
- Improve robustness by increasing training epochs, using data augmentation, and raising image size.
- Ensure images cover tilt/blur/partial occlusions for better generalization.

