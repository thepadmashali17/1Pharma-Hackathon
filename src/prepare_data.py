import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

from tqdm import tqdm
import numpy as np
from PIL import Image
try:
	from pyzbar.pyzbar import decode as zbar_decode  # requires ZBar DLL on Windows
	ZBAR_AVAILABLE = True
except Exception:
	ZBAR_AVAILABLE = False
import cv2


def _xyxy_to_yolo(
	x_min: float,
	y_min: float,
	x_max: float,
	y_max: float,
	img_w: float,
	img_h: float,
) -> Tuple[float, float, float, float]:
	"""Convert [x_min, y_min, x_max, y_max] to YOLO normalized [x_c, y_c, w, h]."""
	# Clamp inputs to image boundaries for safety
	x_min = max(0.0, min(x_min, img_w))
	y_min = max(0.0, min(y_min, img_h))
	x_max = max(0.0, min(x_max, img_w))
	y_max = max(0.0, min(y_max, img_h))

	box_w = max(0.0, x_max - x_min)
	box_h = max(0.0, y_max - y_min)
	if img_w <= 0 or img_h <= 0 or box_w <= 0 or box_h <= 0:
		return 0.5, 0.5, 0.0, 0.0

	x_c = x_min + box_w / 2.0
	y_c = y_min + box_h / 2.0

	# Normalize
	x_c_n = x_c / img_w
	y_c_n = y_c / img_h
	w_n = box_w / img_w
	h_n = box_h / img_h
	return x_c_n, y_c_n, w_n, h_n


def prepare_yolo_labels(
	annotations_path: Path,
	images_dir: Path,
	labels_out_dir: Path,
	image_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"),
) -> None:
	"""
	Read dataset JSON annotations and emit YOLOv8 label files.

	Assumptions about input structure:
	- annotations JSON path: data/train/labels/_annotations.json
	- JSON format example:
	  {
	    "images": [
	      {
	        "image_id": "img001",
	        "file_name": "img001.jpg",
	        "width": 1280,
	        "height": 720,
	        "bboxes": [[x_min, y_min, x_max, y_max], ...]
	      },
	      ...
	    ]
	  }
	- Only one class: class index 0 ('qr').
	"""

	labels_out_dir.mkdir(parents=True, exist_ok=True)

	with annotations_path.open("r", encoding="utf-8") as f:
		data: Dict = json.load(f)

	images: List[Dict] = data.get("images", [])
	if not images:
		raise ValueError("No images found in annotations JSON.")

	for item in tqdm(images, desc="Converting to YOLO labels"):
		file_name = item.get("file_name") or item.get("image") or item.get("path")
		if not file_name:
			# Fallback to image_id + search for file
			image_id = item.get("image_id") or item.get("id")
			if image_id:
				# Try to locate by extension
				candidate = None
				for ext in image_extensions:
					p = images_dir / f"{image_id}{ext}"
					if p.exists():
						candidate = p.name
						break
				file_name = candidate
		if not file_name:
			# Skip if cannot resolve filename
			continue

		img_w = float(item.get("width", 0))
		img_h = float(item.get("height", 0))
		bboxes = item.get("bboxes") or item.get("boxes") or []

		# Prepare label lines
		label_lines: List[str] = []
		for bbox in bboxes:
			if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
				continue
			xmin, ymin, xmax, ymax = map(float, bbox)
			xc, yc, w, h = _xyxy_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
			# Skip degenerate boxes
			if w <= 0.0 or h <= 0.0:
				continue
			label_lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

		# Write label file alongside labels_out_dir
		stem = Path(file_name).stem
		label_path = labels_out_dir / f"{stem}.txt"
		with label_path.open("w", encoding="utf-8") as lf:
			lf.write("\n".join(label_lines))


def main() -> None:
	project_root = Path(__file__).resolve().parents[1]
	annotations_path = project_root / "data" / "train" / "labels" / "_annotations.json"
	images_dir = project_root / "data" / "train" / "images"
	labels_out_dir = project_root / "data" / "train" / "labels"

	if not images_dir.exists():
		images_dir.mkdir(parents=True, exist_ok=True)

	if annotations_path.exists():
		prepare_yolo_labels(
			annotations_path=annotations_path,
			images_dir=images_dir,
			labels_out_dir=labels_out_dir,
		)
	else:
		# Fallback: auto-annotate with pyzbar if available, else OpenCV QRCodeDetector
		if ZBAR_AVAILABLE:
			print("_annotations.json not found. Auto-annotation with pyzbar...")
		else:
			print("_annotations.json not found. Auto-annotation with OpenCV QRCodeDetector...")
		labels_out_dir.mkdir(parents=True, exist_ok=True)
		image_paths = []
		for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
			image_paths.extend(sorted(images_dir.rglob(ext)))
		for img_path in tqdm(image_paths, desc="Auto-annotating"):
			try:
				img_pil = Image.open(img_path).convert("RGB")
				w, h = img_pil.size
				lines = []
				if ZBAR_AVAILABLE:
					decoded = zbar_decode(img_pil)
					for d in decoded:
						x, y, bw, bh = d.rect.left, d.rect.top, d.rect.width, d.rect.height
						x1, y1 = float(x), float(y)
						x2, y2 = float(x + bw), float(y + bh)
						xc, yc, wn, hn = _xyxy_to_yolo(x1, y1, x2, y2, float(w), float(h))
						if wn > 0 and hn > 0:
							lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
				else:
					img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
					detector = cv2.QRCodeDetector()
					# Try multi first
					retval, decoded_info, points, _ = detector.detectAndDecodeMulti(img_cv)
					if retval and points is not None:
						for pts in points:
							xs = pts[:, 0]
							ys = pts[:, 1]
							x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
							xc, yc, wn, hn = _xyxy_to_yolo(x1, y1, x2, y2, float(w), float(h))
							if wn > 0 and hn > 0:
								lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
					else:
						# Fallback single detect
						ret_single, pts = detector.detect(img_cv)
						if ret_single and pts is not None:
							xs = pts[0][:, 0]
							ys = pts[0][:, 1]
							x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
							xc, yc, wn, hn = _xyxy_to_yolo(x1, y1, x2, y2, float(w), float(h))
							if wn > 0 and hn > 0:
								lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
				label_path = labels_out_dir / f"{img_path.stem}.txt"
				with label_path.open("w", encoding="utf-8") as lf:
					lf.write("\n".join(lines))
			except Exception:
				# Write empty file if error, to keep dataset aligned
				(label_path := labels_out_dir / f"{img_path.stem}.txt").write_text("")

	print(f"YOLO labels written to: {labels_out_dir}")


if __name__ == "__main__":
	main()


