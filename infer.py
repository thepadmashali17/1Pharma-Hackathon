import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
from PIL import Image
from ultralytics import YOLO
try:
    from pyzbar.pyzbar import decode as zbar_decode  # optional
    ZBAR_AVAILABLE = True
except Exception:
    ZBAR_AVAILABLE = False
import cv2


def classify_qr_value(value: str | None) -> str | None:
	"""Heuristic classifier for QR content type.

	- If value starts with common manufacturer prefixes, label as 'manufacturer'
	- If it contains 'B' followed by digits or 'BATCH', label as 'batch'
	- If it contains 'MFR', label as 'manufacturer'
	- If it contains 'EXP' or 'MFD', we don't change type but could be metadata
	- Otherwise return None
	"""
	if not value:
		return None
	val = value.strip().upper()
	if val.startswith("MFR") or "MANUFACTURER" in val:
		return "manufacturer"
	if "BATCH" in val or any(val.startswith(prefix) for prefix in ("B", "B#", "B-") if len(val) > 1 and val[1:2].isdigit()):
		return "batch"
	if "REG" in val or "DRUG" in val:
		return "regulatory"
	if "DIST" in val or "DISTRIB" in val:
		return "distributor"
	return None


def load_model(model_path: Path) -> YOLO:
	model = YOLO(str(model_path))
	return model


def run_inference_on_dir(model: YOLO, input_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
	"""Run detection on all images and return mapping image_id -> list of boxes."""
	image_paths = []
	for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
		image_paths.extend(sorted(input_dir.rglob(ext)))

	results: Dict[str, List[Dict[str, Any]]] = {}
	for img_path in image_paths:
		img = Image.open(img_path).convert("RGB")
		pred = model.predict(source=np.array(img), imgsz=640, verbose=False)[0]

		boxes = []
		for b in pred.boxes:
			x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
			boxes.append({"bbox": [x1, y1, x2, y2]})

		image_id = img_path.stem
		results[image_id] = boxes
	return results


def decode_qrs_for_images(
	input_dir: Path,
	detections: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, List[Dict[str, Any]]]:
	"""For each detected bbox, crop and run pyzbar to decode, if possible."""
	decoded: Dict[str, List[Dict[str, Any]]] = {}
	for image_id, qrs in detections.items():
		# Find original image path by trying common extensions
		img_path = None
		for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
			candidate = input_dir / f"{image_id}{ext}"
			if candidate.exists():
				img_path = candidate
				break
		if img_path is None:
			decoded[image_id] = []
			continue

		img = Image.open(img_path).convert("RGB")
		w, h = img.size
		items: List[Dict[str, Any]] = []
		for box in qrs:
			x1, y1, x2, y2 = box["bbox"]
			# Clamp and convert to int pixel coordinates
			x1i = max(0, min(int(x1), w - 1))
			y1i = max(0, min(int(y1), h - 1))
			x2i = max(0, min(int(x2), w))
			y2i = max(0, min(int(y2), h))
			if x2i <= x1i or y2i <= y1i:
				items.append({"bbox": [x1, y1, x2, y2], "value": None})
				continue

			crop = img.crop((x1i, y1i, x2i, y2i))
			# Try decode with pyzbar; if unavailable, use OpenCV QRCodeDetector
			val = None
			if ZBAR_AVAILABLE:
				try:
					res = zbar_decode(crop)
					if res:
						val = res[0].data.decode("utf-8", errors="ignore")
				except Exception:
					val = None
			if val is None:
				try:
					det = cv2.QRCodeDetector()
					data, _pts, _ = det.detectAndDecode(cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR))
					if isinstance(data, str) and len(data) > 0:
						val = data
				except Exception:
					val = None

			type_guess = classify_qr_value(val)
			items.append({"bbox": [x1, y1, x2, y2], "value": val, "type": type_guess})
		decoded[image_id] = items
	return decoded


def save_submission_json(
	path: Path,
	structured: Dict[str, List[Dict[str, Any]]],
	include_values: bool,
) -> None:
	output_list: List[Dict[str, Any]] = []
	for image_id, qrs in structured.items():
		entry = {"image_id": image_id, "qrs": []}
		for q in qrs:
			item = {"bbox": q["bbox"]}
			if include_values:
				item["value"] = q.get("value")
				if q.get("type") is not None:
					item["type"] = q.get("type")
			entry["qrs"].append(item)
		output_list.append(entry)

	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as f:
		json.dump(output_list, f, indent=2)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Multi-QR detection and decoding")
	parser.add_argument(
		"--model",
		type=str,
		default="runs/detect/weights/best.pt",
		help="Path to trained YOLO model (best.pt)",
	)
	parser.add_argument(
		"--input",
		type=str,
		required=True,
		help="Directory containing input images",
	)
	parser.add_argument(
		"--output_detection",
		type=str,
		default="outputs/submission_detection_1.json",
		help="Path to save detection submission JSON",
	)
	parser.add_argument(
		"--output_decoding",
		type=str,
		default="outputs/submission_decoding_2.json",
		help="Path to save decoding submission JSON",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	model_path = Path(args.model)
	input_dir = Path(args.input)
	output_detection = Path(args.output_detection)
	output_decoding = Path(args.output_decoding)

	if not input_dir.exists():
		raise FileNotFoundError(f"Input directory not found: {input_dir}")
	if not model_path.exists():
		raise FileNotFoundError(f"Model not found: {model_path}")

	model = load_model(model_path)

	# Run detection on all images in the input directory
	detections = run_inference_on_dir(model, input_dir)

	# Format results for output
	output_list = []
	for image_id, qrs in detections.items():
		output_list.append({"image_id": image_id, "qrs": qrs})

	# Save detection results
	output_detection_path = Path(output_detection)
	output_detection_path.parent.mkdir(parents=True, exist_ok=True)
	with output_detection_path.open("w", encoding="utf-8") as f:
		json.dump(output_list, f, indent=2)

	print(f"Inference complete. Results saved to {output_detection}")


if __name__ == "__main__":
	main()


