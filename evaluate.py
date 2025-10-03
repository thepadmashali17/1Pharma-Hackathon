import json
from pathlib import Path
from typing import Dict, List, Any

from src.utils.metrics import compute_iou


def load_submission(path: Path) -> Dict[str, List[List[float]]]:
	with path.open("r", encoding="utf-8") as f:
		data = json.load(f)
	out: Dict[str, List[List[float]]] = {}
	for item in data:
		image_id = item["image_id"]
		boxes = [q["bbox"] for q in item.get("qrs", [])]
		out[image_id] = boxes
	return out


def load_ground_truth(path: Path) -> Dict[str, List[List[float]]]:
	# Expecting same JSON schema as submission for simplicity
	return load_submission(path)


def evaluate_detection(gt: Dict[str, List[List[float]]],
						 pred: Dict[str, List[List[float]]],
						 iou_threshold: float = 0.5) -> Dict[str, Any]:
	all_tp = 0
	all_fp = 0
	all_fn = 0
	for image_id, gt_boxes in gt.items():
		pred_boxes = pred.get(image_id, [])
		matched = set()
		for pb in pred_boxes:
			best_iou = 0.0
			best_idx = -1
			for gi, gb in enumerate(gt_boxes):
				if gi in matched:
					continue
				ious = compute_iou(pb, gb)
				if ious > best_iou:
					best_iou = ious
					best_idx = gi
			if best_iou >= iou_threshold and best_idx >= 0:
				matched.add(best_idx)
				all_tp += 1
			else:
				all_fp += 1
		all_fn += max(0, len(gt_boxes) - len(matched))

	precision = all_tp / (all_tp + all_fp) if (all_tp + all_fp) > 0 else 0.0
	recall = all_tp / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0.0
	f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
	return {"precision": precision, "recall": recall, "f1": f1,
			"tp": all_tp, "fp": all_fp, "fn": all_fn}


def main() -> None:
	project_root = Path(__file__).resolve().parent
	# Example usage (adjust file paths accordingly):
	# python evaluate.py --gt outputs/sample_gt.json --pred outputs/submission_detection_1.json
	import argparse
	parser = argparse.ArgumentParser()
	parser.add_argument("--gt", type=str, required=True, help="Path to ground truth JSON")
	parser.add_argument("--pred", type=str, required=True, help="Path to prediction JSON")
	parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
	args = parser.parse_args()

	gt = load_ground_truth(Path(args.gt))
	pred = load_submission(Path(args.pred))
	metrics = evaluate_detection(gt, pred, iou_threshold=args.iou)
	print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
	main()


