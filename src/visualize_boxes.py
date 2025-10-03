import json
import cv2
import os

def draw_boxes(image_path, gt_boxes, pred_boxes, out_path):
    img = cv2.imread(image_path)
    # Draw ground truth boxes in green
    for box in gt_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    # Draw predicted boxes in red
    for box in pred_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.imwrite(out_path, img)

if __name__ == "__main__":
    img_id = "img001"
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    img_path = os.path.join(base_dir, "data", "train", "images", f"{img_id}.jpg")
    gt_path = os.path.join(base_dir, "data", "ground_truth_detection.json")
    pred_path = os.path.join(base_dir, "outputs", "submission_detection_train.json")
    out_path = os.path.join(base_dir, "outputs", f"{img_id}_boxes_vis.jpg")

    with open(gt_path, "r") as f:
        gt_data = json.load(f)
    with open(pred_path, "r") as f:
        pred_data = json.load(f)

    gt_boxes = []
    pred_boxes = []
    for item in gt_data:
        if item["image_id"] == img_id:
            gt_boxes = [q["bbox"] for q in item["qrs"]]
            break
    for item in pred_data:
        if item["image_id"] == img_id:
            pred_boxes = [q["bbox"] for q in item["qrs"]]
            break
    draw_boxes(img_path, gt_boxes, pred_boxes, out_path)
    print(f"Visualization saved to {out_path}")
