from pathlib import Path

from ultralytics import YOLO


def main() -> None:
	project_root = Path(__file__).resolve().parent
	dataset_yaml = project_root / "qr_dataset.yaml"

	if not dataset_yaml.exists():
		raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml}")

	# Load pre-trained YOLOv8n model
	model = YOLO("yolov8n.pt")

	# Train
	results = model.train(
		data=str(dataset_yaml),
		epochs=50,
		imgsz=640,
		batch=16,
		project=str(project_root / "runs"),
		name="detect",
		save=True,
		exist_ok=True,
	)

	best_path = Path(results.save_dir) / "weights" / "best.pt"
	print(f"Training complete. Best model saved at: {best_path}")


if __name__ == "__main__":
	main()


