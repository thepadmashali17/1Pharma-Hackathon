from typing import TypedDict, List, Dict, Any


class QRBox(TypedDict):
	bbox: List[float]
	value: str | None
	type: str | None


class SubmissionItem(TypedDict):
	image_id: str
	qrs: List[Dict[str, Any]]


