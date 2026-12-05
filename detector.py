"""YOLO person detector. Reusable by the dashboard and the FastAPI service."""
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import cv2

PERSON_CLASS_ID = 0  # COCO class 0 = person


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


@dataclass
class DetectionResult:
    ok: bool                       # False = inference failed (NOT "no person")
    person_detected: bool = False
    person_count: int = 0
    max_confidence: float = 0.0
    detections: List[Detection] = field(default_factory=list)
    inference_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self):
        return asdict(self)        # JSON-ready, handy for FastAPI


class PersonDetector:
    def __init__(self, model_path="yolo11n.pt", conf=0.5, imgsz=640):
        from ultralytics import YOLO   # imported here so import errors are clear
        self.model = YOLO(model_path)  # downloads weights on first run
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, frame) -> DetectionResult:
        t0 = time.time()
        try:
            res = self.model.predict(frame, classes=[PERSON_CLASS_ID],
                                     conf=self.conf, imgsz=self.imgsz,
                                     verbose=False)[0]
            dets = []
            for b in res.boxes:
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
                dets.append(Detection(x1, y1, x2, y2, float(b.conf[0])))
            return DetectionResult(
                ok=True,
                person_detected=len(dets) > 0,
                person_count=len(dets),
                max_confidence=max((d.confidence for d in dets), default=0.0),
                detections=dets,
                inference_ms=(time.time() - t0) * 1000,
            )
        except Exception as e:  # never report a failed inference as "no person"
            return DetectionResult(ok=False, error=f"{type(e).__name__}: {e}",
                                   inference_ms=(time.time() - t0) * 1000)

    @staticmethod
    def annotate(frame, result: DetectionResult):
        out = frame.copy()
        for d in result.detections:
            cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), (0, 0, 255), 2)
            cv2.putText(out, f"person {d.confidence:.2f}", (d.x1, max(d.y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return out
