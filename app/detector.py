"""YOLOv8 ONNX detector: letterbox preprocessing, ONNX Runtime inference, decoding and NMS."""
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    box: list  # [x1, y1, x2, y2] in original image pixels


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy NMS. Returns indices of kept boxes, highest score first."""
    if boxes.size == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


class Detector:
    def __init__(self, model_path: str, labels: list[str], imgsz: int = 640, providers: list[str] | None = None):
        self.session = ort.InferenceSession(
            model_path,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.labels = labels
        self.imgsz = imgsz

    @property
    def active_providers(self) -> list[str]:
        return self.session.get_providers()

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        scale = min(self.imgsz / h, self.imgsz / w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w, pad_h = self.imgsz - new_w, self.imgsz - new_h
        left, top = pad_w // 2, pad_h // 2
        padded = cv2.copyMakeBorder(
            resized, top, pad_h - top, left, pad_w - left,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        return padded, scale, left, top

    def detect(self, img_bgr: np.ndarray, conf_thr: float = 0.25, iou_thr: float = 0.45) -> list[Detection]:
        orig_h, orig_w = img_bgr.shape[:2]
        padded, scale, pad_x, pad_y = self._letterbox(img_bgr)

        blob = padded[:, :, ::-1].transpose(2, 0, 1)[None]  # BGR->RGB, HWC->NCHW
        blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0

        raw = self.session.run(None, {self.input_name: blob})[0]  # (1, 4 + num_classes, num_anchors)
        preds = raw[0].T  # (num_anchors, 4 + num_classes)

        class_scores = preds[:, 4:]
        class_ids = class_scores.argmax(axis=1)
        scores = class_scores[np.arange(len(class_ids)), class_ids]

        mask = scores >= conf_thr
        preds, class_ids, scores = preds[mask], class_ids[mask], scores[mask]
        if preds.shape[0] == 0:
            return []

        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

        # Class-aware NMS: offset each class so boxes from different classes never overlap.
        offsets = class_ids[:, None].astype(np.float32) * 7680.0
        keep = nms(boxes + offsets, scores, iou_thr)

        results = []
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            x1 = np.clip((x1 - pad_x) / scale, 0, orig_w)
            y1 = np.clip((y1 - pad_y) / scale, 0, orig_h)
            x2 = np.clip((x2 - pad_x) / scale, 0, orig_w)
            y2 = np.clip((y2 - pad_y) / scale, 0, orig_h)
            cid = int(class_ids[i])
            results.append(
                Detection(
                    class_id=cid,
                    label=self.labels[cid],
                    confidence=round(float(scores[i]), 4),
                    box=[round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                )
            )
        return results
