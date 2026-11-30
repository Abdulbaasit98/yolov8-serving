# YOLOv8 detection service (FastAPI + ONNX Runtime)

A small HTTP service that serves a YOLOv8n object detector. Upload an image, get back
boxes, classes and confidences in original image pixels. Packaged as a Docker image.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status, active ONNX Runtime providers, number of classes |
| POST | `/predict?conf=0.25&iou=0.45` | Multipart upload field `file`; returns detections as JSON |

Example:

```bash
curl -F "file=@bus.jpg" "http://localhost:8000/predict?conf=0.5"
```

```json
{
  "image_size": {"width": 810, "height": 1080},
  "count": 4,
  "detections": [
    {"class_id": 0, "label": "person", "confidence": 0.8902, "box": [670.4, 380.6, 809.9, 879.7]},
    {"class_id": 5, "label": "bus", "confidence": 0.8434, "box": [31.5, 230.7, 801.4, 775.8]}
  ]
}
```

Limits: uploads above 10 MB return 413, undecodable images return 400.

## Run

Local:

```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Docker (CPU):

```bash
docker build -t yolo-service .
docker run -p 8000:8000 yolo-service
```

GPU: use an NVIDIA CUDA base image, install `onnxruntime-gpu`, and set
`ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider`.

## Tests

```bash
pytest -q
```

The tests cover the health endpoint, detection on the bundled bus image (5 detections
with the PyTorch model, including the bus and four people), the confidence threshold,
rejection of bad and oversized uploads, and NMS.

## Design notes

- **Preprocessing:** letterbox resize to 640×640 with gray padding, BGR→RGB, scaled to [0, 1].
- **Postprocessing:** per-anchor argmax over class scores, confidence filter, then class-aware
  greedy NMS. Boxes are mapped back to original image pixels by removing the padding and
  dividing by the scale factor.
- **Model:** YOLOv8n exported to ONNX at fixed 640×640, batch 1 (see the sibling project
  `yolov8-onnx-tensorrt` for the export and benchmark).

## Limitations

- Only the CPU provider was run in this environment. The GPU path is set up but not measured here.
- The Docker image was not built in this environment (no Docker daemon). Build it before relying on it.
- The service loads one model and runs one request at a time. There is no batching and no
  authentication. Add both before exposing it to users.
- The model file (`models/yolov8n.onnx`, 12.85 MB) is not stored in the repository. Copy it into `models/` before `docker build`.
