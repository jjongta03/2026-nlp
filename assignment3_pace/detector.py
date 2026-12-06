"""RGB-only YOLO11n inference. Training frameworks and simulator are not imported."""
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent/'models/vehicle_night_yolo11n.onnx'


class VehicleDetector:
    def __init__(self, model_path=MODEL_PATH, confidence=.25, threads=4):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(Path(model_path).read_bytes(), options,
                                            providers=['CPUExecutionProvider'])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].shape != [1, 3, 224, 384]:
            raise ValueError('detector must accept float RGB [1,3,224,384]')
        self.input_name = inputs[0].name
        self.confidence = float(confidence)
        self.threads = int(threads)

    @staticmethod
    def preprocess(rgb):
        if rgb.shape != (180, 320, 3) or rgb.dtype != np.uint8:
            raise ValueError('expected RGB uint8 (180,320,3)')
        # Same aspect-preserving letterbox as training, with four padded rows.
        image = np.full((224, 384, 3), 114, np.uint8)
        image[4:220] = cv2.resize(rgb, (384, 216), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)/255.

    @staticmethod
    def decode(output, confidence=.25, iou=.45):
        output = np.asarray(output)
        if output.ndim != 3 or output.shape[:2] != (1, 6) or not np.isfinite(output).all():
            raise ValueError('expected finite YOLO output [1,6,N]')
        rows = output[0].T
        classes = rows[:, 4:].argmax(axis=1)
        scores = rows[np.arange(len(rows)), 4+classes]
        keep = (scores >= confidence) & (rows[:, 2] > 0) & (rows[:, 3] > 0)
        rows, classes, scores = rows[keep], classes[keep], scores[keep]
        boxes = rows[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:]/2
        detections = []
        for cls in (0, 1):
            indices = np.flatnonzero(classes == cls)
            if not len(indices):
                continue
            selected = cv2.dnn.NMSBoxes(boxes[indices].tolist(), scores[indices].tolist(),
                                       float(confidence), float(iou), top_k=300)
            for local in np.asarray(selected, dtype=int).reshape(-1):
                idx = indices[local]
                x, y, w, h = boxes[idx]
                coords = np.array([x, y-4, x+w, y+h-4], dtype=float)/1.2
                coords[[0, 2]] = np.clip(coords[[0, 2]], 0, 320)
                coords[[1, 3]] = np.clip(coords[[1, 3]], 0, 180)
                if coords[2]-coords[0] < 1 or coords[3]-coords[1] < 1:
                    continue
                detections.append(dict(class_id=cls, score=float(scores[idx]), box=coords.tolist()))
        return sorted(detections, key=lambda d: -d['score'])

    def detect(self, rgb, confidence=None):
        tensor = self.preprocess(rgb)
        output = self.session.run(None, {self.input_name: tensor})[0]
        return self.decode(output, self.confidence if confidence is None else confidence)
