import numpy as np
from typing import Dict, Optional

from .utils import logmel, normalize_01

CLASSES = ["alarm", "contact", "territorial"]

# ---------- Heuristic baseline ----------
class HeuristicClassifier:
    def classify(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        # crude features
        zcr = (np.abs(np.diff(np.sign(y))) > 0).mean()
        Y = np.fft.rfft(y * np.hanning(len(y)))
        freqs = np.fft.rfftfreq(len(y), 1/sr)
        mag = np.abs(Y) + 1e-9
        centroid = float((freqs * mag).sum() / mag.sum())
        alarm = float(min(1.0, 1.6 * zcr))
        contact = float(min(1.0, max(0.0, (1500 - abs(centroid - 1500)) / 1500)))
        territorial = float(min(1.0, max(0.0, (centroid - 800) / 2000)))
        s = alarm + contact + territorial + 1e-9
        return {"alarm": alarm/s, "contact": contact/s, "territorial": territorial/s}

# ---------- Optional ONNX classifier ----------
class ONNXClassifier:
    def __init__(self, onnx_path: str):
        try:
            import onnxruntime as ort  # type: ignore
            self.ort = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self.ok = True
        except Exception as e:
            print("[Classifier/ONNX] Not available:", e)
            self.ok = False
            self.ort = None

    def classify(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        if not self.ok:
            return HeuristicClassifier().classify(y, sr)
        feat = logmel(y, sr)                     # (mels, T)
        feat = normalize_01(feat)[None, None]    # (1,1,mels,T)
        out = self.ort.run(None, {"input": feat})[0][0]  # (3,) logits or probs
        vec = np.asarray(out, dtype=np.float32)
        # softmax
        e = np.exp(vec - vec.max())
        p = e / (e.sum() + 1e-9)
        return {k: float(v) for k, v in zip(CLASSES, p)}

def get_classifier(onnx_path: Optional[str] = None):
    if onnx_path:
        oc = ONNXClassifier(onnx_path)
        if getattr(oc, "ok", False):
            print("[Classifier] Using ONNX model:", onnx_path)
            return oc
        print("[Classifier] ONNX unavailable, falling back to heuristic")
    return HeuristicClassifier()
