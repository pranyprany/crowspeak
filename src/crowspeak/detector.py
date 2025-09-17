import numpy as np
from collections import deque
from typing import Protocol

class Detector(Protocol):
    def detect(self, y: np.ndarray, sr: int) -> float:
        """Return probability (0..1) that audio contains *crow*."""

# ---------- Heuristic, auto-calibrating baseline ----------
def _band_energy_ratio(y: np.ndarray, sr: int, f_lo=600, f_hi=2000) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    w = np.hanning(n).astype(np.float32)
    Y = np.fft.rfft(y * w)
    freqs = np.fft.rfftfreq(n, 1/sr)
    mag = np.abs(Y) + 1e-9
    band = (freqs >= f_lo) & (freqs <= f_hi)
    e_band = float(np.mean(mag[band]))
    e_all  = float(np.mean(mag))
    return e_band / (e_all + 1e-9)

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))

class RollingCrowDetector:
    """Auto-calibrating band-energy detector for a 'crow present' signal."""
    def __init__(self, f_lo=600, f_hi=2000, ema=0.98, margin=0.08, scale=12.0, rms_gate=5e-4, history_len=200):
        self.f_lo, self.f_hi = f_lo, f_hi
        self.ema, self.margin, self.scale, self.rms_gate = ema, margin, scale, rms_gate
        self.baseline = None
        self.hist = deque(maxlen=history_len)

    def detect(self, y: np.ndarray, sr: int) -> float:
        rms = float(np.sqrt(np.mean(y*y) + 1e-12))
        if rms < self.rms_gate:
            return 0.02  # too quiet
        ratio = _band_energy_ratio(y, sr, self.f_lo, self.f_hi)
        self.hist.append(ratio)
        self.baseline = ratio if self.baseline is None else self.ema * self.baseline + (1.0 - self.ema) * ratio
        delta = ratio - (self.baseline + self.margin)
        return float(max(0.0, min(1.0, _sigmoid(self.scale * delta))))

# ---------- Optional BirdNET adapter ----------
class BirdNetCrowDetector:
    """
    Thin adapter around BirdNET-Analyzer (if installed).
    Looks up 'Corvus splendens' (house crow) by default; customize labels if needed.
    """
    def __init__(self, species_labels=None):
        self.species_labels = species_labels or ["Corvus splendens", "Corvus macrorhynchos", "Corvus corone"]
        try:
            from birdnetlib.analyzer import Analyzer  # type: ignore
            self._an = Analyzer()
            self.ok = True
        except Exception as e:
            print("[BirdNET] Not available:", e)
            self.ok = False
            self._an = None

    def detect(self, y: np.ndarray, sr: int) -> float:
        if not self.ok:
            return 0.0
        try:
            preds = self._an.analyze_samples(y, sr)  # API may vary by version
            crow_p = 0.0
            if isinstance(preds, dict):
                for lab in self.species_labels:
                    crow_p = max(crow_p, float(preds.get(lab, 0.0)))
            else:
                # assume list of (label, prob)
                table = {str(k): float(v) for (k, v) in preds}
                for lab in self.species_labels:
                    crow_p = max(crow_p, table.get(lab, 0.0))
            return float(max(0.0, min(1.0, crow_p)))
        except Exception as e:
            print("[BirdNET] inference error:", e)
            return 0.0

def get_detector(prefer_birdnet: bool = True) -> Detector:
    """Use BirdNET if available (when prefer_birdnet=True), else the rolling heuristic."""
    if prefer_birdnet:
        bn = BirdNetCrowDetector()
        if getattr(bn, "ok", False):
            print("[Detector] Using BirdNET-backed crow detector")
            return bn
        else:
            print("[Detector] BirdNET unavailable, falling back to heuristic")
    return RollingCrowDetector()
