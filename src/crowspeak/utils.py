import numpy as np

def logmel(y: np.ndarray, sr: int, n_fft=1024, hop=256, n_mels=64, eps=1e-9):
    """Return (n_mels, T) log-mel spectrogram (dependency-light).
    Note: This is a simple mel-binning; for training real models prefer librosa.
    """
    if y is None or len(y) == 0:
        return np.zeros((n_mels, 1), dtype=np.float32)

    # Hann window STFT (numpy)
    win = np.hanning(n_fft).astype(np.float32)
    frames = []
    for i in range(0, max(len(y) - n_fft, 0) + 1, hop):
        frames.append(np.fft.rfft(y[i:i + n_fft] * win))
    if not frames:
        return np.zeros((n_mels, 1), dtype=np.float32)

    S = np.abs(np.stack(frames, axis=1))  # (freq, T)

    # Very simple mel filter bank (uniform frequency bins)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    mel_edges = np.linspace(freqs[1] if len(freqs) > 1 else 1.0,
                            freqs[-1] if len(freqs) > 0 else sr / 2,
                            n_mels + 1)
    M = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        band = (freqs >= mel_edges[m]) & (freqs < mel_edges[m + 1])
        if band.any():
            M[m, band] = 1.0 / band.sum()

    mel = M @ S  # (n_mels, T)
    mel = np.log(mel + eps).astype(np.float32)
    return mel

def normalize_01(x: np.ndarray):
    mn, mx = float(x.min()), float(x.max())
    if mx <= mn:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn)).astype(np.float32)
