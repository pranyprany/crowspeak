import numpy as np
import sounddevice as sd
import queue as qmod
from typing import Optional, Iterable

def _first_ok_sample_rate(device: int, want: int, candidates: Iterable[int]):
    """Return the first sample rate the device accepts."""
    # try requested
    try:
        sd.check_input_settings(device=device, samplerate=want, channels=1, dtype='float32')
        return want
    except Exception:
        pass
    # try device default
    try:
        info = sd.query_devices(device, 'input')
        default_sr = int(round(info.get('default_samplerate') or 0))
        if default_sr:
            sd.check_input_settings(device=device, samplerate=default_sr, channels=1, dtype='float32')
            return default_sr
    except Exception:
        pass
    # try common rates
    for sr in candidates:
        try:
            sd.check_input_settings(device=device, samplerate=sr, channels=1, dtype='float32')
            return sr
        except Exception:
            continue
    raise ValueError(f"No compatible sample rate found for device {device}")

class Streamer:
    def __init__(self, queue: qmod.Queue, sample_rate: int = 44100,
                 block_seconds: float = 0.25, device: Optional[int] = None):
        self.queue = queue
        self.sample_rate = sample_rate
        self.block_seconds = block_seconds
        self.block = int(sample_rate * block_seconds)
        self.device = device
        self._stream = None

    def _callback(self, indata, frames, time_info, status):
        if status:
            print("PortAudio status:", status)
        y = indata.copy().astype(np.float32)
        if y.ndim > 1:
            y = np.mean(y, axis=1, keepdims=False)
        if len(y) > self.block:
            y = y[:self.block]
        elif len(y) < self.block:
            y = np.pad(y, (0, self.block - len(y)))
        try:
            self.queue.put_nowait(y)
        except qmod.Full:
            pass

    def start(self):
        # resolve device
        device = self.device if self.device is not None else (sd.default.device[0] if sd.default.device else None)
        if device is None:
            raise RuntimeError("No default input device; please select one in the UI.")
        # pick an acceptable sample rate
        ok_sr = _first_ok_sample_rate(
            device=device,
            want=int(self.sample_rate),
            candidates=[48000, 44100, 32000, 24000, 22050, 16000]
        )
        if ok_sr != self.sample_rate:
            print(f"[Streamer] Adjusted sample_rate {self.sample_rate} -> {ok_sr} for device {device}")
            self.sample_rate = ok_sr
            self.block = int(self.sample_rate * self.block_seconds)

        # open stream (if fixed blocksize fails, retry with None)
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32",
                device=device, blocksize=self.block, callback=self._callback
            )
            self._stream.start()
        except Exception as e:
            print("[Streamer] Retrying with blocksize=None due to:", e)
            self._stream = sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32",
                device=device, blocksize=None, callback=self._callback
            )
            self._stream.start()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
