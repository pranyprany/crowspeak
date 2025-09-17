import threading, queue, time, csv
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import sounddevice as sd
import soundfile as sf

from .stream import Streamer
from .detector import get_detector
from .classifier import get_classifier

POLL_MS = 100  # UI refresh rate

class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("CrowSpeak (starter)")

        # Queues
        self.audio_q = queue.Queue(maxsize=10)
        self.status_q = queue.Queue(maxsize=50)

        # State
        self.running = False
        self.streamer = None
        self.sample_rate = 44100
        self.block_seconds = 0.25
        self.device_index = None
        self.threshold = tk.DoubleVar(value=0.50)
        self.logging = tk.BooleanVar(value=True)
        self.logdir = Path("logs")
        self.logdir.mkdir(exist_ok=True)
        self.csv_path = self.logdir / "events.csv"
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="") as f:
                csv.writer(f).writerow(["time","device","sr","crow_prob","pred",
                                        "p_alarm","p_contact","p_territorial","wav"])

        # Detector / classifier (lazy init in start/run)
        self.detector = get_detector(prefer_birdnet=True)
        self.classifier = get_classifier(onnx_path=None)

        # ---------- UI ----------
        # Top row: device picker
        frame_top = tk.Frame(root)
        frame_top.pack(fill="x", padx=12, pady=(10,6))
        tk.Label(frame_top, text="Input device:").pack(side="left")

        self.devices = sd.query_devices()
        self.input_devices = [(i, d['name']) for i, d in enumerate(self.devices) if d['max_input_channels'] > 0]
        self.dev_var = tk.StringVar(value="(default)")
        self.dev_map = {"(default)": None}
        for i, name in self.input_devices:
            label = f"[{i}] {name}"
            self.dev_map[label] = i
        self.device_menu = ttk.Combobox(frame_top, textvariable=self.dev_var, values=list(self.dev_map.keys()), width=60)
        self.device_menu.pack(side="left", padx=8)
        self.device_menu.set("(default)")
        tk.Button(frame_top, text="Refresh", command=self.refresh_devices).pack(side="left", padx=6)

        # Controls row: threshold + logging
        frame_ctrl = tk.Frame(root); frame_ctrl.pack(fill="x", padx=12, pady=6)
        tk.Label(frame_ctrl, text="Threshold").pack(side="left")
        self.thr_scale = tk.Scale(frame_ctrl, from_=0.05, to=0.95, resolution=0.01, orient="horizontal", variable=self.threshold, length=200)
        self.thr_scale.pack(side="left", padx=6)
        tk.Checkbutton(frame_ctrl, text="Log events", variable=self.logging).pack(side="left", padx=10)
        tk.Button(frame_ctrl, text="Open logs", command=lambda: self.open_logs()).pack(side="left", padx=6)

        # Status labels
        self.status = tk.StringVar(value="Idle")
        self.details = tk.StringVar(value="(waiting for audio)")
        tk.Label(root, textvariable=self.status, font=("Arial", 18)).pack(padx=12, pady=(8,4))
        tk.Label(root, textvariable=self.details, font=("Consolas", 12)).pack(padx=12, pady=(0,8))

        # VU meter
        self.vu = tk.StringVar(value="VU: ")
        tk.Label(root, textvariable=self.vu, font=("Consolas", 11)).pack(padx=12, pady=(0,8))

        # Start/Stop buttons
        frame_btn = tk.Frame(root); frame_btn.pack(padx=12, pady=(4,10))
        tk.Button(frame_btn, text="Start", command=self.start).pack(side="left", padx=6)
        tk.Button(frame_btn, text="Stop", command=self.stop).pack(side="left", padx=6)

        # Poller
        self.root.after(POLL_MS, self.ui_poll)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------- UI wiring ----------
    def refresh_devices(self):
        self.devices = sd.query_devices()
        self.input_devices = [(i, d['name']) for i, d in enumerate(self.devices) if d['max_input_channels'] > 0]
        old = self.dev_var.get()
        self.dev_map = {"(default)": None}
        for i, name in self.input_devices:
            self.dev_map[f"[{i}] {name}"] = i
        self.device_menu['values'] = list(self.dev_map.keys())
        if old in self.dev_map: self.device_menu.set(old)

    def open_logs(self):
        try:
            import os
            os.startfile(self.logdir)  # Windows
        except Exception:
            messagebox.showinfo("Logs", f"Path: {self.logdir.resolve()}")

    def start(self):
        if self.running: return
        self.device_index = self.dev_map.get(self.dev_var.get(), None)
        self.streamer = Streamer(queue=self.audio_q, sample_rate=self.sample_rate,
                                 block_seconds=self.block_seconds, device=self.device_index)
        self.running = True
        self.worker_thread = threading.Thread(target=self.worker, daemon=True)
        self.worker_thread.start()
        self.status.set("Starting…")

    def stop(self):
        if not self.running: return
        self.running = False
        try:
            if self.streamer: self.streamer.stop()
        finally:
            self.status.set("Stopped")

    def on_close(self):
        self.stop()
        self.root.destroy()

    # ---------- Worker & poller ----------
    def worker(self):
        # Start stream
        try:
            self.streamer.start()
            self.status_q.put(("status", "Listening…"))
        except Exception as e:
            self.status_q.put(("status", f"Stream error: {e}"))
            return

        while self.running:
            try:
                y = self.audio_q.get(timeout=0.5)
            except queue.Empty:
                continue

            # detection + classification
            crow_prob = float(self.detector.detect(y, self.streamer.sample_rate))
            call_probs = {}
            if crow_prob >= float(self.threshold.get()):
                call_probs = self.classifier.classify(y, self.streamer.sample_rate)

            # VU
            rms = float(np.sqrt((y*y).mean()))
            bar = "█" * max(1, min(40, int(rms * 400)))

            # Compose message
            ts = time.strftime("%H:%M:%S")
            if call_probs:
                best = max(call_probs, key=call_probs.get)
                msg = f"CROW prob: {crow_prob:.3f} | Call: {best} ({call_probs[best]:.2f})  @ {ts}"
            else:
                msg = f"CROW prob: {crow_prob:.3f}  @ {ts}"

            # Log events (CSV + wav)
            if self.logging.get() and crow_prob >= float(self.threshold.get()):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                wav_path = self.logdir / f"snip_{stamp}.wav"
                try:
                    sf.write(wav_path, y, self.streamer.sample_rate)
                except Exception as e:
                    print("WAV write error:", e)
                    wav_path = Path("")
                pa = call_probs.get("alarm",0.0) if call_probs else 0.0
                pc = call_probs.get("contact",0.0) if call_probs else 0.0
                pt = call_probs.get("territorial",0.0) if call_probs else 0.0
                pred = max(call_probs, key=call_probs.get) if call_probs else ""
                with self.csv_path.open("a", newline="") as f:
                    csv.writer(f).writerow([
                        stamp, self.device_index if self.device_index is not None else "(default)",
                        self.streamer.sample_rate, f"{crow_prob:.3f}", pred,
                        f"{pa:.3f}", f"{pc:.3f}", f"{pt:.3f}", str(wav_path)
                    ])

            # Push to UI
            try:
                self.status_q.put_nowait(("details", msg))
                self.status_q.put_nowait(("vu", f"VU: {bar}  rms={rms:.4f}"))
            except queue.Full:
                try: _ = self.status_q.get_nowait()
                except queue.Empty: pass

        # stop stream on exit
        try: self.streamer.stop()
        except Exception: pass

    def ui_poll(self):
        try:
            while True:
                kind, payload = self.status_q.get_nowait()
                if kind == "status":
                    self.status.set(payload)
                elif kind == "details":
                    self.details.set(payload)
                elif kind == "vu":
                    self.vu.set(payload)
        except queue.Empty:
            pass
        self.root.after(POLL_MS, self.ui_poll)

def main():
    root = tk.Tk()
    App(root)
    root.mainloop()
