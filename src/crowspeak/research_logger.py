import argparse, csv, json, time, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import soundfile as sf

from .stream import Streamer
from .detector import RollingCrowDetector

# Optional BirdNET imports are inside the class so this runs without them

ISO = "%Y-%m-%dT%H:%M:%S.%fZ"

def utc_now_iso():
    return datetime.now(timezone.utc).strftime(ISO)

class BirdNetMultiDetector:
    """
    Multi-species detector using birdnetlib if available.
    Falls back to a simple energy-band 'unknown' detector if dependencies are missing.
    Uses in-memory Recording when supported; otherwise writes a temp WAV and analyzes it.
    """
    def __init__(self, min_conf=0.3, target_labels=None, throttle_errors=True):
        import numpy as _np  # noqa: F401 (helps pyinstaller collect numpy)
        self.min_conf = float(min_conf)
        self.target_labels = set(target_labels) if target_labels else None  # None = all species
        self.ok = False
        self._err = 0
        self._throttle = throttle_errors

        try:
            from birdnetlib.analyzer import Analyzer  # type: ignore
            from birdnetlib import Recording          # type: ignore
            self._Analyzer = Analyzer
            self._Recording = Recording
            self._an = self._Analyzer()
            self.ok = True
            print("[Research] BirdNET active")
        except Exception as e:
            print("[Research] BirdNET unavailable:", e)
            self.ok = False
            self._an = None
            self._Recording = None
            # Heuristic fallback for "any bird-ish energy"
            self._fallback = RollingCrowDetector(f_lo=1000, f_hi=8000, margin=0.10, scale=10.0, rms_gate=2e-4)

    def _infer_via_memory(self, y: np.ndarray, sr: int):
        """Try the in-memory Recording path for newer birdnetlib versions."""
        rec = self._Recording(
            analyzer=self._an,
            audio_array=y.astype(np.float32),  # may fail on older versions
            sample_rate=int(sr)
        )
        rec.analyze()
        return getattr(rec, "detections", [])

    def _infer_via_tempfile(self, y: np.ndarray, sr: int):
        """Fallback: write temp WAV and analyze by file path (works on all versions)."""
        import tempfile, soundfile as sf, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            sf.write(tmp_path, y, sr)
            # Some versions expect `Recording(self._an, tmp_path)`; others use kw `path=` or `filepath=`
            try:
                rec = self._Recording(self._an, tmp_path)  # positional path
            except TypeError:
                try:
                    rec = self._Recording(analyzer=self._an, path=tmp_path)
                except TypeError:
                    rec = self._Recording(analyzer=self._an, filepath=tmp_path)
            rec.analyze()
            return getattr(rec, "detections", [])
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    def infer(self, y: np.ndarray, sr: int):
        """
        Returns a list of detections: [{label, common_name, confidence}, ...] filtered by min_conf and targets.
        With fallback, returns [{'label': 'unknown', 'common_name': 'unknown', 'confidence': p}] when energy is high.
        """
        if not self.ok:
            p = float(self._fallback.detect(y, sr))
            if p >= self.min_conf:
                return [{"label":"unknown", "common_name":"unknown", "confidence":p}]
            return []

        try:
            # First try memory path; if unsupported, use tempfile
            try:
                dets = self._infer_via_memory(y, sr)
            except TypeError:
                dets = self._infer_via_tempfile(y, sr)

            out = []
            for d in dets or []:
                # BirdNET returns keys like 'common_name', 'label', 'confidence'
                name = str(d.get("common_name") or d.get("label") or "").strip()
                lab  = str(d.get("label") or d.get("common_name") or "").strip()
                conf = float(d.get("confidence") or 0.0)
                if conf < self.min_conf:
                    continue
                if self.target_labels and (name not in self.target_labels) and (lab not in self.target_labels):
                    continue
                out.append({"label": lab, "common_name": name, "confidence": conf})
            return out

        except Exception as e:
            self._err += 1
            if (not self._throttle) or (self._err % 10 == 1):
                print("[Research] BirdNET inference error:", e)
            return []


def write_jsonl(path: Path, row: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def run_capture(
    outdir: Path,
    device: int | None,
    sr_want: int,
    block_sec: float,
    snippet_sec: float,
    threshold: float,
    min_conf: float,
    labels: list[str] | None,
    session: str,
    lat: float | None,
    lon: float | None,
    notes: str | None,
    formats: list[str],
):

    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "events.csv"
    jsonl_path = outdir / "events.jsonl"
    if "csv" in formats and not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "timestamp_utc","session","lat","lon","device","sample_rate",
                "species_common","species_label","confidence","wav_path","notes"
            ])

    det = BirdNetMultiDetector(min_conf=min_conf, target_labels=set(labels) if labels else None)

    # Streamer + ring buffer for snippets
    audio_q = __import__("queue").Queue(maxsize=12)
    streamer = Streamer(queue=audio_q, sample_rate=sr_want, block_seconds=block_sec, device=device)

    print("[Research] Starting stream …")
    streamer.start()
    sr = streamer.sample_rate
    print(f"[Research] Device={device if device is not None else '(default)'}  SR={sr} Hz  Block={block_sec}s  Snippet={snippet_sec}s")

    buf_len = int(sr * snippet_sec)
    ring = np.zeros(buf_len, dtype=np.float32)
    pos = 0

    try:
        while True:
            try:
                y = audio_q.get(timeout=1.0)
            except __import__("queue").Empty:
                continue

            # Update ring buffer
            L = len(y)
            if L >= buf_len:
                ring[:] = y[-buf_len:]
                pos = 0
            else:
                end = pos + L
                if end <= buf_len:
                    ring[pos:end] = y
                else:
                    first = buf_len - pos
                    ring[pos:] = y[:first]
                    ring[:L - first] = y[first:]
                pos = (pos + L) % buf_len

            # Inference
            dets = det.infer(y, sr)

            # Thresholding / logging
            for d in dets:
                if d["confidence"] < min_conf or d["confidence"] < threshold:
                    continue

                # Reassemble snippet
                snippet = ring.copy() if pos == 0 else np.concatenate([ring[pos:], ring[:pos]])
                # File structure: outdir/YYYY-MM-DD/<species>/
                day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                species_folder = (d["common_name"] or d["label"] or "unknown").replace(" ", "_")
                target_dir = outdir / day / species_folder
                target_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                wav_path = target_dir / f"{stamp}_{int(d['confidence']*100):02d}.wav"
                try:
                    sf.write(wav_path, snippet, sr)
                except Exception as e:
                    print("[Research] WAV write error:", e)
                    continue

                row = {
                    "timestamp_utc": utc_now_iso(),
                    "session": session,
                    "lat": lat,
                    "lon": lon,
                    "device": device if device is not None else "(default)",
                    "sample_rate": sr,
                    "species_common": d["common_name"],
                    "species_label": d["label"],
                    "confidence": round(float(d["confidence"]), 3),
                    "wav_path": str(wav_path),
                    "notes": notes or "",
                }

                if "csv" in formats:
                    with csv_path.open("a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow([
                            row["timestamp_utc"], row["session"], row["lat"], row["lon"], row["device"], row["sample_rate"],
                            row["species_common"], row["species_label"], row["confidence"], row["wav_path"], row["notes"]
                        ])
                if "jsonl" in formats:
                    write_jsonl(jsonl_path, row)

                # Console feedback
                print(f"[LOG] {row['timestamp_utc']}  {row['species_common'] or row['species_label']}  "
                      f"conf={row['confidence']:.2f}  -> {row['wav_path']}")

    except KeyboardInterrupt:
        print("\n[Research] Stopping …")
    finally:
        try: streamer.stop()
        except Exception: pass

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="CrowSpeak Research Logger — headless multi-species recorder")
    ap.add_argument("--outdir", default="research_logs", help="Output folder (CSV/JSONL + WAV snippets)")
    ap.add_argument("--device", type=int, default=None, help="Input device index (see sounddevice.query_devices())")
    ap.add_argument("--sr", type=int, default=44100, help="Requested sample rate (auto-adjusted if unsupported)")
    ap.add_argument("--block", type=float, default=0.25, help="Stream block seconds")
    ap.add_argument("--snippet", type=float, default=3.0, help="Snippet seconds per detection")
    ap.add_argument("--threshold", type=float, default=0.30, help="Min confidence to log (also used in fallback)")
    ap.add_argument("--min-conf", type=float, default=0.30, help="Min BirdNET confidence")
    ap.add_argument("--labels", type=str, default="", help="Semicolon-separated allowed labels/common_names (empty=all)")
    ap.add_argument("--session", type=str, default="", help="Session ID or free text (e.g., 'Bangalore_park_AM')")
    ap.add_argument("--lat", type=float, default=None, help="Latitude (optional)")
    ap.add_argument("--lon", type=float, default=None, help="Longitude (optional)")
    ap.add_argument("--notes", type=str, default="", help="Notes to include in each row")
    ap.add_argument("--format", type=str, default="csv,jsonl", help="Output formats: csv,jsonl")
    return ap.parse_args(argv)

def main():
    args = parse_args()
    formats = [s.strip().lower() for s in args.format.split(",") if s.strip()]
    labels = [s.strip() for s in args.labels.split(";") if s.strip()] or None
    run_capture(
        outdir=Path(args.outdir),
        device=args.device,
        sr_want=args.sr,
        block_sec=args.block,
        snippet_sec=args.snippet,
        threshold=args.threshold,
        min_conf=args.min_conf,
        labels=labels,
        session=args.session or f"session_{int(time.time())}",
        lat=args.lat,
        lon=args.lon,
        notes=args.notes,
        formats=formats,
    )

if __name__ == "__main__":
    main()
