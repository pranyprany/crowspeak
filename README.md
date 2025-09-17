# CrowSpeak

Realtime crow-call detector + *call-type* classifier (starter).

This repo includes:
- a streaming audio loop (microphone),
- a pluggable **detector** interface (stub provided; swap in BirdNET),
- a tiny **classifier** skeleton for call types (alarm/contact/territorial),
- a minimal Tkinter HUD for live feedback.

> ⚠️ Detector & classifier ship as **light stubs** so the app runs anywhere.
Replace with BirdNET (detector) and a trained model (classifier) when ready.

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .

# Start the HUD (uses default system microphone)
crowspeak
```

## Architecture

```
src/crowspeak/
  stream.py      # audio stream loop
  detector.py    # Detector interface + stub
  classifier.py  # Classifier interface + stub
  ui.py          # Tkinter HUD that wires everything
```

## Replace the stubs

- **Detector**: implement `Detector` to call BirdNET on 1-second buffers.
- **Classifier**: implement `Classifier` returning a dict of class→prob.
- See TODOs in code for hints on quantization and latency.

## License

MIT
