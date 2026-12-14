# 🌱 TinyML Soil Texture Classifier (Raspberry Pi)

A tiny INT8-quantized CNN that classifies soil photos into **clay, loam, sand and silt**, with irrigation advice for each class. It runs fully on-device on a Raspberry Pi, with a web UI, a CLI, a live camera mode and a latency benchmark.

| Model | Runtime | Inference | Network |
|:-----:|:-------:|:---------:|:-------:|
| **~17 KB** INT8 `.tflite` | **~5 MB** LiteRT (vs ~600 MB TensorFlow) | on-device, 4 CPU threads | none needed |

---

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Web UI](#web-ui)
- [How it works](#how-it-works)
- [Repository contents](#repository-contents)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Author](#author)

## Features

- **Tiny model:** ~4,200 parameters, fully INT8 quantized.
- **Light runtime:** uses `ai-edge-litert`, falling back to `tflite-runtime`, then full TensorFlow if neither is installed.
- **Four ways to run:** web UI, single-image CLI, USB/Pi camera, benchmark.
- **Confidence-aware:** warns when the top prediction is below the threshold and names the two classes being confused.
- **Private:** uploaded photos are processed in memory and never written to the SD card.
- **Offline UI:** the web page has no CDN, fonts or external images, so it works without internet.

## Quick start

```bash
# On the Raspberry Pi
git clone https://github.com/mukuldabas099/TinyML.git
cd TinyML
bash setup_pi.sh
python3 deploy_pi.py --web
```

Then open `http://<PI_IP>:5000` on a phone or laptop on the same network. Find the Pi's IP with `hostname -I`.

> Installing manually instead? `pip install -r requirements_pi.txt`

## Usage

| Command | What it does |
|---------|--------------|
| `python3 deploy_pi.py --web` | Start the Flask web UI (port 5000) |
| `python3 deploy_pi.py --image sample.png` | Classify one image and print JSON |
| `python3 deploy_pi.py --camera` | Live camera window: `SPACE` classifies a frame, `Q` quits |
| `python3 deploy_pi.py --bench` | 100-run latency benchmark (ms/img and FPS) |

**Options**

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `soil_tinyml_int8.tflite` | Path to the `.tflite` model |
| `--classes` | `class_names.json` | Path to the class labels |
| `--min-conf` | `0.70` | Below this, the result is flagged as low confidence |
| `--threads` | `4` | CPU threads for inference |
| `--host` / `--port` | `0.0.0.0` / `5000` | Web UI bind address |

Camera mode needs OpenCV (`pip install opencv-python`), which is not part of the base requirements.

**Example CLI output**

```json
{
  "prediction": "loam",
  "confidence": 0.874,
  "second_best": "silt",
  "second_confidence": 0.081,
  "low_confidence": false,
  "advice": "Balanced texture: the easiest soil for most crops.",
  "probabilities": { "clay": 0.024, "loam": 0.874, "sand": 0.021, "silt": 0.081 },
  "latency_ms": 14.37
}
```

(Values above are illustrative.)

## Web UI

Open the page, take or choose a photo (drag and drop also works), and tap **Classify soil**. The result shows:

- the predicted soil type with a confidence ring and a Confident / Low confidence badge
- a thumbnail of the analysed photo
- a probability bar for every class, plus the runner-up and inference time
- irrigation advice, or a retake hint when confidence is low

The UI follows your device's light or dark mode, and uploading a non-image file shows an error instead of crashing. The confidence threshold is set at launch with `--min-conf`.

**Irrigation advice**

| Soil | Advice |
|------|--------|
| Sand | Drains fast, holds little water: irrigate often, in small amounts |
| Silt | Holds water well but can crust: irrigate moderately, avoid compaction |
| Clay | Holds water, drains slowly: irrigate less often, watch for waterlogging |
| Loam | Balanced texture: the easiest soil for most crops |

## How it works

| Stage | Where | What happens |
|:-----:|-------|--------------|
| 1 | Ubuntu laptop | Train a ~4,200-parameter CNN on 1,200 soil images (128×128 → 48×48 RGB) |
| 2 | Ubuntu laptop | INT8 quantization → `soil_tinyml_int8.tflite` (+ C array for ESP32/Arduino) |
| 3 | Laptop → Pi | Clone this repo (or `scp` the files) and start LiteRT + Flask |
| 4 | Pi + browser | Upload photo → quantize → inference → class, probabilities, latency, advice |

**Model details**

- **Dataset:** 840 train / 180 validation / 180 test images, 4 classes
- **Architecture:** Conv2D stem → 3× SeparableConv2D + ReLU6 → GlobalAveragePooling2D → Dense(4)
- **Augmentation:** random flips, rotations, brightness/contrast
- **Quantization:** full INT8 with a representative dataset for calibration

**Inference pipeline**

1. The photo is read from RAM and resized to the model's input size (48×48 RGB).
2. Pixels are mapped to int8 (-128..127) using the model's scale and zero-point.
3. `interpreter.invoke()` runs INT8 inference on the configured CPU threads.
4. Scores are dequantized to 0-100% probabilities and ranked.
5. The UI shows soil type, probability bars, latency and advice. Low confidence shows the two classes the model is confusing.

**Footprint comparison**

| | Laptop | Raspberry Pi |
|---|---|---|
| Model | Keras (~3.5 MB) | INT8 TFLite (~17 KB) |
| Runtime | TensorFlow (~600 MB) | LiteRT (~5 MB) |
| UI | Streamlit | Flask |

## Repository contents

```
.
├── deploy_pi.py             # Inference engine, CLI, camera mode, benchmark, Flask web UI
├── setup_pi.sh              # Installs Pi dependencies (LiteRT/tflite_runtime, Flask, Pillow)
├── requirements_pi.txt      # Python dependencies for the Pi
├── soil_tinyml_int8.tflite  # INT8 quantized model
├── class_names.json         # Class labels (clay, loam, sand, silt)
└── sample.png               # Sample soil image for testing
```

Training code, the dataset and the `.keras` files live on the laptop and are not part of this repo. The `.tflite` model can also be exported as a C array for ESP32 / Arduino.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Page doesn't open from my phone | Use the Pi's IP (`hostname -I`), keep both devices on the same network, and keep the default `--host 0.0.0.0` |
| `ModuleNotFoundError` for the interpreter | Re-run `bash setup_pi.sh`, or `pip install ai-edge-litert` |
| `Could not open camera index 0` | Check the camera is connected and not in use by another app |
| Too many "Low confidence" results | Retake the photo closer, in even daylight, with no shadows; or lower `--min-conf` |
| Slow inference | Try `--threads 2` or `--threads 4` and compare with `--bench` |

## Limitations

- Texture is judged from a photo only. Lighting, moisture, shadows and camera quality all affect accuracy.
- The model was trained on 1,200 images, so unusual soils may be misclassified.
- Advice is general guidance, not a replacement for a lab soil test.

## Author

Mukul Dabas, [@mukuldabas099](https://github.com/mukuldabas099)