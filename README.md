# TinyML Soil Texture Classifier (Raspberry Pi)

A tiny INT8-quantized CNN that classifies soil photos into **clay, loam, sand, silt**
and runs live on a Raspberry Pi through a lightweight Flask web UI.
Model size: **~17 KB**. Runtime: **~5 MB** (LiteRT) instead of ~600 MB TensorFlow.

## How it works

| Stage | Where | What happens |
|-------|-------|--------------|
| 1 | Ubuntu laptop | Train a ~4,200-parameter CNN on 1,200 soil images (128×128 → 48×48 RGB) |
| 2 | Ubuntu laptop | INT8 quantization → `soil_tinyml_int8.tflite` (+ C array for ESP32/Arduino) |
| 3 | Laptop → Pi | Copy bundle via `scp`, start LiteRT + Flask on port 5000 |
| 4 | Pi + browser | Upload photo → quantize → inference → class, probability bars, latency, advice |

**Model details**
- Dataset: 840 train / 180 validation / 180 test images, 4 classes
- Architecture: Conv2D stem → 3× SeparableConv2D + ReLU6 → GlobalAveragePooling2D → Dense(4)
- Augmentation: random flips, rotations, brightness/contrast
- Quantization: full INT8 with a representative dataset for calibration

## Repository contents

```
.
├── deploy_pi.py          # Loads the model, runs inference, serves the Flask web UI
├── setup_pi.sh           # Installs Pi dependencies (LiteRT/tflite_runtime, Flask, Pillow)
├── requirements_pi.txt   # Python dependencies for the Pi
├── soil_tinyml_int8.tflite  # INT8 quantized model
├── class_names.json      # Class labels (clay, loam, sand, silt)
└── sample.png            # Sample soil image for testing
```

## Run on Raspberry Pi

```bash
# 1. Copy the bundle from your laptop (or git clone this repo on the Pi)
scp -r "Tiny ML - pi" pi@<PI_IP>:~/Soil_Classifier_Pi

# 2. On the Pi
cd ~/Soil_Classifier_Pi
bash setup_pi.sh
python3 deploy_pi.py --web
```

Open `http://<PI_IP>:5000` on a phone or laptop on the same network, upload a soil photo,
set the minimum confidence (default 70%), and click **Classify Soil**.

## Inference pipeline

1. Photo is read from RAM (nothing written to the SD card) and resized to 48×48 RGB
2. Pixels are mapped to int8 (-128..127) using the model's scale and zero-point
3. `interpreter.invoke()` runs INT8 inference on 4 ARM CPU threads
4. Scores are dequantized to 0–100% probabilities and ranked
5. UI shows soil type, probability bars, latency (ms) and irrigation advice;
   low confidence shows the two classes the model is confusing

## Footprint comparison

| | Laptop | Raspberry Pi |
|---|---|---|
| Model | Keras (~3.5 MB) | INT8 TFLite (~17 KB) |
| Runtime | TensorFlow (~600 MB) | LiteRT (~5 MB) |
| UI | Streamlit | Flask |

## Notes

- Training code, dataset and `.keras` files live on the laptop and are not part of this repo.
- The `.tflite` model can also be exported as a C array for ESP32 / Arduino.

## Author

Mukul Dabas, [@mukuldabas099](https://github.com/mukuldabas099)
