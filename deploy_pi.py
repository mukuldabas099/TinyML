#!/usr/bin/env python3
"""
deploy_pi.py - Soil Texture Classifier inference on Raspberry Pi using .tflite.

Supports:
  1. Single image CLI inference:  python deploy_pi.py --image photo.jpg
  2. Benchmark mode:              python deploy_pi.py --bench
  3. USB / Pi Camera capture:     python deploy_pi.py --camera
  4. Lightweight Flask Web UI:    python deploy_pi.py --web --port 5000
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

# Use ai-edge-litert (modern) or tflite-runtime (legacy) or full tf.lite as fallback
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

ADVICE = {
    "sand": "Drains fast, holds little water: irrigate often, in small amounts.",
    "silt": "Holds water well but can crust: irrigate moderately, avoid compaction.",
    "clay": "Holds water, drains slowly: irrigate less often, watch for waterlogging.",
    "loam": "Balanced texture: the easiest soil for most crops.",
}

HERE = Path(__file__).resolve().parent


class SoilTFLiteClassifier:
    def __init__(self, model_path: Path, class_names_path: Path, num_threads: int = 4):
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.in_det = self.interpreter.get_input_details()[0]
        self.out_det = self.interpreter.get_output_details()[0]
        self.img_size = int(self.in_det["shape"][1])
        self.class_names = json.loads(class_names_path.read_text())

    def predict_pil(self, img: Image.Image, min_conf: float = 0.70):
        t0 = time.perf_counter()
        rgb = img.convert("RGB").resize((self.img_size, self.img_size))
        x = np.asarray(rgb, dtype=np.float32)[None, ...]

        in_dtype = self.in_det["dtype"]
        if in_dtype in (np.int8, np.uint8):
            scale, zp = self.in_det["quantization"]
            q_min, q_max = (-128, 127) if in_dtype == np.int8 else (0, 255)
            x_in = np.round(x / scale + zp).clip(q_min, q_max).astype(in_dtype)
        else:
            x_in = x

        self.interpreter.set_tensor(self.in_det["index"], x_in)
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.out_det["index"])[0]

        if self.out_det["dtype"] in (np.int8, np.uint8):
            o_scale, o_zp = self.out_det["quantization"]
            probs = (out.astype(np.float32) - o_zp) * o_scale
        else:
            probs = out.astype(np.float32)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        order = probs.argsort()[::-1]
        best, second = self.class_names[order[0]], self.class_names[order[1]]
        p1, p2 = float(probs[order[0]]), float(probs[order[1]])

        return {
            "prediction": best,
            "confidence": p1,
            "second_best": second,
            "second_confidence": p2,
            "low_confidence": p1 < min_conf,
            "advice": ADVICE.get(best, ""),
            "probabilities": {c: float(probs[i]) for i, c in enumerate(self.class_names)},
            "latency_ms": round(latency_ms, 2),
        }


def run_benchmark(clf: SoilTFLiteClassifier, runs: int = 100):
    dummy = Image.fromarray(np.random.randint(0, 255, (clf.img_size, clf.img_size, 3), dtype=np.uint8))
    for _ in range(5):
        clf.predict_pil(dummy)
    times = [clf.predict_pil(dummy)["latency_ms"] for _ in range(runs)]
    mean_ms = float(np.mean(times))
    print(f"Benchmark ({runs} runs, {clf.img_size}x{clf.img_size}): {mean_ms:.2f} ms/img ({1000.0/mean_ms:.1f} FPS)")


def run_camera(clf: SoilTFLiteClassifier, min_conf: float):
    import cv2

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera index 0.")
    print("Press SPACE to classify frame, Q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Soil Classifier (SPACE=classify, Q=quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = clf.predict_pil(Image.fromarray(rgb), min_conf=min_conf)
                print(json.dumps(res, indent=2))
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_web(clf: SoilTFLiteClassifier, host: str, port: int, min_conf: float):
    from flask import Flask, request, render_template_string

    app = Flask(__name__)
    HTML = """<!doctype html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pi Soil Classifier (TFLite)</title>
<style>body{font-family:system-ui,sans-serif;max-width:520px;margin:2rem auto;padding:0 1rem;color:#1f2937}
.card{border:1px solid #d1d5db;border-radius:10px;padding:1rem;margin-top:1rem;background:#f9fafb}
.warn{background:#fef3c7;border-color:#f59e0b}.ok{background:#ecfdf5;border-color:#10b981}
button{background:#15803d;color:#fff;border:0;padding:.6rem 1.2rem;border-radius:8px;cursor:pointer}</style></head>
<body><h2>Raspberry Pi Soil Classifier (TinyML .tflite)</h2>
<form method="post" enctype="multipart/form-data">
  <input type="file" name="photo" accept="image/*" capture="environment" required>
  <button type="submit">Classify</button>
</form>
{% if res %}
<div class="card {{ 'warn' if res.low_confidence else 'ok' }}">
  <h3>Prediction: {{ res.prediction }} ({{ '%.1f'|format(res.confidence*100) }}%)</h3>
  <p>Second: {{ res.second_best }} ({{ '%.1f'|format(res.second_confidence*100) }}%) | Latency: {{ res.latency_ms }} ms</p>
  {% if res.low_confidence %}
    <p><strong>Low confidence:</strong> mixing up {{ res.prediction }} and {{ res.second_best }}. Retake closer in even light.</p>
  {% else %}
    <p>{{ res.advice }}</p>
  {% endif %}
</div>
{% endif %}</body></html>"""

    @app.route("/", methods=["GET", "POST"])
    def index():
        res = None
        if request.method == "POST" and "photo" in request.files:
            img = Image.open(request.files["photo"].stream)
            res = clf.predict_pil(img, min_conf=min_conf)
        return render_template_string(HTML, res=res)

    print(f"Serving Raspberry Pi TFLite UI on http://{host}:{port}")
    app.run(host=host, port=port)


def main():
    parser = argparse.ArgumentParser(description="Raspberry Pi TFLite Soil Classifier")
    parser.add_argument("--model", default=str(HERE / "soil_tinyml_int8.tflite"))
    parser.add_argument("--classes", default=str(HERE / "class_names.json"))
    parser.add_argument("--min-conf", type=float, default=0.70)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--image", help="Path to a soil image file")
    parser.add_argument("--bench", action="store_true", help="Run 100-iteration latency benchmark")
    parser.add_argument("--camera", action="store_true", help="Classify live USB/Pi camera frames")
    parser.add_argument("--web", action="store_true", help="Launch lightweight Flask web UI")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    clf = SoilTFLiteClassifier(Path(args.model), Path(args.classes), num_threads=args.threads)

    if args.bench:
        run_benchmark(clf)
    elif args.camera:
        run_camera(clf, args.min_conf)
    elif args.web:
        run_web(clf, args.host, args.port, args.min_conf)
    elif args.image:
        res = clf.predict_pil(Image.open(args.image), min_conf=args.min_conf)
        print(json.dumps(res, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
