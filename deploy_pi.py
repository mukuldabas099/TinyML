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
import base64
import io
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
    # Fully self-contained page (no CDN, fonts or images) so it works offline on the Pi.
    HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pi Soil Classifier (TFLite)</title>
<style>
:root{--bg:#f4f1ea;--surface:#fff;--text:#1f2937;--muted:#6b7280;--line:#e5e1d8;--brand:#2f7d4f;--brand-d:#256640;
--ok:#15803d;--ok-bg:#ecfdf3;--warn:#b45309;--warn-bg:#fffbeb;--err:#b91c1c;--err-bg:#fef2f2;--track:#eceae3;--shadow:0 1px 2px rgba(0,0,0,.05),0 8px 24px rgba(0,0,0,.06)}
@media(prefers-color-scheme:dark){:root{--bg:#14120f;--surface:#1e1b17;--text:#ece8e1;--muted:#a39d92;--line:#332f28;--brand:#4fae76;--brand-d:#3f9763;
--ok:#4ade80;--ok-bg:#12261a;--warn:#fbbf24;--warn-bg:#2a2210;--err:#f87171;--err-bg:#2c1414;--track:#2a2620;--shadow:0 1px 2px rgba(0,0,0,.4),0 8px 24px rgba(0,0,0,.35)}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:560px;margin:0 auto;padding:1.5rem 1rem 3rem}
header{display:flex;align-items:center;gap:.75rem;margin-bottom:1.25rem}
.logo{width:44px;height:44px;border-radius:12px;background:var(--brand);display:grid;place-items:center;font-size:1.4rem}
h1{font-size:1.2rem;margin:0;line-height:1.2}
.sub{color:var(--muted);font-size:.85rem;margin:0}
.card{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:1.1rem;box-shadow:var(--shadow);margin-bottom:1rem}
.drop{display:block;border:2px dashed var(--line);border-radius:14px;padding:1.5rem 1rem;text-align:center;cursor:pointer;transition:.15s;position:relative;overflow:hidden}
.drop:hover,.drop.over{border-color:var(--brand);background:var(--ok-bg)}
.drop input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.drop .ico{font-size:2rem}
.drop b{display:block;margin-top:.25rem}
.drop small{color:var(--muted)}
#pv{display:none;width:100%;max-height:260px;object-fit:cover;border-radius:10px;margin-bottom:.5rem}
.btn{width:100%;margin-top:.9rem;background:var(--brand);color:#fff;border:0;border-radius:12px;padding:.8rem 1rem;font-size:1rem;font-weight:600;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:.5rem}
.btn:hover{background:var(--brand-d)}
.btn:disabled{opacity:.55;cursor:not-allowed}
.spin{display:none;width:16px;height:16px;border:2px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;animation:s .7s linear infinite}
.loading .spin{display:inline-block}
@keyframes s{to{transform:rotate(360deg)}}
.banner{border-radius:12px;padding:.7rem .9rem;font-size:.92rem;margin-bottom:1rem;border:1px solid}
.banner.err{background:var(--err-bg);color:var(--err);border-color:var(--err)}
.banner.warn{background:var(--warn-bg);color:var(--warn);border-color:var(--warn)}
.result{display:flex;gap:1rem;align-items:center}
.thumb{width:92px;height:92px;border-radius:12px;object-fit:cover;flex:none;border:1px solid var(--line)}
.ring{--c:var(--ok);width:92px;height:92px;border-radius:50%;flex:none;display:grid;place-items:center;
background:conic-gradient(var(--c) calc(var(--p)*1%),var(--track) 0)}
.ring.low{--c:var(--warn)}
.ring span{width:72px;height:72px;border-radius:50%;background:var(--surface);display:grid;place-items:center;font-weight:700;font-size:1.05rem}
.label{color:var(--muted);font-size:.75rem;text-transform:uppercase;letter-spacing:.06em}
.pred{font-size:1.9rem;font-weight:800;text-transform:capitalize;line-height:1.1;margin:.1rem 0 .3rem}
.chip{display:inline-block;font-size:.75rem;font-weight:600;padding:.15rem .55rem;border-radius:999px;background:var(--ok-bg);color:var(--ok)}
.chip.low{background:var(--warn-bg);color:var(--warn)}
.advice{margin:1rem 0 0;padding:.8rem .9rem;border-radius:12px;background:var(--bg);border-left:4px solid var(--brand)}
h3{font-size:.8rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 .7rem}
.row{display:grid;grid-template-columns:3.6rem 1fr 3.4rem;gap:.6rem;align-items:center;margin:.45rem 0;font-size:.9rem}
.row .n{text-transform:capitalize}
.bar{height:10px;background:var(--track);border-radius:99px;overflow:hidden}
.bar i{display:block;height:100%;border-radius:99px;width:0;animation:g .7s ease-out forwards}
@keyframes g{to{width:var(--w)}}
.row .v{text-align:right;color:var(--muted);font-variant-numeric:tabular-nums}
.meta{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.4rem;color:var(--muted);font-size:.82rem;margin-top:.9rem;padding-top:.8rem;border-top:1px solid var(--line)}
footer{text-align:center;color:var(--muted);font-size:.78rem;margin-top:1.5rem}
</style></head>
<body><div class="wrap">
<header><div class="logo">&#127793;</div>
<div><h1>Soil Texture Classifier</h1><p class="sub">TinyML &middot; TFLite on Raspberry Pi</p></div></header>

<form class="card" id="f" method="post" enctype="multipart/form-data">
  <label class="drop" id="drop">
    <img id="pv" alt="Selected photo preview">
    <div id="hint"><div class="ico">&#128247;</div><b>Tap to take or choose a photo</b><small>or drag &amp; drop a soil image here</small></div>
    <input type="file" id="photo" name="photo" accept="image/*" capture="environment" required>
  </label>
  <button class="btn" id="go" type="submit"><span class="spin"></span><span id="lbl">Classify soil</span></button>
</form>

{% if error %}<div class="banner err">{{ error }}</div>{% endif %}

{% if res %}
{% set colors = {'sand':'#d4a24c','silt':'#a8896c','clay':'#b4532a','loam':'#6b4a2b'} %}
<section class="card">
  {% if res.low_confidence %}
  <div class="banner warn"><strong>Low confidence:</strong> the model is mixing up {{ res.prediction }} and {{ res.second_best }}. Retake the photo closer, in even light.</div>
  {% endif %}
  <div class="result">
    {% if thumb %}<img class="thumb" src="{{ thumb }}" alt="Analysed photo">{% endif %}
    <div style="flex:1;min-width:0">
      <div class="label">Prediction</div>
      <div class="pred">{{ res.prediction }}</div>
      <span class="chip {{ 'low' if res.low_confidence }}">{{ 'Low confidence' if res.low_confidence else 'Confident' }}</span>
    </div>
    <div class="ring {{ 'low' if res.low_confidence }}" style="--p:{{ (res.confidence*100)|round(1) }}"><span>{{ '%.0f'|format(res.confidence*100) }}%</span></div>
  </div>
  {% if not res.low_confidence and res.advice %}<p class="advice">{{ res.advice }}</p>{% endif %}
</section>

<section class="card">
  <h3>Class probabilities</h3>
  {% for name, p in res.probabilities|dictsort(by='value', reverse=true) %}
  <div class="row"><span class="n">{{ name }}</span>
    <div class="bar"><i style="--w:{{ (p*100)|round(1) }}%;background:{{ colors.get(name, '#2f7d4f') }}"></i></div>
    <span class="v">{{ '%.1f'|format(p*100) }}%</span></div>
  {% endfor %}
  <div class="meta"><span>Runner-up: {{ res.second_best }} ({{ '%.1f'|format(res.second_confidence*100) }}%)</span>
  <span>Inference: {{ res.latency_ms }} ms</span></div>
</section>
{% endif %}

<footer>Runs fully on-device &middot; min confidence {{ '%.0f'|format(min_conf*100) }}%</footer>
</div>
<script>
const photo=document.getElementById('photo'),pv=document.getElementById('pv'),hint=document.getElementById('hint'),
drop=document.getElementById('drop'),f=document.getElementById('f'),go=document.getElementById('go');
function show(file){if(!file)return;pv.src=URL.createObjectURL(file);pv.style.display='block';
hint.innerHTML='<small>'+file.name+' &middot; tap to change</small>';}
photo.addEventListener('change',()=>show(photo.files[0]));
['dragenter','dragover'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.add('over')}));
['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.remove('over')}));
drop.addEventListener('drop',ev=>{if(ev.dataTransfer.files.length){photo.files=ev.dataTransfer.files;show(photo.files[0]);}});
f.addEventListener('submit',()=>{go.disabled=true;go.classList.add('loading');document.getElementById('lbl').textContent='Analysing...';});
</script></body></html>"""

    @app.route("/", methods=["GET", "POST"])
    def index():
        res, thumb, error = None, None, None
        if request.method == "POST" and "photo" in request.files:
            try:
                img = Image.open(request.files["photo"].stream)
                img.load()
                res = clf.predict_pil(img, min_conf=min_conf)
                small = img.convert("RGB")
                small.thumbnail((400, 400))
                buf = io.BytesIO()
                small.save(buf, "JPEG", quality=85)
                thumb = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            except Exception:
                error = "Could not read that file. Please upload a valid image (JPG or PNG)."
        return render_template_string(HTML, res=res, thumb=thumb, error=error, min_conf=min_conf)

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
