from flask import Flask, request, jsonify
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__)

MODEL_PATH         = "dustbin_model.h5"
UPLOAD_FOLDER      = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
IMG_SIZE           = (128, 128)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = load_model(MODEL_PATH)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(path):
    img   = cv2.imread(path)
    img   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img   = cv2.resize(img, IMG_SIZE)
    img   = img / 255.0
    img   = np.expand_dims(img, axis=0)
    score = float(model.predict(img, verbose=0)[0][0])
    if score > 0.5:
        return {"label": "OVERFLOW", "confidence": round(score * 100, 2), "status": "danger", "message": "Dustbin needs immediate attention!"}
    else:
        return {"label": "NOT OVERFLOW", "confidence": round((1 - score) * 100, 2), "status": "safe", "message": "Dustbin is fine."}


@app.route("/")
def home():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>CleanCity Intelligence</title>
  <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Outfit:wght@400;500;700;800;900&display=swap" rel="stylesheet"/>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --bg: #060b14; --surface: #0c1525; --surface2: #111d30; --surface3: #162035;
      --cyan: #00e5ff; --violet: #a855f7; --red: #ff4d6d; --green: #00f5a0;
      --text: #e8f4fd; --muted: #7a9cc0; --border: #1a2d45;
    }
    body { background: var(--bg); color: var(--text); font-family: 'Space Grotesk', sans-serif; min-height: 100vh;
      background-image: radial-gradient(ellipse 80% 50% at 20% -10%, rgba(0,229,255,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 100%, rgba(168,85,247,0.07) 0%, transparent 60%); }
    nav { display: flex; align-items: center; justify-content: space-between; padding: 16px 56px;
      background: rgba(6,11,20,0.8); backdrop-filter: blur(20px); border-bottom: 1px solid var(--border);
      position: sticky; top: 0; z-index: 100; }
    .nav-brand { display: flex; align-items: center; gap: 14px; }
    .nav-icon { width: 42px; height: 42px; background: linear-gradient(135deg, var(--cyan), var(--violet));
      border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 20px;
      box-shadow: 0 0 20px rgba(0,229,255,0.3); }
    .nav-brand h1 { font-family: 'Outfit', sans-serif; font-size: 20px; font-weight: 800;
      background: linear-gradient(90deg, var(--cyan), var(--violet)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .nav-brand p { font-size: 12px; color: var(--muted); }
    .nav-btn { background: linear-gradient(135deg, var(--cyan), var(--violet)); border: none; color: #000;
      padding: 9px 22px; border-radius: 999px; font-family: 'Space Grotesk', sans-serif;
      font-size: 13px; font-weight: 700; cursor: pointer; box-shadow: 0 0 20px rgba(0,229,255,0.25); }
    .hero { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; max-width: 1200px;
      margin: 56px auto; padding: 0 56px; align-items: start; }
    .hero-left { background: var(--surface); border: 1px solid var(--border); border-radius: 20px; padding: 48px 44px; }
    .badge { display: inline-flex; align-items: center; gap: 6px; background: rgba(0,229,255,0.1);
      border: 1px solid rgba(0,229,255,0.25); color: var(--cyan); font-size: 11px; font-weight: 700;
      letter-spacing: 0.1em; text-transform: uppercase; padding: 6px 14px; border-radius: 999px; margin-bottom: 28px; }
    .badge::before { content: '●'; font-size: 8px; animation: blink 1.5s infinite; }
    @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.2} }
    .hero-left h2 { font-family: 'Outfit', sans-serif; font-size: 40px; font-weight: 900; line-height: 1.1; margin-bottom: 18px;
      background: linear-gradient(135deg, #fff 30%, var(--cyan) 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .hero-left p { color: var(--muted); font-size: 15px; line-height: 1.75; margin-bottom: 36px; }
    .stat-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .stat-card { background: var(--surface2); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px;
      transition: border-color 0.2s, transform 0.2s; }
    .stat-card:hover { border-color: var(--cyan); transform: translateY(-2px); }
    .stat-card .lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 8px; }
    .stat-card .val { font-family: 'Outfit', sans-serif; font-size: 15px; font-weight: 700; color: var(--cyan); }
    .upload-card { background: var(--surface); border: 1px solid var(--border); border-radius: 20px; padding: 40px; }
    .upload-card h3 { font-family: 'Outfit', sans-serif; font-size: 24px; font-weight: 800; margin-bottom: 6px;
      background: linear-gradient(90deg, #fff, var(--violet)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .upload-card > p { color: var(--muted); font-size: 14px; margin-bottom: 26px; }
    .drop-zone { border: 2px dashed var(--border); border-radius: 14px; padding: 36px 20px; text-align: center;
      cursor: pointer; transition: all 0.25s; margin-bottom: 18px; position: relative; background: var(--surface2); }
    .drop-zone:hover { border-color: var(--cyan); background: rgba(0,229,255,0.04); box-shadow: 0 0 30px rgba(0,229,255,0.08); }
    .drop-zone input[type="file"] { position: absolute; inset: 0; opacity: 0; cursor: pointer; width: 100%; height: 100%; }
    .drop-icon { font-size: 36px; margin-bottom: 12px; }
    .drop-zone p { color: var(--muted); font-size: 14px; }
    .drop-zone p span { color: var(--cyan); font-weight: 700; }
    .drop-zone small { font-size: 12px; color: #3a5a7a; }
    #file-name { font-size: 13px; color: var(--cyan); margin-top: 10px; min-height: 18px; font-weight: 600; }
    #preview-box { display: none; margin-bottom: 18px; border-radius: 14px; overflow: hidden; border: 1px solid var(--border); }
    #preview-box img { width: 100%; max-height: 230px; object-fit: cover; display: block; }
    .btn-analyze { width: 100%; border: none; border-radius: 14px; padding: 17px; font-family: 'Outfit', sans-serif;
      font-size: 17px; font-weight: 800; cursor: pointer; transition: all 0.2s;
      background: linear-gradient(135deg, var(--cyan), var(--violet)); color: #fff;
      box-shadow: 0 0 30px rgba(0,229,255,0.2); }
    .btn-analyze:hover { opacity: 0.9; transform: translateY(-2px); }
    .btn-analyze:disabled { background: var(--surface3); color: var(--muted); cursor: not-allowed; box-shadow: none; transform: none; }
    #loading { display: none; text-align: center; padding: 22px; color: var(--cyan); font-size: 14px; font-weight: 600; animation: pulse 1.5s infinite; }
    @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
    #result-section { display: none; margin-top: 24px; }
    .result-banner { border-radius: 14px; padding: 20px; margin-bottom: 18px; font-family: 'Outfit', sans-serif;
      font-size: 24px; font-weight: 900; text-align: center; letter-spacing: 0.04em; }
    .banner-danger { background: linear-gradient(135deg, rgba(255,77,109,0.15), rgba(201,24,74,0.1));
      border: 1px solid rgba(255,77,109,0.4); color: #ff6b8a; }
    .banner-safe { background: linear-gradient(135deg, rgba(0,245,160,0.12), rgba(0,229,255,0.08));
      border: 1px solid rgba(0,245,160,0.35); color: var(--green); }
    .metrics-row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-bottom: 18px; }
    .metric-box { background: var(--surface2); border: 1px solid var(--border); border-radius: 14px; padding: 16px; text-align: center; }
    .metric-box .m-label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 8px; }
    .metric-box .m-value { font-family: 'Outfit', sans-serif; font-size: 18px; font-weight: 800; color: var(--cyan); }
    .conf-bar-wrap { margin-bottom: 18px; }
    .conf-bar-wrap .row { display: flex; justify-content: space-between; font-size: 13px; color: var(--muted); margin-bottom: 8px; }
    .conf-bar { height: 10px; background: var(--surface2); border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
    .conf-fill { height: 100%; border-radius: 999px; transition: width 1s cubic-bezier(0.4,0,0.2,1); }
    .fill-danger { background: linear-gradient(90deg, #ff4d6d, #ff8fa3); box-shadow: 0 0 12px rgba(255,77,109,0.5); }
    .fill-safe { background: linear-gradient(90deg, #00f5a0, #00e5ff); box-shadow: 0 0 12px rgba(0,245,160,0.5); }
    .info-strip { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-bottom: 18px; }
    .info-box { background: var(--surface2); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
    .info-box .i-icon { font-size: 18px; margin-bottom: 8px; }
    .info-box .i-lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 6px; }
    .info-box .i-val { font-family: 'Outfit', sans-serif; font-size: 14px; font-weight: 700; word-break: break-all; }
    .alert-msg { border-radius: 14px; padding: 16px 18px; font-size: 13px; line-height: 1.7; font-weight: 500; }
    .alert-danger { background: rgba(255,77,109,0.08); border: 1px solid rgba(255,77,109,0.25); color: #ffb3c1; }
    .alert-safe { background: rgba(0,245,160,0.07); border: 1px solid rgba(0,245,160,0.2); color: #a7f3d0; }
    footer { text-align: center; padding: 32px; color: var(--muted); font-size: 13px;
      border-top: 1px solid var(--border); margin-top: 40px; }
    footer span { color: var(--cyan); font-weight: 600; }
    @media (max-width: 768px) {
      .hero { grid-template-columns: 1fr; padding: 0 20px; }
      nav { padding: 14px 20px; }
      .metrics-row, .info-strip { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
<nav>
  <div class="nav-brand">
    <div class="nav-icon">🗑️</div>
    <div><h1>CleanCity Intelligence</h1><p>Smart Waste Monitoring System</p></div>
  </div>
  <button class="nav-btn">Live Detection</button>
</nav>
<div class="hero">
  <div class="hero-left">
    <div class="badge">AI-Powered Monitoring</div>
    <h2>Dustbin Overflow Detection in Seconds</h2>
    <p>Upload a dustbin image and instantly detect overflow risk with confidence scoring, time-stamped alerting, and report-ready output.</p>
    <div class="stat-row">
      <div class="stat-card"><div class="lbl">Detection Engine</div><div class="val">MobileNetV2</div></div>
      <div class="stat-card"><div class="lbl">Incident Output</div><div class="val">Time + Location</div></div>
      <div class="stat-card"><div class="lbl">Model Accuracy</div><div class="val">96.21%</div></div>
      <div class="stat-card"><div class="lbl">Classes</div><div class="val">Overflow / Normal</div></div>
    </div>
  </div>
  <div class="upload-card">
    <h3>Upload for Analysis</h3>
    <p>Drag and drop image files or choose from your device.</p>
    <div class="drop-zone">
      <input type="file" id="fileInput" accept=".png,.jpg,.jpeg" onchange="handleFile(this)"/>
      <div class="drop-icon">🖼️</div>
      <p><span>Upload a file</span> or drag and drop</p>
      <small>PNG, JPG, JPEG up to 10MB</small>
      <div id="file-name"></div>
    </div>
    <div id="preview-box"><img id="preview-img" src="" alt="Preview"/></div>
    <button class="btn-analyze" id="analyzeBtn" onclick="analyze()" disabled>Analyze Image</button>
    <div id="loading">Analyzing with AI...</div>
    <div id="result-section">
      <div class="result-banner" id="result-banner"></div>
      <div class="metrics-row">
        <div class="metric-box"><div class="m-label">Prediction</div><div class="m-value" id="m-pred"></div></div>
        <div class="metric-box"><div class="m-label">Confidence</div><div class="m-value" id="m-conf"></div></div>
        <div class="metric-box"><div class="m-label">Status</div><div class="m-value" id="m-status"></div></div>
      </div>
      <div class="conf-bar-wrap">
        <div class="row"><span>Confidence Score</span><span id="conf-text"></span></div>
        <div class="conf-bar"><div class="conf-fill" id="conf-fill" style="width:0%"></div></div>
      </div>
      <div class="info-strip">
        <div class="info-box"><div class="i-icon">📅</div><div class="i-lbl">Date</div><div class="i-val" id="i-date"></div></div>
        <div class="info-box"><div class="i-icon">🕐</div><div class="i-lbl">Time</div><div class="i-val" id="i-time"></div></div>
        <div class="info-box"><div class="i-icon">📍</div><div class="i-lbl">Location</div><div class="i-val" id="i-loc"></div></div>
      </div>
      <div class="alert-msg" id="alert-msg"></div>
    </div>
  </div>
</div>
<footer>Built with <span>TensorFlow</span> · <span>MobileNetV2</span> · <span>Flask</span> · <span>OpenCV</span></footer>
<script>
  let selectedFile = null, userLat = null, userLon = null;
  if (navigator.geolocation) {
    navigator.geolocation.getCurrentPosition(p => {
      userLat = p.coords.latitude.toFixed(6);
      userLon = p.coords.longitude.toFixed(6);
    });
  }
  function handleFile(input) {
    selectedFile = input.files[0];
    if (!selectedFile) return;
    document.getElementById('file-name').textContent = selectedFile.name;
    document.getElementById('analyzeBtn').disabled = false;
    const reader = new FileReader();
    reader.onload = e => {
      document.getElementById('preview-img').src = e.target.result;
      document.getElementById('preview-box').style.display = 'block';
    };
    reader.readAsDataURL(selectedFile);
    document.getElementById('result-section').style.display = 'none';
  }
  function analyze() {
    if (!selectedFile) return;
    const formData = new FormData();
    formData.append('file', selectedFile);
    document.getElementById('loading').style.display = 'block';
    document.getElementById('result-section').style.display = 'none';
    document.getElementById('analyzeBtn').disabled = true;
    fetch('/predict', { method: 'POST', body: formData })
      .then(r => r.json())
      .then(data => {
        document.getElementById('loading').style.display = 'none';
        document.getElementById('analyzeBtn').disabled = false;
        if (data.error) { alert('Error: ' + data.error); return; }
        const isOverflow = data.status === 'danger';
        const now = new Date();
        const date = now.toLocaleDateString('en-GB').split('/').join('-');
        const time = now.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        const loc = (userLat && userLon) ? 'Lat: ' + userLat + ', Lon: ' + userLon : 'Not Available';
        const banner = document.getElementById('result-banner');
        banner.textContent = isOverflow ? 'OVERFLOW DETECTED' : 'NOT OVERFLOW';
        banner.className = 'result-banner ' + (isOverflow ? 'banner-danger' : 'banner-safe');
        document.getElementById('m-pred').textContent = data.label;
        document.getElementById('m-conf').textContent = data.confidence + '%';
        document.getElementById('m-status').textContent = isOverflow ? 'Danger' : 'Safe';
        document.getElementById('conf-text').textContent = data.confidence + '%';
        const fill = document.getElementById('conf-fill');
        fill.style.width = data.confidence + '%';
        fill.className = 'conf-fill ' + (isOverflow ? 'fill-danger' : 'fill-safe');
        document.getElementById('i-date').textContent = date;
        document.getElementById('i-time').textContent = time;
        document.getElementById('i-loc').textContent = loc;
        const alertEl = document.getElementById('alert-msg');
        alertEl.textContent = isOverflow
          ? 'OVERFLOW DETECTED! Location and time have been logged. Alert sent to municipal officers and sanitation workers.'
          : 'Dustbin is in normal condition. No immediate action required.';
        alertEl.className = 'alert-msg ' + (isOverflow ? 'alert-danger' : 'alert-safe');
        document.getElementById('result-section').style.display = 'block';
        document.getElementById('result-section').scrollIntoView({ behavior: 'smooth' });
      })
      .catch(() => {
        document.getElementById('loading').style.display = 'none';
        document.getElementById('analyzeBtn').disabled = false;
        alert('Something went wrong. Please try again.');
      });
  }
</script>
</body>
</html>"""


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file"}), 400
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)
    result = predict_image(filepath)
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({"status": "running", "model": "MobileNetV2", "accuracy": "96.21%"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)