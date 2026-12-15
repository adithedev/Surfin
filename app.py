"""Surfin' web app. One Flask entry point for both local dev and Vercel.
Local:  python app.py  ->  http://localhost:5000   (mobile app at /phone)
Vercel: auto-detected (Flask preset); no vercel.json needed."""
import os
from flask import Flask, request, jsonify, send_from_directory
import surfin_ml as ml

PUB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public")
app = Flask(__name__, static_folder=None)

def body(): return request.get_json(silent=True) or {}
def hist(b): return [h for h in (b.get("history") or [])[-200:] if isinstance(h, dict)]

@app.get("/api/health")
def health(): return jsonify(status="ok", model="surfin-lexicon-drift-v2", emotions=ml.EMOS, storage="client-side (stateless API)")

@app.post("/api/analyze")
def analyze():
    b = body(); text = str(b.get("text") or "").strip()[:2000]
    if not text: return jsonify(error="No text provided"), 400
    try: inten = float(b.get("intensity")) if b.get("intensity") is not None else None
    except (TypeError, ValueError): inten = None
    return jsonify(ml.process_entry(text, hist(b), str(b.get("mood") or "")[:30] or None, inten))

@app.post("/api/insights")
def insights(): return jsonify(ml.insights(hist(body())))

@app.post("/api/chat")
def chat():
    b = body()
    try: turn = int(b.get("turn") or 0)
    except (TypeError, ValueError): turn = 0
    return jsonify(ml.chat_reply(str(b.get("message") or "")[:1000], turn))

@app.get("/api/sample")
def sample(): return jsonify(entries=ml.sample_journey())

@app.get("/")
def home(): return send_from_directory(PUB, "index.html")

@app.get("/phone")
def phone(): return send_from_directory(PUB, "phone.html")

@app.get("/assets/<path:name>")
def assets(name): return send_from_directory(os.path.join(PUB, "assets"), name)

@app.get("/favicon.png")
def favicon(): return send_from_directory(PUB, "favicon.png")

if __name__ == "__main__":
    app.run(port=5000, debug=False)
