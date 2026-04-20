"""
Flask server for plant disease inference.
Provides folder upload API, serves the frontend,
and proxies training commands to the global FL server launcher.
"""
import os
import shutil
import uuid
import requests as http_requests
from flask import Flask, request, jsonify, render_template
from inference import process_folder
from firebase_uploader import upload_results, is_firebase_available
from cloudinary_uploader import upload_unhealthy_images, is_cloudinary_available
from server_finder import find_server_ip

app = Flask(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "client1_model.pt")

os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- Server Launcher Discovery ---
LAUNCHER_PORT = 5007
_launcher_url = None  # cached after first successful discovery


def get_launcher_url():
    """Return the base URL for the launcher API, discovering it if needed."""
    global _launcher_url
    if _launcher_url:
        # Quick health check
        try:
            r = http_requests.get(f"{_launcher_url}/api/ping", timeout=2)
            if r.ok:
                return _launcher_url
        except Exception:
            _launcher_url = None  # stale, re-discover

    # Auto-discover via UDP broadcast
    ip = find_server_ip()
    if ip:
        url = f"http://{ip}:{LAUNCHER_PORT}"
        try:
            r = http_requests.get(f"{url}/api/ping", timeout=2)
            if r.ok:
                _launcher_url = url
                return _launcher_url
        except Exception:
            pass

    return None


# ================================================================
#  Page Routes
# ================================================================

@app.route("/")
def index():
    return render_template("index.html")


# ================================================================
#  Inference API (existing)
# ================================================================

@app.route("/api/firebase-status")
def firebase_status():
    """Check if Firebase is configured."""
    return jsonify({"available": is_firebase_available()})


@app.route("/api/cloudinary-status")
def cloudinary_status():
    """Check if Cloudinary is configured."""
    return jsonify({"available": is_cloudinary_available()})


@app.route("/api/upload", methods=["POST"])
def upload_folder():
    """
    Accept multiple image files, run inference, return results.
    Query param: ?firebase=true  →  also upload results to Firestore.
    """
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    # Create a unique temp folder for this batch
    batch_id = str(uuid.uuid4())[:8]
    batch_dir = os.path.join(UPLOAD_DIR, batch_id)
    os.makedirs(batch_dir, exist_ok=True)

    saved = 0
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')

    try:
        # Save uploaded files
        for f in files:
            if f.filename and f.filename.lower().endswith(valid_extensions):
                safe_name = os.path.basename(f.filename)
                f.save(os.path.join(batch_dir, safe_name))
                saved += 1

        if saved == 0:
            return jsonify({"error": "No valid image files found. Accepted: .jpg, .jpeg, .png, .bmp"}), 400

        # Run inference using existing process_folder (unchanged core logic)
        results = process_folder(batch_dir, MODEL_PATH)

        if results is None:
            return jsonify({"error": "Inference returned no results"}), 500

        # Add batch ID to results
        results["batch_metadata"]["batch_id"] = batch_id

        # Optional Cloudinary upload (unhealthy images only) – run FIRST
        cloudinary_uploads = []
        if request.args.get("cloudinary", "").lower() == "true":
            cloudinary_uploads = upload_unhealthy_images(
                batch_dir, results.get("detailed_results", []), batch_id
            )

        # Merge Cloudinary URLs into detailed_results so Firebase gets them
        if cloudinary_uploads:
            url_map = {u["filename"]: u["cloudinary_url"] for u in cloudinary_uploads}
            for item in results.get("detailed_results", []):
                filename = item.get("metadata", {}).get("filename")
                if filename in url_map:
                    item["cloudinary_url"] = url_map[filename]

        # Optional Firebase upload – only unhealthy images, with cloudinary URLs
        firebase_doc_id = None
        if request.args.get("firebase", "").lower() == "true":
            firebase_results = dict(results)
            firebase_results["detailed_results"] = [
                r for r in results.get("detailed_results", [])
                if r.get("prediction") != "Healthy"
            ]
            firebase_doc_id = upload_results(firebase_results)

        response = {
            "success": True,
            "results": results,
        }
        if firebase_doc_id:
            response["firebase_doc_id"] = firebase_doc_id
        if cloudinary_uploads:
            response["cloudinary_uploads"] = cloudinary_uploads

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        # Cleanup uploaded files
        shutil.rmtree(batch_dir, ignore_errors=True)


# ================================================================
#  Training Proxy API (forwards to Server launcher)
# ================================================================

@app.route("/api/training/start", methods=["POST"])
def training_start():
    """Start federated learning on the global server."""
    url = get_launcher_url()
    if not url:
        return jsonify({"error": "Global server not reachable. Is launcher.py running on the server?"}), 503
    try:
        r = http_requests.post(f"{url}/api/start", timeout=10)
        return jsonify(r.json()), r.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/training/status", methods=["GET"])
def training_status():
    """Check current training status on the global server."""
    url = get_launcher_url()
    if not url:
        return jsonify({"status": "unreachable", "error": "Global server not reachable"}), 503
    try:
        r = http_requests.get(f"{url}/api/status", timeout=5)
        return jsonify(r.json()), r.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/training/stop", methods=["POST"])
def training_stop():
    """Stop federated learning on the global server."""
    url = get_launcher_url()
    if not url:
        return jsonify({"error": "Global server not reachable"}), 503
    try:
        r = http_requests.post(f"{url}/api/stop", timeout=10)
        return jsonify(r.json()), r.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


# ================================================================
#  Main
# ================================================================

if __name__ == "__main__":
    print(f"Model path: {MODEL_PATH}")
    print(f"Model exists: {os.path.exists(MODEL_PATH)}")
    print(f"Firebase available: {is_firebase_available()}")
    print(f"Cloudinary available: {is_cloudinary_available()}")
    import threading

    def _discover_launcher():
        global _launcher_url
        launcher = get_launcher_url()
        if launcher:
            print(f"✅ Launcher found at {launcher}")
        else:
            print("⚠️  Launcher not found yet (will retry on first training request)")

    print("Discovering global server launcher (background)...")
    threading.Thread(target=_discover_launcher, daemon=True).start()
    app.run(host="0.0.0.0", port=5001, debug=True)
