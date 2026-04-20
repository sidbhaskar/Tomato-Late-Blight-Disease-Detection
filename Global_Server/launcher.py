import os
import sys
import signal
import subprocess
import socket
import threading
from flask import Flask, jsonify
from flask_cors import CORS
from server_finder import start_broadcasting_server_ip

app = Flask(__name__)
CORS(app)

# --- State ---
fl_process = None          # subprocess.Popen handle
fl_exit_code = None        # None while running, int after finish


def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def _poll():
    """Check if the FL process has finished and cache exit code."""
    global fl_process, fl_exit_code
    if fl_process is not None:
        ret = fl_process.poll()
        if ret is not None:
            fl_exit_code = ret
            fl_process = None


# ================================================================
#  API Endpoints
# ================================================================

@app.route("/api/start", methods=["POST"])
def start_training():
    global fl_process, fl_exit_code
    _poll()

    if fl_process is not None:
        return jsonify({"status": "already_running", "pid": fl_process.pid}), 409

    server_script = os.path.join(os.path.dirname(__file__), "server.py")
    if not os.path.exists(server_script):
        return jsonify({"error": "server.py not found"}), 500

    python_exe = sys.executable
    fl_process = subprocess.Popen(
        [python_exe, server_script],
        cwd=os.path.dirname(__file__),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    fl_exit_code = None

    return jsonify({
        "status": "started",
        "pid": fl_process.pid,
        "message": f"FL server launched (PID {fl_process.pid})",
    })


@app.route("/api/status", methods=["GET"])
def training_status():
    _poll()

    if fl_process is not None:
        return jsonify({"status": "running", "pid": fl_process.pid})
    elif fl_exit_code is not None:
        return jsonify({"status": "finished", "exit_code": fl_exit_code})
    else:
        return jsonify({"status": "idle"})


@app.route("/api/stop", methods=["POST"])
def stop_training():
    global fl_process, fl_exit_code
    _poll()

    if fl_process is None:
        return jsonify({"status": "idle", "message": "Nothing to stop"}), 200

    pid = fl_process.pid
    try:
        fl_process.terminate()
        fl_process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        fl_process.kill()
    fl_exit_code = fl_process.returncode
    fl_process = None

    return jsonify({"status": "stopped", "pid": pid})


@app.route("/api/ping", methods=["GET"])
def ping():
    """Health check — lets the client confirm the launcher is reachable."""
    return jsonify({"ok": True, "ip": get_local_ip()})


# ================================================================
#  Main
# ================================================================
if __name__ == "__main__":
    # Start the UDP broadcast so clients can auto-discover this machine
    stop_broadcast = threading.Event()
    broadcast_thread = threading.Thread(
        target=start_broadcasting_server_ip,
        args=(stop_broadcast,),
        daemon=True,
    )
    broadcast_thread.start()

    ip = get_local_ip()
    print(f"🚀 Launcher API running at http://{ip}:5007")
    print("   Clients can now trigger training from the browser.")

    try:
        app.run(host="0.0.0.0", port=5007, debug=False)
    except KeyboardInterrupt:
        stop_broadcast.set()
        if fl_process:
            fl_process.terminate()
        print("\nLauncher stopped.")
