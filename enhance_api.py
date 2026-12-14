#!/usr/bin/env python3
"""
HTTP front for speech enhancement, for programs (the Streamlit UI is for people).

    POST /v1/enhance?model=MossFormer2_SE_48K&dereverb=1   body: audio in any format ffmpeg reads
    -> 200 audio/ogg (Opus, 48 kHz mono, 20 ms frames, 32 kbps) of the same length
    GET  /health -> {"ok": true}

Meant to run under llama-swap (speech-swap.yaml, model id "clearervoice"), which starts
it on the first request, unloads other models in its group, and stops it after `ttl`
idle seconds. Stopping the process is what frees the GPU. Models stay cached while it
runs. One job at a time; a second request waits.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import soundfile as sf

APP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP)
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8091
MODELS = {"MossFormer2_SE_48K", "FRCRN_SE_16K", "MossFormerGAN_SE_16K"}
MAX_BYTES = int(os.environ.get("CV_MAX_BYTES", str(512 * 1024 * 1024)))

_gpu = threading.Lock()
_models = {}


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] enhance-api: {msg}", flush=True)


def _model(name):
    if name not in _models:
        from clearvoice import ClearVoice
        if name == "MossFormer2_SE_48K":
            import fast_mossformer
            log(f"MossFormer2 batch {fast_mossformer.install()}")
        t0 = time.time()
        _models[name] = ClearVoice(task="speech_enhancement", model_names=[name])
        log(f"loaded {name} in {time.time() - t0:.1f}s")
    return _models[name]


def _dereverb():
    if "dereverb" not in _models:
        from dereverb import Dereverb
        _models["dereverb"] = Dereverb(log=log)
    return _models["dereverb"]


def _ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[-400:])


def enhance(src_bytes, model, dereverb):
    """Same steps as worker.py's speech_enhancement (without VAD): de-reverb first,
    then the enhancement model, then restore the original loudness."""
    with tempfile.TemporaryDirectory(prefix="cv-api-") as d:
        raw, wav, dry, out, ogg = (os.path.join(d, n) for n in ("in.bin", "in.wav", "dry.wav", "out.wav", "out.ogg"))
        with open(raw, "wb") as f:
            f.write(src_bytes)
        rate = 48000 if model.endswith("48K") else 16000
        _ffmpeg("-i", raw, "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", wav)
        source = wav
        if dereverb:
            a, sr = sf.read(wav, dtype="float32")
            sf.write(dry, _dereverb()(a, sr), sr)
            source = dry
        cv = _model(model)
        cv.write(cv(input_path=source, online_write=False), output_path=out)
        if dereverb:
            from dereverb import match_loudness
            o, osr = sf.read(out, dtype="float32")
            ref, _ = sf.read(wav, dtype="float32")
            sf.write(out, match_loudness(o, ref, osr), osr, subtype="PCM_16")
        _ffmpeg("-i", out, "-ac", "1", "-ar", "48000", "-c:a", "libopus", "-b:a", "32k",
                "-frame_duration", "20", "-application", "voip", ogg)
        with open(ogg, "rb") as f:
            return f.read()


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path == "/health":
            return self._send(200, b'{"ok": true}')
        self._send(404, b'{"error": "not found"}')

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/v1/enhance":
            return self._send(404, b'{"error": "not found"}')
        q = parse_qs(u.query)
        model = q.get("model", ["MossFormer2_SE_48K"])[0]
        dereverb = q.get("dereverb", ["0"])[0] in ("1", "true")
        if model not in MODELS:
            return self._send(400, json.dumps({"error": f"model must be one of {sorted(MODELS)}"}).encode())
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_BYTES:
            return self._send(413 if n else 400, b'{"error": "send the audio as the request body"}')
        body = self.rfile.read(n)
        t0 = time.time()
        try:
            with _gpu:
                ogg = enhance(body, model, dereverb)
        except Exception as e:
            log(f"failed: {e}")
            return self._send(500, json.dumps({"error": str(e)[:300]}).encode())
        log(f"{model} dereverb={dereverb} {n} B -> {len(ogg)} B in {time.time() - t0:.1f}s")
        self._send(200, ogg, "audio/ogg")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    log(f"listening on 127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
