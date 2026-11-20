"""Measure each TTS voice's median pitch (pYIN), to check voice names against what they sound like.

Run inside the TTS container (it has numpy and librosa):
    docker exec -i choana-tts python - < scripts/voice_pitch.py
"""

import json, urllib.request, numpy as np, librosa
texts = ["Hello, this is Choana. The cabin is quiet and everything is ready for the next step.",
         "Good morning. Let me know when you want to start the checklist."]
for v in ["aria","jason","john","leo","sofia"]:
    vals = []
    for t in texts:
        body = json.dumps({"text": t, "voice": v, "stream": False}).encode()
        r = urllib.request.urlopen(urllib.request.Request("http://localhost:8001/v1/speech", body, {"Content-Type": "application/json"}))
        sr = int(r.headers["X-Sample-Rate"])
        x = np.frombuffer(r.read(), np.int16).astype(np.float32) / 32768
        f, voiced, _ = librosa.pyin(x, fmin=60, fmax=400, sr=sr)
        vals.append(np.nanmedian(f[voiced]))
    print(f"{v:6s} pYIN median F0 " + ", ".join(f"{p:.0f}" for p in vals) + " Hz")
