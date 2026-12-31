"""Exercise a running Docker stack without credentials or provider calls."""
import json
import sys
import time
import uuid

import requests

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
client = requests.Session()
response = client.get(base, timeout=10)
response.raise_for_status()
assert "frame-ancestors 'none'" in response.headers.get("Content-Security-Policy", "")
assert response.headers.get("X-Content-Type-Options") == "nosniff"
assert response.headers.get("X-Frame-Options") == "DENY"
assert client.get(f"{base}/api/health", timeout=10).json()["status"] == "ok"
config = client.get(f"{base}/api/config", timeout=10).json()
session = client.get(f"{base}/api/session", timeout=10).json()
assert "has_key" not in session
response = client.post(
    f"{base}/api/auth/password/register",
    json={"email": f"smoke-{uuid.uuid4().hex}@example.test", "password": uuid.uuid4().hex},
    headers={"Origin": base, "X-CSRF-Token": session["csrf"]}, timeout=30,
)
response.raise_for_status()
session = response.json()
options = {
    "mode": "ocr", "profile": "lite", "evolution": False,
    "models": {**config["profiles"]["lite"], "translation_judge": config["translation_judges"]["lite"]},
}
source = "مرحبا بكم في استوديو نقطة\nهذا اختبار لاستخراج النص دون الاتصال بنماذج خارجية."
response = client.post(
    f"{base}/api/jobs", data={"options": json.dumps(options)},
    files={"files": ("smoke.txt", source.encode(), "text/plain")},
    headers={"Origin": base, "X-CSRF-Token": session["csrf"]}, timeout=10,
)
assert response.status_code == 202, response.text
jid = response.json()["id"]
for _ in range(100):
    result = client.get(f"{base}/api/jobs/{jid}", timeout=10).json()
    if result["status"] not in {"queued", "running"}:
        break
    time.sleep(0.2)
assert result["status"] == "completed", result
assert result["result"]["outputs"][0]["text"] == source
assert result["result"]["usage"]["total"]["calls"] == 0
assert requests.get(f"{base}/api/jobs/{jid}", timeout=10).status_code == 401
print("PASS: Docker HTML/API, security headers, session, upload, real pipeline output, 0 provider calls, job isolation.")

for _ in range(30):
    deleted = client.delete(f"{base}/api/jobs/{jid}/history", headers={"Origin": base, "X-CSRF-Token": session["csrf"]}, timeout=10)
    if deleted.status_code == 200:
        break
    time.sleep(.1)
assert deleted.status_code == 200
assert client.get(f"{base}/api/jobs/{jid}").status_code == 404
print("PASS: temporary server result removed after browser acknowledgement.")
