"""Browser-only privacy boundary and temporary worker transport tests."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from server.app import app, JOBS, SESSIONS, Options
from server.config import PROFILES, TRANSLATION_JUDGES


class BrowserPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.data_patch = patch("server.app.DATA", Path(self.temp.name))
        self.data_patch.start()
        self.client = TestClient(app, base_url="http://localhost:8080")
        self.csrf = self.client.get("/api/session").json()["csrf"]
        self.headers = {"origin": "http://localhost:8080", "x-csrf-token": self.csrf}
        self.models = {**PROFILES["lite"], "translation_judge": TRANSLATION_JUDGES["lite"]}

    def tearDown(self):
        self.client.close()
        self.data_patch.stop()
        self.temp.cleanup()

    def test_server_has_no_key_or_preferences_storage_endpoints(self):
        secret = "sk-or-never-send-to-ocr-" * 3
        for path in ("/api/key", "/api/keys", "/api/preferences"):
            result = self.client.post(path, json={"key": secret}, headers=self.headers)
            self.assertEqual(result.status_code, 404)
            self.assertNotIn(secret, result.text)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])
        session = SESSIONS[self.client.cookies.get("studio_session")]
        self.assertFalse(hasattr(session, "encrypted_key"))

    def test_runtime_schema_rejects_key_fields(self):
        with self.assertRaises(ValueError):
            Options(models=self.models, api_key="should-never-be-submitted")

    def test_preprocess_options_match_the_ocr_pipeline(self):
        import preprocess
        self.assertEqual(Options(models=self.models).preprocess_method, preprocess.DEFAULT_METHOD)
        for method in preprocess.OCR_METHODS:
            self.assertEqual(Options(models=self.models, preprocess_method=method).preprocess_method, method)
        with self.assertRaises(ValueError):
            Options(models=self.models, preprocess_method="unknown")

    def test_origin_csrf_and_owner_isolation(self):
        options = {"models": self.models, "mode": "evaluate_translation", "source_text": "source", "candidate_text": "candidate"}
        self.assertEqual(self.client.post("/api/jobs", data={"options": json.dumps(options)}, headers={"origin": "https://other.invalid"}).status_code, 403)
        self.assertEqual(self.client.post("/api/jobs", data={"options": json.dumps(options)}, headers={"origin": "http://localhost:8080"}).status_code, 403)
        sid = self.client.cookies.get("studio_session")
        JOBS["isolation"] = {"id": "isolation", "owner": sid, "status": "running", "created": time.time(), "last_seen": time.time()}
        try:
            with TestClient(app, base_url="http://localhost:8080") as other:
                token = other.get("/api/session").json()["csrf"]
                self.assertEqual(other.get("/api/jobs/isolation/provider").status_code, 404)
                self.assertEqual(other.post("/api/jobs/isolation/provider/fake", json={"status": 200, "body": {}}, headers={"origin": "http://localhost:8080", "x-csrf-token": token}).status_code, 404)
        finally:
            JOBS.pop("isolation", None)

    def test_real_worker_delegates_provider_without_a_server_key(self):
        options = {"models": self.models, "mode": "evaluate_translation", "source_text": "Arabic source", "candidate_text": "English candidate"}
        result = self.client.post("/api/jobs", data={"options": json.dumps(options)}, headers=self.headers)
        self.assertEqual(result.status_code, 202, result.text)
        jid = result.json()["id"]
        pending = None
        for _ in range(200):
            pending = self.client.get(f"/api/jobs/{jid}/provider").json()
            if pending:
                break
            if self.client.get(f"/api/jobs/{jid}").json()["status"] == "failed":
                self.fail(str(self.client.get(f"/api/jobs/{jid}").json()))
            time.sleep(.1)
        self.assertIsNotNone(pending)
        self.assertNotIn("Authorization", json.dumps(pending))
        self.assertNotIn("api_key", json.dumps(pending))
        body = {"model": "test/provider", "choices": [{"message": {"content": json.dumps({"score_10": 8, "issues": []})}}]}
        reply = self.client.post(f"/api/jobs/{jid}/provider/{pending['id']}", json={"status": 200, "body": body}, headers=self.headers)
        self.assertEqual(reply.status_code, 200)
        for _ in range(100):
            job = self.client.get(f"/api/jobs/{jid}").json()
            if job["status"] == "completed" and "process" not in JOBS[jid]:
                break
            time.sleep(.1)
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(job["result"]["outputs"][0]["evaluation"]["score_10"], 8)
        self.assertFalse((Path(self.temp.name) / jid).exists())
        self.assertEqual(self.client.delete(f"/api/jobs/{jid}/history", headers=self.headers).status_code, 200)
        self.assertNotIn(jid, JOBS)
        self.assertFalse((Path(self.temp.name) / "state.json").exists())

    def test_all_model_presets_validate(self):
        for plan, models in PROFILES.items():
            Options(profile=plan, models={**models, "translation_judge": TRANSLATION_JUDGES[plan]})
