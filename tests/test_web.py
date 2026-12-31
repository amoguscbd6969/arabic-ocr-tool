"""Browser-only privacy boundary and temporary worker transport tests."""
import json
import os
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from server.app import app, AUTH_LIMITS, JOBS, SESSIONS, Options
from server.config import PROFILES, TRANSLATION_JUDGES


class BrowserPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.jobs_dir = Path(self.temp.name) / "jobs"
        self.jobs_dir.mkdir()
        self.database = Path(self.temp.name) / "accounts.sqlite3"
        self.env_patch = patch.dict(os.environ, {"STUDIO_ACCOUNT_DB_PATH": str(self.database),
                                                "STUDIO_ACCOUNT_DATABASE_URL": ""})
        self.env_patch.start()
        AUTH_LIMITS.clear()
        self.data_patch = patch("server.app.DATA", self.jobs_dir)
        self.data_patch.start()
        self.client = TestClient(app, base_url="http://localhost:8080")
        self.csrf = self.register(self.client, "test@example.com")["csrf"]
        self.headers = {"origin": "http://localhost:8080", "x-csrf-token": self.csrf}
        self.models = {**PROFILES["lite"], "translation_judge": TRANSLATION_JUDGES["lite"]}

    def tearDown(self):
        self.client.close()
        self.data_patch.stop()
        self.env_patch.stop()
        self.temp.cleanup()

    def register(self, client, email):
        csrf = client.get("/api/session").json()["csrf"]
        response = client.post("/api/auth/password/register", json={"email": email, "password": "example-password"},
                               headers={"origin": "http://localhost:8080", "x-csrf-token": csrf})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_password_hash_login_logout_and_old_session_revocation(self):
        sid = self.client.cookies.get("studio_session")
        with closing(sqlite3.connect(self.database)) as db:
            stored = db.execute("SELECT password_hash FROM studio_accounts").fetchone()[0]
        self.assertTrue(stored.startswith("$2b$12$"))
        self.assertNotIn("example-password", stored)
        logged_out = self.client.post("/api/auth/logout", headers=self.headers)
        self.assertEqual(logged_out.status_code, 200)
        self.assertNotIn(sid, SESSIONS)
        self.assertIsNone(logged_out.json()["user"])
        headers = {**self.headers, "x-csrf-token": logged_out.json()["csrf"]}
        self.assertEqual(self.client.get("/api/jobs/unknown").status_code, 401)
        for password, status in (("wrong-password", 401), ("example-password", 200)):
            response = self.client.post("/api/auth/password/login", json={"email": "TEST@example.com",
                                        "password": password}, headers=headers)
            self.assertEqual(response.status_code, status)

    @patch("server.accounts.google_settings", return_value=("client", "secret", "http://localhost:8080/api/auth/google/callback"))
    @patch("server.accounts.google_identity", return_value=("abc123", "test@example.com"))
    def test_google_state_and_verified_subject_do_not_link_to_password_account(self, identity, _settings):
        from urllib.parse import parse_qs, urlsplit

        password_user = self.client.get("/api/session").json()["user"]["id"]
        other = TestClient(app, base_url="http://localhost:8080")
        self.addCleanup(other.close)
        other.get("/api/session")
        start = other.get("/api/auth/google/start", follow_redirects=False)
        query = parse_qs(urlsplit(start.headers["location"]).query)
        self.assertEqual(query["code_challenge_method"], ["S256"])
        wrong = other.get("/api/auth/google/callback?code=stub&state=wrong", follow_redirects=False)
        self.assertIn("google_failed", wrong.headers["location"])
        identity.assert_not_called()
        ok = other.get("/api/auth/google/callback", params={"code": "stub", "state": query["state"][0]},
                       follow_redirects=False)
        self.assertEqual(ok.headers["location"], "/")
        google_user = other.get("/api/session").json()["user"]["id"]
        self.assertNotEqual(password_user, google_user)
        other.get("/api/auth/google/callback", params={"code": "stub", "state": query["state"][0]},
                  follow_redirects=False)
        identity.assert_called_once()

    def test_server_has_no_key_or_preferences_storage_endpoints(self):
        secret = "sk-or-never-send-to-ocr-" * 3
        for path in ("/api/key", "/api/keys", "/api/preferences"):
            result = self.client.post(path, json={"key": secret}, headers=self.headers)
            self.assertEqual(result.status_code, 404)
            self.assertNotIn(secret, result.text)
        self.assertEqual(list(self.jobs_dir.iterdir()), [])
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
                token = self.register(other, "other@example.com")["csrf"]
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
        self.assertFalse((self.jobs_dir / jid).exists())
        self.assertEqual(self.client.delete(f"/api/jobs/{jid}/history", headers=self.headers).status_code, 200)
        self.assertNotIn(jid, JOBS)
        self.assertFalse((self.jobs_dir / "state.json").exists())

    def test_all_model_presets_validate(self):
        for plan, models in PROFILES.items():
            Options(profile=plan, models={**models, "translation_judge": TRANSLATION_JUDGES[plan]})
