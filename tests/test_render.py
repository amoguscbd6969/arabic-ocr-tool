"""Cloud routing and model bundle tests; no external API calls or model loading."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from server.model_assets import (
    GGUF_REQUIRED, HF_ASSETS, REQUIRED, digest, models_ready, pack_models,
    prepare_hf_models, prepare_models, unpack_models,
)


class ModelBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "models"
        for name in REQUIRED:
            target = self.source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'{"peft_type":"LORA"}' if name.endswith(".json") else b"test-weights")

    def tearDown(self):
        self.temp.cleanup()

    def test_package_excludes_training_outputs_and_restores_weights(self):
        (self.source / "nuqta-finetuned" / "metrics.csv").write_text("private metadata")
        archive = self.root / "bundle.zip"
        report = pack_models(self.source, archive)
        self.assertEqual(report["sha256"], digest(archive))
        with zipfile.ZipFile(archive) as bundle:
            self.assertEqual(set(bundle.namelist()), set(REQUIRED))
        unpack_models(archive, self.root / "restored")
        self.assertTrue(models_ready(self.root / "restored"))

    def test_rejects_unsafe_or_non_inference_entries(self):
        for entry in ("../outside.txt", "/absolute.txt", "nuqta-finetuned/metrics.csv"):
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as bundle:
                for name in REQUIRED:
                    bundle.writestr(name, b"fixture")
                bundle.writestr(entry, "unexpected")
            data.seek(0)
            with self.assertRaises(ValueError):
                unpack_models(data, self.root / "unsafe")
        self.assertFalse((self.root / "outside.txt").exists())

    @patch("requests.get")
    def test_cached_weights_require_no_network_or_url(self, get):
        prepare_models(self.source)
        get.assert_not_called()

    @patch("requests.get")
    def test_checksum_failure_preserves_existing_model_files(self, get):
        get.return_value.__enter__.return_value.iter_content.return_value = [b"wrong archive"]
        before = (self.source / REQUIRED[1]).read_bytes()
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prepare_models(self.source, "https://storage.invalid/models.zip", "0" * 64)
        self.assertEqual((self.source / REQUIRED[1]).read_bytes(), before)

    @patch("requests.get")
    def test_verified_bundle_is_installed_and_reused(self, get):
        archive = self.root / "bundle.zip"
        checksum = pack_models(self.source, archive)["sha256"]
        get.return_value.__enter__.return_value.iter_content.return_value = [archive.read_bytes()]
        destination = self.root / "installed"
        prepare_models(destination, "https://storage.invalid/models.zip", checksum)
        self.assertTrue(models_ready(destination))
        get.reset_mock()
        prepare_models(destination, "https://storage.invalid/expired.zip", checksum)
        get.assert_not_called()

    def test_gguf_bundle_requires_merged_adapter_provenance(self):
        for name in GGUF_REQUIRED:
            target = self.source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"GGUFfixture" if name.endswith(".gguf") else b"weights")
        provenance = self.source / GGUF_REQUIRED[2]
        provenance.write_text(json.dumps({"merged": True, "adapter_sha256": "a" * 64}))
        archive = self.root / "gguf.zip"
        pack_models(self.source, archive, "gguf")
        unpack_models(archive, self.root / "gguf", "gguf")
        self.assertTrue(models_ready(self.root / "gguf", "gguf"))
        provenance.write_text(json.dumps({"merged": False}))
        pack_models(self.source, archive, "gguf")
        with self.assertRaisesRegex(ValueError, "provenance"):
            unpack_models(archive, self.root / "invalid", "gguf")


class HuggingFaceAssetsTests(unittest.TestCase):
    @patch("requests.get")
    def test_downloads_both_repos_and_preserves_existing_assets_on_mismatch(self, get):
        from hashlib import sha256

        assets = tuple((repo, path, 4, sha256(b"good").hexdigest())
                       for repo, path, _, _ in (HF_ASSETS[0], HF_ASSETS[-2]))
        response = get.return_value.__enter__.return_value
        with tempfile.TemporaryDirectory() as temporary, patch("server.model_assets.HF_ASSETS", assets):
            root = Path(temporary) / "models"
            first = root / assets[0][1]
            first.parent.mkdir(parents=True)
            first.write_bytes(b"old")
            response.iter_content.side_effect = [[b"go", b"od"], [b"bad!"]]
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                prepare_hf_models(root, "test-token")
            self.assertEqual(first.read_bytes(), b"old")
            self.assertFalse((root / assets[1][1]).exists())

            get.reset_mock()
            response.iter_content.side_effect = [[b"go", b"od"], [b"good"]]
            prepare_hf_models(root, "test-token")
            for call, (repo, path, _, _) in zip(get.call_args_list, assets, strict=True):
                self.assertEqual(call.args[0], f"https://huggingface.co/{repo}/resolve/main/{Path(path).name}")
                self.assertEqual(call.kwargs["headers"], {"Authorization": "Bearer test-token"})
                self.assertTrue(call.kwargs["stream"])
                self.assertEqual((root / path).read_bytes(), b"good")
            get.reset_mock()
            prepare_hf_models(root, "")
            get.assert_not_called()


class RenderRoutingTests(unittest.TestCase):
    def test_https_host_origin_cookie_and_spa_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            static = Path(temporary) / "dist"
            static.mkdir()
            (static / "index.html").write_text("<html>OCR frontend</html>")
            code = '''
from fastapi.testclient import TestClient
from server.app import app
with TestClient(app, base_url="https://ocr-demo.onrender.com") as client:
    assert client.get("/api/health").status_code == 200
    session = client.get("/api/session")
    assert "Secure" in session.headers["set-cookie"]
    headers = {"origin": "https://ocr-demo.onrender.com", "x-csrf-token": session.json()["csrf"]}
    assert client.post("/api/missing", json={}, headers=headers).status_code == 404
    assert client.post("/api/missing", json={}, headers={"origin": "https://other.invalid"}).status_code == 403
    assert "OCR frontend" in client.get("/").text
    assert "OCR frontend" in client.get("/settings").text
    assert client.get("/assets/missing.js").status_code == 404
    assert client.get("/api/missing").status_code == 404
    assert "Content-Security-Policy" in client.get("/").headers
    assert client.get("/api/health", headers={"host": "other.invalid"}).status_code == 400
'''
            result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                env={**os.environ, "RENDER_EXTERNAL_HOSTNAME": "ocr-demo.onrender.com",
                     "RENDER_EXTERNAL_URL": "https://ocr-demo.onrender.com",
                     "STUDIO_STATIC_DIR": str(static), "STUDIO_SECURE_COOKIE": "1",
                     "STUDIO_DATA_DIR": str(Path(temporary) / "jobs")})
            self.assertEqual(result.returncode, 0, result.stderr)
