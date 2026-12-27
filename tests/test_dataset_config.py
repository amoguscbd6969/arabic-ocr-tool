"""Source configuration stays local while public aliases remain usable."""
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import preprocess_data as export


class DatasetSourceConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config_path = self.root / "sources.json"
        self.config_path.write_text(json.dumps({
            "repositories": {"collection": "private-fixture/collection", "paired": "private-fixture/paired"},
            "subsets": {"SOURCE_A": "hidden-lines", "SOURCE_D": "overlap-lines", "SOURCE_F": "hidden-parquet"},
        }), encoding="utf-8")
        self.environment = patch.dict(os.environ, {"OCR_DATASET_CONFIG": str(self.config_path)})
        self.environment.start()
        export.dataset_sources.cache_clear()

    def tearDown(self):
        export.dataset_sources.cache_clear()
        self.environment.stop()
        self.temp.cleanup()

    def test_missing_config_fails_before_download(self):
        self.config_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "OCR_DATASET_CONFIG"):
            export.source_repository("collection")

    def test_resolves_private_repo_and_validates_missing_entries(self):
        self.assertEqual(export.source_repository("paired"), "private-fixture/paired")
        self.assertEqual(export.source_subset("SOURCE_A"), "hidden-lines")
        with self.assertRaisesRegex(ValueError, "Missing private subset"):
            export.source_subset("SOURCE_UNKNOWN")

    def test_remote_archive_uses_configured_name_but_local_cache_uses_alias(self):
        archive = self.root / "fixture.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("images/train/example.txt", "fixture")
        download = Mock(return_value=str(archive))
        with patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(hf_hub_download=download)}):
            cache = export.extract_images("SOURCE_A", self.root / "cache")
        download.assert_called_once_with("private-fixture/collection", "hidden-lines/images.zip", repo_type="dataset")
        self.assertEqual(cache.name, "SOURCE_A")
        self.assertTrue((cache / ".extracted").is_file())

    def test_overlap_policy_uses_private_labels(self):
        for label in ("hidden-lines-v1", "overlap-lines-public"):
            allowed, _ = export.training_policy("SOURCE_F", {"dataset": label})
            self.assertFalse(allowed)
        self.assertTrue(export.training_policy("SOURCE_F", {"dataset": "separate-lines"})[0])
