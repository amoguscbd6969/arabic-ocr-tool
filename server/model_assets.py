"""Package local inference weights and install a verified bundle at cloud startup."""
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

REQUIRED = (
    "nuqta-finetuned/adapter_config.json",
    "nuqta-finetuned/adapter_model.safetensors",
    "arabicocr-khatt-finetuned/crnn_best.pt",
)
OPTIONAL = (
    "nuqta-finetuned/chat_template.jinja",
    "nuqta-finetuned/processor_config.json",
    "nuqta-finetuned/tokenizer_config.json",
    "nuqta-finetuned/tokenizer.json",
    "arabicocr-khatt-finetuned/bigram_lm.json",
)
MAX_BUNDLE_BYTES = 2 * 1024**3


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def models_ready(root):
    root = Path(root)
    return all((root / name).is_file() and (root / name).stat().st_size for name in REQUIRED)


def pack_models(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not models_ready(source):
        raise ValueError("Missing local Nuqta adapter or CRNN checkpoint.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for name in REQUIRED + OPTIONAL:
            path = source / name
            if path.is_file():
                bundle.write(path, name)
    return {"archive": str(output), "sha256": digest(output), "size_bytes": output.stat().st_size}


def unpack_models(archive, destination):
    """Accept inference assets only, rejecting traversal, links and oversized ZIPs."""
    destination = Path(destination)
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        names = [entry.filename for entry in entries if not entry.is_dir()]
        if len(names) != len(set(names)) or not set(REQUIRED).issubset(names):
            raise ValueError("Model bundle has duplicate entries or missing weights.")
        if sum(entry.file_size for entry in entries) > MAX_BUNDLE_BYTES:
            raise ValueError("Model bundle is too large.")
        for entry in entries:
            name = PurePosixPath(entry.filename)
            if (name.is_absolute() or ".." in name.parts or "\\" in entry.filename
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError("Unsafe path in model bundle.")
            if entry.is_dir():
                continue
            if entry.filename not in REQUIRED + OPTIONAL:
                raise ValueError("Model bundle contains non-inference files.")
            target = destination / entry.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(entry) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    if not models_ready(destination):
        raise ValueError("Model bundle contains empty weights.")
    config = json.loads((destination / REQUIRED[0]).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("peft_type") != "LORA":
        raise ValueError("Expected a Nuqta LoRA adapter configuration.")


def prepare_models(root, url="", expected_sha=""):
    root = Path(root).resolve()
    expected_sha = expected_sha.strip().lower()
    marker = root / ".bundle.sha256"
    if models_ready(root) and (not expected_sha or marker.is_file() and marker.read_text().strip() == expected_sha):
        return
    if not url or urlsplit(url).scheme != "https":
        raise ValueError("Set LOCAL_MODELS_URL to an HTTPS URL for the private model bundle.")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("Set LOCAL_MODELS_SHA256 to the checksum printed by the pack command.")
    import requests

    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="model-install-", dir=root.parent) as temporary:
        archive = Path(temporary) / "models.zip"
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                size = 0
                with archive.open("wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_BUNDLE_BYTES:
                            raise ValueError("Model download exceeded its size limit.")
                        output.write(chunk)
        except requests.RequestException:
            raise RuntimeError("Could not download LOCAL_MODELS_URL; check its access and expiry.") from None
        if digest(archive) != expected_sha:
            raise ValueError("Model bundle checksum mismatch; existing weights were kept.")
        extracted = Path(temporary) / "extracted"
        unpack_models(archive, extracted)
        root.mkdir(parents=True, exist_ok=True)
        for source in extracted.rglob("*"):
            if source.is_file():
                target = root / source.relative_to(extracted)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
        marker.write_text(expected_sha + "\n", encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("--source", default="models")
    pack.add_argument("--output", default="tmp/render-models.zip")
    commands.add_parser("prepare")
    args = parser.parse_args()
    if args.command == "pack":
        print(json.dumps(pack_models(args.source, args.output), indent=2))
    else:
        prepare_models(os.getenv("LOCAL_MODELS_DIR", "/var/data/models"),
                       os.getenv("LOCAL_MODELS_URL", ""), os.getenv("LOCAL_MODELS_SHA256", ""))
        print("Local inference weights are ready.")


if __name__ == "__main__":
    main()
