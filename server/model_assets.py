"""Package local inference weights and install a verified bundle at cloud startup."""
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import tarfile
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
GGUF_REQUIRED = (
    "nuqta-finetuned/nuqta.gguf", "nuqta-finetuned/mmproj.gguf",
    "nuqta-finetuned/conversion.json", "arabicocr-khatt-finetuned/crnn_best.pt",
)


def asset_layout(runtime):
    if runtime == "transformers":
        return REQUIRED, OPTIONAL
    if runtime == "gguf":
        return GGUF_REQUIRED, ("arabicocr-khatt-finetuned/bigram_lm.json",)
    raise ValueError("Unknown local model runtime.")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def models_ready(root, runtime="transformers"):
    root = Path(root)
    required, _ = asset_layout(runtime)
    return all((root / name).is_file() and (root / name).stat().st_size for name in required)


def pack_models(source, output, runtime="transformers"):
    source, output = Path(source).resolve(), Path(output).resolve()
    required, optional = asset_layout(runtime)
    if not models_ready(source, runtime):
        raise ValueError("Missing local Nuqta adapter or CRNN checkpoint.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for name in required + optional:
            path = source / name
            if path.is_file():
                bundle.write(path, name)
    return {"archive": str(output), "sha256": digest(output), "size_bytes": output.stat().st_size}


def unpack_models(archive, destination, runtime="transformers"):
    """Accept inference assets only, rejecting traversal, links and oversized ZIPs."""
    destination = Path(destination)
    required, optional = asset_layout(runtime)
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        names = [entry.filename for entry in entries if not entry.is_dir()]
        if len(names) != len(set(names)) or not set(required).issubset(names):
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
            if entry.filename not in required + optional:
                raise ValueError("Model bundle contains non-inference files.")
            target = destination / entry.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(entry) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    if not models_ready(destination, runtime):
        raise ValueError("Model bundle contains empty weights.")
    if runtime == "transformers":
        config = json.loads((destination / REQUIRED[0]).read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("peft_type") != "LORA":
            raise ValueError("Expected a Nuqta LoRA adapter configuration.")
    else:
        for name in GGUF_REQUIRED[:2]:
            with (destination / name).open("rb") as source:
                if source.read(4) != b"GGUF":
                    raise ValueError("Invalid GGUF model header.")
        config = json.loads((destination / GGUF_REQUIRED[2]).read_text(encoding="utf-8"))
        if not config.get("merged") or not re.fullmatch(r"[0-9a-f]{64}", config.get("adapter_sha256", "")):
            raise ValueError("Missing merged fine-tuned adapter provenance.")


def prepare_models(root, url="", expected_sha="", runtime="transformers"):
    root = Path(root).resolve()
    expected_sha = expected_sha.strip().lower()
    marker = root / ".bundle.sha256"
    if models_ready(root, runtime) and (not expected_sha or marker.is_file() and marker.read_text().strip() == expected_sha):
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
        unpack_models(archive, extracted, runtime)
        root.mkdir(parents=True, exist_ok=True)
        for source in extracted.rglob("*"):
            if source.is_file():
                target = root / source.relative_to(extracted)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
        marker.write_text(expected_sha + "\n", encoding="ascii")


def install_engine(directory):
    """Install a pinned, checksum-verified CPU engine during image build."""
    import requests
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="llama-build-") as temporary:
        archive = Path(temporary) / "engine.tar.gz"
        url = "https://github.com/ggml-org/llama.cpp/releases/download/b13747/llama-b13747-bin-ubuntu-x64.tar.gz"
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with archive.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
        if digest(archive) != "7a46323aa9dd745e374e3f9a99ea2e0a078cd0e28101452f4d1077999b74faad":
            raise ValueError("CPU engine checksum mismatch.")
        with tarfile.open(archive) as bundle:
            bundle.extractall(directory, filter="data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("--source", default="models")
    pack.add_argument("--output", default="tmp/render-models.zip")
    pack.add_argument("--runtime", choices=("transformers", "gguf"), default="transformers")
    commands.add_parser("prepare")
    engine = commands.add_parser("install-engine")
    engine.add_argument("--directory", default="/opt/llama")
    args = parser.parse_args()
    if args.command == "pack":
        print(json.dumps(pack_models(args.source, args.output, args.runtime), indent=2))
    elif args.command == "install-engine":
        install_engine(args.directory)
    else:
        prepare_models(os.getenv("LOCAL_MODELS_DIR", "/var/data/models"),
                       os.getenv("LOCAL_MODELS_URL", ""), os.getenv("LOCAL_MODELS_SHA256", ""),
                       os.getenv("NUQTA_RUNTIME", "transformers"))
        print("Local inference weights are ready.")


if __name__ == "__main__":
    main()
