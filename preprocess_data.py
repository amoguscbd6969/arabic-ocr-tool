"""Build a portable, preprocessed SOURCE_B + complete manuscript collection locally.

No torch/transformers imports. Images and JSONL paths are relative to the export.
Dependencies: huggingface_hub, pyarrow (SOURCE_B/SOURCE_F only), pillow, numpy, OpenCV.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import islice
from pathlib import Path
from threading import get_ident

from PIL import Image, ImageOps

SUBSETS = ("SOURCE_A", "SOURCE_C", "SOURCE_D", "SOURCE_E", "SOURCE_G",
           "SOURCE_F", "SOURCE_H")
SPLITS = ("train", "validation", "test")
WIDTH, HEIGHT = 2048, 256


@lru_cache(maxsize=1)
def dataset_sources():
    """Read private repository IDs and subset names from ignored local config."""
    path = Path(os.getenv("OCR_DATASET_CONFIG") or Path(__file__).with_name(".dataset-sources.local.json"))
    if not path.is_file():
        raise FileNotFoundError(
            "Set OCR_DATASET_CONFIG to a private JSON file containing "
            "repositories (collection, paired) and subsets (SOURCE_* to remote name)."
        )
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Dataset source config must be a JSON object.")
    return config


def source_repository(kind):
    value = dataset_sources().get("repositories", {}).get(kind)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing private repository config: {kind}")
    return value


def source_subset(alias):
    value = dataset_sources().get("subsets", {}).get(alias)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing private subset config: {alias}")
    return value


def line_canvas(image):
    """Same Nuqta line geometry as training, computed only once on local CPU."""
    gray = ImageOps.autocontrast(image.convert("L"))
    box = gray.point(lambda p: 255 if p < 248 else 0).getbbox()
    if box:
        l, t, r, b = box
        gray = gray.crop((max(0, l-8), max(0, t-8), min(gray.width, r+8), min(gray.height, b+8)))
    scale = min((WIDTH-32)/gray.width, (HEIGHT-32)/gray.height)
    resized = gray.resize((max(1, round(gray.width*scale)), max(1, round(gray.height*scale))), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (WIDTH, HEIGHT), 255)
    canvas.paste(resized, (WIDTH-16-resized.width, (HEIGHT-resized.height)//2))
    return canvas


def training_policy(subset, row):
    """Conservatively exclude known overlap, non-Arabic lines and whole pages."""
    if subset == "SOURCE_G":
        return False, "page-level: not a line-recognition target"
    if subset == "SOURCE_F":
        corpus = str(row.get("dataset", "")).lower()
        if not corpus:
            return False, "SOURCE_F missing dataset provenance"
        if any(source_subset(alias).lower() in corpus for alias in ("SOURCE_A", "SOURCE_D")):
            return False, "SOURCE_F overlaps dedicated SOURCE_A/SOURCE_D splits"
    if subset.startswith("SOURCE_H") and str(row.get("lang", "")).lower() != "ara":
        return False, "non-Arabic line"
    return True, ""


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes dataset: {relative}")
    return path


def extract_images(subset, cache):
    from huggingface_hub import hf_hub_download
    root = cache / subset
    marker = root / ".extracted"
    if not marker.exists():
        archive = hf_hub_download(source_repository("collection"), f"{source_subset(subset)}/images.zip", repo_type="dataset")
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                safe_path(root, member.filename)
            handle.extractall(root)
        marker.touch()
    return root


@lru_cache(maxsize=2)
def repository_files(repo):
    from huggingface_hub import HfApi
    return tuple(HfApi().list_repo_files(repo, repo_type="dataset"))


def parquet_rows(subset, split):
    """Stream embedded images/labels directly; no datasets/torch/pandas layer."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo = source_repository("paired" if subset == "SOURCE_B" else "collection")
    prefix = "" if subset == "SOURCE_B" else f"{source_subset(subset)}/data/"
    files = sorted(name for name in repository_files(repo)
                   if name.startswith(prefix) and name.endswith(".parquet")
                   and (Path(name).name.startswith(f"{split}-") or Path(name).stem == split))
    if not files:
        raise FileNotFoundError(f"No {subset} Parquet shards for {split}")
    for name in files:
        path = hf_hub_download(repo, name, repo_type="dataset")
        with pq.ParquetFile(path) as parquet:
            # Only materialize a small batch, including compressed image bytes.
            for batch in parquet.iter_batches(batch_size=16):
                yield from batch.to_pylist()


def source_rows(subset, split, cache, source_a_root=None):
    """Yield image inputs, untouched labels and provenance, without training libs."""
    from huggingface_hub import hf_hub_download

    if subset in {"SOURCE_B", "SOURCE_F"}:
        for index, row in enumerate(parquet_rows(subset, split)):
            if subset == "SOURCE_B":
                for field, view in (("hw_image", "handwriting"), ("gt_image", "printed")):
                    yield {"image_input": row[field], "text": str(row["text"]),
                           "source": f"SOURCE_B-{view}", "original_id": str(index), "unit": "line"}
            else:
                text = row.get("transcription", row.get("text"))
                if "image" not in row or text is None:
                    raise ValueError(f"SOURCE_F needs image,transcription; found {list(row)}")
                if not str(text).strip():
                    continue
                allowed, reason = training_policy(subset, row)
                yield {"image_input": row["image"], "text": str(text),
                       "source": "SOURCE_F/" + hashlib.sha256(str(row.get("dataset", "unknown")).encode()).hexdigest()[:12],
                       "original_id": str(index), "unit": "line",
                       "document_id": str(row.get("manuscript_name", "")),
                       "eligible": allowed, "exclusion": reason}
        return

    raw_split = "val" if split == "validation" else split
    local_index = {}
    if subset == "SOURCE_A" and source_a_root:
        for p in Path(source_a_root).rglob("*"):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                if p.stem in local_index:
                    raise ValueError(f"Duplicate local SOURCE_A image: {p.stem}")
                local_index[p.stem] = p
        if not local_index:
            raise FileNotFoundError(f"No SOURCE_A images at {source_a_root}")
    root = None if local_index else extract_images(subset, cache)
    manifest = hf_hub_download(source_repository("collection"), f"{source_subset(subset)}/{raw_split}.csv", repo_type="dataset")
    page_index = None
    if subset.startswith("SOURCE_H"):
        page_index = {}
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                page_index.setdefault(p.name, []).append(p)
    with open(manifest, encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            name = row.get("image_path") or row.get("image_file")
            if not name or not str(row.get("text", "")).strip():
                continue
            image = local_index.get(Path(name).stem) if local_index else safe_path(root / "images" / raw_split, name)
            if page_index is not None and not image.is_file():
                candidates = page_index.get(Path(name).name, [])
                if len(candidates) != 1:
                    raise ValueError(f"Ambiguous/missing SOURCE_H page: {name}")
                image = candidates[0]
            if image is None or not image.is_file():
                raise FileNotFoundError(f"{subset}/{split}: {name}")
            allowed, reason = training_policy(subset, row)
            result = {"image_input": str(image), "text": str(row["text"]),
                      "source": subset, "original_id": f"{index}:{name}",
                      "unit": "page" if subset == "SOURCE_G" else "line",
                      "eligible": allowed, "exclusion": reason,
                      "already_preprocessed": bool(local_index)}
            if page_index is not None:
                result["bbox"] = [float(row[k]) for k in ("bbox_x", "bbox_y", "bbox_width", "bbox_height")]
                result["document_id"] = row.get("document_id", "")
                result["lang"] = row.get("lang", "")
            yield result


def open_image(value):
    if isinstance(value, Image.Image):
        return value.copy().convert("RGB")
    if isinstance(value, dict):
        value = io.BytesIO(value["bytes"]) if value.get("bytes") else value["path"]
    with Image.open(value) as image:
        return image.convert("RGB")

def preprocess_image(image, bbox=None):
    """Decode, optionally crop [x, y, width, height], then use preprocess.py."""
    import preprocess

    image = open_image(image)
    if bbox is not None:
        x, y, w, h = bbox
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x+w > image.width+1 or y+h > image.height+1:
            raise ValueError(f"Invalid crop {bbox} on {image.size}")
        image = image.crop((int(x), int(y), min(image.width, round(x+w)), min(image.height, round(y+h))))
    return preprocess.preprocess_document(
        image, target_width=2000, apply_orientation=False,
    ).image


def export_record(row, root, split, recipe, preprocess_fn=preprocess_image):
    image = open_image(row["image_input"])
    if "bbox" in row:
        x, y, w, h = row["bbox"]
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x+w > image.width+1 or y+h > image.height+1:
            raise ValueError(f"Invalid crop {row['bbox']} on {image.size}")
        image = image.crop((int(x), int(y), min(image.width, round(x+w)), min(image.height, round(y+h))))
    # Recipe and source pixels make repeated local runs resumable without stale cache.
    digest = hashlib.sha256((recipe + str(bool(row.get("already_preprocessed")))).encode() + str(image.size).encode() + image.tobytes()).hexdigest()
    image_path = Path("images") / split / f"{digest}.png"
    destination = root / image_path
    line_path = Path("nuqta") / split / f"{digest}.png"
    if not destination.is_file():
        processed = image if row.get("already_preprocessed") else preprocess_fn(image)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(f".{os.getpid()}.{get_ident()}.tmp")
        processed.save(temporary, format="PNG")
        temporary.replace(destination)
    if row["unit"] == "line" and not (root / line_path).is_file():
        with Image.open(destination) as processed:
            canvas = line_canvas(processed)
        (root / line_path).parent.mkdir(parents=True, exist_ok=True)
        temporary = (root / line_path).with_suffix(f".{get_ident()}.tmp")
        canvas.save(temporary, format="PNG")
        temporary.replace(root / line_path)
    result = {k: v for k, v in row.items() if k not in {"image_input", "already_preprocessed", "bbox"}}
    result.update(image=image_path.as_posix(), split=split, sha256=digest,
                  eligible=row.get("eligible", True), exclusion=row.get("exclusion", ""),
                  document_preprocessed=True,
                  nuqta_image=line_path.as_posix() if row["unit"] == "line" else "")
    result["id"] = hashlib.sha256(f"{row['source']}:{split}:{row['original_id']}".encode()).hexdigest()
    return result


def build_dataset(output, cache, sources, workers=4, source_a_root=None, limit=0):
    import preprocess
    preprocess.cv2.setNumThreads(1)
    output, cache = Path(output).resolve(), Path(cache).resolve()
    output.mkdir(parents=True, exist_ok=True)
    import inspect
    recipe = hashlib.sha256(
        Path(preprocess.__file__).read_bytes() + inspect.getsource(preprocess_image).encode("utf-8")
    ).hexdigest() + ":export-v2"
    config = {"recipe": recipe, "sources": list(sources), "limit_per_source_split": limit,
              "source_a_root": str(Path(source_a_root).resolve()) if source_a_root else None}
    previous = output / "build_config.json"
    if previous.exists() and json.loads(previous.read_text(encoding="utf-8")) != config:
        raise ValueError("Output was built with another recipe/config. Use a new output directory.")
    previous.write_text(json.dumps(config, indent=2), encoding="utf-8")
    # A failed/restarted build must not look like a complete training dataset.
    (output / "dataset_info.json").write_text('{"format": "incomplete"}', encoding="utf-8")
    counts = {}
    # Test > validation > train priority removes exact cross-split image duplicates
    # from training, while retaining every original row in the exported dataset.
    held_out = set()
    for split in reversed(SPLITS):
        split_hashes, count, eligible = set(), 0, 0
        source_counts = {}
        destination = output / f"{split}.jsonl"
        with destination.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as stream:
            for source in sources:
                rows = iter(source_rows(source, split, cache, source_a_root))
                # Bound in-flight images/embedded bytes, including SOURCE_B/SOURCE_F.
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    seen = set()
                    processed = 0
                    while batch := list(islice(rows, workers * 2 if not limit else min(workers * 2, max(0, limit-processed)))):
                        for row in pool.map(
                            lambda r: export_record(
                                r, output, split, recipe, preprocess_fn=preprocess_image,
                            ),
                            batch,
                        ):
                            if row["id"] in seen:
                                raise ValueError(f"Duplicate source row: {row['id']}")
                            seen.add(row["id"])
                            if row["sha256"] in held_out:
                                row.update(eligible=False, exclusion="exact image duplicate in held-out split")
                            split_hashes.add(row["sha256"])
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                            count += 1
                            eligible += int(row["eligible"])
                            stats = source_counts.setdefault(row["source"], {"rows": 0, "trainable_lines": 0})
                            stats["rows"] += 1
                            stats["trainable_lines"] += int(row["eligible"])
                            processed += 1
                        if processed % 1000 < workers * 2:
                            print(f"{split}/{source}: {processed}", flush=True)
                    print(f"{split}/{source}: completed {processed}", flush=True)
        destination.with_suffix(".jsonl.tmp").replace(destination)
        held_out.update(split_hashes)
        counts[split] = {"rows": count, "trainable_lines": eligible, "by_source": source_counts}
    metadata = {"format": "arabic-ocr-portable-v1", "splits": counts, **config,
                "licenses": "Mixed: non-commercial/research; verify SOURCE_A/SOURCE_F and SOURCE_H terms before publishing. Prefer a private Kaggle dataset.",
                "exclusions": "All rows retained. SOURCE_G pages, non-Arabic SOURCE_H, overlapping SOURCE_F corpora and cross-split duplicate pixels are not line-training samples."}
    (output / "dataset_info.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data_preprocessed_all")
    parser.add_argument("--cache", default="data_cache")
    parser.add_argument("--sources", nargs="+", choices=("SOURCE_B", *SUBSETS), default=["SOURCE_B", *SUBSETS])
    parser.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2)//2)))
    parser.add_argument("--source_a-root", help="Optional existing data_preprocessed directory; otherwise download raw SOURCE_A")
    parser.add_argument("--limit", type=int, default=0, help="Smoke test: max rows per source/split (0=all)")
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 0 or len(set(args.sources)) != len(args.sources):
        parser.error("workers must be positive, limit nonnegative, sources unique")
    build_dataset(args.output, args.cache, args.sources, args.workers, args.source_a_root, args.limit)


if __name__ == "__main__":
    main()
