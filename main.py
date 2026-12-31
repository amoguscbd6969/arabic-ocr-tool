"""Arabic OCR command entry point and pipeline orchestrator.

Paid OCR is isolated in ``paid_ocr.py`` and the local-first free profile is
isolated in ``free_ocr.py``. This module resolves inputs, coordinates document
processing, and writes managed logs and outputs.

Setup: python -m pip install -r requirements.txt
Run:   python main.py sample.jpg
       python main.py report.pdf --document-mode mixed
       python main.py report.pdf --document-mode full-ocr

Managed layout:
- input/<source files>
- log/<source name>/<preprocessing, model transcripts, reports>
- output/<source name>/final.txt
"""

import argparse
import difflib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

import calculate_cost
import convert
import free_ocr
import paid_ocr
import preprocess

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "input"
LOG_DIR = PROJECT_DIR / "log"
OUTPUT_DIR = PROJECT_DIR / "output"

DOCUMENT_MODES = {"mixed", "full-ocr"}

FUZZY_AGREEMENT = 0.85
ALIGNMENT_GAP_COST = 0.45
AUDIT_RATE = 0.05
IGNORE_DIACRITICS = False
UNCLEAR_RE = re.compile(r"[\[\(\{]\s*غير\s+واضح\s*[\]\)\}]")


def report_path(path: str | Path) -> str:
    """Return portable metadata without exposing a user's absolute path."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return resolved.name


def resolve_input_path(path: str | Path) -> Path:
    """Resolve explicit paths first, then convenient names inside input/."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    managed_candidate = INPUT_DIR / candidate
    if managed_candidate.is_file():
        return managed_candidate
    raise FileNotFoundError(candidate)


def sanitize_artifact_name(name: str) -> str:
    """Remove invisible, unsafe, and Windows-reserved filename characters."""
    clean = re.sub(
        r"[\x00-\x1f\x7f-\x9f\u200e\u200f\u202a-\u202e\ufeff]", "", name
    ).strip()
    clean = re.sub(r'[\\/*?:"<>| ]', "_", clean)
    return clean or "document"


def artifact_directories(path: str | Path) -> tuple[Path, Path]:
    """Return and create the managed log/output folders for one input."""
    name = sanitize_artifact_name(Path(path).stem)
    log_dir = (LOG_DIR / name).resolve()
    output_dir = (OUTPUT_DIR / name).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return log_dir, output_dir


def source_signature(path: str | Path) -> dict:
    """Return a cheap source fingerprint used to reject stale OCR output."""
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def find_cached_ocr_output(
    path: str | Path,
    document_mode: str = "mixed",
    preprocess_method: str | None = None,
) -> Path | None:
    """Return a reusable managed OCR result, or None when it may be stale."""
    input_path = resolve_input_path(path)
    artifact_name = sanitize_artifact_name(input_path.stem)
    log_dir = LOG_DIR / artifact_name
    output_path = OUTPUT_DIR / artifact_name / "final.txt"
    if not output_path.is_file() or output_path.stat().st_size == 0:
        return None

    if input_path.suffix.lower() in convert.IMAGE_EXTENSIONS:
        report_candidates = [log_dir / f"{artifact_name}.final.json"]
    else:
        report_candidates = [
            log_dir / document_mode / f"{artifact_name}.final.json",
        ]
        # Compatibility with document reports created before mode-specific log
        # directories were introduced. Those reports represent mixed mode.
        if document_mode == "mixed":
            report_candidates.append(log_dir / f"{artifact_name}.final.json")

    report_path = next((candidate for candidate in report_candidates if candidate.is_file()), None)
    if (
        input_path.suffix.lower() not in convert.IMAGE_EXTENSIONS
        and document_mode != "mixed"
        and report_path is None
    ):
        return None
    if report_path is None and preprocess_method is not None:
        return None
    if report_path is not None:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if preprocess_method is not None and report.get("preprocessing", {}).get("method", "classic") != preprocess_method:
            return None
        if input_path.suffix.lower() not in convert.IMAGE_EXTENSIONS:
            recorded_mode = report.get("document_mode", "mixed")
            if recorded_mode != document_mode:
                return None
        recorded_signature = report.get("source_signature")
        if recorded_signature is not None:
            return output_path if recorded_signature == source_signature(input_path) else None

    # Backward-compatible check for older reports without a signature. A source
    # modified after the OCR output is treated as stale and must be processed.
    if output_path.stat().st_mtime_ns < input_path.stat().st_mtime_ns:
        return None
    return output_path


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u0640", "")
    if IGNORE_DIACRITICS:
        text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_abstention(text: str) -> bool:
    return bool(UNCLEAR_RE.search(text))


def similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, norm(left), norm(right), autojunk=False).ratio()


def preprocess_for_ocr(img: Image.Image, method: str = preprocess.DEFAULT_METHOD) -> preprocess.PreprocessResult:
    """Run local document cleanup without any orientation correction."""
    return preprocess.preprocess_document(img, apply_orientation=False, method=method)


def _ink_preview(img: Image.Image) -> np.ndarray:
    scale = min(1.0, 1000 / img.width, 2500 / img.height)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    gray = ImageOps.autocontrast(img.convert("L").resize(size))
    return (np.asarray(gray) < 170).astype(np.uint8)


def line_view(img: Image.Image) -> Image.Image:
    """Straighten sloping baselines for rechecks only, keeping the page OCR unchanged."""
    ink = _ink_preview(img)
    height, width = ink.shape
    if min(height, width) < 80:
        return img

    def strength(angle: float) -> float:
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
        rotated = cv2.warpAffine(ink, transform, (width, height), flags=cv2.INTER_NEAREST)
        counts = rotated.sum(axis=1, dtype=np.float32)
        smoothed = cv2.GaussianBlur(counts[:, None], (1, 0), 3)
        return float(np.sum(smoothed ** 2))

    baseline = strength(0)
    score, angle = max((strength(i / 2), i / 2) for i in range(-12, 13) if i)
    if score <= baseline * 1.10:
        return img
    return img.rotate(angle, Image.Resampling.BICUBIC, expand=True, fillcolor="white")


def segment_line_bands(img: Image.Image) -> list[tuple[int, int]]:
    """Separate overlapping ascenders and descenders at valleys in the ink profile."""
    ink = _ink_preview(img)
    height, width = ink.shape
    rows = ink.sum(axis=1, dtype=np.float32)
    floor = float(np.percentile(rows, 10))
    active = np.flatnonzero(rows > floor + max(2, width * 0.003))
    if not active.size:
        return []

    # Smooth at a fraction of typical character height so isolated dots don't
    # become extra lines. Keep weaker peaks for short first and last lines.
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    heights = heights[(stats[1:, cv2.CC_STAT_AREA] > 12) & (heights > 4) & (heights < height / 2)]
    sigma = float(np.clip(np.percentile(heights, 70) * 0.38, 2, 16)) if heights.size else 3.0
    profile = cv2.GaussianBlur(np.maximum(rows - floor, 0)[:, None], (1, 0), sigma,
                               borderType=cv2.BORDER_CONSTANT).ravel()
    padded = np.pad(profile, 1)
    maxima = np.flatnonzero((profile > padded[:-2]) & (profile >= padded[2:]) &
                            (profile > max(1.5, profile.max() * 0.07)))
    peaks = []
    for y in maxima:
        # Reject shallow dips between the upper and lower parts of one line.
        if peaks:
            last = peaks[-1]
            valley = profile[last:y].min()
            if y - last < 3 * sigma or valley > 0.70 * min(profile[last], profile[y]):
                if profile[y] > profile[last]:
                    peaks[-1] = y
                continue
        peaks.append(y)

    cuts = [0]
    for left, right in zip(peaks, peaks[1:]):
        cuts.append(int(left + np.argmin(profile[left:right])))
    cuts.append(height)
    bands = []
    for top, bottom in zip(cuts, cuts[1:]):
        occupied = active[(active >= top) & (active < bottom)]
        if occupied.size >= 2:
            bands.append((round(int(occupied[0]) * img.height / height),
                          round((int(occupied[-1]) + 1) * img.height / height)))
    return bands


def crop_visual_line(
    img: Image.Image,
    bands: list[tuple[int, int]],
    ordinal: int,
    total_blocks: int,
) -> Image.Image:
    if total_blocks <= 1 or len(bands) != total_blocks or not 0 <= ordinal < total_blocks:
        return img
    top, bottom = bands[ordinal]
    padding = max(4, round((bottom - top) * 0.20))
    return img.crop((0, max(0, top - padding), img.width, min(img.height, bottom + padding)))


def align(a: list[str], b: list[str]) -> list[dict]:
    """Globally align OCR lines and label fuzzy agreement or abstention."""
    rows, columns = len(a) + 1, len(b) + 1
    costs = [[0.0] * columns for _ in range(rows)]
    moves = [[""] * columns for _ in range(rows)]
    for i in range(1, rows):
        costs[i][0], moves[i][0] = i * ALIGNMENT_GAP_COST, "a"
    for j in range(1, columns):
        costs[0][j], moves[0][j] = j * ALIGNMENT_GAP_COST, "b"
    for i in range(1, rows):
        for j in range(1, columns):
            options = {
                "pair": costs[i - 1][j - 1] + 1.0 - similarity(a[i - 1], b[j - 1]),
                "a": costs[i - 1][j] + ALIGNMENT_GAP_COST,
                "b": costs[i][j - 1] + ALIGNMENT_GAP_COST,
            }
            move = min(options, key=options.get)
            costs[i][j], moves[i][j] = options[move], move

    aligned = []
    i, j = len(a), len(b)
    while i or j:
        move = moves[i][j]
        if move == "pair":
            left, right = a[i - 1], b[j - 1]
            score = similarity(left, right)
            left_abstains, right_abstains = contains_abstention(left), contains_abstention(right)
            if left_abstains != right_abstains:
                status = "abstention"
            elif not left_abstains and score >= FUZZY_AGREEMENT:
                status = "agree"
            else:
                status = "dispute"
            aligned.append({
                "status": status, "a": left, "b": right,
                "similarity": round(score, 4), "a_index": i - 1, "b_index": j - 1,
            })
            i -= 1
            j -= 1
        elif move == "a":
            aligned.append({
                "status": "single_source", "a": a[i - 1], "b": "", "similarity": 0.0,
                "a_index": i - 1, "b_index": None,
            })
            i -= 1
        else:
            aligned.append({
                "status": "single_source", "a": "", "b": b[j - 1], "similarity": 0.0,
                "a_index": None, "b_index": j - 1,
            })
            j -= 1
    aligned.reverse()
    return aligned


def _supported_line(result: dict, a: str, b: str) -> bool:
    """Reject multi-line replies, unrelated crops and losses of agreed digits."""
    text = result["text"].strip()
    if not result["supported"] or not text or len(text.splitlines()) != 1:
        return False
    if contains_abstention(text) and not (contains_abstention(a) and contains_abstention(b)):
        return False
    digits = re.findall(r"\d+", a)
    if digits == re.findall(r"\d+", b) and digits != re.findall(r"\d+", text):
        return False
    return max(similarity(text, a), similarity(text, b)) >= 0.55


def resolve_lines(
    img: Image.Image, bands: list[tuple[int, int]], blocks: list[dict], *, local_only: bool = False,
) -> list[dict]:
    """Emit one transcription per block. Preserve rejected alternatives in the report."""
    final = []
    # When A merged lines, B may be the only reading with one line per band.
    # Use that layout for fallbacks to avoid repeating the adjacent B-only text.
    b_matches_layout = len(bands) == len(blocks) and all(row["b"] for row in blocks)
    for ordinal, block in enumerate(blocks):
        a, b, status = block["a"], block["b"], block["status"]
        base = {"similarity": block["similarity"]}
        if local_only:
            flag = "local_agreed" if status == "agree" else "local_unverified"
            final.append({"text": b or a, "flag": flag, **base})
            continue
        if status == "single_source":
            final.append({"text": a or b, "flag": "single_source_a" if a else "single_source_b", **base})
            continue

        # A blank or fragmentary B cannot displace a fuller primary reading.
        prefer_b = contains_abstention(a) and not contains_abstention(b) and (
            block["similarity"] >= 0.55 or not UNCLEAR_RE.sub("", a).strip()
        )
        if b_matches_layout and not contains_abstention(b):
            neighbors = blocks[max(0, ordinal - 1):ordinal + 2]
            if len(a) > len(b) * 1.5 and any(not row["a"] for row in neighbors):
                prefer_b = True
        fallback = b if prefer_b else a
        digit_conflict = re.findall(r"\d+", a) != re.findall(r"\d+", b)
        if status == "agree" and not digit_conflict and random.random() >= AUDIT_RATE:
            final.append({"text": a, "flag": "agreed", **base})
            continue
        if status == "abstention" and not digit_conflict and (prefer_b or not contains_abstention(a)):
            final.append({"text": fallback, "flag": "single_source_b" if prefer_b else "single_source_a", **base})
            continue

        # No proportional mapping: one missed line can shift every subsequent crop.
        if len(bands) != len(blocks) and len(blocks) > 1:
            result = {"error": "line count mismatch", "supported": False, "text": ""}
        else:
            crop = crop_visual_line(img, bands, ordinal, len(blocks))
            result = paid_ocr.recheck(crop, block)
        if _supported_line(result, a, b):
            flag = "corrected_by_audit" if status == "agree" and not digit_conflict else "corrected"
            final.append({"text": result["text"].strip(), "flag": flag, **base})
        else:
            final.append({"text": fallback, "flag": "unresolved", "candidates": [a, b],
                          "error": result.get("error", "unverified recheck"), **base})
    return final


def process(
    path: str,
    *,
    preprocess_method: str = preprocess.DEFAULT_METHOD,
    log_dir: Path | None = None,
    output_path: Path | None = None,
    artifact_name: str | None = None,
) -> Path:
    image_path = Path(path)
    raw_img = Image.open(image_path).convert("RGB")
    artifact_name = sanitize_artifact_name(artifact_name or image_path.stem)

    if log_dir is None:
        log_dir, default_output_dir = artifact_directories(image_path)
    else:
        log_dir = Path(log_dir).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        default_output_dir = (OUTPUT_DIR / artifact_name).resolve()
        default_output_dir.mkdir(parents=True, exist_ok=True)

    if output_path is None:
        default_output_dir.mkdir(parents=True, exist_ok=True)
        output_path = default_output_dir / "final.txt"
    else:
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

    prepared = preprocess_for_ocr(raw_img, preprocess_method)
    img = prepared.image

    # Đảm bảo đường dẫn tuyệt đối, chuẩn chuỗi string tránh lỗi Errno 22
    preprocessed_path = (log_dir / f"{artifact_name}_preprocessed.png").resolve()
    img.save(str(preprocessed_path), format="PNG")

    paragraph_boxes, layout_quality = preprocess.detect_arabic_paragraphs(prepared)

    for free_suffix in (
        "_diacritized.txt",
        "_modelA_diacritized.txt",
        "_modelB_diacritized.txt",
        "_resolved.txt",
    ):
        (log_dir / f"{artifact_name}{free_suffix}").unlink(missing_ok=True)
    classification = {"type": "unknown", "confidence": None}
    remote_error = None
    crnn = None
    nuqta = None
    try:
        classification = paid_ocr.classify_document(img)
        primary_model = paid_ocr.select_primary_model(classification["type"])
        print(
            f"{path}: {classification['type']} "
            f"(confidence {classification['confidence']:.0%}); primary={primary_model}"
        )
        if classification["type"] == "printed":
            a, crop_route = paid_ocr.printed_ocr_with_optional_crops(
                img, prepared, paragraph_boxes, layout_quality
            )
        else:
            a = paid_ocr.ocr(primary_model, img)
            crop_route = {
                "attempted": False,
                "selected": "full",
                "reason": f"crop OCR disabled for {classification['type']} page",
            }
    except paid_ocr.RemoteOCRUnavailable as exc:
        if paid_ocr.ACTIVE_MODEL_PROFILE != "free":
            raise
        remote_error = str(exc)
        print(f"Remote OCR unavailable. Using CRNN-CTC as model A: {exc}", flush=True)
        crnn = free_ocr.recognize_crnn(img)
        a = crnn.lines
        primary_model = crnn.engine
        if crnn.error:
            print(f"CRNN fallback unavailable: {crnn.error}", flush=True)
        crop_route = {"attempted": False, "selected": "local_only", "reason": remote_error}
    secondary_model = paid_ocr.MODEL_SECONDARY
    if paid_ocr.ACTIVE_MODEL_PROFILE == "free":
        nuqta = free_ocr.recognize_finetuned_nuqta(img)
        if not nuqta.lines:
            if not a:
                raise RuntimeError(f"Both OCR candidates are unavailable; Nuqta: {nuqta.error}")
            print(f"Nuqta unavailable; keeping the single available OCR candidate: {nuqta.error}", flush=True)
        b = nuqta.lines
        secondary_model = nuqta.engine
    else:
        b = paid_ocr.ocr(secondary_model, img, prompt=paid_ocr.SECONDARY_OCR_PROMPT)
    (log_dir / f"{artifact_name}_modelA.txt").write_text("\n".join(a), encoding="utf-8")
    (log_dir / f"{artifact_name}_modelB.txt").write_text("\n".join(b), encoding="utf-8")

    view = line_view(img)
    bands = segment_line_bands(view)
    blocks = align(a, b)
    final = resolve_lines(view, bands, blocks, local_only=bool(remote_error))

    output_path.write_text("\n".join(item["text"] for item in final), encoding="utf-8")
    output = {
        "input": report_path(image_path),
        "source_signature": source_signature(image_path),
        "infer_unclear": paid_ocr.INFER_UNCLEAR,
        "model_profile": paid_ocr.ACTIVE_MODEL_PROFILE,
        "document_type": classification["type"],
        "classification_confidence": classification["confidence"],
        "remote_ocr_error": remote_error,
        "local_fallback": crnn.as_dict() if crnn is not None else None,
        "local_nuqta": nuqta.as_dict() if nuqta is not None else None,
        "models": {
            "primary": primary_model,
            "secondary": secondary_model,
            "recheck": paid_ocr.MODEL_RECHECK,
        },
        "preprocessing": prepared.metadata,
        "preprocessed_image": report_path(preprocessed_path),
        "paragraph_detection": {
            "quality": layout_quality.as_dict(),
            "boxes": [box.as_dict() for box in paragraph_boxes],
        },
        "crop_route": crop_route,
        "detected_line_bands": len(bands),
        "line_view_size": view.size,
        "line_bands": bands,
        "lines": final,
    }
    (log_dir / f"{artifact_name}.final.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    unresolved_count = sum(item["flag"] == "unresolved" for item in final)
    print(f"{path}: {len(final)} lines, {unresolved_count} unresolved")
    return output_path


def evolve(
    path: str,
    candidate_path: Path,
    *,
    log_dir: Path | None = None,
    artifact_name: str | None = None,
) -> Path:
    """Run prompt-diverse retries and make the adjudicated text authoritative."""
    # When this file is executed as __main__, let mark.py reuse this exact module
    # instance instead of importing a second copy with separate usage counters.
    sys.modules.setdefault("main", sys.modules[__name__])
    import mark

    mark.configure_models(
        paid_ocr.MODEL_MARK_BLIND,
        paid_ocr.MODEL_MARK_FORENSIC,
        paid_ocr.MODEL_MARK_JUDGE,
    )

    image_path = Path(path)
    artifact_name = sanitize_artifact_name(artifact_name or image_path.stem)
    if log_dir is None:
        log_dir, _ = artifact_directories(image_path)
    else:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_path = log_dir / f"{artifact_name}_preprocessed.png"
    evaluation_image = preprocessed_path if preprocessed_path.exists() else image_path
    if paid_ocr.ACTIVE_MODEL_PROFILE == "free":
        for suffix in ("_retry.txt", "_draft.txt", ".mark.json"):
            (log_dir / f"{artifact_name}{suffix}").unlink(missing_ok=True)
        baseline_report = log_dir / f"{artifact_name}.final.json"
        if json.loads(baseline_report.read_text(encoding="utf-8")).get("remote_ocr_error"):
            print("Skipping remote evaluation; keeping local OCR fallback output.")
            return candidate_path
    try:
        report = mark.run(evaluation_image, candidate_path)
    except paid_ocr.RemoteOCRUnavailable as exc:
        if paid_ocr.ACTIVE_MODEL_PROFILE != "free":
            raise
        print(f"Remote evaluation unavailable; keeping baseline: {exc}")
        return candidate_path
    report["original_image"] = report_path(image_path)
    report["evaluation_image"] = report_path(evaluation_image)

    # Preserve both variants and let the evaluator select the authoritative one.
    # If evaluation fails, these writes never run, so the baseline stays usable.
    draft_path = log_dir / f"{artifact_name}_draft.txt"
    draft_path.write_text(candidate_path.read_text(encoding="utf-8"), encoding="utf-8")
    retry_path = log_dir / f"{artifact_name}_retry.txt"
    retry_text = "\n".join(report["final_lines"])
    retry_path.write_text(retry_text, encoding="utf-8")

    score_better_or_equal = report["final_score_10"] >= report["current_score_10"]
    wer_better_or_equal = report["final_estimated_wer"] <= report["current_estimated_wer"]
    strictly_better = (
        report["final_score_10"] > report["current_score_10"]
        or report["final_estimated_wer"] < report["current_estimated_wer"]
    )
    accepted = score_better_or_equal and wer_better_or_equal and strictly_better
    report["selection"] = {
        "accepted_retry": accepted,
        "authoritative_output": report_path(candidate_path),
        "rule": "score must not decrease, estimated WER must not increase, and one must improve",
    }
    if accepted:
        candidate_path.write_text(retry_text, encoding="utf-8")

    mark_report_path = log_dir / f"{artifact_name}.mark.json"
    mark_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"{path}: evolved {report['current_score_10']:.1f}/10 -> "
        f"{report['final_score_10']:.1f}/10; estimated WER "
        f"{report['current_estimated_wer']:.1%} -> {report['final_estimated_wer']:.1%}"
    )
    decision = "accepted retry" if accepted else "kept baseline"
    print(
        f"Selection: {decision}; final: {candidate_path}; draft: {draft_path}; "
        f"retry: {retry_path}; report: {mark_report_path}"
    )
    return candidate_path


def _ocr_annotation(source: str, document_mode: str) -> str:
    if document_mode == "full-ocr":
        return f"[[OCR_PAGE | {source}]]"
    if re.fullmatch(r"page \d+", source):
        return f"[[OCR_PAGE_SCAN | {source}]]"
    return f"[[OCR_IMAGE | {source}]]"


def process_document(
    path: str,
    use_evolution: bool = True,
    document_mode: str = "mixed",
    preprocess_method: str = preprocess.DEFAULT_METHOD,
) -> Path:
    """Process documents in mixed extraction mode or full-page OCR mode."""
    if document_mode not in DOCUMENT_MODES:
        raise ValueError(f"document_mode must be one of {sorted(DOCUMENT_MODES)}")
    input_path = Path(path)
    artifact_name = sanitize_artifact_name(input_path.stem)
    document_log_dir, output_dir = artifact_directories(input_path)
    log_dir = document_log_dir / document_mode
    log_dir.mkdir(parents=True, exist_ok=True)
    parts = (
        convert.render_document_pages(input_path)
        if document_mode == "full-ocr"
        else convert.load_document(input_path)
    )
    if not parts:
        raise ValueError(f"No readable text or OCR-worthy images found in {input_path}")

    final_lines = []
    draft_lines = []
    part_reports = []
    for ordinal, part in enumerate(parts, start=1):
        summary = part.summary()
        if part.kind == "text":
            lines = [line.strip() for line in str(part.content).splitlines() if line.strip()]
            final_lines.extend(lines)
            draft_lines.extend(lines)
            summary.update({"method": "direct_text_extraction", "output_lines": len(lines)})
            part_reports.append(summary)
            print(f"{path}: {part.source}: extracted {len(lines)} typed lines directly")
            continue

        part_name = f"part_{ordinal:04d}"
        part_log_dir = log_dir / "parts" / part_name
        part_log_dir.mkdir(parents=True, exist_ok=True)
        source_image = part_log_dir / f"{part_name}_source.png"
        part.content.save(source_image, format="PNG")
        candidate_path = process(
            str(source_image),
            preprocess_method=preprocess_method,
            log_dir=part_log_dir,
            output_path=part_log_dir / f"{part_name}_ocr.txt",
            artifact_name=part_name,
        )
        baseline_lines = [
            line.strip()
            for line in candidate_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        annotation = _ocr_annotation(part.source, document_mode)
        draft_lines.append(annotation)
        draft_lines.extend(baseline_lines)
        if use_evolution:
            evolve(
                str(source_image),
                candidate_path,
                log_dir=part_log_dir,
                artifact_name=part_name,
            )
        selected_lines = [
            line.strip()
            for line in candidate_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        final_lines.append(annotation)
        final_lines.extend(selected_lines)
        summary.update({
            "method": "ocr_with_evolution" if use_evolution and (part_log_dir / f"{part_name}.mark.json").exists() else "ocr_baseline",
            "draft_lines": len(baseline_lines),
            "output_lines": len(selected_lines),
            "output_annotation": annotation,
            "log_directory": report_path(part_log_dir),
        })
        mark_report = part_log_dir / f"{part_name}.mark.json"
        if mark_report.exists():
            evaluation = json.loads(mark_report.read_text(encoding="utf-8"))
            summary["evaluation"] = {
                "current_score_10": evaluation.get("current_score_10"),
                "final_score_10": evaluation.get("final_score_10"),
                "current_estimated_wer": evaluation.get("current_estimated_wer"),
                "final_estimated_wer": evaluation.get("final_estimated_wer"),
                "accepted_retry": evaluation.get("selection", {}).get("accepted_retry"),
            }
        part_reports.append(summary)

    output_path = output_dir / "final.txt"
    output_path.write_text("\n".join(final_lines), encoding="utf-8")
    if use_evolution and any(part.kind == "image" for part in parts):
        (log_dir / f"{artifact_name}_draft.txt").write_text(
            "\n".join(draft_lines), encoding="utf-8"
        )
    report = {
        "input": report_path(input_path),
        "input_type": input_path.suffix.lower(),
        "preprocessing": {"method": preprocess_method},
        "source_signature": source_signature(input_path),
        "infer_unclear": paid_ocr.INFER_UNCLEAR,
        "model_profile": paid_ocr.ACTIVE_MODEL_PROFILE,
        "document_mode": document_mode,
        "parts": part_reports,
        "typed_parts": sum(part.kind == "text" for part in parts),
        "image_parts": sum(part.kind == "image" for part in parts),
        "output_lines": len(final_lines),
        "output": report_path(output_path),
    }
    (log_dir / f"{artifact_name}.final.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"{path}: complete; {report['typed_parts']} typed parts, "
        f"{report['image_parts']} OCR parts -> {output_path}"
    )
    return output_path


def process_input(
    path: str,
    use_evolution: bool = True,
    document_mode: str = "mixed",
    preprocess_method: str = preprocess.DEFAULT_METHOD,
) -> Path:
    """Dispatch a regular image or a supported document through the pipeline."""
    input_path = resolve_input_path(path)
    extension = input_path.suffix.lower()
    if extension not in convert.SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(convert.SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported input type {extension!r}. Supported: {supported}")
    if extension in convert.IMAGE_EXTENSIONS:
        candidate = process(str(input_path), preprocess_method=preprocess_method)
        return evolve(str(input_path), candidate) if use_evolution else candidate
    return process_document(
        str(input_path),
        use_evolution=use_evolution,
        document_mode=document_mode,
        preprocess_method=preprocess_method,
    )


def translate_output(
    input_path: str | Path,
    final_text_path: str | Path,
    target_language: str,
    translation_mode: str = "verified",
    translation_profile: str = "free",
) -> Path:
    """Translate a completed OCR result into one managed output artifact."""
    import translate

    translate.configure_model_profile(translation_profile)

    resolved_input = resolve_input_path(input_path)
    log_dir, output_dir = artifact_directories(resolved_input)
    target_name, target_code = translate.normalize_target(target_language)
    translation_log = (
        log_dir
        / "translation"
        / target_code
        / translation_mode
        / translation_profile
    )
    translation_output = output_dir / "translations" / f"{target_code}.txt"
    result = translate.translate_file(
        final_text_path,
        target_code,
        mode=translation_mode,
        output_path=translation_output,
        log_dir=translation_log,
    )
    print(
        f"{resolved_input}: translated to {target_name} ({translation_mode}) -> {result}"
    )
    return result


def preprocess_only(path: str, method: str = preprocess.DEFAULT_METHOD) -> Path:
    """Write an OCR-ready image and metadata without making any API calls."""
    input_path = resolve_input_path(path)
    if input_path.suffix.lower() not in convert.IMAGE_EXTENSIONS:
        raise ValueError("--preprocess-only currently accepts image files only")
    with Image.open(input_path) as opened:
        result = preprocess_for_ocr(opened.convert("RGB"), method)
    boxes, quality = preprocess.detect_arabic_paragraphs(result)
    artifact_name = sanitize_artifact_name(input_path.stem)
    log_dir, _ = artifact_directories(input_path)
    output_path = log_dir / f"{artifact_name}_preprocessed.png"
    preprocess_report_path = log_dir / f"{artifact_name}.preprocess.json"
    result.image.save(output_path, format="PNG", optimize=True)
    preprocess_report_path.write_text(
        json.dumps(
            {
                "input": report_path(input_path),
                "output": report_path(output_path),
                "infer_unclear": paid_ocr.INFER_UNCLEAR,
                "model_profile": paid_ocr.ACTIVE_MODEL_PROFILE,
                "preprocessing": result.metadata,
                "paragraph_detection": {
                    "quality": quality.as_dict(),
                    "boxes": [box.as_dict() for box in boxes],
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Preprocessed image: {output_path}")
    print(f"Preprocess report: {preprocess_report_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Adaptive Arabic OCR for images, PDF, Word, PowerPoint, spreadsheets, and text files."
    )
    parser.add_argument("inputs", nargs="+", help="one or more image or document paths")
    parser.add_argument(
        "--no-evolve",
        action="store_true",
        help="skip the two retry prompts and profile-selected visual adjudication",
    )
    parser.add_argument(
        "--preprocess-method",
        choices=preprocess.OCR_METHODS,
        help=f"image enhancement for OCR (default: {preprocess.DEFAULT_METHOD})",
    )
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="write enhanced image and preprocessing report, then stop before OCR/API calls",
    )
    parser.add_argument(
        "--document-mode",
        choices=sorted(DOCUMENT_MODES),
        default="mixed",
        help=(
            "mixed: extract typed text directly and OCR only images/scans; "
            "full-ocr: render and OCR every page"
        ),
    )
    parser.add_argument(
        "--translate",
        action="append",
        metavar="LANG",
        help="translate final OCR text; repeat for multiple targets, e.g. --translate en --translate vi",
    )
    parser.add_argument(
        "--translation-mode",
        choices=["verified", "fast"],
        default="verified",
        help=(
            "verified: local direct/pivot + free multilingual + profile-selected judge; "
            "fast: local direct/pivot only for configured targets "
            "(zero OpenRouter API calls)"
        ),
    )
    parser.add_argument(
        "--translation-profile",
        choices=["free", "lite", "high", "max"],
        default="free",
        help=(
            "model profile used only for verified translation judging "
            "(default: free; independent of the OCR profile)"
        ),
    )
    parser.add_argument(
        "--force-ocr",
        action="store_true",
        help="ignore an existing output/<name>/final.txt and run OCR again before translation",
    )
    profile_group = parser.add_mutually_exclusive_group()
    for profile in ("free", "lite", "high", "max"):
        profile_group.add_argument(
            f"--{profile}",
            dest="model_profile",
            action="store_const",
            const=profile,
            help=f"use the {profile} model profile (default: lite)",
        )
    parser.set_defaults(model_profile="lite")
    args = parser.parse_args()
    paid_ocr.configure_model_profile(args.model_profile)
    print(f"Model profile: {paid_ocr.ACTIVE_MODEL_PROFILE}")
    if args.preprocess_only and args.translate:
        parser.error("--translate cannot be combined with --preprocess-only")
    for input_path in args.inputs:
        method = args.preprocess_method or preprocess.DEFAULT_METHOD
        if args.preprocess_only:
            preprocess_only(input_path, method)
        else:
            final_text_path = None
            if args.translate and not args.force_ocr:
                final_text_path = find_cached_ocr_output(
                    input_path,
                    document_mode=args.document_mode,
                    preprocess_method=args.preprocess_method,
                )
                if final_text_path is not None:
                    print(f"{input_path}: using existing OCR output -> {final_text_path}")
            if final_text_path is None:
                final_text_path = process_input(
                    input_path,
                    use_evolution=not args.no_evolve,
                    document_mode=args.document_mode,
                    preprocess_method=method,
                )
            for target_language in args.translate or []:
                translate_output(
                    input_path,
                    final_text_path,
                    target_language,
                    translation_mode=args.translation_mode,
                    translation_profile=args.translation_profile,
                )
    translation_module = sys.modules.get("translate")
    translation_usage = (
        getattr(translation_module, "MODEL_USAGE", {})
        if translation_module is not None
        else {}
    )
    cost_report = calculate_cost.build_cost_report(
        {
            "ocr": paid_ocr.MODEL_USAGE,
            "translation": translation_usage,
        },
        command=sys.argv,
    )
    calculate_cost.print_cost_report(cost_report)
