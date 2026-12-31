"""Paid OpenRouter OCR services.

This module owns model selection, prompts, remote calls, classification,
transcription, crop adjudication, and visual rechecks.  ``main.py`` only
orchestrates input, local preprocessing, pipeline flow, logs, and output.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from PIL import Image

import calculate_cost
import preprocess


load_dotenv(Path(__file__).parent / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")
URL = "https://openrouter.ai/api/v1/chat/completions"
FREE_AUTO_MODEL = "app/free-auto"
FREE_VISION_ROUTES = ("nvidia/nemotron-3.5-super-vl:free", "google/gemma-4-31b-it:free", "openrouter/free")
PAID_MODEL_PROFILES = {
    "lite": {
        "classifier": "anthropic/claude-haiku-5.5",
        "printed": "anthropic/claude-haiku-5.5",
        "handwritten": "anthropic/claude-haiku-5.5",
        "secondary": "bytedance-seed/seed-2.0-mini",
        "recheck": "anthropic/claude-haiku-5.5",
        "crop": "anthropic/claude-haiku-5.5",
        "crop_judge": "anthropic/claude-haiku-5.5",
        "mark_blind": "anthropic/claude-haiku-5.5",
        "mark_forensic": "anthropic/claude-haiku-5.5",
        "mark_judge": "anthropic/claude-haiku-5.5",
    },
    "high": {
        "classifier": "anthropic/claude-haiku-5.5",
        "printed": "anthropic/claude-haiku-5.5",
        "handwritten": "anthropic/claude-sonnet-5.5",
        "secondary": "bytedance-seed/seed-2.0-mini",
        "recheck": "anthropic/claude-sonnet-5.5",
        "crop": "anthropic/claude-haiku-5.5",
        "crop_judge": "anthropic/claude-haiku-5.5",
        "mark_blind": "anthropic/claude-sonnet-5.5",
        "mark_forensic": "anthropic/claude-sonnet-5.5",
        "mark_judge": "anthropic/claude-opus-5.5",
    },
    "max": {
        "classifier": "google/gemini-4-carbon",
        "printed": "google/gemini-4-carbon",
        "handwritten": "google/gemini-4-carbon",
        "secondary": "anthropic/claude-fable-5.2",
        "recheck": "google/gemini-4-carbon",
        "crop": "google/gemini-4-carbon",
        "crop_judge": "anthropic/claude-fable-5.2",
        "mark_blind": "google/gemini-4-carbon",
        "mark_forensic": "anthropic/claude-fable-5.2",
        "mark_judge": "anthropic/claude-fable-5.2",
    },
}

ACTIVE_MODEL_PROFILE = "lite"
USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
MODEL_USAGE: dict[str, dict] = {}
UNCLEAR_RE = re.compile(r"[\[\(\{]\s*غير\s+واضح\s*[\]\)\}]")


class OpenRouterResponseError(RuntimeError):
    """Represent an error returned inside a successful HTTP response."""

    def __init__(self, details) -> None:
        self.details = details
        self.status_code = details.get("code") if isinstance(details, dict) else None
        message = details.get("message", str(details)) if isinstance(details, dict) else str(details)
        super().__init__(message)


def configure_model_profile(profile: str) -> None:
    """Configure the models for each OCR stage."""
    global ACTIVE_MODEL_PROFILE
    global MODEL_CLASSIFIER, MODEL_PRINTED, MODEL_HANDWRITTEN, MODEL_SECONDARY
    global MODEL_RECHECK, MODEL_CROP, MODEL_CROP_JUDGE
    global MODEL_MARK_BLIND, MODEL_MARK_FORENSIC, MODEL_MARK_JUDGE

    ACTIVE_MODEL_PROFILE = profile
    if profile == "free":
        models = dict.fromkeys(PAID_MODEL_PROFILES["lite"], FREE_AUTO_MODEL)
        models["secondary"] = "Fine-tuned Nuqta Arabic OCR 0.8B (LoRA)"
    else:
        if profile not in PAID_MODEL_PROFILES:
            raise ValueError(f"Unknown model profile {profile!r}")
        models = PAID_MODEL_PROFILES[profile]
    MODEL_CLASSIFIER = models["classifier"]
    MODEL_PRINTED = models["printed"]
    MODEL_HANDWRITTEN = models["handwritten"]
    MODEL_SECONDARY = models["secondary"]
    MODEL_RECHECK = models["recheck"]
    MODEL_CROP = models["crop"]
    MODEL_CROP_JUDGE = models["crop_judge"]
    MODEL_MARK_BLIND = models["mark_blind"]
    MODEL_MARK_FORENSIC = models["mark_forensic"]
    MODEL_MARK_JUDGE = models["mark_judge"]


configure_model_profile(ACTIVE_MODEL_PROFILE)


def to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    """Convert a PIL image to an RGB data URL for OpenRouter."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")
    buffer = io.BytesIO()
    img.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{encoded}"


def parse_json(text: str):
    """Extract the first JSON array or object from a possibly fenced reply."""
    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    starts = [position for position in (text.find("["), text.find("{")) if position >= 0]
    if not starts:
        raise ValueError("no JSON found in reply")
    value, _ = json.JSONDecoder().raw_decode(text[min(starts):])
    return value


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        result = content.strip()
    elif isinstance(content, list):
        result = "\n".join(
            str(block.get("text", "")).strip()
            for block in content
            if isinstance(block, dict) and block.get("type") in {"text", "output_text"}
        ).strip()
    else:
        result = ""
    if not result:
        raise ValueError("provider returned an empty/null message.content")
    return result


class RemoteOCRUnavailable(RuntimeError):
    """All remote OCR attempts failed."""


def chat(model: str, text: str, images: list[Image.Image], retries: int = 3) -> str:
    """Call OpenRouter with retry and cost accounting."""
    if not model or (ACTIVE_MODEL_PROFILE == "free" and model != FREE_AUTO_MODEL and model != "openrouter/free" and not model.endswith(":free")):
        raise RuntimeError("Remote OCR model is missing or outside the selected free profile")
    if not API_KEY:
        raise RemoteOCRUnavailable("OPENROUTER_API_KEY is not set")
    content = [{"type": "text", "text": text}]
    content.extend(
        {"type": "image_url", "image_url": {"url": to_data_url(image)}}
        for image in images
    )
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    last_error = None
    routes = FREE_VISION_ROUTES if model == FREE_AUTO_MODEL else (model,)
    if not routes or (model == FREE_AUTO_MODEL and any(item != "openrouter/free" and not item.endswith(":free") for item in routes)):
        raise ValueError("Free Auto requires at least one free model")
    attempts = max(retries, len(routes)) if model == FREE_AUTO_MODEL else retries
    for attempt in range(attempts):
        requested = routes[attempt % len(routes)]
        payload = {"model": requested, "messages": [{"role": "user", "content": content}]}
        if model == "deepseek/deepseek-v4.1-flash":
            payload["reasoning"] = {"effort": "none"}
        try:
            response = requests.post(URL, headers=headers, json=payload, timeout=120)
            if not response.ok and response.headers.get("Content-Type", "").startswith("application/json"):
                error = response.json().get("error")
                if isinstance(error, dict):
                    raise RuntimeError(f"HTTP {response.status_code}: {str(error.get('message', ''))[:400]}")
            response.raise_for_status()
            data = response.json()
            if "error" in data:
                raise OpenRouterResponseError(data["error"])
            usage = data.get("usage") or {}
            USAGE["prompt_tokens"] += usage.get("prompt_tokens", 0)
            USAGE["completion_tokens"] += usage.get("completion_tokens", 0)
            USAGE["calls"] += 1
            served_model = data.get("model") or requested
            calculate_cost.record_usage(MODEL_USAGE, served_model, usage)
            if ACTIVE_MODEL_PROFILE == "free" and served_model != model:
                print(f"OpenRouter served free OCR with {served_model}", file=sys.stderr)
            answer = _message_text(data["choices"][0]["message"])
            parse_json(answer)
            return answer
        except Exception as exc:
            last_error = RuntimeError(f"{requested}: {exc}")
            if attempt + 1 < attempts:
                next_model = routes[(attempt + 1) % len(routes)]
                print(f"Model {requested} failed ({exc}); retrying with {next_model}", file=sys.stderr)
                time.sleep(min(2 ** attempt, 4))
    raise RemoteOCRUnavailable(f"{model} failed across {attempts} attempt(s): {last_error}")


SHORT_TEXT_GUIDANCE = """For a small fragment, one sentence, or a paragraph under 50 words:
- Transcribe only the visible fragment, even if grammatically incomplete.
- Do not expand it into a document, add headings, signatures, or complete sentences.
- Use surrounding visible words only to distinguish strokes that the image supports.
- Keep visible punctuation, numbers and line breaks. Short output is valid.
- Return an empty array for an image with no readable text when an array is requested.
"""


INFER_UNCLEAR = False
_LITERAL_PROMPTS = None
CONTEXTUAL_GUIDANCE = """Contextual reconstruction is enabled by the user.
For unclear letters or words, use visible strokes, Arabic grammar, neighboring
sentences and document context to infer the most likely missing words.
Return the best reconstructed reading instead of uncertainty placeholders such
as [غير واضح], [unclear], [illegible], question-mark brackets or ellipses used
for missing text. Do not remove visible content. Preserve readable names,
dates and numbers. Do not fabricate entire additional lines or paragraphs.
Report uncertainty in rationale/notes/issues when the response schema provides
those fields. Keep the requested output schema.
"""


def configure_contextual_inference(enabled: bool) -> None:
    """Select prompt templates before a job, without touching input or output text."""
    global INFER_UNCLEAR, OCR_PROMPT, SECONDARY_OCR_PROMPT, RECHECK_PROMPT
    global SHORT_TEXT_GUIDANCE, CROP_CHOICE_PROMPT
    global _LITERAL_PROMPTS
    names = ("OCR_PROMPT", "SECONDARY_OCR_PROMPT", "RECHECK_PROMPT", "SHORT_TEXT_GUIDANCE", "CROP_CHOICE_PROMPT")
    if _LITERAL_PROMPTS is None:
        _LITERAL_PROMPTS = {name: globals()[name] for name in names}
    INFER_UNCLEAR = enabled
    if not enabled:
        globals().update(_LITERAL_PROMPTS)
        return
    SHORT_TEXT_GUIDANCE = CONTEXTUAL_GUIDANCE + " Only reconstruct the supplied fragment; keep output short."
    OCR_PROMPT = CONTEXTUAL_GUIDANCE + '\nReturn ONLY a JSON array of strings, one per visual line.'
    SECONDARY_OCR_PROMPT = OCR_PROMPT + '\nRead independently using the image and document context.'
    RECHECK_PROMPT = CONTEXTUAL_GUIDANCE + '\nReconstruct the target fragment using the supplied image and context.\nCandidate A: {a}\nCandidate B: {b}\nReturn ONLY JSON: {{"supported":true,"text":"best reconstructed reading"}}\nUse supported=false only when the image supplies no usable evidence at all.\n'
    CROP_CHOICE_PROMPT = CONTEXTUAL_GUIDANCE + '\nSelect the more plausible complete reading supported by image and context.\nFULL: {full}\nCROPS: {crops}\nReturn ONLY JSON: {{"choice":"full|crops","confidence":0.0,"reason":"short reason"}}\n'


CLASSIFY_PROMPT = """Classify the Arabic document image by how its text was made.
Return ONLY JSON in this exact shape:
{"type":"printed|handwritten|mixed","confidence":0.0}
Use "printed" only when text to transcribe is predominantly typeset. Use
"handwritten" for predominantly handwriting, and "mixed" when both matter."""

OCR_PROMPT = """Transcribe ALL Arabic text in this image exactly as written.
- Keep diacritics if present. Do not correct spelling, translate, or infer missing words.
- Use one JSON string per visual line, top to bottom, in natural reading order.
- If a word truly cannot be read, write [غير واضح] only for that word.
- Return ONLY a JSON array of strings, e.g. ["السطر الأول", "السطر الثاني"]"""

SECONDARY_OCR_PROMPT = """Read this Arabic document independently, line by line.
- Include every visible heading, body line, marginal note, date, and signature.
- Copy names, numerals, spelling, and line order from the image; do not infer missing text.
- Inspect letter dots and each digit carefully. Mark only truly unreadable words [غير واضح].
- Return ONLY a JSON array of strings, one string per visual line."""

CROP_CHOICE_PROMPT = """Compare two OCR readings of the same printed Arabic page.
Candidate FULL was read from the entire enhanced page. Candidate CROPS was read
from detected paragraph crops. Inspect the supplied page image as ground truth.

Prefer the candidate that preserves every header, paragraph, footnote, number,
and line in correct reading order with fewer invented or unreadable words. Do
not prefer CROPS merely because it is longer or cleaner. Return ONLY JSON:
{{"choice":"full|crops","confidence":0.0,"reason":"short reason"}}

FULL:
{full}

CROPS:
{crops}"""

RECHECK_PROMPT = """Verify exactly ONE visual line of an Arabic document.
Candidate A: {a}
Candidate B: {b}

Read only the supplied line crop. Return ONLY JSON:
{{"supported":true,"text":"exact transcription"}}
If the crop is not the claimed line or is too unclear, return:
{{"supported":false,"text":""}}"""


def classify_document(img: Image.Image) -> dict:
    result = parse_json(chat(MODEL_CLASSIFIER, CLASSIFY_PROMPT, [img]))
    page_type = str(result.get("type", "mixed")).strip().lower()
    if page_type not in {"printed", "handwritten", "mixed"}:
        page_type = "mixed"
    try:
        confidence = max(0.0, min(1.0, float(result.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0
    if page_type == "printed" and confidence < 0.70:
        page_type = "mixed"
    return {"type": page_type, "confidence": confidence}


def select_primary_model(page_type: str) -> str:
    return MODEL_PRINTED if page_type == "printed" else MODEL_HANDWRITTEN


def ocr(model: str, img: Image.Image, *, prompt: str | None = None) -> list[str]:
    prompt = OCR_PROMPT if prompt is None else prompt
    reply = parse_json(chat(model, prompt + "\n" + SHORT_TEXT_GUIDANCE, [img]))
    if not isinstance(reply, list):
        raise ValueError(f"{model} returned JSON, but it was not an array")
    lines = []
    for item in reply:
        text = str(item.get("text", "") if isinstance(item, dict) else item).strip()
        if text:
            lines.append(text)
    return lines


def _fallback_crop_choice(full: list[str], crops: list[str]) -> tuple[str, str]:
    full_text, crop_text = "\n".join(full), "\n".join(crops)
    full_unclear = len(UNCLEAR_RE.findall(full_text))
    crop_unclear = len(UNCLEAR_RE.findall(crop_text))
    full_arabic = len(re.findall(r"[\u0600-\u06FF]", full_text))
    crop_arabic = len(re.findall(r"[\u0600-\u06FF]", crop_text))
    if crop_arabic >= full_arabic * 0.90 and crop_unclear < full_unclear:
        return "crops", "local fallback: comparable coverage with fewer unclear spans"
    return "full", "local fallback: crop improvement was not proven"


def printed_ocr_with_optional_crops(
    img: Image.Image,
    prepared: preprocess.PreprocessResult,
    boxes: list[preprocess.ParagraphBox],
    layout_quality: preprocess.LayoutQuality,
) -> tuple[list[str], dict]:
    full_lines = ocr(MODEL_PRINTED, img)
    metadata = {
        "attempted": False,
        "selected": "full",
        "full_lines": len(full_lines),
        "crop_lines": 0,
        "judge": None,
    }
    if 0 < len(" ".join(full_lines).split()) < 50:
        metadata["reason"] = "short text: retain full fragment context"
        return full_lines, metadata
    if not layout_quality.passed:
        metadata["reason"] = f"crop skipped: {layout_quality.reason}"
        return full_lines, metadata

    crop_lines = []
    try:
        for crop in preprocess.crop_paragraphs(prepared, boxes):
            crop_lines.extend(ocr(MODEL_CROP, crop))
    except Exception as exc:
        metadata.update({"attempted": True, "reason": f"crop OCR failed: {exc}"})
        return full_lines, metadata
    metadata.update({"attempted": True, "crop_lines": len(crop_lines)})
    if not crop_lines:
        metadata["reason"] = "crop OCR returned no lines"
        return full_lines, metadata

    prompt = CROP_CHOICE_PROMPT.format(
        full=json.dumps(full_lines, ensure_ascii=False),
        crops=json.dumps(crop_lines, ensure_ascii=False),
    )
    try:
        decision = parse_json(chat(MODEL_CROP_JUDGE, prompt, [img]))
        choice = str(decision.get("choice", "full")).lower()
        confidence = max(0.0, min(1.0, float(decision.get("confidence", 0.0))))
        if choice not in {"full", "crops"} or confidence < 0.60:
            choice, reason = _fallback_crop_choice(full_lines, crop_lines)
        else:
            reason = str(decision.get("reason", ""))
        metadata["judge"] = {
            "model": MODEL_CROP_JUDGE,
            "choice": choice,
            "confidence": confidence,
            "reason": reason,
        }
    except Exception as exc:
        choice, reason = _fallback_crop_choice(full_lines, crop_lines)
        metadata["judge"] = {
            "model": "local_fallback",
            "choice": choice,
            "confidence": 0.0,
            "reason": reason,
            "error": str(exc),
        }
    metadata["selected"] = choice
    metadata["reason"] = metadata["judge"]["reason"]
    return (crop_lines if choice == "crops" else full_lines), metadata


def recheck(crop: Image.Image, block: dict) -> dict:
    prompt = (
        RECHECK_PROMPT.format(a=block["a"] or "(nothing)", b=block["b"] or "(nothing)")
        + "\nRead only the central line. Ignore fragments from adjacent lines at the edges. "
        "Check letter dots, hamza, spacing and numerals against the image. "
        "Keep the spelling as written, including unusual spelling. Return one line only.\n"
        + SHORT_TEXT_GUIDANCE
    )
    try:
        result = parse_json(chat(MODEL_RECHECK, prompt, [crop]))
        return {
            "supported": result.get("supported") is True,
            "text": result["text"].strip() if isinstance(result.get("text"), str) else "",
        }
    except Exception as exc:
        message = f"recheck failed: {exc}"
        print(message, file=sys.stderr)
        return {"supported": False, "text": "", "error": message}
