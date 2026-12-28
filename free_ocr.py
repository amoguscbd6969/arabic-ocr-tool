"""Local OCR candidates for the free profile.

Loads the fine-tuned Nuqta adapter and the CRNN fallback. Remote model calls
and candidate adjudication are handled by paid_ocr.py for every profile.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from dotenv import load_dotenv



PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

CRNN_MODEL_NAME = "FixFips/arabicocr-khatt (CRNN-CTC)"
DEFAULT_FINETUNED_DIR = PROJECT_DIR / "models" / "arabicocr-khatt-finetuned"
_OCR = None
_LOAD_ERROR: Exception | None = None


@dataclass
class LocalOCRResult:
    engine: str
    lines: list[str]
    elapsed_seconds: float
    error: str | None = None
    segmentation: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _clean_lines(lines: list[str]) -> list[str]:
    return [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in lines
        if isinstance(line, str) and line.strip()
    ]


def _load_model():
    global CRNN_MODEL_NAME, _OCR, _LOAD_ERROR
    if _OCR is not None:
        return _OCR
    if _LOAD_ERROR is not None:
        raise RuntimeError(str(_LOAD_ERROR)) from _LOAD_ERROR
    try:
        from arabicocr_khatt import ArabicOCR

        device = os.getenv("ARABICOCR_KHATT_DEVICE") or None
        configured_checkpoint = os.getenv("ARABICOCR_KHATT_CHECKPOINT")
        checkpoint = (
            Path(configured_checkpoint).expanduser().resolve()
            if configured_checkpoint
            else DEFAULT_FINETUNED_DIR / "crnn_best.pt"
        )
        if configured_checkpoint and not checkpoint.is_file():
            raise FileNotFoundError(
                f"ARABICOCR_KHATT_CHECKPOINT does not exist: {checkpoint}"
            )
        if checkpoint.is_file():
            bigram_path = checkpoint.with_name("bigram_lm.json")
            bigram_lm = None
            if bigram_path.is_file():
                from arabicocr_khatt.pipeline import load_bigram_lm_json

                bigram_lm = load_bigram_lm_json(bigram_path)
            _OCR = ArabicOCR(str(checkpoint), device=device, bigram_lm=bigram_lm)
            CRNN_MODEL_NAME = f"Fine-tuned ArabicOCR_KHATT ({checkpoint.name})"
        else:
            _OCR = ArabicOCR.from_pretrained(device=device)
        return _OCR
    except Exception as exc:
        _LOAD_ERROR = exc
        raise RuntimeError(
            "ArabicOCR_KHATT is unavailable. Install it with "
            "`python -m pip install arabicocr-khatt`. The first run also needs "
            "network access to download its checkpoint. A fine-tuned checkpoint "
            "can be selected with ARABICOCR_KHATT_CHECKPOINT. Original error: "
            f"{exc}"
        ) from exc


def _segment_tall_page(img: Image.Image) -> list[Image.Image]:
    """Avoid the upstream page segmenter's height-scaled over-merging."""
    if img.height <= img.width * 1.2:
        return [img]

    from arabicocr_khatt.pipeline import _robust_binarize, segment_into_lines

    binary = _robust_binarize(img)
    ink = 255 - binary
    height, width = ink.shape
    rule_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(width // 8, 80), 1)
    )
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, rule_kernel, iterations=1)
    projection = (cv2.subtract(ink, rules) > 0).sum(axis=1)

    target_height = max(140, min(220, int(width * 0.18)))
    cuts = [0]
    cursor = 0
    while height - cursor > target_height + 60:
        ideal = cursor + target_height
        low = max(cursor + 110, ideal - 40)
        high = min(height - 80, ideal + 40)
        if high <= low:
            break
        cut = low + int(np.argmin(projection[low : high + 1]))
        cuts.append(cut)
        cursor = cut
    cuts.append(height)

    lines: list[Image.Image] = []
    for top, bottom in zip(cuts, cuts[1:]):
        tile = img.crop((0, top, width, bottom))
        detected = segment_into_lines(tile, min_h=10, min_width_ratio=0.15)
        # segment_into_lines returns its full input when no candidate survives.
        if len(detected) == 1 and detected[0].size == tile.size:
            continue
        lines.extend(detected)
    return lines or [img]


def recognize_crnn(img: Image.Image) -> LocalOCRResult:
    """Recognize a raw page with the single SOURCE_A CRNN-CTC model."""
    started = time.perf_counter()
    try:
        if os.getenv("NUQTA_RUNTIME") == "gguf" and os.getenv("CRNN_CHILD") != "1":
            # Release Torch with the child before starting the GGUF engine.
            with tempfile.TemporaryDirectory(prefix="crnn-local-") as temporary:
                image_path = Path(temporary) / "input.png"
                result_path = Path(temporary) / "result.json"
                img.save(image_path)
                code = (
                    "import json,sys; from pathlib import Path; from PIL import Image; "
                    "import free_ocr; r=free_ocr.recognize_crnn(Image.open(sys.argv[1])); "
                    "Path(sys.argv[2]).write_text(json.dumps(r.as_dict()),encoding='utf-8')"
                )
                child = subprocess.run([sys.executable, "-c", code, str(image_path), str(result_path)],
                    env={**os.environ, "CRNN_CHILD": "1"}, capture_output=True, text=True,
                    timeout=float(os.getenv("CRNN_TIMEOUT", "900")),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if child.returncode or not result_path.is_file():
                    raise RuntimeError(f"Isolated CRNN exited {child.returncode}: {child.stderr[-300:]}")
                return LocalOCRResult(**json.loads(result_path.read_text(encoding="utf-8")))
        model = _load_model()
        configured_upscale = os.getenv("ARABICOCR_KHATT_UPSCALE")
        upscale = (
            max(1.0, float(configured_upscale))
            if configured_upscale
            else (2.0 if img.width < 1500 else 1.0)
        )
        rgb = img.convert("RGB")
        line_images = _segment_tall_page(rgb)
        tiled = not (len(line_images) == 1 and line_images[0] is rgb)
        if tiled:
            recognized = [
                model.recognize(line, segment=False, upscale=upscale)
                for line in line_images
            ]
        else:
            recognized = model.recognize_lines(rgb, segment=True, upscale=upscale)
        lines = _clean_lines(recognized)
        if not lines:
            raise RuntimeError("ArabicOCR_KHATT returned no text")
        return LocalOCRResult(
            CRNN_MODEL_NAME,
            lines,
            time.perf_counter() - started,
            segmentation="tiled_line_segmentation" if tiled else "upstream_page_segmentation",
        )
    except Exception as exc:
        return LocalOCRResult(
            CRNN_MODEL_NAME, [], time.perf_counter() - started, str(exc)
        )


# ---------------------------------------------------------------------------
# Nuqta local candidate

NUQTA_PROMPT = (
    "Transcribe the Arabic text in this image exactly as written. Include only "
    "the diacritics (tashkeel) that are visible in the image."
)


@dataclass
class NuqtaResult:
    engine: str
    lines: list[str]
    elapsed_seconds: float
    error: str | None = None
    executable: str | None = None
    loop_detected: bool = False
    warning: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)



def _truncate_repetition_loop(text: str) -> tuple[str, bool]:
    """Discard a generated loop while preserving complete preceding lines."""
    loop_start = None
    for pattern in (r"(.)\1{12,}", r"(.{2,20})(?:\1){7,}"):
        match = re.search(pattern, text)
        if match and (loop_start is None or match.start() < loop_start):
            loop_start = match.start()

    # Also catch models that repeat a complete line rather than one token.
    offsets = []
    normalized_lines = []
    offset = 0
    for line in text.splitlines(keepends=True):
        offsets.append(offset)
        normalized_lines.append(re.sub(r"\s+", " ", line).strip())
        offset += len(line)
    for index in range(3, len(normalized_lines)):
        repeated = normalized_lines[index]
        if repeated and all(
            normalized_lines[index - step] == repeated for step in range(4)
        ):
            repeated_lines_start = offsets[index - 2]
            if loop_start is None or repeated_lines_start < loop_start:
                loop_start = repeated_lines_start
            break

    if loop_start is None:
        return text, False
    contaminated_line_start = text.rfind("\n", 0, loop_start) + 1
    return text[:contaminated_line_start].rstrip(), True


def _clean_nuqta_output(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = text.replace("�", "").strip()
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


_NUQTA_ADAPTER_CACHE = None


def _nuqta_line_canvas(image: Image.Image) -> Image.Image:
    """Prepare line crops in the same compact canvas shape used for fine-tuning."""
    gray = ImageOps.autocontrast(image.convert("L"))
    box = gray.point(lambda pixel: 255 if pixel < 248 else 0).getbbox()
    if box:
        x0, y0, x1, y1 = box
        gray = gray.crop((max(0, x0 - 8), max(0, y0 - 8), min(gray.width, x1 + 8), min(gray.height, y1 + 8)))
    scale = min(2016 / gray.width, 224 / gray.height)
    resized = gray.resize(
        (max(1, round(gray.width * scale)), max(1, round(gray.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("L", (2048, 256), 255)
    canvas.paste(resized, (2032 - resized.width, (256 - resized.height) // 2))
    return canvas.resize((1024, 128), Image.Resampling.LANCZOS).convert("RGB")


def _recognize_nuqta_adapter(img: Image.Image, adapter: Path) -> NuqtaResult:
    """Run the saved Nuqta LoRA adapter on segmented page lines."""
    global _NUQTA_ADAPTER_CACHE
    import torch
    import preprocess as document_preprocess
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    started = time.perf_counter()
    adapter_name = "Fine-tuned Nuqta Arabic OCR 0.8B (LoRA)"
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Adapter weights missing: {adapter}")

    if _NUQTA_ADAPTER_CACHE is None or _NUQTA_ADAPTER_CACHE[0] != adapter:
        repo = os.getenv("NUQTA_BASE_MODEL", "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B")
        source = config.get("base_model_name_or_path", "").replace("\\", "/")
        match = re.search(r"snapshots/([0-9a-f]{40})", source)
        revision = os.getenv("NUQTA_BASE_REVISION") or (match.group(1) if match else None)
        offline = os.getenv("NUQTA_OFFLINE", "").lower() in {"1", "true", "yes"}
        device = os.getenv("NUQTA_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        processor = AutoProcessor.from_pretrained(repo, revision=revision, local_files_only=offline)
        processor.tokenizer.padding_side = "left"
        base = AutoModelForMultimodalLM.from_pretrained(
            repo, revision=revision, dtype=dtype, attn_implementation="sdpa", local_files_only=offline,
        )
        model = PeftModel.from_pretrained(base, str(adapter)).to(device).eval()
        model.config.use_cache = True
        _NUQTA_ADAPTER_CACHE = (adapter, processor, model)

    _, processor, model = _NUQTA_ADAPTER_CACHE
    crops = _segment_tall_page(img.convert("RGB"))
    if len(crops) == 1 and img.height <= img.width * 1.2:
        from arabicocr_khatt.pipeline import segment_into_lines

        # Wide snippets may still contain several lines. The adapter was
        # trained on line canvases, so avoid squeezing a paragraph into one.
        detected = segment_into_lines(img.convert("RGB"), min_h=3, min_width_ratio=0.03)
        if len(detected) > 1:
            crops = detected
    lines, loop_detected = [], False
    for index, crop in enumerate(crops, 1):
        prepared = document_preprocess.preprocess_document(
            crop, target_width=2000, apply_orientation=False,
        ).image
        fragment_prompt = NUQTA_PROMPT + (
            " This is a cropped text fragment. Return only its visible text, "
            "even if incomplete. Do not add a heading or continue the sentence."
        )
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": fragment_prompt},
        ]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            images=[_nuqta_line_canvas(prepared)], text=[prompt], return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs, do_sample=False,
                max_new_tokens=int(os.getenv("NUQTA_LINE_MAX_TOKENS", "256")),
                repetition_penalty=1.02,
            )
        text = processor.batch_decode(
            output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
        )[0]
        text, loop = _truncate_repetition_loop(_clean_nuqta_output(text))
        loop_detected |= loop
        lines.extend(_clean_lines(text.splitlines()))
        print(f"Nuqta LoRA line {index}/{len(crops)}", flush=True)

    return NuqtaResult(
        adapter_name, lines, time.perf_counter() - started,
        error=None if lines else "Fine-tuned Nuqta returned no transcription",
        executable="transformers+peft", loop_detected=loop_detected,
        warning="Line crops use the local page segmenter; segmentation can affect accuracy.",
    )


def recognize_finetuned_nuqta(img: Image.Image) -> NuqtaResult:
    adapter = Path(os.getenv("NUQTA_ADAPTER_DIR") or PROJECT_DIR / "models" / "nuqta-finetuned")
    if os.getenv("NUQTA_RUNTIME", "transformers") == "gguf":
        return _recognize_nuqta_gguf(img, adapter.expanduser().resolve())
    return _recognize_nuqta_adapter(img, adapter.expanduser().resolve())


def _recognize_nuqta_gguf(img: Image.Image, directory: Path) -> NuqtaResult:
    """Run merged user weights with mmap, without importing Torch in this process."""
    import main
    import preprocess as document_preprocess

    started = time.perf_counter()
    engine = "Fine-tuned Nuqta Arabic OCR 0.8B (GGUF)"
    model = directory / "nuqta.gguf"
    projector = directory / "mmproj.gguf"
    executable = os.getenv("NUQTA_LLAMA_CLI", "/opt/llama/llama-b13747/llama-cli")
    try:
        provenance = json.loads((directory / "conversion.json").read_text(encoding="utf-8"))
        if not provenance.get("merged") or not re.fullmatch(r"[0-9a-f]{64}", provenance.get("adapter_sha256", "")):
            raise ValueError("GGUF weights must include provenance for the merged fine-tuned adapter.")
        engine = f"Fine-tuned Nuqta Arabic OCR 0.8B (GGUF {provenance.get('quantization', 'quantized')})"
        if not model.is_file() or not projector.is_file():
            raise FileNotFoundError("Missing merged Nuqta GGUF model or projector.")
        bands = main.segment_line_bands(img)
        # Pixel-based segmentation avoids loading the Torch CRNN segmenter
        # alongside a second inference process on small-memory hosts.
        count = len(bands) or 1
        lines, loop_detected = [], False
        with tempfile.TemporaryDirectory(prefix="nuqta-gguf-") as temporary:
            path = Path(temporary) / "line.png"
            response_path = Path(temporary) / "response.txt"
            for index in range(1, count + 1):
                crop = main.crop_visual_line(img, bands, index - 1, count) if bands else img
                prepared = document_preprocess.preprocess_document(crop, target_width=1000, apply_orientation=False).image
                _nuqta_line_canvas(prepared).save(path)
                response_path.unlink(missing_ok=True)
                command = [executable, "-m", str(model), "--mmproj", str(projector), "--image", str(path),
                    "-p", NUQTA_PROMPT, "-t", "1", "-tb", "1", "-c", os.getenv("NUQTA_CONTEXT", "512"),
                    "-b", "4", "-ub", "1", "-n", os.getenv("NUQTA_LINE_MAX_TOKENS", "128"),
                    "--jinja", "--no-warmup", "--image-min-tokens", "16", "--image-max-tokens", "128",
                    "--single-turn", "--simple-io", "--no-display-prompt", "--color", "off",
                    "--reasoning", "off", "--chat-template-kwargs", '{"enable_thinking":false}',
                    "--output-file", str(response_path),
                    "--no-mmproj-offload", "-ngl", "0", "--temp", "0", "--load-mode", "mmap"]
                result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=float(os.getenv("NUQTA_TIMEOUT", "900")),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode:
                    raise RuntimeError(f"Nuqta GGUF exited {result.returncode}: {result.stderr[-500:]}")
                # The CLI's output file has explicit role headers; stdout also
                # contains terminal banners and must never become OCR text.
                transcript = response_path.read_text(encoding="utf-8")
                _, role, response = transcript.partition("Assistant:\n")
                if not role:
                    raise RuntimeError("Nuqta CLI returned no assistant transcription.")
                text, loop = _truncate_repetition_loop(_clean_nuqta_output(response))
                loop_detected |= loop
                lines.extend(_clean_lines(text.splitlines()))
                print(f"Nuqta GGUF line {index}/{count}", flush=True)
        return NuqtaResult(engine, lines, time.perf_counter() - started,
            error=None if lines else "Fine-tuned Nuqta GGUF returned no transcription",
            executable=executable, loop_detected=loop_detected,
            warning="Quantized weights and small inference buffers; output quality requires evaluation.")
    except Exception as exc:
        return NuqtaResult(engine, [], time.perf_counter() - started, error=str(exc), executable=executable)
