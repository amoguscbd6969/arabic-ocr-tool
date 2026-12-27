"""Read the CLI's model presets without importing heavyweight OCR modules."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL = "Fine-tuned Nuqta Arabic OCR 0.8B (LoRA)"


def literal_assignment(filename: str, name: str):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"Missing pipeline configuration: {name}")


PROFILES = literal_assignment("paid_ocr.py", "PAID_MODEL_PROFILES")
FREE_MODEL = literal_assignment("paid_ocr.py", "FREE_AUTO_MODEL")
FREE_FALLBACKS = list(literal_assignment("paid_ocr.py", "FREE_VISION_ROUTES"))
PROFILES = {"free": {**dict.fromkeys(PROFILES["lite"], FREE_MODEL), "secondary": LOCAL_MODEL}, **PROFILES}
TRANSLATION_JUDGES = literal_assignment("translate.py", "TRANSLATION_JUDGES")
MULTILINGUAL_MODEL = literal_assignment("translate.py", "FREE_MULTILINGUAL_MODEL")


def model_catalog():
    """Catalog existing project models without loading weights or calling providers."""
    remote = set(literal_assignment("calculate_cost.py", "PRICES_PER_MILLION_USD"))
    remote.update(v for preset in PROFILES.values() for v in preset.values() if v != LOCAL_MODEL)
    remote.update(TRANSLATION_JUDGES.values())
    remote.add(MULTILINGUAL_MODEL)
    remote.discard(FREE_MODEL)
    remote.update(FREE_FALLBACKS)
    local = set(literal_assignment("translate.py", "SPECIALIST_MODELS").values())
    for route in literal_assignment("translate.py", "PIVOT_MODELS").values():
        local.update(route[:2])
    local.update({literal_assignment("free_ocr.py", "CRNN_MODEL_NAME").split(" ")[0],
                  literal_assignment("free_ocr.py", "NUQTA_MODEL_REPO"),
                  "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B"})
    return ([{"id": FREE_MODEL, "kind": "auto", "roles": list(PROFILES["lite"]), "note": "Free models · Auto · fallback theo cài đặt cá nhân"}]
            + [{"id": name, "kind": "openrouter"} for name in sorted(remote)]
            + [{"id": LOCAL_MODEL, "kind": "local", "roles": ["secondary"], "note": "OCR cục bộ · Model B"}]
            + [{"id": name, "kind": "local", "roles": [], "note": "Cục bộ · pipeline tự chọn theo tác vụ/ngôn ngữ"} for name in sorted(local)])


MODEL_CATALOG = model_catalog()
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".ptt", ".pttx", ".xls", ".xlsx", ".csv", ".tsv", ".txt"}
