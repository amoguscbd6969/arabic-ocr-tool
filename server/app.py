"""Web gateway for the Arabic OCR pipeline, with optional same-origin SPA hosting."""
import importlib.util
import json
import mimetypes
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import queue
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlencode

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from server.config import EXTENSIONS, FREE_MODEL, FREE_FALLBACKS, LOCAL_MODEL, MODEL_CATALOG, MULTILINGUAL_MODEL, PROFILES, ROOT, TRANSLATION_JUDGES
from server import accounts
from server.security import SESSION_TTL, Session

DATA = Path(os.getenv("STUDIO_DATA_DIR", str(ROOT / "tmp" / "studio"))).resolve()
DATA.mkdir(parents=True, exist_ok=True)
MAX_BYTES = 25 * 1024 * 1024
SESSIONS: dict[str, Session] = {}
JOBS: dict[str, dict] = {}
LOCK = threading.RLock()
AUTH_LIMITS: dict[tuple[str, str], tuple[int, float]] = {}
PASSWORD_WORK = threading.BoundedSemaphore(2)
POOL = ThreadPoolExecutor(max_workers=max(1, int(os.getenv("STUDIO_MAX_WORKERS", "2"))))
JOB_TIMEOUT = max(60, int(os.getenv("STUDIO_JOB_TIMEOUT", "1800")))
ALLOWED_ORIGINS = {origin.strip() for origin in os.getenv("STUDIO_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173,http://127.0.0.1:5173,http://localhost:8888,http://127.0.0.1:8888").split(",") if origin.strip()}
ALLOWED_HOSTS = {host.strip() for host in os.getenv("STUDIO_HOSTS", "localhost,127.0.0.1,api,testserver").split(",") if host.strip()}
if os.getenv("RENDER_EXTERNAL_HOSTNAME"):
    ALLOWED_HOSTS.add(os.environ["RENDER_EXTERNAL_HOSTNAME"])
if os.getenv("RENDER_EXTERNAL_URL"):
    ALLOWED_ORIGINS.add(os.environ["RENDER_EXTERNAL_URL"].rstrip("/"))

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
    "connect-src 'self' https://openrouter.ai https://generativelanguage.googleapis.com "
    "https://api.openai.com https://api.mistral.ai; font-src 'self'; object-src 'none'; "
    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
)
@asynccontextmanager
async def lifespan(application):
    # These are only this application's temporary job directories.
    for directory in DATA.iterdir():
        if re.fullmatch(r"[a-f0-9]{32}", directory.name) and directory.is_dir() and not directory.is_symlink() and directory.resolve().parent == DATA:
            shutil.rmtree(directory)
    stop = threading.Event()
    def sweep():
        while not stop.wait(30):
            cleanup()
    thread = threading.Thread(target=sweep, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2)
        with LOCK:
            for job in JOBS.values():
                if job["status"] in {"uploading", "queued", "running"}:
                    job["status"] = "cancelled"
                    if job.get("process"):
                        stop_process(job["process"], force=True)
                    if job.get("pending"):
                        job["pending"]["event"].set()


app = FastAPI(lifespan=lifespan, title="Arabic OCR Pipeline API", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=sorted(ALLOWED_HOSTS))


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # FastAPI's default validation error includes the submitted input, including secrets.
    return JSONResponse({"detail": "Dữ liệu gửi lên không hợp lệ."}, status_code=422)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        if request.headers.get("origin") not in ALLOWED_ORIGINS:
            return JSONResponse({"detail": "Origin không được phép."}, status_code=403)
    try:
        content_length = int(request.headers.get("content-length", "0"))
    except ValueError:
        return JSONResponse({"detail": "Content-Length không hợp lệ."}, status_code=400)
    if content_length > MAX_BYTES + 1024 * 1024:
        return JSONResponse({"detail": "Tổng dung lượng tối đa là 25 MB."}, status_code=413)
    cleanup()
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
    return response


def session_for(request: Request, mutate: bool = False) -> tuple[str, Session]:
    sid = request.cookies.get("studio_session", "")
    with LOCK:
        session = SESSIONS.get(sid)
        if not session or session.expires < time.time():
            raise HTTPException(401, "Phiên đã hết hạn. Hãy tải lại trang và nhập key.")
        if mutate and not secrets.compare_digest(request.headers.get("x-csrf-token", ""), session.csrf):
            raise HTTPException(403, "CSRF token không hợp lệ. Hãy tải lại trang.")
    return sid, session


def require_account(request: Request, mutate: bool = False):
    sid, session = session_for(request, mutate)
    if not session.user:
        raise HTTPException(401, "Hãy đăng nhập để sử dụng OCR.")
    return sid, session


def cleanup():
    now = time.time()
    with LOCK:
        for jid, job in list(JOBS.items()):
            if job["status"] not in {"uploading", "queued", "running"} and now - job.get("finished", job["created"]) > 600:
                JOBS.pop(jid)
        for sid, session in list(SESSIONS.items()):
            if session.expires < now:
                SESSIONS.pop(sid)
        for key, (_, until) in list(AUTH_LIMITS.items()):
            if until < now:
                AUTH_LIMITS.pop(key)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def configuration():
    return {
        "profiles": PROFILES, "translation_judges": TRANSLATION_JUDGES,
        "multilingual_model": MULTILINGUAL_MODEL,
        "model_options": [model["id"] for model in MODEL_CATALOG],
        "model_catalog": MODEL_CATALOG,
        "local_models_installed": bool(importlib.util.find_spec("transformers") and importlib.util.find_spec("peft")),
        "max_upload_mb": 25,
        "free_fallback_models": FREE_FALLBACKS,
    }


@app.get("/api/session")
def get_session(request: Request, response: Response):
    sid = request.cookies.get("studio_session", "")
    with LOCK:
        if sid not in SESSIONS:
            sid = secrets.token_urlsafe(32)
            SESSIONS[sid] = Session(expires=time.time() + 900)
        session = SESSIONS[sid]
    session_cookie(response, sid, session)
    return session_payload(session)


def session_cookie(response, sid, session):
    # A Google authorization redirect is a top-level GET that needs this cookie.
    response.set_cookie("studio_session", sid, httponly=True, samesite="lax",
                        secure=os.getenv("STUDIO_SECURE_COOKIE") == "1",
                        path="/api", max_age=max(1, int(session.expires - time.time())))


def session_payload(session):
    return {"csrf": session.csrf, "expires_at": session.expires, "user": session.user,
            "google_enabled": accounts.google_settings() is not None}


def rotate_session(response, old_sid, user=None):
    sid = secrets.token_urlsafe(32)
    session = Session(user=user, expires=time.time() + (SESSION_TTL if user else 900))
    with LOCK:
        SESSIONS.pop(old_sid, None)
        SESSIONS[sid] = session
        for job in JOBS.values():
            if job["owner"] == old_sid and job["status"] in {"uploading", "queued", "running"}:
                job.update(status="cancelled", finished=time.time())
                if job.get("pending"):
                    job["pending"]["event"].set()
                if job.get("process"):
                    stop_process(job["process"])
    session_cookie(response, sid, session)
    return session_payload(session)


class Credentials(BaseModel):
    email: str = Field(max_length=254)
    password: SecretStr = Field(max_length=72)


def normalized_email(value):
    email = value.strip().casefold()
    if len(email) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(422, "Địa chỉ email không hợp lệ.")
    return email


def limit_auth(request, email=None):
    keys = [(("ip", request.client.host if request.client else "unknown"), 20)]
    if email:
        keys.append((("email", email), 8))
    now = time.time()
    with LOCK:
        for key, maximum in keys:
            count, until = AUTH_LIMITS.get(key, (0, now + 300))
            if count >= maximum:
                raise HTTPException(429, "Quá nhiều lần thử. Hãy đợi vài phút.",
                                    headers={"Retry-After": str(max(1, int(until - now)))})
            AUTH_LIMITS[key] = count + 1, until


@app.exception_handler(accounts.AccountsUnavailable)
def unavailable_accounts(request, exc):
    return JSONResponse({"detail": "Kho tài khoản chưa được cấu hình hoặc tạm thời không truy cập được."},
                        status_code=503)


@app.post("/api/auth/password/{action}")
def password_auth(action: Literal["register", "login"], credentials: Credentials, request: Request,
                  response: Response):
    sid, session = session_for(request, True)
    if session.user:
        raise HTTPException(409, "Hãy đăng xuất trước khi đổi tài khoản.")
    email = normalized_email(credentials.email)
    raw = credentials.password.get_secret_value()
    password = raw.encode("utf-8")
    if len(password) > 72 or (action == "register" and len(raw) < 12):
        raise HTTPException(422, "Mật khẩu mới cần ít nhất 12 ký tự và tối đa 72 byte UTF-8.")
    limit_auth(request, email)
    if not PASSWORD_WORK.acquire(blocking=False):
        raise HTTPException(429, "Đang xử lý đăng nhập khác. Hãy thử lại.", headers={"Retry-After": "3"})
    try:
        if action == "register":
            try:
                user = accounts.create_account(email, password_hash=accounts.hash_password(password))
            except accounts.AccountConflict:
                raise HTTPException(409, "Không thể đăng ký email này. Hãy thử đăng nhập.") from None
        else:
            user = accounts.authenticate(email, password)
            if user is None:
                raise HTTPException(401, "Email hoặc mật khẩu không đúng.")
    finally:
        PASSWORD_WORK.release()
    return rotate_session(response, sid, user)


def google_failure(code):
    return RedirectResponse("/?" + urlencode({"login_error": code}), status_code=303)


@app.get("/api/auth/google/start")
def google_start(request: Request):
    if not (settings := accounts.google_settings()):
        return google_failure("google_unavailable")
    limit_auth(request)
    # The login page has already fetched /api/session and set the cookie.
    _, session = session_for(request)
    if session.user:
        return RedirectResponse("/", status_code=303)
    client, _, redirect = settings
    state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(3))
    with LOCK:
        session.google = state, nonce, verifier, time.time() + 600
    query = urlencode({"client_id": client, "redirect_uri": redirect, "response_type": "code",
                       "scope": "openid email", "state": state, "nonce": nonce,
                       "code_challenge": accounts.pkce_challenge(verifier), "code_challenge_method": "S256"})
    return RedirectResponse(f"https://accounts.google.com/o/oauth2/v2/auth?{query}", status_code=303)


@app.get("/api/auth/google/callback")
def google_callback(request: Request, code: str = "", state: str = ""):
    if not (settings := accounts.google_settings()):
        return google_failure("google_unavailable")
    try:
        sid, session = session_for(request)
    except HTTPException:
        return google_failure("google_failed")
    with LOCK:
        if session.user or not session.google or not secrets.compare_digest(session.google[0], state):
            return google_failure("google_failed")
        _, nonce, verifier, expiry = session.google
        session.google = None
    if not code or time.time() >= expiry:
        return google_failure("google_failed")
    try:
        subject, email = accounts.google_identity(settings, code, verifier, nonce)
        user = accounts.create_account(normalized_email(email), google_sub=subject)
    except accounts.AccountsUnavailable:
        return google_failure("storage_unavailable")
    except Exception:
        return google_failure("google_failed")
    response = RedirectResponse("/", status_code=303)
    rotate_session(response, sid, user)
    return response


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    sid, _ = require_account(request, True)
    return rotate_session(response, sid)


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["ocr", "ocr_translate", "translate", "evaluate_ocr", "evaluate_translation"] = "ocr"
    profile: Literal["free", "lite", "high", "max", "custom"] = "lite"
    models: dict[str, str]
    target: Literal["en", "vi", "fr", "de", "es", "it", "pt", "ru", "zh", "ja", "ko", "tr", "id"] = "vi"
    translation_profile: Literal["free", "lite", "high", "max"] = "free"
    translation_mode: Literal["verified", "fast"] = "verified"
    document_mode: Literal["mixed", "full-ocr"] = "mixed"
    preprocess_method: Literal["paper", "classic", "color"] = "paper"
    infer_unclear: bool = True
    free_fallback_models: list[str] = Field(default_factory=lambda: list(FREE_FALLBACKS), min_length=1, max_length=8)
    translation_model: str = MULTILINGUAL_MODEL
    evolution: bool = True
    source_text: str = Field(default="", max_length=100_000)
    candidate_text: str = Field(default="", max_length=100_000)
    reference_text: str = Field(default="", max_length=100_000)

    @model_validator(mode="after")
    def validate_models(self):
        if len(set(self.free_fallback_models)) != len(self.free_fallback_models):
            raise ValueError("Fallback models must be unique.")
        for model in self.free_fallback_models + [self.translation_model]:
            if len(model) > 180 or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9][A-Za-z0-9_./:+-]*", model) or not (model.endswith(":free") or model == "openrouter/free"):
                raise ValueError("Fallback and translation candidates must be free models.")
        if self.infer_unclear and self.mode in {"translate", "ocr_translate"} and self.translation_mode == "fast":
            raise ValueError("Contextual inference for translation requires verified mode.")
        if set(self.models) != set(PROFILES["lite"]) | {"translation_judge"}:
            raise ValueError("Thiếu hoặc thừa vai trò model.")
        for role, model in self.models.items():
            if role == "secondary" and model == LOCAL_MODEL:
                continue
            if role == "translation_judge" and model == FREE_MODEL:
                raise ValueError("Free models Auto is for OCR roles; select a translation judge model.")
            if self.profile == "free" and model != FREE_MODEL and model != "openrouter/free" and not model.endswith(":free"):
                raise ValueError("Free plan only accepts free models.")
            if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9][A-Za-z0-9_./:+-]*", model) or len(model) > 180:
                raise ValueError(f"Model ID không hợp lệ: {role}")
        return self


def owned_job(jid: str, request: Request, mutate: bool = False):
    sid, _ = require_account(request, mutate)
    with LOCK:
        job = JOBS.get(jid)
        if not job or job["owner"] != sid:
            raise HTTPException(404, "Không tìm thấy tác vụ tạm.")
        job["last_seen"] = time.time()
        return job


def stop_process(process, force=False):
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        else:
            process.kill() if force else process.terminate()
    except (ProcessLookupError, OSError):
        pass


def run_job(jid: str, payload: dict):
    process = None
    directory = Path(payload["directory"])
    try:
        with LOCK:
            if JOBS[jid]["status"] == "cancelled":
                return
            JOBS[jid]["status"] = "running"
        worker_env = os.environ.copy()
        for secret_name in ("STUDIO_ACCOUNT_DATABASE_URL", "GOOGLE_CLIENT_SECRET", "HF_TOKEN"):
            worker_env.pop(secret_name, None)
        worker_env.update(PYTHONIOENCODING="utf-8", PYTHON_DOTENV_DISABLED="1")
        process = subprocess.Popen([sys.executable, "-m", "server.worker"], cwd=ROOT, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
            start_new_session=os.name == "posix", env=worker_env)
        with LOCK:
            JOBS[jid]["process"] = process
        process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        process.stdin.flush()
        messages = queue.Queue()
        def read_worker():
            for line in process.stdout:
                messages.put(line)
            messages.put(None)
        threading.Thread(target=read_worker, daemon=True).start()
        deadline = time.time() + JOB_TIMEOUT
        while time.time() < deadline:
            with LOCK:
                job = JOBS[jid]
                if job["status"] == "cancelled":
                    break
                if time.time() - job["last_seen"] > 90:
                    raise RuntimeError("Trình duyệt đã ngắt kết nối.")
            try:
                line = messages.get(timeout=1)
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError("Worker kết thúc trước khi trả kết quả.")
            message = json.loads(line)
            if message.get("type") == "provider_request":
                rid = secrets.token_hex(16)
                pending = {"id": rid, "body": message["body"], "reply": None, "event": threading.Event()}
                with LOCK:
                    job["pending"] = pending
                request_deadline = time.time() + 150
                while not pending["event"].wait(1):
                    if time.time() > request_deadline or job["status"] == "cancelled" or time.time() - job["last_seen"] > 90:
                        raise RuntimeError("Trình duyệt chưa trả kết quả OpenRouter. Giữ tab mở khi chạy.")
                with LOCK:
                    job.pop("pending", None)
                process.stdin.write(json.dumps(pending["reply"], ensure_ascii=False) + "\n")
                process.stdin.flush()
            else:
                with LOCK:
                    if job["status"] != "cancelled":
                        job.update(status="completed" if message.pop("ok") else "failed", result=message)
                break
        else:
            raise RuntimeError(f"Tác vụ vượt quá {JOB_TIMEOUT // 60} phút.")
    except Exception as exc:
        with LOCK:
            if jid in JOBS and JOBS[jid]["status"] != "cancelled":
                JOBS[jid].update(status="failed", result={"error": str(exc)[:500]})
    finally:
        if process:
            if process.poll() is None:
                stop_process(process, force=True)
            process.wait()
            process.stdin.close()
            process.stdout.close()
        if directory.resolve().parent == DATA:
            shutil.rmtree(directory, ignore_errors=True)
        with LOCK:
            if jid in JOBS:
                JOBS[jid].pop("process", None)
                JOBS[jid].pop("pending", None)
                JOBS[jid]["finished"] = time.time()


@app.post("/api/jobs", status_code=202)
async def create_job(request: Request, options: str = Form(...), files: list[UploadFile] = File(default=[])):
    sid, _ = require_account(request, True)
    try:
        parsed = Options.model_validate_json(options)
    except ValidationError:
        raise HTTPException(422, "Cấu hình không hợp lệ.") from None
    if len(files) > 8:
        raise HTTPException(400, "Tối đa 8 tệp.")
    if parsed.mode in {"ocr", "ocr_translate", "evaluate_ocr"} and not files:
        raise HTTPException(400, "Hãy tải tài liệu lên.")
    if parsed.mode == "evaluate_ocr" and (len(files) != 1 or Path(files[0].filename or "").suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}):
        raise HTTPException(400, "Đánh giá OCR cần đúng một ảnh.")
    if parsed.mode == "translate" and not files and not parsed.source_text.strip():
        raise HTTPException(400, "Hãy nhập văn bản cần dịch.")
    if parsed.mode.startswith("evaluate") and not parsed.candidate_text.strip():
        raise HTTPException(400, "Hãy nhập bản cần đánh giá.")
    if parsed.mode == "evaluate_translation" and not parsed.source_text.strip():
        raise HTTPException(400, "Hãy nhập văn bản gốc.")
    with LOCK:
        if sum(j["status"] in {"uploading", "queued", "running"} for j in JOBS.values()) >= 100 or any(j["owner"] == sid and j["status"] in {"uploading", "queued", "running"} for j in JOBS.values()):
            raise HTTPException(429, "Đang có tác vụ xử lý.")
        jid = secrets.token_hex(16)
        JOBS[jid] = {"id": jid, "owner": sid, "status": "uploading", "created": time.time(), "last_seen": time.time(), "mode": parsed.mode}
    directory = DATA / jid
    names = {}
    total = 0
    try:
        (directory / "input").mkdir(parents=True)
        for index, upload in enumerate(files):
            suffix = Path(upload.filename or "").suffix.lower()
            if suffix not in EXTENSIONS or (parsed.mode == "translate" and suffix != ".txt") or parsed.mode == "evaluate_translation":
                raise HTTPException(400, "Định dạng tệp không hỗ trợ.")
            safe_name = f"document_{index + 1}{suffix}"
            names[safe_name] = Path((upload.filename or safe_name).replace("\\", "/")).name[:200]
            with (directory / "input" / safe_name).open("wb") as destination:
                while chunk := await upload.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise HTTPException(413, "Tối đa 25 MB.")
                    destination.write(chunk)
            if (directory / "input" / safe_name).stat().st_size == 0:
                raise HTTPException(400, "Tệp rỗng.")
        payload = {"options": parsed.model_dump(), "directory": str(directory), "files": list(names), "names": names}
        with LOCK:
            JOBS[jid]["status"] = "queued"
        POOL.submit(run_job, jid, payload)
    except Exception:
        with LOCK:
            JOBS.pop(jid, None)
        shutil.rmtree(directory, ignore_errors=True)
        raise
    finally:
        for upload in files:
            await upload.close()
    return {"id": jid, "status": "queued"}


@app.get("/api/jobs/{jid}")
def get_job(jid: str, request: Request):
    job = owned_job(jid, request)
    with LOCK:
        return {k: v for k, v in job.items() if k not in {"owner", "process", "pending"}}


@app.get("/api/jobs/{jid}/provider")
def provider_request(jid: str, request: Request):
    job = owned_job(jid, request)
    with LOCK:
        pending = job.get("pending")
        return {"id": pending["id"], "body": pending["body"]} if pending and pending["reply"] is None else None


class ProviderReply(BaseModel):
    status: int = Field(ge=100, le=599)
    body: dict


@app.post("/api/jobs/{jid}/provider/{rid}")
def provider_reply(jid: str, rid: str, body: ProviderReply, request: Request):
    job = owned_job(jid, request, True)
    with LOCK:
        pending = job.get("pending")
        if not pending or pending["id"] != rid:
            raise HTTPException(409, "Yêu cầu đã kết thúc.")
        pending["reply"] = body.model_dump()
        pending["event"].set()
    return {"ok": True}


@app.delete("/api/jobs/{jid}")
def cancel_job(jid: str, request: Request):
    job = owned_job(jid, request, True)
    with LOCK:
        if job["status"] in {"uploading", "queued", "running"}:
            job["status"] = "cancelled"
            if process := job.get("process"):
                stop_process(process)
            if job.get("pending"):
                job["pending"]["event"].set()
    return {"status": job["status"]}


@app.delete("/api/jobs/{jid}/history")
def acknowledge_job(jid: str, request: Request):
    job = owned_job(jid, request, True)
    with LOCK:
        if job["status"] in {"uploading", "queued", "running"} or job.get("process"):
            raise HTTPException(409, "Đang dọn dữ liệu tạm. Thử lại sau.")
        JOBS.pop(jid)
    return {"deleted": True}


class FrontendFiles(StaticFiles):
    """Serve SPA navigation without masking missing API or asset requests."""

    async def __call__(self, scope, receive, send):
        path = scope["path"].lstrip("/")
        if path == "api" or path.startswith("api/"):
            raise StarletteHTTPException(404)
        await super().__call__(scope, receive, send)

    async def get_response(self, path, scope):
        if path == "api" or path.startswith("api/"):
            raise StarletteHTTPException(404)
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404 or "." in Path(path).name or path.startswith("assets/"):
                raise
            return await super().get_response("index.html", scope)


def mount_frontend(application, directory):
    # Some Windows installations have no registered MIME type for the previews.
    mimetypes.add_type("image/webp", ".webp")
    application.mount("/", FrontendFiles(directory=directory, html=True), name="frontend")


if static_directory := os.getenv("STUDIO_STATIC_DIR"):
    mount_frontend(app, Path(static_directory).resolve())
