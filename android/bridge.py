"""FastAPI HTTPS + WebSocket bridge and companion web UI for Android over private VPN."""

from __future__ import annotations

import logging
from typing import Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from android.auth import DeviceSession, PairingAuthManager, SlidingWindowRateLimiter
from config.settings import Settings
from core.brain import JarvisBrain
from security.audit import audit_event

logger = logging.getLogger("jarvis.android.bridge")

COMPANION_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>JARVIS Companion</title>
<style>
  :root { color-scheme: dark; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: #0f172a; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }
  header { padding: 12px 16px; background: #1e293b; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; }
  header h1 { margin: 0; font-size: 1.05rem; letter-spacing: 0.04em; }
  .badge { font-size: 0.75rem; padding: 3px 8px; border-radius: 999px; background: #334155; }
  main { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 10px; }
  .card { background: #1e293b; padding: 16px; border-radius: 12px; border: 1px solid #334155; max-width: 420px; margin: 24px auto; width: 92%; }
  .msg { max-width: 85%; padding: 10px 14px; border-radius: 14px; line-height: 1.4; white-space: pre-wrap; }
  .user { align-self: flex-end; background: #2563eb; color: #fff; }
  .bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; }
  form.bar { display: flex; gap: 8px; padding: 10px 12px; background: #1e293b; border-top: 1px solid #334155; }
  input, button { font-size: 1rem; border-radius: 10px; border: 1px solid #475569; padding: 10px 12px; }
  input { flex: 1; background: #0f172a; color: #f8fafc; }
  button { background: #2563eb; color: #fff; border: none; font-weight: 600; cursor: pointer; }
  button.secondary { background: #334155; font-size: 0.85rem; padding: 6px 10px; }
  .hidden { display: none !important; }
  .err { color: #fca5a5; font-size: 0.85rem; margin-top: 8px; }
</style>
</head>
<body>
<header>
  <h1>JARVIS</h1>
  <div>
    <span id="status" class="badge">Locked</span>
    <button id="logoutBtn" class="secondary hidden" type="button">Logout</button>
  </div>
</header>
<section id="pairView" class="card">
  <h2 style="margin-top:0;font-size:1rem;">Pair Android Device</h2>
  <p style="font-size:0.9rem;color:#94a3b8;">Enter the one-time pairing code shown on your Mac.</p>
  <input id="pairCode" placeholder="XXXX-XXXX-XXXX" autocomplete="off" style="width:100%;box-sizing:border-box;margin-bottom:10px;">
  <button id="pairBtn" type="button" style="width:100%;">Pair Securely</button>
  <div id="pairErr" class="err"></div>
</section>
<main id="chatView" class="hidden"></main>
<form id="chatForm" class="bar hidden">
  <input id="promptInput" placeholder="Ask JARVIS..." autocomplete="off">
  <button type="submit">Send</button>
</form>
<script>
const storeKey = "jarvis_session_token";
const statusEl = document.getElementById("status");
const pairView = document.getElementById("pairView");
const chatView = document.getElementById("chatView");
const chatForm = document.getElementById("chatForm");
const logoutBtn = document.getElementById("logoutBtn");
const pairErr = document.getElementById("pairErr");

function setPaired(paired) {
  pairView.classList.toggle("hidden", paired);
  chatView.classList.toggle("hidden", !paired);
  chatForm.classList.toggle("hidden", !paired);
  logoutBtn.classList.toggle("hidden", !paired);
  statusEl.textContent = paired ? "Connected" : "Locked";
}

function addMsg(text, who) {
  const div = document.createElement("div");
  div.className = "msg " + who;
  div.textContent = text;
  chatView.appendChild(div);
  chatView.scrollTop = chatView.scrollHeight;
}

document.getElementById("pairBtn").addEventListener("click", async () => {
  pairErr.textContent = "";
  const code = document.getElementById("pairCode").value.trim();
  const res = await fetch("/api/pair", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({pairing_code: code, device_name: navigator.userAgent.slice(0, 48)})
  });
  if (!res.ok) { pairErr.textContent = "Invalid or expired pairing code."; return; }
  const data = await res.json();
  sessionStorage.setItem(storeKey, data.session_token);
  setPaired(true);
  addMsg("Connected securely. How can I help?", "bot");
});

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("promptInput");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  addMsg(text, "user");
  const token = sessionStorage.getItem(storeKey) || "";
  const res = await fetch("/api/ask", {
    method: "POST",
    headers: {"Content-Type": "application/json", "Authorization": "Bearer " + token},
    body: JSON.stringify({text, for_voice: true})
  });
  if (res.status === 401) { sessionStorage.removeItem(storeKey); setPaired(false); return; }
  const data = await res.json();
  addMsg(data.text || data.detail || "No reply.", "bot");
});

logoutBtn.addEventListener("click", async () => {
  const token = sessionStorage.getItem(storeKey) || "";
  await fetch("/api/logout", {method: "POST", headers: {"Authorization": "Bearer " + token}});
  sessionStorage.removeItem(storeKey);
  chatView.innerHTML = "";
  setPaired(false);
});

setPaired(Boolean(sessionStorage.getItem(storeKey)));
</script>
</body>
</html>
"""


class PairRequest(BaseModel):
    pairing_code: str = Field(..., min_length=4, max_length=32)
    device_name: str = Field(default="Android", max_length=64)


class AskRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    for_voice: bool = Field(default=True)


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


def create_bridge_app(
    settings: Settings,
    *,
    brain: JarvisBrain,
    auth_manager: PairingAuthManager | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    cert_fingerprint: str = "",
) -> FastAPI:
    """Create the hardened FastAPI app for the private VPN + TLS Android bridge."""
    auth = (
        auth_manager
        if auth_manager is not None
        else PairingAuthManager(
            pairing_ttl_sec=settings.pairing_ttl_sec,
            session_ttl_sec=settings.session_ttl_sec,
        )
    )
    limiter = (
        rate_limiter
        if rate_limiter is not None
        else SlidingWindowRateLimiter(limit_per_min=settings.rate_limit_per_min)
    )

    app = FastAPI(
        title="JARVIS Secure Android Bridge",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.auth = auth
    app.state.rate_limiter = limiter
    app.state.brain = brain

    @app.middleware("http")
    async def _security_headers(request: Request, call_next: Callable):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        return response

    def _require_session(authorization: str | None = Header(default=None)) -> DeviceSession:
        token = _extract_bearer(authorization)
        if not token:
            raise HTTPException(status_code=401, detail="Missing bearer session token.")
        session = auth.verify_session(token)
        if session is None:
            raise HTTPException(status_code=401, detail="Invalid or expired session token.")
        return session

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(COMPANION_HTML)

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "service": "jarvis-android-bridge",
            "tls_fingerprint": cert_fingerprint,
        }

    @app.post("/api/pair")
    async def pair(payload: PairRequest, request: Request) -> JSONResponse:
        client_ip = request.client.host if request.client else "unknown"
        allowed, _remaining = limiter.allow(f"pair:{client_ip}")
        if not allowed:
            raise HTTPException(status_code=429, detail="Rate limit exceeded.")

        result = auth.exchange_pairing_code(
            payload.pairing_code,
            device_name=payload.device_name,
        )
        if result is None:
            raise HTTPException(status_code=401, detail="Invalid or expired pairing code.")
        token, session = result
        return JSONResponse(
            {
                "session_token": token,
                "device_id": session.device_id,
                "device_name": session.device_name,
                "expires_at": session.expires_at,
            }
        )

    @app.post("/api/ask")
    async def ask(
        payload: AskRequest,
        session: DeviceSession = Depends(_require_session),
    ) -> dict[str, object]:
        allowed, _remaining = limiter.allow(f"ask:{session.device_id}")
        if not allowed:
            raise HTTPException(status_code=429, detail="Rate limit exceeded.")

        cleaned = payload.text.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Text must not be empty.")

        res = brain.ask(cleaned, for_voice=payload.for_voice)
        audit_event(
            action="android_ask",
            actor=session.device_id,
            status="blocked" if res.blocked_sensitive else "ok",
            details={"provider": res.provider, "latency_ms": res.latency_ms},
        )
        return {
            "text": res.text,
            "provider": res.provider,
            "model": res.model,
            "latency_ms": res.latency_ms,
            "blocked_sensitive": res.blocked_sensitive,
            "used_fallback": res.used_fallback,
        }

    @app.get("/api/status")
    async def status(session: DeviceSession = Depends(_require_session)) -> dict[str, object]:
        mem_stats = brain.memory.stats() if brain.memory is not None else None
        return {
            "device_id": session.device_id,
            "ai_provider": settings.ai_provider,
            "memory_stats": mem_stats,
            "automation_enabled": brain.automation is not None,
        }

    @app.post("/api/logout")
    async def logout(authorization: str | None = Header(default=None)) -> dict[str, str]:
        token = _extract_bearer(authorization)
        if not token or not auth.revoke_session(token):
            raise HTTPException(status_code=401, detail="Invalid or expired session token.")
        return {"status": "logged_out"}

    @app.websocket("/ws")
    async def websocket_chat(websocket: WebSocket) -> None:
        token = websocket.query_params.get("token") or _extract_bearer(
            websocket.headers.get("authorization")
        )
        session = auth.verify_session(token) if token else None
        if session is None:
            await websocket.close(code=1008)
            return

        await websocket.accept()
        try:
            while True:
                try:
                    data = await websocket.receive_json()
                except ValueError:
                    await websocket.send_json({"type": "error", "detail": "Invalid JSON payload."})
                    continue

                allowed, _remaining = limiter.allow(f"ws:{session.device_id}")
                if not allowed:
                    await websocket.send_json({"type": "error", "detail": "Rate limit exceeded."})
                    continue

                raw_text = str(data.get("text", "")).strip() if isinstance(data, dict) else ""
                for_voice = bool(data.get("for_voice", True)) if isinstance(data, dict) else True
                if not raw_text:
                    await websocket.send_json({"type": "error", "detail": "Text must not be empty."})
                    continue
                if len(raw_text) > 4000:
                    await websocket.send_json(
                        {"type": "error", "detail": "Text must be 4000 characters or fewer."}
                    )
                    continue

                res = brain.ask(raw_text, for_voice=for_voice)
                await websocket.send_json(
                    {
                        "type": "reply",
                        "text": res.text,
                        "provider": res.provider,
                        "model": res.model,
                        "latency_ms": res.latency_ms,
                        "blocked_sensitive": res.blocked_sensitive,
                    }
                )
        except WebSocketDisconnect:
            return

    return app
