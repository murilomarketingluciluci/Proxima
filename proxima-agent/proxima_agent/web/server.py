"""Proxima — Web Server.
FastAPI server handling WebSocket communication and REST APIs for the Web UI.
"""
import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse, unquote
import httpx

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from . import db
from .agent_bridge import WebConsole, AgentRunner
from .session_runtime import SessionRuntime


_STATIC_DIR = Path(__file__).parent / "static"



_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


def _is_loopback_origin(origin: str) -> bool:
    if not origin:
        return False
    try:
        host = urlparse(origin).hostname
    except Exception:
        return False
    return host in _LOOPBACK_HOSTS


def _origin_allowed(origin: str | None, expected_port: int | None = None) -> bool:
    if not origin:
        return True
    if not _is_loopback_origin(origin):
        return False
    if expected_port is not None:
        try:
            parsed = urlparse(origin)
            origin_port = parsed.port
            if origin_port is None:
                origin_port = 443 if parsed.scheme == "https" else 80
            if origin_port != expected_port:
                return False
        except Exception:
            return False
    return True


def _gateway_url() -> str:
    try:
        from ..config import DEFAULT_API_URL
        return DEFAULT_API_URL
    except Exception:
        return "http://127.0.0.1:3210/v1"



@asynccontextmanager
async def _lifespan(app: "FastAPI"):
    db.init_db()
    yield



app = FastAPI(title="Proxima Agent", docs_url=None, redoc_url=None, lifespan=_lifespan)



@app.middleware("http")
async def _origin_guard(request: Request, call_next):
    if not _origin_allowed(request.headers.get("origin"), request.url.port):
        return JSONResponse(
            status_code=403,
            content={"error": "Cross-origin requests are not allowed"},
        )
    return await call_next(request)


_active_ws: WebSocket | None = None
_active_console: WebConsole | None = None
_agent_runner = AgentRunner()
_ws_lock = asyncio.Lock()



async def check_gateway_health(api_url: str, api_key: str | None = None) -> bool:
    try:
        base = api_url.rstrip("/")
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        # Try /models endpoint (standard OpenAI-compat)
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{base}/models", headers=headers)
            return r.status_code == 200
    except Exception:
        return False


try:
    _STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
except Exception as _static_err:
    print(f"[web] Static files unavailable: {_static_err}")



def _serve_index() -> HTMLResponse:
    index_path = _STATIC_DIR / "index.html"
    try:
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return HTMLResponse(
            content="<h1>Proxima Web UI not installed</h1>"
                    "<p><code>static/index.html</code> is missing from this build.</p>",
            status_code=500,
        )
    except OSError as e:
        return HTMLResponse(
            content=f"<h1>Proxima Web UI error</h1><p>Could not read index.html: {e}</p>",
            status_code=500,
        )


@app.get("/")
async def root():
    return _serve_index()


@app.get("/c/{conv_id}")
async def serve_chat(conv_id: str):
    return _serve_index()



@app.get("/api/status")
async def get_status():
    active = sum(1 for runtime in _runtimes.values() if runtime.running)
    return {
        "connected": any(bool(sockets) for sockets in _subscribers.values()),
        "agent_running": active > 0,
        "active_sessions": active,
        "session_count": len(_runtimes),
    }


@app.get("/api/config")
async def get_config():
    from ..config import load_config
    return load_config()


@app.post("/api/config")
async def update_config(data: dict):
    from ..config import load_config, save_config
    config = load_config()
    config.update(data)
    save_config(config)
    
    # Check gateway health with new settings and push to active websocket if open
    global _active_ws
    if _active_ws is not None:
        gateway_ok = await check_gateway_health(
            config.get("api_url") or _gateway_url(),
            config.get("api_key")
        )
        try:
            await _active_ws.send_json({
                "type": "status",
                "connected": gateway_ok,
                "model": config.get("model", "auto"),
            })
        except Exception:
            pass
            
    return {"status": "ok"}


@app.get("/api/conversations")
async def list_conversations():
    return db.list_conversations()


@app.get("/api/conversations/{conv_id}")
async def get_conversation(conv_id: str):
    messages = db.get_messages(conv_id)
    executions = db.get_executions(conv_id)
    return {"messages": messages, "executions": executions}


@app.delete("/api/conversations/{conv_id}")
async def delete_conversation(conv_id: str):
    db.delete_conversation(conv_id)
    return {"status": "deleted"}


@app.post("/api/conversations/{conv_id}/pin")
async def pin_conversation(conv_id: str, data: dict):
    is_pinned = data.get("is_pinned", False)
    db.set_pinned(conv_id, is_pinned)
    return {"status": "ok", "is_pinned": is_pinned}


@app.post("/api/conversations/{conv_id}/folder")
async def folder_conversation(conv_id: str, data: dict):
    folder_name = data.get("folder_name")
    db.set_folder(conv_id, folder_name)
    return {"status": "ok", "folder_name": folder_name}


@app.post("/api/conversations/{conv_id}/title")
async def update_conversation_title(conv_id: str, data: dict):
    title = data.get("title")
    if not title:
        return JSONResponse(status_code=400, content={"detail": "Title is required"})
    db.update_conversation_title(conv_id, title)
    return {"status": "ok", "title": title}


@app.get("/api/history")
async def get_history():
    return db.list_conversations(limit=100)


@app.get("/api/file")
async def get_workspace_file(path: str):
    p = Path(path)
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    else:
        p = p.resolve()

    from .. import config as _config
    try:
        workspace = Path(_config.get_workspace_dir()).resolve()
    except Exception:
        workspace = Path.cwd().resolve()
    home_proxima = (Path.home() / ".proxima-agent").resolve()
    cwd = Path.cwd().resolve()

    def _within(base: Path) -> bool:
        return p == base or base in p.parents

    if not (_within(workspace) or _within(home_proxima) or _within(cwd)):
        return JSONResponse(status_code=403, content={"error": "Access denied"})

    name_l = p.name.lower()
    _BLOCKED_SUFFIXES = {".key", ".pem", ".env", ".sqlite", ".sqlite3"}
    _BLOCKED_NAMES = {"byok.json", "keys.json", ".env"}
    if (
        ".db" in name_l
        or ".sqlite" in name_l
        or p.suffix.lower() in _BLOCKED_SUFFIXES
        or name_l in _BLOCKED_NAMES
    ):
        return JSONResponse(status_code=403, content={"error": "Access denied"})

    if not p.exists() or not p.is_file():
        return JSONResponse(status_code=404, content={"error": "File not found"})
        
    return FileResponse(p)



_UPLOAD_DIR = Path.home() / ".proxima-agent" / "uploads"
_MAX_UPLOAD_SIZE = 25 * 1024 * 1024


@app.post("/api/upload")
async def upload_file(request: Request):
    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    content = await request.body()
    if len(content) > _MAX_UPLOAD_SIZE:
        return JSONResponse(
            status_code=413,
            content={"error": f"File too large ({len(content) / 1024 / 1024:.1f} MB). Max is 25 MB."},
        )
    if len(content) == 0:
        return JSONResponse(status_code=400, content={"error": "File is empty."})

    filename = unquote(request.headers.get("x-filename", "file"))
    ext = Path(filename).suffix or ""
    dest = _UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    dest.write_bytes(content)

    return {"path": str(dest.resolve()), "name": filename, "size": len(content)}




@app.get("/api/byok/keys")
async def byok_list_keys():
    from ..config import list_agent_byok_keys, get_agent_byok_model
    keys = list_agent_byok_keys()
    result = {}
    for provider, configured in keys.items():
        entry = {"configured": configured}
        if configured:
            model = get_agent_byok_model(provider)
            if model:
                entry["model"] = model
        result[provider] = entry
    return result


@app.post("/api/byok/keys")
async def byok_save_key(data: dict):
    from ..config import save_agent_byok_key
    provider = data.get("provider", "").lower().strip()
    key = data.get("key", "").strip()
    if not provider or not key:
        return JSONResponse(status_code=400, content={"error": "provider and key required"})
    try:
        save_agent_byok_key(provider, key)
        return {"status": "ok", "provider": provider}
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


@app.delete("/api/byok/keys/{provider}")
async def byok_remove_key(provider: str):
    from ..config import remove_agent_byok_key
    try:
        remove_agent_byok_key(provider.lower().strip())
        return {"status": "ok", "provider": provider}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


@app.get("/api/models")
async def get_gateway_models():
    try:
        from ..config import load_config as _lc, DEFAULT_API_URL as _default_gw
        _cfg = _lc()
        gateway_url = (_cfg.get("api_url") or _default_gw).rstrip("/")
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{gateway_url}/models")
            if r.status_code == 200:
                payload = r.json()
                rows = payload.get("data", [])
                payload["data"] = [m for m in rows if isinstance(m, dict) and m.get("status") == "enabled"]
                return payload
    except Exception as e:
        return {"data": [], "error": str(e)}
    return {"data": []}


@app.get("/api/byok/models")
async def byok_get_models():
    from ..config import (
        list_agent_byok_keys, get_agent_byok_model,
        BYOK_VALID_PROVIDERS,
    )

    PROVIDER_NAMES = {
        "chatgpt": "OpenAI", "claude": "Anthropic", "gemini": "Gemini AI",
        "perplexity": "Perplexity", "deepseek": "DeepSeek", "groq": "Groq",
        "xai": "xAI (Grok)", "openrouter": "OpenRouter", "together": "Together AI",
        "fireworks": "Fireworks", "mistral": "Mistral", "nvidia": "NVIDIA NIM",
    }

    global_models = []
    global_enabled = False
    try:
        from ..config import load_config as _lc, DEFAULT_API_URL as _default_gw
        _cfg = _lc()
        gateway_url = (_cfg.get("api_url") or _default_gw).rstrip("/")
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{gateway_url}/byok/models")
            if r.status_code == 200:
                data = r.json()
                global_enabled = data.get("enabled", False)
                global_models = data.get("models", [])
    except Exception:
        pass

    local_keys = list_agent_byok_keys()
    local_models = []
    for provider in BYOK_VALID_PROVIDERS:
        if local_keys.get(provider):
            local_models.append({
                "id": provider,
                "name": PROVIDER_NAMES.get(provider, provider),
                "model": get_agent_byok_model(provider) or "auto",
                "source": "local",
            })

    seen = {m["id"] for m in local_models}
    for gm in global_models:
        if not isinstance(gm, dict):
            continue
        gid = gm.get("id")
        if not isinstance(gid, str) or not gid or gid in seen:
            continue
        gm["source"] = "global"
        seen.add(gid)
        local_models.append(gm)

    return {
        "global_enabled": global_enabled,
        "models": local_models,
        "has_local": any(local_keys.values()),
    }


@app.post("/api/byok/model")
async def byok_save_model(data: dict):
    from ..config import save_agent_byok_model
    provider = data.get("provider", "").lower().strip()
    model_id = data.get("model_id", "").strip()
    if not provider:
        return JSONResponse(status_code=400, content={"error": "provider required"})
    save_agent_byok_model(provider, model_id)
    return {"status": "ok", "provider": provider, "model": model_id or "auto"}



_runtimes = {}
_subscribers = {}


async def _publish_conversation(event):
    conversation_id = event.get("conversation_id")
    for socket in tuple(_subscribers.get(conversation_id, ())):
        try:
            await socket.send_json(event)
        except Exception:
            _subscribers.get(conversation_id, set()).discard(socket)


def _runtime(conversation_id):
    if conversation_id not in _runtimes:
        _runtimes[conversation_id] = SessionRuntime(conversation_id, _publish_conversation)
    return _runtimes[conversation_id]


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    if not _origin_allowed(ws.headers.get("origin"), ws.url.port):
        await ws.close(code=1008)
        return
    await ws.accept()
    from ..config import load_config
    config = load_config()
    selected = None
    gateway_ok = await check_gateway_health(config.get("api_url") or _gateway_url(), config.get("api_key"))
    await ws.send_json({"type": "status", "connected": gateway_ok, "running": False,
                        "model": config.get("model", "auto"), "mode": config.get("permission_mode", "smart")})

    async def subscribe(cid):
        nonlocal selected
        if not cid or not isinstance(cid, str):
            return None
        if selected and selected != cid:
            _subscribers.get(selected, set()).discard(ws)
        selected = cid
        _subscribers.setdefault(cid, set()).add(ws)
        runtime = _runtime(cid)
        await runtime.publish_queue()
        await ws.send_json({"type": "status", "running": runtime.running, "conversation_id": cid})
        await runtime.replay_request(ws)
        return runtime

    try:
        while True:
            try:
                msg = json.loads(await ws.receive_text())
            except (ValueError, TypeError):
                continue
            if not isinstance(msg, dict):
                continue
            kind = msg.get("type")
            try:
                if kind == "subscribe":
                    await subscribe(msg.get("conversation_id"))
                    continue
                if kind == "new_session":
                    if selected:
                        _subscribers.get(selected, set()).discard(ws)
                    selected = None
                    await ws.send_json({"type": "session_reset", "conversation_id": None})
                    continue
                if kind in ("set_model", "set_mode", "set_multi_agent"):
                    key = {"set_model": "model", "set_mode": "permission_mode", "set_multi_agent": "multi_agent"}[kind]
                    field = {"set_model": "model", "set_mode": "mode", "set_multi_agent": "enabled"}[kind]
                    value = msg.get(field)
                    config[key] = value
                    await ws.send_json({"type": "status", "mode" if key == "permission_mode" else key: value})
                    continue
                if kind == "message":
                    content = str(msg.get("content") or "").strip()
                    if not content:
                        continue
                    model = msg.get("model") or config.get("model", "auto")
                    mode = msg.get("mode") or config.get("permission_mode", "smart")
                    if mode not in ("smart", "suggest", "full_auto"):
                        raise ValueError("Invalid permission mode")
                    catalogue = await get_gateway_models()
                    allowed = {m.get("id") for m in catalogue.get("data", []) if m.get("status") == "enabled"}
                    allowed.discard("auto")
                    allowed.discard("all")
                    allowed.discard(None)
                    if not allowed or (model != "auto" and model not in allowed):
                        raise ValueError("Model unavailable or disabled in Proxima")
                    cid = msg.get("conversation_id") or selected
                    if not cid:
                        cid = db.create_conversation(model=model, mode=mode)
                        db.update_conversation_title(cid, content[:80].replace("\n", " "))
                        await ws.send_json({"type": "session_init", "conversation_id": cid})
                    runtime = await subscribe(cid)
                    if runtime is None:
                        raise ValueError("Invalid conversation")
                    temporary_chat = msg.get("temporary_chat") is True
                    if temporary_chat and model.split(":", 1)[0] != "chatgpt":
                        raise ValueError("Temporary Chat requires an explicit ChatGPT model")
                    task_config = dict(config, model=model, temporary_chat=temporary_chat)
                    if msg.get("thinking_level"):
                        task_config["thinking_level"] = msg["thinking_level"]
                    await runtime.submit({"content": content, "config": task_config,
                                          "mode": mode, "file_path": msg.get("file_path"),
                                          "file_names": [name for name in msg.get("file_names", []) if isinstance(name, str)][:1]},
                                         interrupt=msg.get("delivery") == "interrupt")
                    continue
                cid = msg.get("conversation_id") or selected
                runtime = _runtimes.get(cid)
                if runtime is None or cid != selected:
                    continue
                if kind == "stop":
                    active = runtime.queue.snapshot()["active"]
                    requested_task = msg.get("task_id")
                    if requested_task and (not active or active["task_id"] != requested_task):
                        continue
                    await runtime.cancel()
                elif kind == "pause":
                    await runtime.pause()
                elif kind == "resume":
                    await runtime.resume()
                elif kind == "discard_task":
                    await runtime.discard(msg.get("task_id"))
                elif kind == "approve":
                    await runtime.input("y" if msg.get("approved") else "n", msg.get("task_id"), msg.get("request_id"))
                elif kind in ("input_response", "suggest_choice"):
                    await runtime.input(msg.get("value", msg.get("choice", "")), msg.get("task_id"), msg.get("request_id"))
            except Exception as exc:
                await ws.send_json({"type": "error", "message": str(exc), "conversation_id": selected})
    except WebSocketDisconnect:
        pass
    finally:
        if selected:
            _subscribers.get(selected, set()).discard(ws)


def run_server(host: str = None, port: int = None):
    import uvicorn
    if host is None or port is None:
        try:
            from ..config import load_config, WEB_UI_HOST, WEB_UI_PORT
            cfg = load_config()
            host = host or WEB_UI_HOST
            port = port or cfg.get("port") or WEB_UI_PORT
        except Exception:
            host = host or "127.0.0.1"
            port = port or 8500
    print(f"\n  Proxima Agent Web UI")
    print(f"  > http://{host}:{port}")
    print(f"  > Press Ctrl+C to stop\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
