"""Conversation-local agent runtime, communicating through a private pipe."""
import threading
from uuid import uuid4
from .agent_bridge import WebConsole, _default_api_url, _default_api_key


def run_worker(connection, conversation_id):
    import os
    os.environ["PROXIMA_SESSION_ID"] = conversation_id
    from openai import OpenAI
    from ..agent import run_agent_loop, reset_session
    from ..permissions import PermissionMode
    from ..config import get_agent_byok_key
    from . import db

    send_lock = threading.Lock()
    closing = threading.Event()
    messages = []
    active = None
    current_task = None
    pending_request = None
    request_lock = threading.Lock()

    def emit(data):
        with send_lock:
            connection.send(dict(data, conversation_id=conversation_id))

    class PipeConsole(WebConsole):
        def __init__(self):
            super().__init__(None, None)
            self.conversation_id = conversation_id

        def _send_sync(self, data):
            nonlocal pending_request
            if self.is_disconnected:
                return
            event = dict(data, task_id=current_task)
            if event.get("type") in ("approval_request", "input_request", "suggest_request"):
                with request_lock:
                    pending_request = uuid4().hex
                    event["request_id"] = pending_request
            emit(event)

    console = PipeConsole()

    def work(task):
        nonlocal pending_request
        result = None
        client = None
        try:
            config = task["config"]
            mode = PermissionMode(task.get("mode", "smart"))
            model = config.get("model", "auto")
            provider = model.split(":", 1)[0]
            key = get_agent_byok_key(provider) if provider != "auto" else None
            client = OpenAI(base_url=config.get("api_url") or _default_api_url(),
                            api_key=config.get("api_key") or _default_api_key(),
                            default_headers={"X-Provider-Key": key} if key else None)
            if not messages:
                for item in db.get_messages(conversation_id):
                    if item.get("role") in ("user", "assistant", "system"):
                        messages.append({"role": item["role"], "content": item["content"]})
            metadata = {"task_id": task["task_id"], "file_names": task.get("file_names", [])}
            db.save_message(conversation_id, "user", task["content"], metadata=metadata)
            console.send_event("user_message", content=task["content"], file_names=metadata["file_names"])
            console.send_status(running=True, model=model, mode=mode.value)
            result = run_agent_loop(client=client, config=config,
                                    user_message=task["content"], messages=messages,
                                    console=console, permission_mode=mode,
                                    file_path=task.get("file_path"),
                                    conversation_id=conversation_id)
            if result:
                db.save_message(conversation_id, "assistant", str(result))
        except Exception as exc:
            console.send_error(str(exc))
        finally:
            with request_lock:
                pending_request = None
            if client is not None:
                client.close()
            emit({"type": "worker_complete", "task_id": task["task_id"],
                  "cancelled": console.is_cancelled})

    try:
        while not closing.is_set():
            command = connection.recv()
            kind = command.get("type")
            if kind == "run":
                if active is not None:
                    active.join()
                console.reset_cancel()
                current_task = command["task"]["task_id"]
                with request_lock:
                    pending_request = None
                active = threading.Thread(target=work, args=(command["task"],), daemon=True)
                active.start()
            elif kind == "input":
                with request_lock:
                    if (pending_request is not None and command.get("request_id") == pending_request
                            and command.get("task_id") == current_task and not console.is_cancelled):
                        pending_request = None
                        console.receive_input(str(command.get("value", "")))
            elif kind == "cancel":
                with request_lock:
                    pending_request = None
                console.cancel()
            elif kind == "shutdown":
                console.cancel()
                closing.set()
    except (EOFError, BrokenPipeError):
        console.cancel()
    finally:
        if active is not None:
            active.join()
        reset_session()
        connection.close()
