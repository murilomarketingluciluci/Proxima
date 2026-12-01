"""Process isolation and task scheduling for independent conversations."""
import asyncio
import multiprocessing
from .session_queue import SessionQueue
from .isolated_worker import run_worker


class SessionRuntime:
    def __init__(self, conversation_id, emit, worker_target=run_worker):
        self.conversation_id = conversation_id
        self.emit = emit
        self._worker_target = worker_target
        self.queue = SessionQueue()
        self._process = None
        self._pipe = None
        self._reader = None
        self._closed = False
        self._pending_request = None
        self._lock = asyncio.Lock()

    @property
    def running(self):
        return self.queue.snapshot()["active"] is not None

    async def publish(self, event):
        await self.emit(dict(event, conversation_id=self.conversation_id))

    async def publish_queue(self):
        snapshot = self.queue.snapshot()
        def public_task(task):
            return {k: task.get(k) for k in ("task_id", "content", "file_path", "file_names", "mode")}
        await self.publish({"type": "queue_update", "active": public_task(snapshot["active"]) if snapshot["active"] else None,
                            "pending": [public_task(t) for t in snapshot["pending"]], "paused": snapshot["paused"]})

    async def submit(self, payload, interrupt=False):
        async with self._lock:
            if self._closed:
                raise RuntimeError("Session is closed")
            task = self.queue.submit(payload, priority=interrupt)
            if interrupt and self.running and self._pipe is not None:
                self._pending_request = None
                self._pipe.send({"type": "cancel"})
            await self.publish_queue()
            await self._dispatch()
            return task["task_id"]

    async def _dispatch(self):
        if self._closed or self.running:
            return
        snapshot = self.queue.snapshot()
        if snapshot["paused"] or not snapshot["pending"]:
            return
        if self._process is None or not self._process.is_alive():
            if self._pipe is not None:
                self._pipe.close()
            if self._process is not None:
                self._process.join(timeout=0)
                self._process.close()
            ctx = multiprocessing.get_context("spawn")
            parent, child = ctx.Pipe()
            process = ctx.Process(target=self._worker_target, args=(child, self.conversation_id), name="proxima-session-" + self.conversation_id[:12])
            try:
                process.start()
            except Exception:
                parent.close()
                raise
            finally:
                child.close()
            self._process, self._pipe = process, parent
            self._reader = asyncio.create_task(self._read(parent, process))
        task = self.queue.next()
        if task is not None:
            try:
                self._pipe.send({"type": "run", "task": task})
            except Exception:
                self.queue.complete(task["task_id"])
                raise
            await self.publish_queue()

    async def _read(self, pipe, process):
        try:
            while not self._closed and pipe is self._pipe:
                while pipe.poll():
                    event = pipe.recv()
                    if event.get("type") == "worker_complete":
                        async with self._lock:
                            if self.queue.complete(event.get("task_id")):
                                self._pending_request = None
                                await self.publish({"type": "agent_done", "cancelled": event.get("cancelled", False)})
                                await self.publish_queue()
                                await self._dispatch()
                                await self.publish({"type": "status", "running": self.running})
                    else:
                        async with self._lock:
                            active = self.queue.snapshot()["active"]
                            if not active or event.get("task_id") != active["task_id"]:
                                continue
                            if event.get("type") in ("approval_request", "input_request", "suggest_request"):
                                self._pending_request = dict(event)
                            await self.publish(event)
                if not process.is_alive():
                    break
                await asyncio.sleep(0.04)
        except (EOFError, OSError):
            pass
        finally:
            async with self._lock:
                if not self._closed and pipe is self._pipe and not process.is_alive():
                    active = self.queue.snapshot()["active"]
                    if active:
                        self.queue.complete(active["task_id"])
                        self.queue.pause()
                        await self.publish({"type": "error", "message": "Session worker stopped unexpectedly. Remaining tasks are paused."})
                        await self.publish_queue()
                        await self.publish({"type": "status", "running": False})

    async def cancel(self):
        async with self._lock:
            self.queue.pause()
            self._pending_request = None
            if self.running and self._pipe is not None:
                self._pipe.send({"type": "cancel"})
            await self.publish_queue()

    async def pause(self):
        async with self._lock:
            self.queue.pause()
            await self.publish_queue()

    async def resume(self):
        async with self._lock:
            self.queue.resume()
            await self._dispatch()
            await self.publish_queue()

    async def discard(self, task_id):
        async with self._lock:
            removed = self.queue.discard(task_id)
            await self.publish_queue()
            return removed

    async def input(self, value, task_id=None, request_id=None):
        async with self._lock:
            request = self._pending_request
            if (self.running and self._pipe is not None and request is not None
                    and request.get("task_id") == task_id and request.get("request_id") == request_id):
                self._pending_request = None
                self._pipe.send({"type": "input", "value": value, "task_id": task_id, "request_id": request_id})
                return True
            return False

    async def replay_request(self, socket):
        async with self._lock:
            if self._pending_request is not None:
                await socket.send_json(dict(self._pending_request, conversation_id=self.conversation_id))

    async def close(self):
        async with self._lock:
            self._closed = True
            if self._pipe is not None:
                try:
                    self._pipe.send({"type": "shutdown"})
                except (OSError, EOFError):
                    pass
        if self._process is not None:
            await asyncio.to_thread(self._process.join, 5)
            if self._process.is_alive():
                return False
            self._process.close()
            self._process = None
        if self._reader is not None:
            await self._reader
        if self._pipe is not None:
            self._pipe.close()
        return True
