"""Independent FIFO task queues for conversation runtimes."""
from collections import deque
from threading import RLock
from uuid import uuid4


class SessionQueue:
    def __init__(self):
        self._lock = RLock()
        self._pending = deque()
        self._active = None
        self._paused = False

    def submit(self, payload, priority=False):
        with self._lock:
            task = dict(payload)
            task["task_id"] = uuid4().hex
            if priority:
                self._pending.appendleft(task)
            else:
                self._pending.append(task)
            return dict(task)

    def next(self):
        with self._lock:
            if self._paused or self._active is not None or not self._pending:
                return None
            self._active = self._pending.popleft()
            return dict(self._active)

    def complete(self, task_id):
        with self._lock:
            if self._active is None or self._active["task_id"] != task_id:
                return False
            self._active = None
            return True

    def pause(self):
        with self._lock:
            self._paused = True

    def resume(self):
        with self._lock:
            self._paused = False

    def discard(self, task_id):
        with self._lock:
            for task in self._pending:
                if task["task_id"] == task_id:
                    self._pending.remove(task)
                    return True
            return False

    def snapshot(self):
        with self._lock:
            return {"active": dict(self._active) if self._active else None,
                    "pending": [dict(task) for task in self._pending],
                    "paused": self._paused}
