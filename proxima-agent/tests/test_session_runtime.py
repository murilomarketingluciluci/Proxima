import unittest
from unittest.mock import AsyncMock, Mock
from proxima_agent.web.session_runtime import SessionRuntime


class SessionRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_stale_approval(self):
        runtime = SessionRuntime("conversation-a", AsyncMock())
        runtime._pipe = Mock()
        task = runtime.queue.submit({"content": "task"})
        runtime.queue.next()
        runtime._pending_request = {"task_id": task["task_id"], "request_id": "request-a"}
        self.assertFalse(await runtime.input("y", task["task_id"], "wrong"))
        self.assertFalse(await runtime.input("y", "other-task", "request-a"))
        runtime._pipe.send.assert_not_called()
        self.assertTrue(await runtime.input("y", task["task_id"], "request-a"))
        self.assertFalse(await runtime.input("y", task["task_id"], "request-a"))
        runtime._pipe.send.assert_called_once()

    async def test_cancel_is_local(self):
        a = SessionRuntime("a", AsyncMock())
        b = SessionRuntime("b", AsyncMock())
        for runtime in (a, b):
            runtime.queue.submit({"content": runtime.conversation_id})
            runtime.queue.next()
            runtime._pipe = Mock()
        await a.cancel()
        a._pipe.send.assert_called_once_with({"type": "cancel"})
        b._pipe.send.assert_not_called()
        self.assertTrue(a.queue.snapshot()["paused"])
        self.assertFalse(b.queue.snapshot()["paused"])
        self.assertTrue(b.running)

    async def test_public_queue_excludes_private_configuration(self):
        emit = AsyncMock()
        runtime = SessionRuntime("a", emit)
        runtime.queue.submit({"content": "task", "config": {"api_key": "test-private-value"}})
        await runtime.publish_queue()
        event = emit.await_args.args[0]
        self.assertEqual(event["conversation_id"], "a")
        self.assertNotIn("config", event["pending"][0])
        self.assertNotIn("test-private-value", str(event))

    async def test_replays_pending_request(self):
        runtime = SessionRuntime("a", AsyncMock())
        socket = AsyncMock()
        runtime._pending_request = {"type": "approval_request", "task_id": "t", "request_id": "r"}
        await runtime.replay_request(socket)
        socket.send_json.assert_awaited_once_with({"type": "approval_request", "task_id": "t", "request_id": "r", "conversation_id": "a"})


# Spawn-safe worker fixture: no provider calls, external actions or user data.
def simulated_worker(connection, conversation_id):
    import os
    active = None
    counter = 0
    try:
        while True:
            cmd = connection.recv()
            kind = cmd["type"]
            if kind == "run":
                active = cmd["task"]
                counter += 1
                connection.send({"type": "test_started", "task_id": active["task_id"], "pid": os.getpid(), "counter": counter, "content": active["content"]})
            elif kind == "cancel" and active:
                connection.send({"type": "worker_complete", "task_id": active["task_id"], "cancelled": True})
                active = None
            elif kind == "shutdown":
                break
    finally:
        connection.close()


class MultiprocessRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_processes_and_independent_cancellation(self):
        import asyncio
        events_a, events_b = [], []
        async def emit_a(event): events_a.append(event)
        async def emit_b(event): events_b.append(event)
        a = SessionRuntime("a", emit_a, worker_target=simulated_worker)
        b = SessionRuntime("b", emit_b, worker_target=simulated_worker)
        async def wait_for(predicate):
            for _ in range(250):
                if predicate(): return
                await asyncio.sleep(0.04)
            self.fail("Timed out waiting for worker event")
        try:
            await asyncio.gather(a.submit({"content": "A1"}), b.submit({"content": "B1"}))
            await wait_for(lambda: any(e["type"] == "test_started" for e in events_a) and any(e["type"] == "test_started" for e in events_b))
            first_a = next(e for e in events_a if e["type"] == "test_started")
            first_b = next(e for e in events_b if e["type"] == "test_started")
            self.assertNotEqual(first_a["pid"], first_b["pid"])
            self.assertEqual(first_a["counter"], 1)
            self.assertEqual(first_b["counter"], 1)
            await a.submit({"content": "A2"})
            await a.cancel()
            await wait_for(lambda: not a.running)
            self.assertTrue(b.running)
            self.assertEqual(len(a.queue.snapshot()["pending"]), 1)
            await a.resume()
            await wait_for(lambda: any(e.get("content") == "A2" for e in events_a if e["type"] == "test_started"))
            second_a = next(e for e in events_a if e.get("content") == "A2" and e["type"] == "test_started")
            self.assertEqual(second_a["pid"], first_a["pid"])
            self.assertEqual(second_a["counter"], 2)
            self.assertFalse(any(e.get("conversation_id") != "b" for e in events_b))
            print("Verified independent process IDs:", first_a["pid"], first_b["pid"])
            await a.cancel()
            await b.cancel()
            await wait_for(lambda: not a.running and not b.running)
        finally:
            self.assertTrue(await a.close())
            self.assertTrue(await b.close())
