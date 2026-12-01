import unittest
from concurrent.futures import ThreadPoolExecutor
from proxima_agent.web.session_queue import SessionQueue


class SessionQueueTests(unittest.TestCase):
    def test_fifo_and_single_active(self):
        q = SessionQueue()
        a = q.submit({"content": "one", "file_path": "a.png"})
        b = q.submit({"content": "two"})
        self.assertEqual(q.next(), a)
        self.assertIsNone(q.next())
        self.assertTrue(q.complete(a["task_id"]))
        self.assertEqual(q.next(), b)

    def test_priority_preserves_active(self):
        q = SessionQueue()
        a = q.submit({"content": "current"})
        q.next()
        b = q.submit({"content": "queued"})
        c = q.submit({"content": "priority"}, priority=True)
        self.assertEqual(q.snapshot()["active"], a)
        self.assertFalse(q.complete(b["task_id"]))
        q.complete(a["task_id"])
        self.assertEqual(q.next(), c)
        q.complete(c["task_id"])
        self.assertEqual(q.next(), b)

    def test_pause_resume_and_discard(self):
        q = SessionQueue()
        a = q.submit({"content": "one"})
        b = q.submit({"content": "two"})
        q.pause()
        self.assertIsNone(q.next())
        self.assertTrue(q.discard(a["task_id"]))
        q.resume()
        self.assertEqual(q.next(), b)

    def test_conversations_are_independent(self):
        a, b = SessionQueue(), SessionQueue()
        a.submit({"content": "A"})
        b.submit({"content": "B"})
        self.assertEqual(a.next()["content"], "A")
        self.assertEqual(b.next()["content"], "B")
        a.pause()
        self.assertFalse(b.snapshot()["paused"])

    def test_concurrent_submission(self):
        q = SessionQueue()
        with ThreadPoolExecutor(max_workers=8) as pool:
            tasks = list(pool.map(lambda i: q.submit({"content": str(i)}), range(100)))
        self.assertEqual(len(q.snapshot()["pending"]), 100)
        self.assertEqual(len({t["task_id"] for t in tasks}), 100)
        with ThreadPoolExecutor(max_workers=8) as pool:
            active = list(pool.map(lambda _: q.next(), range(8)))
        self.assertEqual(sum(t is not None for t in active), 1)
