import os
import sys
import tempfile
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch
import importlib
attachment = importlib.import_module("proxima_agent.tools.attach")


class AttachmentIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = patch.dict(os.environ, {"PROXIMA_DATA_DIR": self.tmp.name, "PROXIMA_SESSION_ID": "session-a"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.a = Path(self.tmp.name) / "a.txt"
        self.b = Path(self.tmp.name) / "b.txt"
        self.a.write_text("attachment A")
        self.b.write_text("attachment B")

    def test_sessions_do_not_consume_each_others_attachments(self):
        attachment.attach(str(self.a))
        with patch.dict(os.environ, {"PROXIMA_SESSION_ID": "session-b"}):
            self.assertIsNone(attachment.consume_pending())
            attachment.attach(str(self.b))
        self.assertEqual(attachment.consume_pending(), str(self.a))
        with patch.dict(os.environ, {"PROXIMA_SESSION_ID": "session-b"}):
            self.assertEqual(attachment.consume_pending(), str(self.b))

    def test_clear_is_session_local(self):
        attachment.attach(str(self.a))
        with patch.dict(os.environ, {"PROXIMA_SESSION_ID": "session-b"}):
            attachment.attach(str(self.b))
            attachment.clear_pending()
        self.assertEqual(attachment.consume_pending(), str(self.a))

    def test_session_id_cannot_escape_storage(self):
        with patch.dict(os.environ, {"PROXIMA_SESSION_ID": "../../unsafe"}):
            slot = Path(attachment._slot_path()).resolve()
            self.assertTrue(slot.is_relative_to(Path(self.tmp.name).resolve()))

    def test_child_process_inherits_session(self):
        env = dict(os.environ)
        result = subprocess.run([sys.executable, "-B", "-c", "import sys; from proxima_agent.tools.attach import attach; attach(sys.argv[1])", str(self.a)], env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(attachment.consume_pending(), str(self.a))
