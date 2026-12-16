import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from minepilot.dashboard import serve


class ControlsTests(unittest.TestCase):
    def test_local_controls_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            server = serve(path, 0)
            base = "http://127.0.0.1:" + str(server.server_port)

            def post(action, origin=base):
                req = urllib.request.Request(
                    base + "/api/" + action, method="POST", headers={"Origin": origin}
                )
                with urllib.request.urlopen(req, timeout=2) as reply:
                    self.assertEqual(reply.status, 204)

            try:
                with self.assertRaises(urllib.error.HTTPError) as error:
                    post("stop", "https://example.org")
                self.assertEqual(error.exception.code, 403)
                self.assertFalse((path / "STOP").exists())
                post("pause")
                with urllib.request.urlopen(base + "/api/state", timeout=2) as r:
                    self.assertTrue(json.load(r)["paused"])
                post("resume")
                self.assertFalse((path / "PAUSE").exists())
                post("stop")
                self.assertTrue((path / "STOP").exists())
            finally:
                server.shutdown()
                server.server_close()
