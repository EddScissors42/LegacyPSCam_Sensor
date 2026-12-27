"""Skalitz JS (Lite): the Skalitz Engine port that refines the camera pose on the phone (new WebApp)."""
import json
import re
import shutil
import ssl
import subprocess
import tempfile
import unittest
import urllib.request
from pathlib import Path

from webapp.server import SKALITZ_JS_FILES, PhoneWebAppServer, skalitz_js_bundle

REPO = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")


class _LL:
    def __init__(self):
        self.sent = []

    def send_camera_pose(self, seq, proc_ms, w, v, n):
        self.sent.append(list(w))
        return True


def _msg(w, sk, seq, ts, wr=None):
    m = {"t": "cam_pose", "seq": seq, "ts": ts, "procMs": 12.0, "w": w, "v": [0.9] * 33, "n": [0.5] * 66}
    if sk:
        m["sk"] = 1
    if wr is not None:
        m["wr"] = wr
    return m


class TestSkalitzJS(unittest.TestCase):
    @unittest.skipUnless(NODE, "Node.js not installed")
    def test_engine_suite_in_node(self):
        res = subprocess.run([NODE, "--test", str(REPO / "tests" / "js" / "skalitz_js.test.js")],
                             capture_output=True, text=True, timeout=120, cwd=str(REPO))
        self.assertEqual(res.returncode, 0, res.stdout[-3000:] + res.stderr[-2000:])

    def test_bundle_holds_every_module_in_order(self):
        bundle = skalitz_js_bundle()
        self.assertTrue(bundle.startswith("<script>") and bundle.endswith("</script>"))
        self.assertEqual(bundle.count("</script>"), 1, "no module may close the inline script early")
        marks = [bundle.index(f"Skalitz JS (Lite) - {name[:-3]}") for name in SKALITZ_JS_FILES]
        self.assertEqual(marks, sorted(marks))

    def test_served_page_inlines_the_engine_and_every_script_parses(self):
        srv = PhoneWebAppServer(port=0)
        self.assertTrue(srv.start(bind_host="127.0.0.1"))
        try:
            ctx = ssl._create_unverified_context()
            url = f"https://127.0.0.1:{srv.actual_port}/?t={srv.session_token}"
            with urllib.request.urlopen(url, timeout=5.0, context=ctx) as resp:
                body = resp.read().decode("utf-8")
        finally:
            srv.stop()
        self.assertNotIn("<!--__SKALITZ_JS__-->", body)
        self.assertIn("SkalitzJS.Engine", body)
        self.assertIn("requestVideoFrameCallback", body)
        self.assertIn("sk: useSk ? 1 : 0", body)
        if not NODE:
            return
        scripts = re.findall(r"<script>(.*?)</script>", body, re.S)
        self.assertGreaterEqual(len(scripts), 2)
        with tempfile.TemporaryDirectory() as td:
            for i, js in enumerate(scripts):
                f = Path(td) / f"s{i}.js"
                f.write_text(js, encoding="utf-8")
                res = subprocess.run([NODE, "--check", str(f)], capture_output=True, text=True, timeout=30)
                self.assertEqual(res.returncode, 0, res.stderr[-2000:])

    def test_a_refined_pose_skips_the_pc_filter(self):
        srv = PhoneWebAppServer(port=0)
        slot = srv.slots[0]
        slot.ll_client = _LL()
        still, moved = [0.1, -0.4, 0.0] * 33, [0.6, -0.4, 0.0] * 33
        srv._process_phone_message(slot, _msg(still, True, 1, 1000.0))
        srv._process_phone_message(slot, _msg(moved, True, 2, 1033.0))
        self.assertEqual(slot.ll_client.sent[-1], moved, "already refined on the phone: sent as is")
        # An older page (no sk) still goes through the PC filter, which holds a one-frame jump
        slot2 = srv.slots[1]
        slot2.ll_client = _LL()
        srv._process_phone_message(slot2, _msg(still, False, 1, 1000.0))
        srv._process_phone_message(slot2, _msg(moved, False, 2, 1033.0))
        self.assertNotEqual(slot2.ll_client.sent[-1], moved)

    def test_pose_recording_writes_points_only(self):
        srv = PhoneWebAppServer(port=0)
        slot = srv.slots[0]
        slot.ll_client = _LL()
        with tempfile.TemporaryDirectory() as td:
            srv.pose_record = True
            srv._pose_rec_path = Path(td) / "webapp_pose_test.jsonl"
            raw = [0.2, -0.4, 0.1] * 33
            srv._process_phone_message(slot, _msg([0.1, -0.4, 0.0] * 33, True, 7, 1234.0, wr=raw))
            rows = [json.loads(ln) for ln in srv._pose_rec_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]), {"slot", "seq", "ts", "procMs", "sk", "w", "wr", "v"})
        self.assertEqual(rows[0]["wr"], raw)
        self.assertEqual(rows[0]["sk"], 1)


if __name__ == "__main__":
    unittest.main()
