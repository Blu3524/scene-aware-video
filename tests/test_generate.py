"""Test the ComfyUI adapter against a tiny local HTTP double with no models."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "skills/scene-aware-video/scripts/generate.py"
VIDEO = b"\0\0\0\x18ftypisom" + b"test payload"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data):
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self.server.posts.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        self.send(b'{"prompt_id":"shot-2"}')

    def do_GET(self):
        self.server.gets.append(self.path)
        if self.path == "/history/shot-2":
            item = dict(type="output", filename="take 2.mp4", subfolder=self.server.subfolder)
            self.send(json.dumps({"shot-2": {"outputs": {"9": {"images": [item]}}}}).encode())
        elif self.server.redirect:
            self.send_response(302)
            self.send_header("Location", "/another")
            self.end_headers()
        else:
            self.send(VIDEO)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        shot = dict(range_s=[2, 4], picture="A corridor", space="hall", ambience="Rain",
                    lines=["2–3s | Man | Hello there | quiet"], mix_hint="Keep reflections.")
        plan = dict(timebase="Absolute", listener="Door", shots=[{}, shot])
        graph = {"6": dict(class_type="CLIPTextEncode", inputs=dict(text="old", clip=["7", 0])),
                 "8": dict(class_type="LoadImage", inputs=dict(image="reference.png"))}
        for name, data in [("plan.json", plan), ("graph.json", graph)]:
            (self.root / name).write_text(json.dumps(data), encoding="utf-8")
        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.server.posts, self.server.gets = [], []
        self.server.redirect, self.server.subfolder = False, "shots"
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def invoke(self, name, *options, valid=True):
        command = [sys.executable, str(SCRIPT), "plan.json", "graph.json", name, "--shot", "2",
                   "--node", "6", "--port", str(self.server.server_port), *options]
        result = subprocess.run(command, cwd=self.root, capture_output=True, timeout=8)
        self.assertEqual(result.returncode == 0, valid, result.stderr)
        return self.root / name

    def test_preview_then_run(self):
        job = json.loads(self.invoke("job.json").read_text(encoding="utf-8"))
        self.assertEqual(self.server.posts, [])
        graph = job["prompt"]
        for token in ["corridor", "Hello there", "quiet", "Rain", "reflections"]:
            self.assertIn(token, graph["6"]["inputs"]["text"])
        self.assertEqual(graph["8"]["inputs"]["image"], "reference.png")
        output = self.invoke("out.mp4", "--run")
        self.invoke("out.mp4", "--run", valid=False)
        self.assertEqual(output.read_bytes(), VIDEO)
        self.assertEqual(self.server.posts, [("/prompt", job)])
        self.assertEqual(self.server.gets, ["/history/shot-2",
                         "/view?filename=take+2.mp4&subfolder=shots&type=output"])

    def test_link_and_paths(self):
        self.invoke("out.mp4", "--run", "--field", "clip", valid=False)
        self.assertEqual(self.server.posts, [])
        self.server.subfolder = "../private"
        self.assertFalse(self.invoke("out.mp4", "--run", valid=False).exists())
        self.assertEqual(self.server.gets, ["/history/shot-2"])

    def test_refuse_redirect(self):
        self.server.redirect = True
        self.assertFalse(self.invoke("out.mp4", "--run", valid=False).exists())
        self.assertEqual(len(self.server.gets), 2)


if __name__ == "__main__":
    unittest.main()
