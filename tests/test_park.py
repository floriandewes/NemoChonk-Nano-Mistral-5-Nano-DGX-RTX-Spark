#!/usr/bin/env python3
"""Unit and integration tests for NemoChonk park/unpark and peer-parking."""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import types

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

if "tekken_tokenizer" not in sys.modules:
    _stub = types.ModuleType("tekken_tokenizer")
    _stub.TekkenTokenizer = object
    _stub.split_reasoning_and_tools = lambda text, _tools=None: ("", text, [])
    sys.modules["tekken_tokenizer"] = _stub

import park_manager  # noqa: E402
from http_server import EngineClient, ReusePortThreadingHTTPServer, make_handler  # noqa: E402


FAKE_ENGINE_CODE = r"""
import json, os, signal, socket, sys
sock_path = sys.argv[1]
try:
    os.unlink(sock_path)
except OSError:
    pass
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(sock_path)
srv.listen(16)
srv.settimeout(0.2)
stopping = False
def _stop(_s, _f):
    global stopping
    stopping = True
signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
while not stopping:
    try:
        conn, _ = srv.accept()
    except socket.timeout:
        continue
    except OSError:
        break
    data = b""
    while b"\n" not in data:
        c = conn.recv(4096)
        if not c:
            break
        data += c
    req = json.loads(data.split(b"\n", 1)[0].decode())
    if req.get("health"):
        resp = {"status": "ok", "max_seq_len": 524288, "max_slots": 8, "active_sessions": 0, "pending_requests": 0}
        conn.sendall((json.dumps(resp) + "\n").encode())
    else:
        conn.sendall((json.dumps({"token": 42}) + "\n").encode())
        conn.sendall((json.dumps({"done": True, "prompt_tokens": 3, "generated_tokens": 1}) + "\n").encode())
    conn.close()
srv.close()
try:
    os.unlink(sock_path)
except OSError:
    pass
"""


class _FakeTokenizer:
    bos_id = 1
    eos_id = 2

    def forced_tool(self, _tc, _tools):
        return None

    def encode_chat(self, _msgs, reasoning_effort="high", tools=None):
        return [1, 10, 11], []

    def encode_text(self, _t):
        return [10, 11]

    def decode_ids(self, ids, skip_special=True):
        return "OK"


class TestParkLifecycle(unittest.TestCase):
    def _http(self, port: int, path: str, *, method: str = "GET", token: str | None = None, payload=None):
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def test_boot_parked_metrics_auth_unpark_peer_and_repark(self) -> None:
        peer_calls: list[tuple[str, str]] = []

        class PeerHandler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode()
                peer_calls.append((self.headers.get("Authorization", ""), body))
                out = json.dumps({"ok": True, "mask": 0, "resident_mask": 0}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        peer_srv = HTTPServer(("127.0.0.1", 0), PeerHandler)
        peer_port = peer_srv.server_address[1]
        peer_thread = threading.Thread(target=peer_srv.serve_forever, daemon=True)
        peer_thread.start()

        old_env = {k: os.environ.get(k) for k in ("TF_PARK_TOKEN", "TF_PARK_PEERS", "TF_PARK_BOOT", "TF_PARK_AUTO")}
        try:
            os.environ["TF_PARK_TOKEN"] = "secret_park_tok"
            os.environ["TF_PARK_PEERS"] = f"http://127.0.0.1:{peer_port}"
            os.environ["TF_PARK_BOOT"] = "1"
            os.environ["TF_PARK_AUTO"] = "1"

            with tempfile.TemporaryDirectory() as td:
                engine_py = Path(td) / "fake_engine.py"
                engine_py.write_text(FAKE_ENGINE_CODE)
                sock = str(Path(td) / "eng.sock")
                ctrl = str(Path(td) / "eng.sock.park")

                sup = park_manager.ParkSupervisor(
                    engine_cmd=[sys.executable, str(engine_py), sock],
                    sock_path=sock,
                    ctrl_sock_path=ctrl,
                    engine_timeout=15.0,
                    boot_parked=True,
                )
                sup.start()
                try:
                    pc = park_manager.ParkClient(ctrl)
                    httpd = ReusePortThreadingHTTPServer(
                        ("127.0.0.1", 0),
                        make_handler(EngineClient(sock), _FakeTokenizer(), "NemoChonk-Nano", None, pc),
                    )
                    port = httpd.server_address[1]
                    t = threading.Thread(target=httpd.serve_forever, daemon=True)
                    t.start()
                    try:
                        # 1. Unauthorized /admin/resident -> 401
                        code, _ = self._http(port, "/admin/resident")
                        self.assertEqual(code, 401)

                        # 2. Authorized /admin/resident -> parked
                        code, body = self._http(port, "/admin/resident", token="secret_park_tok")
                        self.assertEqual(code, 200)
                        d = json.loads(body)
                        self.assertEqual(d["resident_mask"], 0)
                        self.assertTrue(d["parked"])

                        # 3. Unauthenticated /v1/metrics -> tensorfold:parked 1
                        code, metrics = self._http(port, "/v1/metrics")
                        self.assertEqual(code, 200)
                        self.assertIn("tensorfold:parked 1", metrics)
                        self.assertIn("tensorfold:resident_mask 0", metrics)

                        # 4. /v1/chat/completions auto-parks peer & unparks engine
                        code, chat_body = self._http(
                            port,
                            "/v1/chat/completions",
                            method="POST",
                            payload={"model": "NemoChonk-Nano", "messages": [{"role": "user", "content": "hi"}]},
                        )
                        self.assertEqual(code, 200, chat_body)
                        self.assertEqual(len(peer_calls), 1)
                        self.assertEqual(peer_calls[0][0], "Bearer secret_park_tok")

                        # 5. Now resident on /admin/resident and /v1/metrics
                        code, body = self._http(port, "/admin/resident", token="secret_park_tok")
                        self.assertEqual(code, 200)
                        d = json.loads(body)
                        self.assertEqual(d["resident_mask"], 1)
                        self.assertFalse(d["parked"])

                        code, metrics = self._http(port, "/v1/metrics")
                        self.assertEqual(code, 200)
                        self.assertIn("tensorfold:parked 0", metrics)
                        self.assertIn("tensorfold:resident_mask 1", metrics)

                        # 6. POST /admin/park stops engine and restores parked state
                        code, park_body = self._http(
                            port,
                            "/admin/park",
                            method="POST",
                            token="secret_park_tok",
                            payload={"nodes": ["spark-sgta"], "holder": "test"},
                        )
                        self.assertEqual(code, 200, park_body)
                        pd = json.loads(park_body)
                        self.assertTrue(pd["ok"])
                        self.assertTrue(pd["parked"])
                        self.assertEqual(pd["resident_mask"], 0)
                        self.assertFalse(os.path.exists(sock))
                    finally:
                        httpd.shutdown()
                        httpd.server_close()
                finally:
                    sup.stop()
        finally:
            peer_srv.shutdown()
            peer_srv.server_close()
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_tp2_resident_mask(self) -> None:
        old_tp = os.environ.get("TF_TP_SIZE")
        try:
            os.environ["TF_TP_SIZE"] = "1"
            self.assertEqual(park_manager.resident_full_mask(), 1)
            os.environ["TF_TP_SIZE"] = "2"
            self.assertEqual(park_manager.resident_full_mask(), 3)
        finally:
            if old_tp is None:
                os.environ.pop("TF_TP_SIZE", None)
            else:
                os.environ["TF_TP_SIZE"] = old_tp


if __name__ == "__main__":
    unittest.main()
