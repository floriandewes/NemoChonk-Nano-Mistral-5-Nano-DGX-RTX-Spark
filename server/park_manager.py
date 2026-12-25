#!/usr/bin/env python3
"""Process-level park/unpark supervisor for nemochonk_engine.

Matches the TensorFold park protocol used by GLM-5.3-Flash, DeepSeek-V4.1-Flash,
Qwen4-35B-FP8, and llmodem:
  - GET  /admin/resident -> {"resident_mask": 0|1, "parked": bool, "generating": N, "lock": bool}
  - POST /admin/park     -> stop nemochonk_engine (frees 100% GPU/unified RAM), keep HTTP up
  - POST /admin/unpark   -> park peers in TF_PARK_PEERS, respawn nemochonk_engine, wait ready
  - Auto-unpark on /v1/chat/completions and /v1/completions when TF_PARK_AUTO=1
  - Unauthenticated tensorfold:parked / tensorfold:resident_mask gauges on /v1/metrics & /metrics
"""

from __future__ import annotations

import ctypes
import hmac
import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def park_token() -> str:
    return _env("TF_PARK_TOKEN")


def park_holder() -> str:
    return _env("TF_PARK_HOLDER", "nemochonk") or "nemochonk"


def park_nodes() -> list[str]:
    raw = _env("TF_PARK_NODES", "spark-sgta,spark-s0")
    nodes = [p.strip() for p in raw.split(",") if p.strip()]
    return nodes or ["spark-sgta"]


def park_peers() -> list[str]:
    raw = _env("TF_PARK_PEERS")
    return [p.strip().rstrip("/") for p in raw.split(",") if p.strip()]


def park_auto() -> bool:
    return _env("TF_PARK_AUTO", "1") != "0"


def park_boot() -> bool:
    return _env("TF_PARK_BOOT", "0") == "1"


def resident_full_mask() -> int:
    try:
        tp = int(_env("TF_TP_SIZE") or _env("TP_SIZE", "1") or "1")
    except ValueError:
        tp = 1
    return (1 << max(1, min(tp, 8))) - 1


def check_park_auth(auth_header: str | None) -> bool:
    expect = park_token()
    if not expect:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    return hmac.compare_digest(auth_header[7:], expect)


def mem_available_bytes() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    return 0


def _shm_name_for_socket(sock_path: str) -> str:
    so_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build", "libnc_shm.so"))
    if not os.path.exists(so_path):
        return ""
    try:
        lib = ctypes.CDLL(so_path)
        lib.nc_shm_ring_name_from_sock.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.nc_shm_ring_name_from_sock.restype = None
        buf = ctypes.create_string_buffer(128)
        lib.nc_shm_ring_name_from_sock(sock_path.encode("utf-8"), buf, 128)
        name = buf.value.decode("utf-8", errors="ignore")
        return name if name.startswith("/nc_imgring_") else ""
    except Exception:
        return ""


def _cleanup_engine_ipc(sock_path: str) -> None:
    try:
        os.unlink(sock_path)
    except OSError:
        pass
    shm = _shm_name_for_socket(sock_path)
    if shm:
        try:
            os.unlink("/dev/shm" + shm)
        except OSError:
            pass


def _probe_engine_health(sock_path: str, timeout: float = 2.0) -> dict[str, Any] | None:
    if not os.path.exists(sock_path):
        return None
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(sock_path)
        s.sendall(b'{"health":true}\n')
        data = b""
        while b"\n" not in data:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
        line = data.split(b"\n", 1)[0]
        if not line:
            return None
        parsed = json.loads(line.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None
    finally:
        try:
            s.close()
        except OSError:
            pass


def _post_peer_park(base: str, body_bytes: bytes, token: str) -> None:
    url = f"{base}/admin/park"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for _ in range(100):
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=1800) as resp:
                if resp.status == 200:
                    return
                raise RuntimeError(f"peer {base} returned HTTP {resp.status}")
        except urllib.error.HTTPError as exc:
            if exc.code in (409, 503):
                time.sleep(3.0)
                continue
            if exc.code == 404:
                print(f"[park] peer {base} has no /admin/park (404); skipping", flush=True)
                return
            raise RuntimeError(f"peer {base} returned HTTP {exc.code}") from exc
        except OSError:
            print(f"[park] peer {base} is not up; leaving it", flush=True)
            return
    raise RuntimeError(f"peer {base} stayed busy after 100 retries")


def park_all_peers(holder: str | None = None) -> None:
    peers = park_peers()
    if not peers:
        return
    tok = park_token()
    payload = json.dumps({"nodes": park_nodes(), "holder": holder or park_holder()}).encode("utf-8")
    for peer in peers:
        print(f"[park] requesting peer park on {peer}", flush=True)
        _post_peer_park(peer, payload, tok)


class ParkSupervisor:
    """Single-owner lifecycle controller for nemochonk_engine, exposed over a local Unix socket."""

    def __init__(
        self,
        *,
        engine_cmd: list[str] | None,
        sock_path: str,
        ctrl_sock_path: str,
        engine_timeout: float = 1800.0,
        boot_parked: bool = False,
        engine_log_path: str | None = None,
    ) -> None:
        self.engine_cmd = list(engine_cmd) if engine_cmd else None
        self.sock_path = sock_path
        self.ctrl_sock_path = ctrl_sock_path
        self.engine_timeout = float(engine_timeout)
        self.boot_parked = boot_parked
        self.engine_log_path = engine_log_path

        self._mu = threading.Lock()
        self._op_lock = threading.Lock()
        self._op_busy = False
        self._proc: subprocess.Popen | None = None
        self._log_fh = None
        self._generation = 0
        self._inflight = 0
        self._stop_event = threading.Event()
        self._srv_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def managed(self) -> bool:
        return bool(self.engine_cmd)

    def _is_proc_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _is_resident(self) -> bool:
        if self.managed():
            return self._is_proc_alive() and os.path.exists(self.sock_path)
        return os.path.exists(self.sock_path)

    def _engine_active_count(self) -> int:
        if not os.path.exists(self.sock_path):
            return 0
        h = _probe_engine_health(self.sock_path, timeout=1.5)
        if not h:
            return 0
        return int(h.get("active_sessions", 0)) + int(h.get("pending_requests", 0))

    def _spawn_engine_locked(self) -> None:
        if not self.engine_cmd:
            return
        if self._is_proc_alive() and os.path.exists(self.sock_path):
            return
        # Clean up any exited process/socket first
        self._terminate_engine_locked()
        _cleanup_engine_ipc(self.sock_path)
        stdout_target = None
        if self.engine_log_path:
            os.makedirs(os.path.dirname(self.engine_log_path), exist_ok=True)
            self._log_fh = open(self.engine_log_path, "ab")
            stdout_target = self._log_fh
        print(f"[park] spawning nemochonk_engine: {' '.join(self.engine_cmd)}", flush=True)
        self._proc = subprocess.Popen(
            self.engine_cmd,
            stdout=stdout_target,
            stderr=subprocess.STDOUT if stdout_target is not None else None,
        )
        deadline = time.monotonic() + self.engine_timeout
        while time.monotonic() < deadline:
            if self._stop_event.is_set():
                self._terminate_engine_locked()
                raise RuntimeError("server stopping during engine startup")
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                self._terminate_engine_locked()
                raise RuntimeError(f"nemochonk_engine exited early (rc={rc})")
            if os.path.exists(self.sock_path) and _probe_engine_health(self.sock_path, timeout=1.0) is not None:
                self._generation += 1
                print(f"[park] nemochonk_engine ready (pid={self._proc.pid}, gen={self._generation})", flush=True)
                return
            time.sleep(0.25)
        self._terminate_engine_locked()
        raise RuntimeError(f"timed out waiting {self.engine_timeout:.0f}s for {self.sock_path}")

    def _terminate_engine_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            print(f"[park] stopping nemochonk_engine (pid={proc.pid}) to release GPU memory", flush=True)
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=5.0)
                except OSError:
                    pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
        _cleanup_engine_ipc(self.sock_path)

    def start(self) -> None:
        """Start the control socket server, and spawn the engine unless boot_parked=True."""
        try:
            os.unlink(self.ctrl_sock_path)
        except OSError:
            pass
        os.makedirs(os.path.dirname(self.ctrl_sock_path) or "/tmp", exist_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(self.ctrl_sock_path)
        os.chmod(self.ctrl_sock_path, 0o600)
        srv.listen(64)
        srv.settimeout(0.5)
        self._srv_sock = srv

        if self.managed() and not self.boot_parked:
            with self._op_lock:
                self._op_busy = True
                try:
                    park_all_peers()
                    self._spawn_engine_locked()
                finally:
                    self._op_busy = False
        elif self.managed() and self.boot_parked:
            print("[park] TF_PARK_BOOT=1: starting parked (0 GiB GPU used until first request)", flush=True)

        self._thread = threading.Thread(target=self._serve_loop, name="nc-park-ctrl", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._srv_sock is not None:
            try:
                self._srv_sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        with self._op_lock:
            if self.managed():
                self._terminate_engine_locked()
        try:
            os.unlink(self.ctrl_sock_path)
        except OSError:
            pass

    def _serve_loop(self) -> None:
        assert self._srv_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, _ = self._srv_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_conn, args=(conn,), daemon=True)
            t.start()

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(self.engine_timeout + 60.0)
            data = b""
            while b"\n" not in data:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
            line = data.split(b"\n", 1)[0]
            if not line:
                return
            req = json.loads(line.decode("utf-8"))
            resp = self.dispatch(req)
            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        except Exception as exc:
            try:
                conn.sendall((json.dumps({"code": 500, "body": {"ok": False, "error": str(exc)}}) + "\n").encode("utf-8"))
            except OSError:
                pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = req.get("cmd")
        if cmd == "status":
            with self._mu:
                inflight = self._inflight
                gen = self._generation
                busy = self._op_busy
            resident = self._is_resident()
            eng_busy = self._engine_active_count() if resident else 0
            generating = max(inflight, eng_busy)
            return {
                "code": 200,
                "body": {
                    "resident_mask": resident_full_mask() if resident else 0,
                    "parked": not resident,
                    "generating": generating,
                    "lock": busy,
                    "generation": gen,
                },
            }

        if cmd == "park":
            if not self.managed():
                return {"code": 404, "body": {"error": {"message": "park manager not attached to engine"}}}
            with self._op_lock:
                self._op_busy = True
                try:
                    with self._mu:
                        inflight = self._inflight
                    if inflight > 0 or (self._is_resident() and self._engine_active_count() > 0):
                        return {"code": 503, "retry_after": "5", "body": {"ok": False, "error": "busy"}}
                    self._terminate_engine_locked()
                    avail = mem_available_bytes()
                    return {
                        "code": 200,
                        "body": {
                            "ok": True,
                            "mask": 0,
                            "resident_mask": 0,
                            "parked": True,
                            "mem_available": avail,
                        },
                    }
                finally:
                    self._op_busy = False

        if cmd == "unpark":
            if not self.managed():
                return {"code": 404, "body": {"error": {"message": "park manager not attached to engine"}}}
            holder = str(req.get("holder") or park_holder())
            with self._op_lock:
                self._op_busy = True
                try:
                    if not self._is_resident():
                        park_all_peers(holder=holder)
                        self._spawn_engine_locked()
                    avail = mem_available_bytes()
                    full_mask = resident_full_mask()
                    return {
                        "code": 200,
                        "body": {
                            "ok": True,
                            "mask": full_mask,
                            "resident_mask": full_mask,
                            "parked": False,
                            "generation": self._generation,
                            "mem_available": avail,
                        },
                    }
                except Exception as exc:
                    return {"code": 500, "body": {"ok": False, "error": str(exc)}}
                finally:
                    self._op_busy = False

        if cmd == "acquire":
            if self.managed() and not self._is_resident():
                if not park_auto():
                    return {"code": 503, "body": {"error": {"message": "model is parked (TF_PARK_AUTO=0)"}}}
                with self._op_lock:
                    self._op_busy = True
                    try:
                        if not self._is_resident():
                            park_all_peers()
                            self._spawn_engine_locked()
                    except Exception as exc:
                        return {"code": 503, "body": {"error": {"message": f"auto-unpark failed: {exc}"}}}
                    finally:
                        self._op_busy = False
            with self._mu:
                self._inflight += 1
                gen = self._generation
            return {"code": 200, "body": {"ok": True, "generation": gen}}

        if cmd == "release":
            with self._mu:
                if self._inflight > 0:
                    self._inflight -= 1
            return {"code": 200, "body": {"ok": True}}

        return {"code": 400, "body": {"error": f"unknown park cmd: {cmd}"}}


class ParkClient:
    """Thin client used by HTTP worker processes to talk to ParkSupervisor."""

    def __init__(self, ctrl_sock_path: str | None, timeout: float = 1860.0) -> None:
        self.ctrl_sock_path = ctrl_sock_path
        self.timeout = timeout

    def enabled(self) -> bool:
        return bool(self.ctrl_sock_path) and os.path.exists(self.ctrl_sock_path)

    def _call(self, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        assert self.ctrl_sock_path
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout or self.timeout)
        try:
            s.connect(self.ctrl_sock_path)
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            data = b""
            while b"\n" not in data:
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk
            line = data.split(b"\n", 1)[0]
            return json.loads(line.decode("utf-8"))
        finally:
            try:
                s.close()
            except OSError:
                pass

    def status(self) -> dict[str, Any]:
        if not self.enabled():
            return {"resident_mask": resident_full_mask(), "parked": False, "generating": 0, "lock": False, "generation": 0}
        try:
            return self._call({"cmd": "status"}, timeout=5.0)["body"]
        except Exception:
            return {"resident_mask": 0, "parked": True, "generating": 0, "lock": False, "generation": 0}

    def park(self, holder: str | None = None) -> dict[str, Any]:
        return self._call({"cmd": "park", "holder": holder or "peer"}, timeout=180.0)

    def unpark(self, holder: str | None = None) -> dict[str, Any]:
        return self._call({"cmd": "unpark", "holder": holder or park_holder()}, timeout=self.timeout)

    def acquire(self) -> dict[str, Any]:
        if not self.enabled():
            return {"code": 200, "body": {"ok": True, "generation": 0}}
        return self._call({"cmd": "acquire"}, timeout=self.timeout)

    def release(self) -> None:
        if not self.enabled():
            return
        try:
            self._call({"cmd": "release"}, timeout=5.0)
        except Exception:
            pass
