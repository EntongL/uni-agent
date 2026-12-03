"""Minimal /evaluate endpoint so the repository KernelGYM client can score candidates.

The documented KernelGYM host refused connections. This process speaks the same
submit contract and returns a terminal JSON body, which the client accepts
without polling. One candidate at a time, on ASCEND_RT_VISIBLE_DEVICES=0.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "eval_worker.py"
PYTHON = os.environ.get("PYTHON", "/SharePath/lientong/venv/bin/python")
PORT = int(os.environ.get("LOCAL_KERNELGYM_PORT", "19011"))
EVAL_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[local-kernelgym] {self.address_string()} {fmt % args}", flush=True)

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/health", "/"}:
            self._send(200, {"status": "ok"})
            return
        self._send(404, {"status": "error", "error_message": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/evaluate":
            self._send(404, {"status": "error", "error_message": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            self._send(400, {"status": "error", "compiled": False, "correctness": False, "decoy_kernel": False, "error_message": "invalid json"})
            return
        job = ROOT / "jobs" / uuid.uuid4().hex
        job.mkdir(parents=True)
        request_path = job / "request.json"
        result_path = job / "result.json"
        request_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = "0"
        env.pop("PYTHONPATH", None)
        try:
            with EVAL_LOCK:
                proc = subprocess.run(
                [PYTHON, str(WORKER), str(request_path), str(job), str(result_path)],
                cwd=str(ROOT),
                env=env,
                text=True,
                capture_output=True,
                timeout=600,
            )
        except subprocess.TimeoutExpired as exc:
            self._send(200, {
                "status": "timeout",
                "compiled": False,
                "correctness": False,
                "decoy_kernel": False,
                "error_message": f"local evaluator exceeded 600s: {(exc.stderr or '')[-500:]}",
            })
            return
        if not result_path.is_file():
            self._send(200, {
                "status": "failed",
                "compiled": False,
                "correctness": False,
                "decoy_kernel": False,
                "error_message": (proc.stderr or proc.stdout or "worker produced no result")[-2000:],
            })
            return
        self._send(200, json.loads(result_path.read_text(encoding="utf-8")))


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"local kernelgym http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
