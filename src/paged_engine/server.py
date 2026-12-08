"""Stdlib-only HTTP front end for the engine (no web framework dependency).

Endpoints
    POST /v1/completions   OpenAI-compatible subset: prompt, max_tokens, temperature,
                           stream (SSE), seed. n must be 1.
    GET  /healthz          liveness: 200 as soon as the process serves HTTP
    GET  /readyz           readiness: 200 only once weights are loaded and the engine
                           loop is running; 503 while loading or draining
    GET  /metrics          Prometheus text format, vLLM-style names (see metrics.py)

Configuration (environment variables)
    MODEL            HF repo id of a GPT-2-family checkpoint   (openai-community/gpt2)
    NUM_KV_BLOCKS    physical KV blocks                         (512)
    BLOCK_SIZE       tokens per block                           (16)
    MAX_NUM_SEQS     max sequences per batch                    (32)
    PORT             listen port                                (8000)
    HOST             bind address                               (0.0.0.0)
    DEVICE           cpu | mps                                  (cpu)
    DRAIN_TIMEOUT_S  max seconds to finish in-flight work on SIGTERM (30)

Threading model: one engine thread owns the LLMEngine and steps it; HTTP
handler threads only enqueue requests and read per-request token queues.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .engine import LLMEngine, TokenEvent
from .metrics import ServerMetrics
from .sequence import SamplingParams

log = logging.getLogger("paged_engine.server")

MAX_BODY_BYTES = 1 << 20


@dataclass
class ServerConfig:
    model: str = "openai-community/gpt2"
    num_kv_blocks: int = 512
    block_size: int = 16
    max_num_seqs: int = 32
    port: int = 8000
    host: str = "0.0.0.0"
    device: str = "cpu"
    drain_timeout_s: float = 30.0

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> ServerConfig:
        env = dict(os.environ if env is None else env)
        c = cls()
        c.model = env.get("MODEL", c.model)
        c.num_kv_blocks = int(env.get("NUM_KV_BLOCKS", c.num_kv_blocks))
        c.block_size = int(env.get("BLOCK_SIZE", c.block_size))
        c.max_num_seqs = int(env.get("MAX_NUM_SEQS", c.max_num_seqs))
        c.port = int(env.get("PORT", c.port))
        c.host = env.get("HOST", c.host)
        c.device = env.get("DEVICE", c.device)
        c.drain_timeout_s = float(env.get("DRAIN_TIMEOUT_S", c.drain_timeout_s))
        for name in ("num_kv_blocks", "block_size", "max_num_seqs"):
            if getattr(c, name) <= 0:
                raise ValueError(f"{name.upper()} must be positive")
        if c.device not in ("cpu", "mps"):
            raise ValueError("DEVICE must be cpu or mps")
        return c


class EngineService:
    """Owns the engine thread; bridges HTTP handler threads to it via queues."""

    def __init__(self, cfg: ServerConfig) -> None:
        self.cfg = cfg
        self.engine: LLMEngine | None = None
        self.tokenizer = None
        self.metrics = ServerMetrics(cfg.model)
        self.ready = threading.Event()
        self.draining = threading.Event()
        self.load_error: str | None = None
        self.load_seconds: float | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._submit: queue.Queue = queue.Queue()
        self._streams: dict[str, queue.Queue] = {}
        self._pending = 0  # submitted requests whose HTTP response is not fully written
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    # ---- lifecycle ------------------------------------------------------
    def load(self, model=None, tokenizer=None) -> None:
        """Load weights (unless injected) and start the engine loop. Safe to run in a thread."""
        t0 = time.monotonic()
        try:
            if model is None:
                from .model import load_gpt2, load_tokenizer

                model = load_gpt2(self.cfg.device, repo=self.cfg.model)
                tokenizer = load_tokenizer(self.cfg.model)
            self.tokenizer = tokenizer
            self.engine = LLMEngine(
                model,
                num_blocks=self.cfg.num_kv_blocks,
                block_size=self.cfg.block_size,
                max_num_seqs=self.cfg.max_num_seqs,
            )
        except Exception as e:  # surfaced via /readyz and logs, never swallowed silently
            self.load_error = f"{type(e).__name__}: {e}"
            log.exception("model load failed")
            return
        self.load_seconds = time.monotonic() - t0
        self._thread = threading.Thread(target=self._loop, name="engine", daemon=True)
        self._thread.start()
        self.ready.set()
        log.info("ready: model=%s load_seconds=%.2f", self.cfg.model, self.load_seconds)

    def is_ready(self) -> bool:
        return self.ready.is_set() and not self.draining.is_set()

    def idle(self) -> bool:
        with self._lock:
            return self._pending == 0

    def drain(self, timeout: float) -> bool:
        """Stop accepting work, then wait for in-flight requests. Returns True if fully drained."""
        self.draining.set()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.idle():
                return True
            time.sleep(0.05)
        return self.idle()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # ---- request path (handler threads) --------------------------------
    def submit(self, prompt_ids: list[int], params: SamplingParams) -> tuple[str, queue.Queue]:
        rid = f"cmpl-{uuid.uuid4().hex[:24]}"
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._pending += 1
            self._streams[rid] = q
        self._submit.put((rid, prompt_ids, params))
        self._wake.set()
        return rid, q

    def _finish_stream(self, rid: str) -> None:
        """Engine side: no more events will be sent for rid."""
        with self._lock:
            self._streams.pop(rid, None)

    def done(self) -> None:
        """Handler side: the HTTP response for one submitted request has been written."""
        with self._lock:
            self._pending -= 1

    # ---- engine thread --------------------------------------------------
    def _loop(self) -> None:
        eng = self.engine
        assert eng is not None
        while not self._stop.is_set():
            while True:
                try:
                    rid, ids, params = self._submit.get_nowait()
                except queue.Empty:
                    break
                try:
                    eng.add_request(rid, ids, params)
                except ValueError as e:
                    with self._lock:
                        q = self._streams.get(rid)
                    if q is not None:
                        q.put(e)
                    self._finish_stream(rid)
            if not eng.has_unfinished():
                self._wake.wait(timeout=0.1)
                self._wake.clear()
                continue
            try:
                events = eng.step()
            except Exception as e:  # fail every in-flight request loudly rather than hang them
                log.exception("engine step failed")
                for rid in list(eng.requests):
                    with self._lock:
                        q = self._streams.get(rid)
                    if q is not None:
                        q.put(RuntimeError(f"engine failure: {e}"))
                    self._finish_stream(rid)
                self._stop.set()
                self.ready.clear()
                return
            self.metrics.drain(eng.stats)
            for ev in events:
                with self._lock:
                    q = self._streams.get(ev.request_id)
                if q is not None:
                    q.put(ev)
                if ev.finished and eng.requests[ev.request_id].finished:
                    eng.release(ev.request_id)
                    self._finish_stream(ev.request_id)

    # ---- metrics --------------------------------------------------------
    def render_metrics(self) -> str:
        eng = self.engine
        if eng is None:
            from .engine import EngineStats

            return self.metrics.render(
                running=0,
                waiting=0,
                kv_usage=0.0,
                num_blocks=self.cfg.num_kv_blocks,
                block_size=self.cfg.block_size,
                stats=EngineStats(),
            )
        return self.metrics.render(
            running=eng.num_running,
            waiting=eng.num_waiting,
            kv_usage=eng.kv_usage(),
            num_blocks=eng.num_blocks,
            block_size=eng.block_size,
            stats=eng.stats,
        )


class _Detok:
    """Incremental detokeniser: never emits half of a multi-byte UTF-8 character."""

    def __init__(self, tokenizer) -> None:
        self.tok = tokenizer
        self.ids: list[int] = []
        self.emitted = 0

    def push(self, token_id: int, final: bool) -> str:
        self.ids.append(token_id)
        text = self.tok.decode(self.ids)
        if text.endswith("�") and not final:
            return ""
        delta = text[self.emitted :]
        self.emitted = len(text)
        return delta


class BadRequest(ValueError):
    pass


def parse_completion_request(body: dict, tokenizer) -> tuple[list[int], SamplingParams, bool]:
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    prompt = body.get("prompt")
    if isinstance(prompt, str):
        if not prompt:
            raise BadRequest("prompt must be non-empty")
        ids = tokenizer.encode(prompt).ids
    elif isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
        ids = list(prompt)
    else:
        raise BadRequest("prompt must be a non-empty string or list of token ids")
    max_tokens = body.get("max_tokens", 16)
    temperature = body.get("temperature", 1.0)
    stream = body.get("stream", False)
    seed = body.get("seed")
    n = body.get("n", 1)
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= 1024:
        raise BadRequest("max_tokens must be an integer in [1, 1024]")
    if not isinstance(temperature, int | float) or isinstance(temperature, bool) or not 0 <= temperature <= 5:
        raise BadRequest("temperature must be a number in [0, 5]")
    if not isinstance(stream, bool):
        raise BadRequest("stream must be a boolean")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise BadRequest("seed must be an integer")
    if n != 1:
        raise BadRequest("only n=1 is supported over HTTP")
    params = SamplingParams(max_tokens=max_tokens, temperature=float(temperature), seed=seed)
    return ids, params, stream


def make_handler(service: EngineService):
    class Handler(BaseHTTPRequestHandler):
        server_version = "paged-engine/0.1"

        def log_message(self, fmt, *args):  # route access logs through logging
            log.info("%s %s", self.address_string(), fmt % args)

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode())

        def _error(self, code: int, msg: str, kind: str = "invalid_request_error") -> None:
            self._json(code, {"error": {"message": msg, "type": kind}})

        def do_GET(self):  # noqa: N802 (stdlib naming)
            if self.path == "/healthz":
                self._send(200, b"ok\n", "text/plain")
            elif self.path == "/readyz":
                if service.is_ready():
                    self._send(200, b"ready\n", "text/plain")
                elif service.load_error:
                    self._send(503, f"load failed: {service.load_error}\n".encode(), "text/plain")
                elif service.draining.is_set():
                    self._send(503, b"draining\n", "text/plain")
                else:
                    self._send(503, b"loading\n", "text/plain")
            elif self.path == "/metrics":
                self._send(200, service.render_metrics().encode(), "text/plain; version=0.0.4; charset=utf-8")
            else:
                self._error(404, "not found", "not_found")

        def do_POST(self):  # noqa: N802
            if self.path != "/v1/completions":
                return self._error(404, "not found", "not_found")
            if not service.is_ready():
                return self._error(503, "server not ready", "unavailable")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._error(400, "bad Content-Length")
            if not 0 < length <= MAX_BODY_BYTES:
                return self._error(413 if length > MAX_BODY_BYTES else 400, "body size out of range")
            try:
                body = json.loads(self.rfile.read(length))
                ids, params, stream = parse_completion_request(body, service.tokenizer)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self._error(400, "body is not valid JSON")
            except BadRequest as e:
                return self._error(400, str(e))

            rid, q = service.submit(ids, params)
            try:
                self._respond(rid, q, ids, stream)
            finally:
                service.done()

        def _respond(self, rid, q, ids, stream) -> None:
            created = int(time.time())
            detok = _Detok(service.tokenizer)
            model = service.cfg.model
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
            text, n_out, reason = [], 0, None
            while True:
                ev = q.get()
                if isinstance(ev, Exception):
                    if stream:
                        self._sse({"error": {"message": str(ev)}})
                        return
                    return self._error(400, str(ev))
                assert isinstance(ev, TokenEvent)
                n_out += 1
                piece = detok.push(ev.token_id, ev.finished)
                reason = ev.finish_reason
                if stream:
                    self._sse(
                        {
                            "id": rid,
                            "object": "text_completion",
                            "created": created,
                            "model": model,
                            "choices": [
                                {"index": 0, "text": piece, "logprobs": None, "finish_reason": reason}
                            ],
                        }
                    )
                else:
                    text.append(piece)
                if ev.finished:
                    break
            if stream:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self._json(
                200,
                {
                    "id": rid,
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [
                        {"index": 0, "text": "".join(text), "logprobs": None, "finish_reason": reason}
                    ],
                    "usage": {
                        "prompt_tokens": len(ids),
                        "completion_tokens": n_out,
                        "total_tokens": len(ids) + n_out,
                    },
                },
            )

        def _sse(self, obj) -> None:
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

    return Handler


def build_server(cfg: ServerConfig, service: EngineService) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(service))
    httpd.daemon_threads = True
    return httpd


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    cfg = ServerConfig.from_env()
    service = EngineService(cfg)
    httpd = build_server(cfg, service)
    log.info("listening on %s:%d (model loading in background)", cfg.host, cfg.port)
    threading.Thread(target=service.load, name="loader", daemon=True).start()

    def on_sigterm(signum, _frame):
        # serve_forever() runs on this (main) thread, so shutdown must come from another one.
        def _drain_and_stop():
            log.info("signal %d: draining (timeout %.0fs)", signum, cfg.drain_timeout_s)
            clean = service.drain(cfg.drain_timeout_s)
            log.info("drain %s; shutting down", "complete" if clean else "timed out")
            httpd.shutdown()

        threading.Thread(target=_drain_and_stop, name="drain", daemon=True).start()

    signal.signal(signal.SIGTERM, on_sigterm)
    signal.signal(signal.SIGINT, on_sigterm)
    try:
        httpd.serve_forever()
    finally:
        service.stop()
        httpd.server_close()
        log.info("bye")


if __name__ == "__main__":
    main()
