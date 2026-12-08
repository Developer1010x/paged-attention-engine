import json
import re
import threading
import urllib.error
import urllib.request

import pytest

from paged_engine.metrics import Histogram
from paged_engine.server import EngineService, ServerConfig, build_server


class StubTokenizer:
    """Byte-ish tokenizer over the tiny model's 97-token vocab (no download)."""

    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text):
        return self._Enc([ord(c) % 97 for c in text])

    def decode(self, ids):
        return "".join(chr(32 + i) for i in ids)


@pytest.fixture
def server(tiny_model):
    cfg = ServerConfig(
        model="tiny-test", num_kv_blocks=64, block_size=4, max_num_seqs=8, port=0, host="127.0.0.1"
    )
    svc = EngineService(cfg)
    httpd = build_server(cfg, svc)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield svc, base
    httpd.shutdown()
    svc.stop()
    httpd.server_close()


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.read().decode(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), e.headers


def _post(url, obj):
    req = urllib.request.Request(
        url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), e.headers


def test_health_ready_lifecycle(server, tiny_model):
    svc, base = server
    assert _get(base + "/healthz")[0] == 200
    code, body, _ = _get(base + "/readyz")
    assert (code, body.strip()) == (503, "loading")
    assert _post(base + "/v1/completions", {"prompt": "hi"})[0] == 503
    svc.load(tiny_model, StubTokenizer())
    assert _get(base + "/readyz")[0] == 200
    svc.draining.set()
    code, body, _ = _get(base + "/readyz")
    assert (code, body.strip()) == (503, "draining")


def test_completion_non_streaming(server, tiny_model):
    svc, base = server
    svc.load(tiny_model, StubTokenizer())
    code, body, _ = _post(
        base + "/v1/completions", {"prompt": "hello world", "max_tokens": 7, "temperature": 0}
    )
    assert code == 200, body
    out = json.loads(body)
    assert out["object"] == "text_completion"
    assert out["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    assert len(out["choices"][0]["text"]) == 7
    assert out["choices"][0]["finish_reason"] in ("length", "stop")


def test_completion_streaming_sse(server, tiny_model):
    svc, base = server
    svc.load(tiny_model, StubTokenizer())
    code, body, headers = _post(
        base + "/v1/completions", {"prompt": [1, 2, 3], "max_tokens": 5, "temperature": 0, "stream": True}
    )
    assert code == 200
    assert headers["Content-Type"] == "text/event-stream"
    events = [line[6:] for line in body.split("\n\n") if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert len(chunks) == 5
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert all(c["choices"][0]["finish_reason"] is None for c in chunks[:-1])


@pytest.mark.parametrize(
    "bad",
    [
        {"prompt": ""},
        {"prompt": 3},
        {"prompt": "x", "max_tokens": 0},
        {"prompt": "x", "temperature": -1},
        {"prompt": "x", "n": 2},
        {"prompt": "x", "stream": "yes"},
    ],
)
def test_bad_requests_rejected(server, tiny_model, bad):
    svc, base = server
    svc.load(tiny_model, StubTokenizer())
    code, body, _ = _post(base + "/v1/completions", bad)
    assert code == 400
    assert "error" in json.loads(body)


def test_request_too_long_for_context_is_400(server, tiny_model):
    svc, base = server
    svc.load(tiny_model, StubTokenizer())
    code, body, _ = _post(base + "/v1/completions", {"prompt": [1] * 250, "max_tokens": 100})
    assert code == 400 and "exceeds context" in body


METRIC_LINE = re.compile(
    r'^[a-zA-Z_:][a-zA-Z0-9_:]*(\{([a-zA-Z_][a-zA-Z0-9_]*="(\\.|[^"\\])*",?)*\})? '
    r"(-?[0-9.eE+-]+|\+Inf|NaN)$"
)


def test_metrics_prometheus_format(server, tiny_model):
    svc, base = server
    svc.load(tiny_model, StubTokenizer())
    for _ in range(3):
        _post(base + "/v1/completions", {"prompt": "abc", "max_tokens": 4, "temperature": 0})
    code, text, headers = _get(base + "/metrics")
    assert code == 200
    assert headers["Content-Type"].startswith("text/plain; version=0.0.4")
    types = {}
    for line in text.strip().split("\n"):
        if line.startswith("# TYPE"):
            _, _, name, kind = line.split()
            types[name] = kind
        elif not line.startswith("#"):
            assert METRIC_LINE.match(line), line
    expected = {
        "paged_engine:num_requests_running": "gauge",
        "paged_engine:num_requests_waiting": "gauge",
        "paged_engine:kv_cache_usage_perc": "gauge",
        "paged_engine:num_preemptions_total": "counter",
        "paged_engine:prompt_tokens_total": "counter",
        "paged_engine:generation_tokens_total": "counter",
        "paged_engine:request_success_total": "counter",
        "paged_engine:time_to_first_token_seconds": "histogram",
        "paged_engine:inter_token_latency_seconds": "histogram",
        "paged_engine:e2e_request_latency_seconds": "histogram",
    }
    for name, kind in expected.items():
        assert types.get(name) == kind, name
    assert 'paged_engine:prompt_tokens_total{model_name="tiny-test"} 9' in text
    assert 'paged_engine:generation_tokens_total{model_name="tiny-test"} 12' in text
    assert 'paged_engine:e2e_request_latency_seconds_count{model_name="tiny-test"} 3' in text
    assert 'paged_engine:inter_token_latency_seconds_count{model_name="tiny-test"} 9' in text
    assert 'paged_engine:kv_cache_usage_perc{model_name="tiny-test"} 0' in text  # all freed


def test_histogram_buckets_cumulative():
    h = Histogram((0.1, 1.0))
    for v in (0.05, 0.1, 0.5, 5.0):
        h.observe(v)
    lines = h.render("x", {})
    assert lines == [
        'x_bucket{le="0.1"} 2',
        'x_bucket{le="1"} 3',
        'x_bucket{le="+Inf"} 4',
        "x_sum 5.65",
        "x_count 4",
    ]


def test_drain_waits_for_inflight(server, tiny_model):
    svc, base = server
    svc.load(tiny_model, StubTokenizer())
    result = {}
    t = threading.Thread(
        target=lambda: result.update(
            r=_post(base + "/v1/completions", {"prompt": "abc", "max_tokens": 40, "temperature": 0})
        )
    )
    t.start()
    while svc.idle():
        pass
    assert svc.drain(timeout=30)
    t.join()
    assert result["r"][0] == 200
    assert json.loads(result["r"][1])["usage"]["completion_tokens"] == 40


def test_config_from_env():
    c = ServerConfig.from_env(
        {
            "NUM_KV_BLOCKS": "128",
            "BLOCK_SIZE": "8",
            "MAX_NUM_SEQS": "4",
            "PORT": "9000",
            "MODEL": "openai-community/gpt2",
        }
    )
    assert (c.num_kv_blocks, c.block_size, c.max_num_seqs, c.port) == (128, 8, 4, 9000)
    with pytest.raises(ValueError):
        ServerConfig.from_env({"BLOCK_SIZE": "0"})
