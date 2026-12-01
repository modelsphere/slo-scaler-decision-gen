"""Smoke test: server.py serves /healthz, /readyz, /decisions from a snapshot,
and 503s /readyz + /decisions when the controller hasn't ticked yet."""

import json
import threading
import urllib.error
import urllib.request

from decision_gen import server


def _find_free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(snapshot, ready=True):
    port = _find_free_port()
    httpd = server.ThreadingHTTPServer(
        ("127.0.0.1", port),
        server.make_handler(lambda: snapshot, lambda: ready),
    )
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def _get(port, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_health_and_decisions_on_empty_snapshot():
    snapshot = {"apiVersion": "llmscaling.inference.x-k8s.io/v1alpha1", "decisions": []}
    httpd, port = _start(snapshot)
    try:
        assert _get(port, "/healthz") == (200, {"status": "ok"})
        assert _get(port, "/readyz") == (200, {"status": "ok"})
        status, body = _get(port, "/decisions")
        assert status == 200
        assert body["apiVersion"] == "llmscaling.inference.x-k8s.io/v1alpha1"
        assert body["decisions"] == []
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_not_ready_503s_readyz_and_decisions():
    """Pre-first-tick, the empty boot snapshot must not be presented as data.
    /healthz stays up so the kubelet doesn't kill a slow-starting pod."""
    snapshot = {"apiVersion": "llmscaling.inference.x-k8s.io/v1alpha1", "decisions": []}
    httpd, port = _start(snapshot, ready=False)
    try:
        s, body = _get(port, "/healthz")
        assert s == 200 and body == {"status": "ok"}

        s, body = _get(port, "/readyz")
        assert s == 503 and body["status"] == "not_ready"

        s, body = _get(port, "/decisions")
        assert s == 503 and body["status"] == "not_ready"

        s, body = _get(port, "/decisions?serviceId=foo")
        assert s == 503 and body["status"] == "not_ready"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_decisions_filtering():
    snapshot = {
        "apiVersion": "llmscaling.inference.x-k8s.io/v1alpha1",
        "decisions": [
            {"namespace": "kimi", "serviceId": "kimi-k25", "replicas": {"active": 2}},
            {"namespace": "modelforge", "serviceId": "fallback-modelforge-01",
             "replicas": {"active": 1}},
        ],
    }
    httpd, port = _start(snapshot)
    try:
        _, body = _get(port, "/decisions?namespace=kimi")
        assert [d["serviceId"] for d in body["decisions"]] == ["kimi-k25"]

        _, body = _get(port, "/decisions?serviceId=fallback-modelforge-01")
        assert [d["namespace"] for d in body["decisions"]] == ["modelforge"]

        _, body = _get(port, "/api/v1alpha1/decisions")
        assert len(body["decisions"]) == 2
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_fleets_endpoint_gated_on_ready_and_404_without_manager():
    payload = {"mode": "dry-run", "fleets": [{"name": "f", "result": "unchanged"}]}
    snapshot = {"apiVersion": "llmscaling.inference.x-k8s.io/v1alpha1", "decisions": []}
    state = {"ready": False}
    port = _find_free_port()
    httpd = server.ThreadingHTTPServer(
        ("127.0.0.1", port),
        server.make_handler(lambda: snapshot, lambda: True, lambda: payload,
                            lambda: state["ready"]),
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        s, body = _get(port, "/fleets")
        assert s == 503 and body["status"] == "not_ready"
        state["ready"] = True
        assert _get(port, "/fleets") == (200, payload)
    finally:
        httpd.shutdown()
        httpd.server_close()

    httpd, port = _start(snapshot)
    try:
        assert _get(port, "/fleets")[0] == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
