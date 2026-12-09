"""Pause / resume / cancel of web jobs (cooperative, at step boundaries)."""
import threading
import time

from fastapi.testclient import TestClient

from omnisg.core import runner
from omnisg.core.context import PipelineContext
from omnisg.core.registry import register
from omnisg.core.schema import Meta, SceneGraph
from omnisg.server import app as server

GATE = {}


@register("_test_gate")
def _gate(ctx):
    GATE["entered"].set()
    GATE["release"].wait(5)
    return ctx


@register("_test_noop")
def _noop(ctx):
    GATE.setdefault("ran", []).append(len(GATE.get("ran", [])))
    return ctx


def _fake_parse(source, model=None, modality=None, config=None, on_step=None):
    ctx = PipelineContext(modality="text", source_file=None, model="mock", config={})
    runner.run(ctx, [{"id": "a", "op": "_test_gate"}, {"id": "b", "op": "_test_noop"},
                     {"id": "c", "op": "_test_noop"}], on_step=on_step)
    return SceneGraph(meta=Meta(modality="text", pipeline=[], model="mock"), nodes=[], edges=[])


def _wait(client, job, status, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        got = client.get(f"/api/jobs/{job}").json()
        if got["status"] == status:
            return got
        time.sleep(0.05)
    raise AssertionError(f"job never reached {status}: {got['status']}")


def _start(monkeypatch, tmp_path):
    GATE.clear()
    GATE.update(entered=threading.Event(), release=threading.Event(), ran=[])
    monkeypatch.setattr(server.omnisg, "parse", _fake_parse)
    monkeypatch.setattr(server, "_RESULTS_DIR", tmp_path)
    job = server._new_job("text", "mock", text="x")
    threading.Thread(target=server._run_job, args=(job, "x", "text", "mock"), daemon=True).start()
    assert GATE["entered"].wait(5)
    return TestClient(server.app), job


def test_pause_waits_at_next_step_then_resume_finishes(monkeypatch, tmp_path):
    client, job = _start(monkeypatch, tmp_path)
    assert client.post(f"/api/jobs/{job}/pause").json()["status"] == "pausing"
    GATE["release"].set()
    paused = _wait(client, job, "paused")
    assert paused["waiting_step"] == "b" and GATE["ran"] == []
    assert [s["status"] for s in paused["steps"]] == ["done", "paused", "pending"]
    client.post(f"/api/jobs/{job}/resume")
    done = _wait(client, job, "done")
    assert [s["status"] for s in done["steps"]] == ["done", "done", "done"]


def test_cancel_stops_before_next_step(monkeypatch, tmp_path):
    client, job = _start(monkeypatch, tmp_path)
    assert client.post(f"/api/jobs/{job}/cancel").json()["status"] == "cancelling"
    GATE["release"].set()
    got = _wait(client, job, "cancelled")
    assert GATE["ran"] == [] and got["error"] is None
    assert client.post(f"/api/jobs/{job}/resume").status_code == 409


def test_cancel_while_paused(monkeypatch, tmp_path):
    client, job = _start(monkeypatch, tmp_path)
    client.post(f"/api/jobs/{job}/pause")
    GATE["release"].set()
    _wait(client, job, "paused")
    client.post(f"/api/jobs/{job}/cancel")
    _wait(client, job, "cancelled")
    assert GATE["ran"] == []
