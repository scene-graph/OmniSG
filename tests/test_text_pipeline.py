"""M1 tests: span alignment correctness + mock end-to-end pipeline."""
import pytest

from omnisg import parse
from omnisg.core.context import PipelineContext
from omnisg.operators.text_align import _occurrences, span_align


def test_occurrences_exact_and_duplicates():
    text = "the cat sat on the cat mat"
    occ = _occurrences(text, "cat")
    assert occ == [(4, 7), (19, 22)]


def test_occurrences_case_insensitive_fallback():
    occ = _occurrences("A Dog runs.", "a dog")
    assert occ == [(0, 5)]


def test_occurrences_missing():
    assert _occurrences("hello world", "cat") == []


def test_span_align_builds_graph_and_claims_spans_once():
    text = "The man holds a cup. He smiles."
    ctx = PipelineContext(modality="text", text=text, model="mock")
    ctx.state["raw_parse"] = {
        "entities": [
            {"name": "man", "label": "person", "attributes": ["smiling"],
             "mentions": ["The man", "He"]},
            {"name": "cup", "label": "cup", "attributes": [], "mentions": ["a cup"]},
        ],
        "relations": [
            {"subject": "man", "predicate": "holding", "object": "cup",
             "evidence": "holds a cup"},
            {"subject": "man", "predicate": "holding", "object": "ghost"},  # unknown → dropped
        ],
    }
    ctx = span_align(ctx)
    g = ctx.graph
    assert [n.label for n in g.nodes] == ["person", "cup"]
    person = g.nodes[0]
    assert person.grounding is not None
    starts = [s.start for s in person.grounding.spans]
    assert text[starts[0]:starts[0] + 7] == "The man"
    assert len(person.grounding.spans) == 2  # coref: two mentions, two spans
    assert len(g.edges) == 1
    assert g.edges[0].evidence["text_span"]["start"] == text.index("holds a cup")


def test_span_align_ungrounded_node_survives():
    ctx = PipelineContext(modality="text", text="short text", model="mock")
    ctx.state["raw_parse"] = {
        "entities": [{"name": "x", "label": "thing", "mentions": ["not present"]}],
        "relations": [],
    }
    ctx = span_align(ctx)
    assert ctx.graph.nodes[0].grounding is None  # kept, not dropped
    assert ctx.state["ground_report"][0]["source"] == "none"


def test_span_align_name_fallback_when_mention_hallucinated():
    text = "A cat sleeps on the sofa."
    ctx = PipelineContext(modality="text", text=text, model="mock")
    ctx.state["raw_parse"] = {
        "entities": [{"name": "cat", "label": "cat",
                      "mentions": ["the fluffy feline"]}],  # LLM 改写，原文没有
        "relations": [],
    }
    ctx = span_align(ctx)
    node = ctx.graph.nodes[0]
    assert node.grounding is not None
    sp = node.grounding.spans[0]
    assert text[sp.start:sp.end].lower() == "cat"
    assert ctx.state["ground_report"][0]["source"] == "fallback"


def test_span_verify_removes_invalid_spans_and_evidence():
    from omnisg.core.schema import TextSpan
    from omnisg.operators.text_verify import span_verify

    text = "A cat sleeps on the sofa."
    ctx = PipelineContext(modality="text", text=text, model="mock")
    ctx.state["raw_parse"] = {
        "entities": [
            {"name": "cat", "label": "cat", "mentions": ["cat"]},
            {"name": "sofa", "label": "sofa", "mentions": ["sofa"]},
        ],
        "relations": [{"subject": "cat", "predicate": "sleeping on", "object": "sofa",
                       "evidence": "sleeps on the sofa"}],
    }
    ctx = span_align(ctx)
    # 注入坏数据模拟未来 aligner 出错：越界 span + 无效 evidence
    ctx.graph.nodes[0].grounding.spans.append(TextSpan(start=900, end=920))
    ctx.graph.edges[0].evidence = {"text_span": {"start": 500, "end": 510}}
    ctx = span_verify(ctx)
    assert all(sp.end <= len(text) for sp in ctx.graph.nodes[0].grounding.spans)
    assert ctx.graph.edges[0].evidence is None
    assert "removed" in ctx.state["_last_summary"]


def test_parse_mock_end_to_end():
    graph = parse("A young girl is feeding pigeons in the park.", model="mock",
                  config={})  # 隔离全局 config
    assert graph.meta.modality == "text"
    assert graph.meta.model == "mock"
    assert graph.meta.pipeline == ["llm_parse", "span_align", "span_verify"]
    assert len(graph.nodes) >= 2
    assert len(graph.edges) >= 1
    # every grounded span must slice cleanly out of the source
    for node in graph.nodes:
        if node.grounding:
            for sp in node.grounding.spans:
                assert 0 <= sp.start < sp.end <= len("A young girl is feeding pigeons in the park.")


def test_parse_unknown_modality_rejected():
    with pytest.raises(NotImplementedError):
        parse("whatever", modality="rgbd")  # RGB-D pipeline 属于 M5-b


def test_custom_model_registry_roundtrip(tmp_path, monkeypatch):
    """网页「Add model」：自定义模型入注册表、可覆盖 key、可删除。"""
    from omnisg.llm import client as llm_client

    monkeypatch.setattr(llm_client, "LOCAL_OVERRIDES_PATH",
                        str(tmp_path / "models.local.yaml"))
    llm_client.save_custom_model("my-vllm", "internvl3-8b",
                                 "http://10.0.0.2:8000/v1/",
                                 api_key="sk-test", vision=True)
    reg = llm_client.load_registry()
    entry = next(m for m in reg["models"] if m["name"] == "my-vllm")
    assert entry["custom"] and entry["base_url"] == "http://10.0.0.2:8000/v1"
    assert entry["capabilities"] == ["text", "vision"]
    status = llm_client.model_status(entry)
    assert status["custom"] and status["key_set"]
    # 编辑不填 key → 保留旧 key；save_override 直接改自定义条目
    llm_client.save_custom_model("my-vllm", "internvl3-8b",
                                 "http://10.0.0.3:8000/v1")
    entry = next(m for m in llm_client.load_registry()["models"]
                 if m["name"] == "my-vllm")
    assert entry["api_key"] == "sk-test"
    assert entry["base_url"] == "http://10.0.0.3:8000/v1"
    # 删除
    assert llm_client.remove_custom_model("my-vllm")
    assert not any(m["name"] == "my-vllm"
                   for m in llm_client.load_registry()["models"])
    assert not llm_client.remove_custom_model("gpt-4o")  # 内置不可删
