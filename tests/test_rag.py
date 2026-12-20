import json

import numpy

import rag


class FakeResponse:
    def __init__(self, text: str):
        self.text = text


class FakeModel:
    def __init__(self, name: str):
        pass

    def embed(self, texts):
        return [[3.0, 4.0, 0.0] for _ in texts]

    def query_embed(self, queries):
        return [[1.0, 0.0, 0.0]]


def test_split_chunks_keeps_heading_once():
    chunks = rag._split_chunks(
        r"^## ", "## Setup\n\nBody text.\n", {"page_name": "config"}
    )
    assert len(chunks) == 1
    assert chunks[0]["section_name"] == "Setup"
    assert chunks[0]["text"].count("Setup") == 1
    assert chunks[0]["page_name"] == "config"


def test_split_chunks_on_subheadings():
    text = "Intro\n### First\n\nOne.\n### Second\n\nTwo.\n"
    chunks = rag._split_chunks(
        r"^### ", text, {"page_name": "mcp", "url": "https://opencode.ai/docs/mcp"}
    )
    assert [c["section_name"] for c in chunks] == ["First", "Second"]
    assert all(c["url"] == "https://opencode.ai/docs/mcp" for c in chunks)
    assert chunks[0]["text"].count("First") == 1
    assert "One." in chunks[0]["text"]
    assert "Two." in chunks[1]["text"]


def test_fetch_chunks_filters_by_length(monkeypatch):
    page = (
        "## Tiny\nhi\n\n"
        "## Good\n" + "a" * 100 + "\n\n### Sub\n" + "b" * 100 + "\n\n"
        "## Huge\n" + "c" * 1500 + "\n"
    )
    monkeypatch.setattr(rag, "_retry_request", lambda *_: FakeResponse(page))
    chunks = rag._fetch_chunks([("config", "https://opencode.ai/docs/config")])
    names = {c["section_name"] for c in chunks}
    assert "Good" in names
    assert "Sub" in names
    assert "Tiny" not in names
    assert "Huge" not in names
    assert all(80 <= len(c["text"]) < 1400 for c in chunks)


def test_build_normalizes_and_saves_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rag, "TextEmbedding", FakeModel)
    monkeypatch.setattr(
        rag, "_fetch_chunks", lambda pages: [{"text": "one"}, {"text": "two"}]
    )
    monkeypatch.setattr(rag, "_get_urls", lambda: [])

    rag.build()

    data = numpy.load(tmp_path / "opencode.npz")
    vecs = data["vecs"]
    assert vecs.shape == (2, 3)
    assert vecs.dtype == numpy.int8
    assert numpy.allclose(vecs.tolist(), [[76, 102, 0], [76, 102, 0]])
    assert numpy.allclose(numpy.linalg.norm(vecs / 127.0, axis=1), 1.0, atol=0.01)
    meta = json.loads(data["meta"].item())
    assert [m["text"] for m in meta] == ["one", "two"]


def test_search_ranks_by_similarity(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rag, "TextEmbedding", FakeModel)
    chunks = [
        {"url": "low", "page_name": "p", "section_name": "s", "text": "low"},
        {"url": "high", "page_name": "p", "section_name": "s", "text": "high"},
        {"url": "mid", "page_name": "p", "section_name": "s", "text": "mid"},
    ]
    numpy.savez(
        tmp_path / "opencode.npz",
        vecs=numpy.array(
            [[0.0, 127.0, 0.0], [127.0, 0.0, 0.0], [90.0, 90.0, 0.0]],
            dtype=numpy.int8,
        ),
        meta=json.dumps(chunks),
    )

    rag.search("query")

    lines = [l for l in capsys.readouterr().out.splitlines() if " | " in l]
    assert [l.split(" | ")[1] for l in lines] == ["high", "mid", "low"]
