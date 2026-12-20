import json
import shutil
from pathlib import Path

import rag

FIXTURES = Path(__file__).parent / "fixtures"


class FixedQueryModel:
    def __init__(self, vector):
        self.vector = vector

    def query_embed(self, queries):
        return [self.vector]


def test_search_fixture_top_hit(tmp_path, monkeypatch, capsys):
    shutil.copy(FIXTURES / "opencode.npz", tmp_path / "opencode.npz")
    monkeypatch.chdir(tmp_path)
    queries = json.loads((FIXTURES / "queries.json").read_text())

    for item in queries:
        monkeypatch.setattr(
            rag, "TextEmbedding", lambda name, v=item["embedding"]: FixedQueryModel(v)
        )
        rag.search(item["query"])
        lines = [l for l in capsys.readouterr().out.splitlines() if " | " in l]
        assert lines[0].split(" | ")[1] == item["expected_url"]
