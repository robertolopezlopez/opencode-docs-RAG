import rag


def test_split_chunks_keeps_heading_once():
    chunks = rag._split_chunks(
        r"^## ", "## Setup\n\nBody text.\n", {"page_name": "config"}
    )
    assert len(chunks) == 1
    assert chunks[0]["section_name"] == "Setup"
    assert chunks[0]["text"].count("Setup") == 1
    assert chunks[0]["page_name"] == "config"
