import json
import re
import sys
from typing import Any
from fastembed import TextEmbedding
from http import HTTPStatus
import numpy
import requests
from requests import exceptions as rex

DOC_LIST_ADDRESS = "https://opencode.ai/docs/llms.txt"


def _split_chunks(pattern: re.Pattern[str], text: str, extra: dict) -> list[dict]:
    sections = re.split(pattern, text, flags=re.M)[1:]
    chunks = []
    i = 0
    while i < len(sections):
        # re.split removed only the marker, so the heading is the first line
        section_text = sections[i]
        section_name = section_text.split("\n", 1)[0]

        i += 1
        section_text = f"""
{extra["page_name"]}
{section_text}
"""
        chunks.append({"text": section_text, "section_name": section_name} | extra)
    return chunks


def _retry_request(page_name: str, page_url: str) -> requests.Response:
    response = None
    for _ in range(3):
        try:
            response = requests.get(f"{page_url}.md", timeout=10)
        except Exception as e:
            print(f"WARN: GET {page_url}.md : {e}", file=sys.stderr)
            continue
        if response.status_code == HTTPStatus.OK:
            return response
        if 300 <= response.status_code < 500:
            break
    msg = f"skipping {page_name} ({page_url}.md) {response.status_code if response is not None else ''}"
    if response is None or not 300 <= response.status_code < 500:
        msg += " after 3 retries"
    raise rex.RetryError(msg)


def _fetch_chunks(pages: list[Any]) -> list[dict]:
    chunks = []
    processed = 0
    filter_condition = lambda s: 80 <= len(s["text"]) < 1400
    for page_name, page_url in pages:
        try:
            response = _retry_request(page_name, page_url)
        except rex.RetryError as e:
            print(
                f"WARN: {e}",
                file=sys.stderr,
            )
            continue
        processed += 1

        content = response.text
        page_data = {"url": page_url, "page_name": page_name}
        sections = _split_chunks(r"^## ", content, page_data)
        for section in sections:
            text = section["text"]

            sub_sections = _split_chunks(r"^### ", text, page_data)
            sub_sections = [s for s in sub_sections if filter_condition(s)]
            chunks.extend(sub_sections)
        sections = [s for s in sections if filter_condition(s)]
        chunks += sections
    print(f"INFO: processed {processed} pages")
    if len(pages) != processed:
        print(f"WARN: some pages were not processed")
    return chunks


def _get_urls() -> list[Any]:
    response = requests.get(DOC_LIST_ADDRESS, timeout=10)
    response.raise_for_status()
    return re.findall(
        r"\[([^\]]*)\]\((https://opencode\.ai/docs[^)\s]*)\)", response.text
    )


def build():
    chunks = _fetch_chunks(_get_urls())
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")

    vectors = numpy.array(list(model.embed([c["text"] for c in chunks])))
    assert len(chunks) == len(vectors)

    vectors = vectors / numpy.linalg.norm(vectors, axis=1, keepdims=True)

    vectors = numpy.round(vectors * 127).astype(numpy.int8)
    numpy.savez("opencode.npz", vecs=vectors, meta=json.dumps(chunks))
    print(f"indexed {len(chunks)} chunks")


def search(q: str):
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
    data = numpy.load("opencode.npz")
    vecs = data["vecs"]
    chunks = json.loads(data["meta"].item())
    query_vectors = numpy.asarray(list(model.query_embed([q]))[0], dtype=numpy.float32)
    query_vectors = query_vectors / numpy.linalg.norm(query_vectors)
    query_vectors_i8 = numpy.round(query_vectors * 127).astype(numpy.int8)
    scores = (vecs.astype(numpy.int32) @ query_vectors_i8.astype(numpy.int32)) / 127**2
    order = scores.argsort()[::-1][:3]
    for i in order:
        print(
            f"{scores[i]} | {chunks[i]['url']} | {chunks[i]['page_name']} | {chunks[i]['section_name']}"
        )
        print(chunks[i]["text"])
        if i != order[-1]:
            print("\n\n-------------------------------------\n\n")


if __name__ == "__main__":
    if len(sys.argv) <= 1:
        exit(1)

    if sys.argv[1] == "build":
        build()
        exit(0)

    search(sys.argv[1])
