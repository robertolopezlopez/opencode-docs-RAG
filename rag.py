import http
import json
import re
import sys
from datetime import datetime, timedelta
from typing import Any
from fastembed import TextEmbedding
from http import HTTPStatus
import numpy
import requests
from requests import exceptions as rex

DOC_LIST_ADDRESS = "https://opencode.ai/docs/llms.txt"


def split_chunks(pattern: re.Pattern[str], text: str, extra: dict) -> list[Any]:
    sections = re.split(pattern, text, flags=re.M)[1:]
    chunks = []
    i = 0
    while i < len(sections):
        # heading of the current section; re.split already removed '## '
        section_text = sections[i]
        section_name = section_text.split("\n", 1)[0]

        i += 1
        section_text = f"""
{extra["page_name"]}
{section_name}

{section_text}
"""
        chunks.append({"text": section_text, "section_name": section_name} | extra)
    return chunks


def _retry_request(page_name: str, page_url: str) -> requests.Response:
    for _ in range(3):
        try:
            response = requests.get(f"{page_url}.md", timeout=10)
        except Exception as e:
            print(f"WARN: GET {page_url}.md : {e}", file=sys.stderr)
            continue
        if response.status_code == HTTPStatus.OK:
            return response
    raise rex.RetryError(
        f"skipping {page_name} ({page_url}.md) {response.status_code} after 3 retries"
    )


def fetch_chunks(pages: list[Any]) -> list[str]:
    chunks = []
    processed = 0
    for page_name, page_url in pages:
        try:
            response = _retry_request(page_name, page_url)
        except rex.RetryError:
            print(
                f"WARN: skipping {page_name} ({page_url}.md) {response.status_code} after 3 retries",
                file=sys.stderr,
            )
            continue
        processed += 1

        content = response.text
        page_data = {"url": page_url, "page_name": page_name}
        sections = split_chunks(r"^## ", content, page_data)
        filter_condition = lambda s: 80 <= len(s["text"]) < 1400
        sections = [s for s in sections if filter_condition(s)]
        chunks += sections
        for section in sections:
            sub_sections = split_chunks(r"^### ", section["text"], page_data)
            chunks.extend(list(sub_sections))
    print(f"processed {processed} pages")
    return chunks


def get_urls() -> list[Any]:
    response = requests.get(DOC_LIST_ADDRESS, timeout=10)
    response.raise_for_status()
    return re.findall(
        r"\[([^\]]*)\]\((https://opencode\.ai/docs[^)\s]*)\)", response.text
    )


def build():
    chunks = fetch_chunks(get_urls())
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")

    vectors = numpy.array(list(model.embed([c["text"] for c in chunks])))
    assert len(chunks) == len(vectors)

    vectors = vectors / numpy.linalg.norm(vectors, axis=1, keepdims=True)

    numpy.savez("opencode.npz", vecs=vectors, meta=json.dumps(chunks))
    print(f"indexed {len(chunks)} chunks")


def search(q: str):
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
    data = numpy.load("opencode.npz")
    vecs = data["vecs"]
    chunks = json.loads(data["meta"].item())
    query_vectors = numpy.asarray(list(model.query_embed([q]))[0], dtype=numpy.float32)
    query_vectors = query_vectors / numpy.linalg.norm(query_vectors)
    scores = vecs @ query_vectors
    order = scores.argsort()[::-1][:3]
    for i in order:
        print(
            f"{scores[i]} | {chunks[i]['url']} | {chunks[i]['page_name']} | {chunks[i]['section_name']}"
        )
        print(chunks[i]["text"])
        if i != order[-1]:
            print("\n\n-------------------------------------\n\n")


if len(sys.argv) <= 1:
    exit(1)

if sys.argv[1] == "build":
    build()
    exit(0)

search(sys.argv[1])
