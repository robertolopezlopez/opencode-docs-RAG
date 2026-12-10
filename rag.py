import http
import json
import re
import sys
from typing import Any
from fastembed import TextEmbedding
import numpy
import requests


DOC_LIST_ADDRESS = "https://opencode.ai/docs/llms.txt"


def split_chunks(pattern: re.Pattern[str], text: str, extra: dict) -> list[Any]:
  sections = re.split(pattern, text, flags=re.M)[1:]
  chunks = []
  i = 0
  while i < len(sections):
    # heading of the current section; re.split already removed '## '
    section_name = sections[i].split("\n", 1)[0]
    section_text = sections[i]
    
    i += 1
    # skip chunks too short and too long
    # if not 80 <= len(section_text) < 1400:
    #   continue
    section_text = f"""
{extra["page_name"]}
{section_name}

{section_text}
"""
    chunks.append({"text": section_text, "section_name": section_name} | extra)
  return chunks


def fetch_chunks(pages: list[Any]) -> list[str]:
  chunks = []
  for page_name, page_url in pages:
    response = requests.get(f"{page_url}.md", timeout=10)
    if response.status_code != 200:
      continue
  
    content = response.text
    page_data = {"url": page_url, "page_name": page_name}
    sections = split_chunks(r"^## ", content, page_data)
    for section in sections:
      sub_sections = split_chunks(r"^### ", section["text"], page_data)
      sub_sections = filter(lambda s: 80 <= len(s) < 1400, sections)
      chunks.extend(sub_sections)
    sections = filter(lambda s: 80 <= len(s) < 1400, sections)
    chunks.extend(sections)
  return chunks


def get_urls() -> list[Any]:
  response = requests.get(DOC_LIST_ADDRESS, timeout=10)
  response.raise_for_status()
  return re.findall(r"\[([^\]]*)\]\((https://opencode\.ai/docs[^)\s]*)\)", response.text)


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
  vecs = data['vecs']
  chunks = json.loads(data['meta'].item())
  query_vectors = numpy.asarray(list(model.query_embed([q]))[0], dtype=numpy.float32)
  query_vectors = query_vectors / numpy.linalg.norm(query_vectors)
  scores = vecs @ query_vectors
  order = scores.argsort()[::-1][:3]
  for i in order:
    print(f"{scores[i]} | {chunks[i]['url']} | {chunks[i]['page_name']} | {chunks[i]['section_name']}")
    print(chunks[i]["text"])
    if i != order[-1]:
      print("\n\n-------------------------------------\n\n")

if len(sys.argv) <= 1:
  exit(1)

if sys.argv[1] == 'build':
  build()
  exit(0)

search(sys.argv[1])