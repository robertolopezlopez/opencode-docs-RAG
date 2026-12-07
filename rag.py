import http
import json
import re
import sys
from fastembed import TextEmbedding
import numpy as np
import requests


URLS = []
DOC_LIST_ADDRESS = "https://opencode.ai/docs/llms.txt"


def fetch_chunks(pages: list[str]) -> list[str]:
  chunks = []
  for p in pages:
    response = requests.get(f"{p}.md", timeout=10)
    if response.status_code != 200:
      continue
  
    content = response.text
    sections = re.split(r"^## ", content, flags=re.M)[1:]
    for s in sections:
      chunks.append({"url": p, "text": s})
  return chunks


def get_urls():
  global URLS
  if not URLS:
    response = requests.get(DOC_LIST_ADDRESS, timeout=10)
    response.raise_for_status()
    URLS = re.findall(r"\((https://opencode\.ai/docs[^)\s]*)\)", response.text)
  return URLS


def build():
  chunks = fetch_chunks(get_urls())
  model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")

  vectors = np.array(list(model.embed([c["text"] for c in chunks])))
  assert len(chunks) == len(vectors)

  vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

  np.savez("opencode.npz", vecs=vectors, meta=json.dumps(chunks))
  print(f"indexed {len(chunks)} chunks")

def search(q: str):
  model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
  data = np.load("opencode.npz")
  vecs = data['vecs']
  chunks = json.loads(data['meta'].item())
  query_vectors = np.asarray(list(model.query_embed([q]))[0], dtype=np.float32)
  query_vectors = query_vectors / np.linalg.norm(query_vectors)
  scores = vecs @ query_vectors
  order = scores.argsort()[::-1][:3]
  for i in order:
    print(f"\n\n{scores[i]} {chunks[i]['url']}")
    print(chunks[i]["text"][:100])

if len(sys.argv) <= 1:
  exit(1)

if sys.argv[1] == 'build':
  build()
  exit(0)

search(sys.argv[1])