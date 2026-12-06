import json
import re
import sys
from fastembed import TextEmbedding
import numpy as np
import requests


URLS = [
  "https://opencode.ai/docs/config",
         "https://opencode.ai/docs/permissions",                   
         "https://opencode.ai/docs/mcp-servers", 
     ]


model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
vectors = []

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


def build():
  chunks = fetch_chunks(URLS)

  vectors = np.array(list(model.embed([c["text"] for c in chunks])))

  vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

  np.savez("opencode.npz", vecs=vectors, meta=json.dumps(chunks))

def search(q: str):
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