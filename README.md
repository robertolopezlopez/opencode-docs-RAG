# small rag

this tiny rag is a demo on some opencode documents

uv tool python rag.py build

fetches each document, splits it in chunks, calculates embeddings and saves them in `opencode.npz`

uv tool python rag.py "your query"

from `opencode.npz`, it loads npz vectors and npz chunks; calculates query result vectors and scores; prints scores, url and beginning of the chunk
