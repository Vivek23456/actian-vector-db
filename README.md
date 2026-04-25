# FieldMind

Offline field-maintenance search for disconnected sites: **Actian VectorAI DB** stores dense vectors; the app fuses **semantic (MiniLM)** and **lexical (BM25)** with **reciprocal rank fusion (RRF)**, with optional **multimodal CLIP** and **Ollama** for a short local answer. Built for the [Actian VectorAI DB Build Challenge](https://dorahacks.io/hackathon/2097/detail).

## Why this fits the rubric

| Criterion | What FieldMind does |
|---|---|
| **VectorAI DB (30%)** | All chunks live in gRPC collections; two named vector spaces: text (384d) + image (512d). |
| **Hybrid fusion** | Dense top-k + BM25 top-k → **RRF** (not a single stale ranker). |
| **Filtered search** | Sidebar filters: `asset` + part-number substring, applied to fused hits. |
| **Multimodal** | `sentence-transformers/clip-ViT-B-32` for images; fused with text hits for image queries. |
| **Offline / ARM (bonus)** | Embeddings and DB are local; no cloud keys required. Ollama optional via `OLLAMA_BASE_URL`. |

## Prerequisites

- Python 3.10+
- Docker (for VectorAI DB)
- The hackathon’s **`actian-vectorai`** client and the **DB container image** from the official quickstart (see Discord: `https://discord.gg/432A2M63Py`).

> **Note:** The public PyPI name may be distributed alongside the challenge materials. If `pip install actian-vectorai` fails, use the source / index link from Discord.

## Quick start

1. **Start the database** (image name may differ — use the one from Actian’s repo):

   ```bash
   cp .env.example .env
   docker compose up -d
   ```

   Set `VECTORAI_GRPC=localhost:50051` in `.env` if your compose maps that port.

2. **Create a venv and install**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e .
   # If actian-vectorai is not on PyPI for you, install it first per Actian’s instructions, then: pip install -e . --no-deps
   pip install -r requirements.txt
   ```

3. **Sample data** (optional demo image):

   ```bash
   python scripts/seed_demo_image.py
   ```

4. **Ingest** manuals + images into VectorAI DB + BM25 index:

   ```bash
   export FIELDMIND_DATA=$PWD/data/sample
   python scripts/ingest_all.py
   ```

5. **Run the UI**

   ```bash
   export FIELDMIND_DATA=$PWD/data/sample
   streamlit run fieldmind/app.py
   ```

6. **Optional: Ollama** (local LLM for synthesis only — not required for search):

   ```bash
   export OLLAMA_BASE_URL=http://127.0.0.1:11434
   ollama pull qwen2.5:7b-instruct
   ```

## Environment

| Variable | Meaning |
|---|---|
| `VECTORAI_GRPC` | Host:port of VectorAI DB gRPC (default `localhost:50051`). |
| `FIELDMIND_DATA` | Data root; expects `manuals/`, `images/`, and writes `bm25_corpus.jsonl` here. |
| `OLLAMA_BASE_URL` | If set, the UI can call Ollama for a short answer from top chunks. |
| `FIELDMIND_TEXT_COLLECTION` / `FIELDMIND_IMAGE_COLLECTION` | Override collection names. |

## Architecture

```text
[PDF/MD + images] → [chunking] → [MiniLM / CLIP embeddings] → [Actian: upsert]
                                       ↓
[Query] → [MiniLM] → [vector top-k] ──┬→ [RRF] → [metadata filters] → [UI / Ollama]
          [BM25]   → [lexical top-k] —┘
[Query + image] → [CLIP] → [image top-k] ──→ [RRF with text]
```

## Demo video checklist

- Show **wifi/airplane off** and search still working.
- Show **one** query with **hybrid** (semantic + keyword) and **RRF** in the story.
- Show **filter** (asset or part no.).
- (Optional) **multimodal** with `demo_crack.png`.

## License

MIT (sample content is synthetic for demo use).
