from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# Allow running as `streamlit run fieldmind/app.py` from project root
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fieldmind.config import get_settings
from fieldmind.ingest import ingest_images, ingest_manuals
from fieldmind.search import FusedResult, hybrid_text_search, multimodal_search, ollama_answer
from fieldmind import store

LOGO_CANDIDATES = [
    _ROOT / "assets" / "logo.png",
    _ROOT / "assets" / "logo.jpg",
    _ROOT / "assets" / "logo.jpeg",
]
LOGO_PATH = next((p for p in LOGO_CANDIDATES if p.is_file()), None)

st.set_page_config(
    page_title="FieldMind",
    page_icon=str(LOGO_PATH) if LOGO_PATH else "",
    layout="wide",
    initial_sidebar_state="expanded",
)

if LOGO_PATH:
    st.image(str(LOGO_PATH), width=280)

st.title("FieldMind")
st.caption("Offline field maintenance: Actian VectorAI DB + dense + BM25 (RRF) + optional CLIP + local Ollama.")


@st.cache_resource
def _check_vectorai() -> str:
    try:
        store.ping()
    except Exception as e:
        return str(e)[:200]
    return "ok"


st.sidebar.subheader("VectorAI DB")
status = _check_vectorai()
if status != "ok":
    st.error(
        "VectorAI DB: "
        + status
        + " — Start the engine (`docker compose up`), set `VECTORAI_GRPC`, and `pip install actian-vectorai`."
    )
else:
    st.sidebar.success("Connected")

st.sidebar.markdown("—")
st.sidebar.subheader("Ingest (sample data)")
if st.sidebar.button("Ingest `data/sample/manuals` + `images`"):
    with st.spinner("Ingesting… (first run downloads models)"):
        n = ingest_manuals()
        m = ingest_images()
    st.sidebar.success(f"Manual chunks: {n}  ·  Images: {m}")

q = st.text_input("Question / symptoms / part no.", placeholder="e.g. seal failure 80 PSI or P/N 4521-B")
mode = st.radio("Search mode", ["Hybrid (semantic + keyword RRF)", "Multimodal (text + image)"])

assets = [
    "all",
    "centrifugal_pump_101",
    "hydrau_unit_h22",
    "unknown",
]
s = get_settings()
asset = st.selectbox("asset filter (metadata)", assets, index=0)
part_f = st.text_input("Part number substring (optional filter)", value="")

img_file = st.file_uploader("Optional image (multimodal): defect photo or component", type=["png", "jpg", "jpeg", "webp"])
pil = None
if img_file is not None:
    from PIL import Image
    from io import BytesIO

    pil = Image.open(BytesIO(img_file.getvalue()))


if st.button("Run search", type="primary") and (q or pil is not None):
    s2 = get_settings()
    st.info(f"Collections: **{s2.text_collection}** (384d text), **{s2.image_collection}** (512d CLIP). gRPC: `{s2.vectorai_host}`")
    with st.spinner("Searching…"):
        try:
            if mode == "Multimodal (text + image)" and pil is not None:
                rows: list[FusedResult] = multimodal_search(
                    q or "describe this issue", pil, topk=10
                )
            else:
                if not (q and q.strip()):
                    st.warning("Add a text query, or use multimodal with an image.")
                    rows = []
                else:
                    rows = hybrid_text_search(
                        q.strip(), topk=10, asset=asset, part_substr=part_f
                    )
        except Exception as e:
            st.exception(e)
            rows = []

    for r in rows:
        with st.expander(
            f"#{r.rank}  {r.rrf_score:.4f}  ·  {r.source or r.chunk_id}  ·  {r.asset}"
        ):
            st.markdown(r.text or "_no text_")
            if r.part_nos:
                st.caption("Parts: " + r.part_nos)
            st.caption(f"chunk_id: `{r.chunk_id}`  ·  kind: {r.kind}")

    oll = os.environ.get("OLLAMA_BASE_URL", "").strip()
    if oll and rows and q and st.checkbox("Synthesize with Ollama (local LLM)"):
        ctx = [r.text for r in rows if r.text][:4]
        with st.spinner("Ollama…"):
            ans = ollama_answer(q, ctx)
        if ans:
            st.subheader("Assistant")
            st.write(ans)
        else:
            st.warning("Ollama did not return an answer. Is the model pulled? e.g. `ollama pull qwen2.5:7b-instruct`")
else:
    st.write("Enter a query and click **Run search**.")

st.divider()
st.markdown(
    """
**Features:** **Hybrid** = dense (MiniLM) + BM25 → **RRF**; **filtered** search by `asset` and part substring; **multimodal** = CLIP + text; optional **Ollama** with `OLLAMA_BASE_URL` (fully offline with local embeddings + DB)."""
)
