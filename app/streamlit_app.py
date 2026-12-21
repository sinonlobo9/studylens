"""StudyLens Streamlit app.  Run: streamlit run app/streamlit_app.py"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from studylens.config import settings
from studylens.llm.router import get_llm
from studylens.pipeline import ask
from studylens.prompts import MODES
from studylens.rag.retrieve import HybridRetriever, load_reranker
from studylens.rag.store import get_vectorstore, ingest_files

st.set_page_config(page_title="StudyLens", page_icon="🎓", layout="wide")
st.title("🔍 StudyLens: study with your own notes")
st.caption("Answers come only from the documents you upload, with a citation on every claim.")


@st.cache_resource
def get_retriever(method: str) -> HybridRetriever:
    return HybridRetriever(get_vectorstore(), method=method, reranker=load_reranker(settings.reranker_model))


with st.sidebar:
    mode = st.selectbox("Mode", MODES, format_func=lambda m: m.replace("_", " ").title())
    method = st.selectbox("Retrieval", ["hybrid", "dense", "bm25"])
    st.caption(f"LLM: `{settings.llm_provider}` · embeddings: `{settings.embedding_model}`")
    st.divider()
    uploads = st.file_uploader("Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploads and st.button("Add to knowledge base", type="primary"):
        with tempfile.TemporaryDirectory() as tmp, st.spinner("Indexing..."):
            paths = []
            for up in uploads:
                p = Path(tmp) / Path(up.name).name
                p.write_bytes(up.getvalue())
                paths.append(str(p))
            n = ingest_files(paths, get_retriever(method).vs)
            get_retriever(method).refresh()
        st.success(f"Indexed {n} chunks (re-uploads are de-duplicated).")
    enable_stt = st.checkbox("Voice question (STT)")
    enable_tts = st.checkbox("Read answers aloud (TTS)")

if "history" not in st.session_state:
    st.session_state.history = []

audio = st.file_uploader("Audio question", type=["wav", "mp3", "m4a"]) if enable_stt else None
question = st.chat_input("Ask about your notes...")
if audio is not None and st.button("Transcribe and ask"):
    from studylens.audio.stt import stt_transcribe_audio_file

    with tempfile.NamedTemporaryFile(suffix=Path(audio.name).suffix) as tmp:
        tmp.write(audio.getvalue())
        tmp.flush()
        question = stt_transcribe_audio_file(tmp.name)

if question:
    with st.spinner("Thinking..."):
        try:
            ans = ask(question, mode, get_retriever(method), get_llm())
        except Exception as e:  # surface provider/config errors in the UI
            st.error(str(e))
            ans = None
    if ans is not None:
        st.session_state.history.append((question, ans))


def render_quiz(quiz: dict, key: str) -> None:
    score = 0
    for i, q in enumerate(quiz["questions"]):
        st.markdown(f"**Q{i + 1}. {q['question']}**")
        if q["type"] == "mcq":
            choice = st.radio("Answer", q["options"], key=f"{key}-{i}", index=None, label_visibility="collapsed")
            if choice is not None:
                ok = choice == q["answer"]
                score += ok
                (st.success if ok else st.error)(("Correct. " if ok else f"Answer: {q['answer']}. ") + q["explanation"])
        else:
            with st.expander("Show answer"):
                st.write(q["answer"])
        st.caption(" ".join(q["citations"]))
    st.info(f"Score so far: {score}/{len(quiz['questions'])}")


for n, (q, a) in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        if a.structured and a.mode == "quiz":
            render_quiz(a.structured, key=f"quiz{n}")
        elif a.structured and a.mode == "flashcards":
            for card in a.structured["cards"]:
                with st.expander(card["front"]):
                    st.write(card["back"])
                    st.caption(" ".join(card["citations"]))
        else:
            st.markdown(a.text)
        if a.invalid_citations:
            st.warning(f"Unverified citations removed from trust: {', '.join(a.invalid_citations)}")
        with st.expander(f"Sources ({len(a.retrieved)}) · {a.latency_ms}"):
            st.write(a.retrieved)
        if enable_tts and n == len(st.session_state.history) - 1 and a.text:
            from studylens.audio.tts import tts_to_mp3_bytes

            try:
                st.audio(tts_to_mp3_bytes(a.text[:2500]), format="audio/mpeg")
            except Exception as e:
                st.info(f"TTS unavailable: {e}")
