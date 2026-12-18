import csv
import io
import json
import pickle
import re

import faiss
import numpy as np
import streamlit as st
from openai import OpenAI
from sentence_transformers import SentenceTransformer

INDEX_FILE = "book.index"
META_FILE = "chunks.pkl"
EMBED_MODEL = "all-MiniLM-L6-v2"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Local-only fallback; keep this blank/placeholder in Git and set GROQ_API_KEY in Streamlit Secrets.
GROQ_API_KEY = ""

st.set_page_config(page_title="Big Robbins Quiz & RAG", layout="wide")
st.title("Big Robbins — Quiz Generator & Book Chat")


@st.cache_resource
def load_assets():
    embedder = SentenceTransformer(EMBED_MODEL)
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE, "rb") as f:
        chunks = pickle.load(f)
    return embedder, index, chunks


def is_toc_noise(text: str) -> bool:
    return "....." in text or "· · ·" in text


def retrieve_chunks(
    query: str,
    top_k: int = 6,
    min_score: float = 0.20,
    skip_toc: bool = True,
) -> list[dict]:
    embedder, index, chunks = load_assets()
    q_vec = embedder.encode([query], normalize_embeddings=True)
    scores, indices = index.search(np.array(q_vec, dtype="float32"), top_k * 3)

    hits = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1 or score < min_score:
            continue
        item = chunks[idx]
        if skip_toc and is_toc_noise(item["text"]):
            continue
        hits.append({"score": float(score), "page": item["page"], "text": item["text"]})
        if len(hits) >= top_k:
            break
    return hits


def get_groq_key() -> str:
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return GROQ_API_KEY.strip()


def call_groq(model: str, system_prompt: str, user_prompt: str) -> str:
    key = get_groq_key()
    if not key:
        raise ValueError("Missing GROQ_API_KEY. Add it to Streamlit Secrets or local fallback.")
    client = OpenAI(api_key=key, base_url=GROQ_BASE_URL)
    resp = client.chat.completions.create(
        model=model.strip(),
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content or ""


def parse_json_array(raw: str) -> list[dict]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if match:
        data = json.loads(match.group(0))
        if isinstance(data, list):
            return data
    raise ValueError("Could not parse JSON quiz output from Groq.")


def normalize_page_ref(raw_page: object) -> str:
    text = str(raw_page if raw_page is not None else "?").strip()
    cleaned = re.sub(r"^(?:PDF\s*)?p\.?\s*", "", text, flags=re.IGNORECASE).strip()
    return cleaned or "?"


def mcqs_to_csv(mcqs: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "question",
        "option_0",
        "option_1",
        "option_2",
        "option_3",
        "correct_index",
        "explanation",
        "page_reference",
    ])
    for q in mcqs:
        opts = list(q.get("options", [])) + ["", "", "", ""]
        writer.writerow([
            q.get("question", ""),
            opts[0],
            opts[1],
            opts[2],
            opts[3],
            q.get("correct_index", 0),
            q.get("explanation", ""),
            normalize_page_ref(q.get("page_reference", "?")),
        ])
    return buf.getvalue()


with st.sidebar:
    st.header("Groq Settings")
    model = st.text_input("Model ID", value="openai/gpt-oss-120b")
    st.caption("API key is loaded automatically from Streamlit Secrets (or local fallback).")
    top_k = st.slider("Chunks per topic", min_value=3, max_value=10, value=6)
    skip_toc = st.checkbox("Skip TOC / dot-leader chunks", value=True)

tab_quiz, tab_chat = st.tabs(["Quiz Generator", "Chat with Book"])

with tab_quiz:
    col1, col2 = st.columns([3, 1])
    with col1:
        topic = st.text_input("Topic / pathology concept", value="reversible cell injury vs necrosis")
    with col2:
        num_q = st.number_input("Number of MCQs", min_value=1, max_value=10, value=5)

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        generate_clicked = st.button("Generate Quiz from Big Robbins")
    with btn_col2:
        reset_clicked = st.button("Reset Quiz")

    if reset_clicked:
        st.session_state.pop("mcqs", None)
        st.session_state.pop("answers", None)
        st.rerun()

    if generate_clicked:
        hits = retrieve_chunks(topic, top_k=top_k, skip_toc=skip_toc)
        if not hits:
            st.warning("No matching passages found in book.index.")
        else:
            context = "\n\n".join(f"[PDF p. {h['page']}]\n{h['text']}" for h in hits)
            sys_prompt = (
                "You are a pathology exam writer. Create MCQs strictly from the provided "
                "Big Robbins excerpts. Return ONLY a JSON array of objects with keys: "
                "question, options (list of 4 strings), correct_index (0-3), explanation, page_reference."
            )
            usr_prompt = f"Generate {num_q} MCQs on '{topic}' from:\n{context}"
            with st.spinner("Generating quiz with Groq..."):
                try:
                    raw = call_groq(model, sys_prompt, usr_prompt)
                    st.session_state.mcqs = parse_json_array(raw)
                    st.session_state.answers = {}
                except Exception as exc:
                    st.error(f"Error: {exc}")

    mcqs = st.session_state.get("mcqs", [])
    if mcqs:
        answers = st.session_state.setdefault("answers", {})
        correct_count = 0

        for i, q in enumerate(mcqs):
            opts = list(q.get("options", []))
            correct = int(q.get("correct_index", 0))
            page_num = normalize_page_ref(q.get("page_reference", "?"))

            st.markdown(f"### Q{i + 1} (PDF p. {page_num})")
            st.write(q.get("question", ""))
            choice = st.radio(
                "Choose an option",
                options=list(range(len(opts))),
                format_func=lambda idx, o=opts: o[idx],
                key=f"q_{i}",
            )
            if st.button("Check Answer", key=f"chk_{i}"):
                answers[i] = choice

            if i in answers:
                picked = answers[i]
                if picked == correct:
                    correct_count += 1
                    st.success(f"Correct — {q.get('explanation', '')}")
                else:
                    ans_text = opts[correct] if 0 <= correct < len(opts) else ""
                    st.error(f"Incorrect. Correct answer: {ans_text}. {q.get('explanation', '')}")

        st.divider()
        st.info(f"Score: {correct_count} / {len(mcqs)} (Checked {len(answers)} / {len(mcqs)})")

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                "Download Quiz (JSON)",
                data=json.dumps(mcqs, indent=2),
                file_name="robbins_quiz.json",
                mime="application/json",
            )
        with dl_col2:
            st.download_button(
                "Download Quiz (CSV)",
                data=mcqs_to_csv(mcqs),
                file_name="robbins_quiz.csv",
                mime="text/csv",
            )

with tab_chat:
    question = st.text_input("Ask a question from Big Robbins")
    if st.button("Ask Book") and question.strip():
        hits = retrieve_chunks(question, top_k=top_k, skip_toc=skip_toc)
        context = "\n\n".join(f"[PDF p. {h['page']}]\n{h['text']}" for h in hits)
        sys_prompt = (
            "Answer strictly from the provided Big Robbins excerpts and cite PDF page numbers "
            "inline like (PDF p. 46). If not covered, say so."
        )
        with st.spinner("Thinking..."):
            try:
                answer = call_groq(model, sys_prompt, f"Excerpts:\n{context}\n\nQuestion: {question}")
                st.markdown(answer)
                with st.expander("Retrieved Excerpts"):
                    for h in hits:
                        st.markdown(f"**PDF p. {h['page']}** (score: {h['score']:.3f})")
                        st.write(h["text"])
            except Exception as exc:
                st.error(f"Error: {exc}")
