# =====================================================================
#  Soumya's AI - a local multi-PDF question answering chatbot
#  Python + Streamlit + Ollama + PyMuPDF + NumPy  (no paid API)
#
#  Run it with:   streamlit run mini_chat_app.py
# =====================================================================
import hashlib
import html
import json
import re
import time
import uuid
from pathlib import Path

import numpy as np
import pymupdf
import requests
import streamlit as st

# ---------------------------------------------------------------------
#  1. SETTINGS  (the only place where the model names are written)
# ---------------------------------------------------------------------
OLLAMA_URL  = "http://localhost:11434"
CHAT_MODEL  = "qwen2.5:1.5b"        # writes the answers
EMBED_MODEL = "nomic-embed-text"    # turns text into numbers (embeddings)

APP_DIR      = Path(__file__).resolve().parent
DATA_DIR     = APP_DIR / "mini_chat_data"                 # everything the app saves
CACHE_DIR    = DATA_DIR / "cache"                         # read PDFs + embeddings
HISTORY_FILE = DATA_DIR / "mini_chat_history.json"        # saved chats
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE           = 800     # characters in one chunk
MAX_CONTEXT_CHARS    = 5000    # PDF text sent to the model per question (smaller = faster)
SUMMARY_CHARS        = 3500    # PDF text sent to the model when explaining one PDF
MIN_SCORE            = 0.30    # below this we say "not enough information"
MAX_HISTORY_MESSAGES = 8       # how many earlier messages the model remembers
MAX_ANSWER_TOKENS    = 500     # longest answer the model may write

SYSTEM_PROMPT = (
    "You are Soumya's AI, a friendly and helpful assistant. "
    "Answer clearly and simply. If you are not sure, say so instead of inventing facts."
)
PDF_RULES = (
    "You answer questions using ONLY the document excerpts below.\n"
    "- Every excerpt is labelled with its document name. Keep facts from different "
    "documents separate and mention the document name.\n"
    "- If the answer is not in the excerpts, say: \"This is not mentioned in the PDFs.\"\n"
    "- Do not invent tools, numbers or steps. Keep the answer short and simple."
)
SUMMARY_RULES = (
    "Explain the document below in 4 to 6 simple lines: what it is about, the tools used, "
    "and the main result. Use only facts from the text. Do not invent details."
)
NOT_FOUND_TEXT = (
    "I could not find enough information in the selected PDF(s) to answer this, "
    "and I do not want to guess."
)

# ---------------------------------------------------------------------
#  2. PAGE LOOK  (dark theme, your messages on the right, AI on the left)
# ---------------------------------------------------------------------
st.set_page_config(page_title="Soumya's AI", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp, [data-testid="stAppViewContainer"] {background: #0f172a; color: #e5e7eb;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stBottom"] > div {background: #0f172a;}
[data-testid="stSidebar"] {background: #111c33; border-right: 1px solid #334155;}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3 {color: #e5e7eb;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #94a3b8;}
#MainMenu, footer {visibility: hidden;}
.block-container {max-width: 900px; padding-top: 1.6rem;}

[data-testid="stChatInput"] {background: #1e293b; border: 1px solid #334155; border-radius: 16px;}
[data-testid="stChatInput"] textarea {color: #e5e7eb; background: transparent;}
[data-testid="stChatMessage"] {background: transparent;}
[data-testid="stSidebar"] .stButton > button {background: #1e293b; color: #e5e7eb; border: 1px solid #334155;
    border-radius: 10px; text-align: left;}
[data-testid="stSidebar"] .stButton > button:hover {border-color: #38bdf8; color: #ffffff;}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {background: #5b21b6; border-color: #7c3aed; color: #ffffff;}

.hero {background: linear-gradient(135deg, #0f172a, #1e293b); border: 1px solid #334155;
       border-radius: 14px; padding: 18px 24px; margin-bottom: 14px;}
.hero-title {font-size: 26px; font-weight: 700; color: #ffffff;}
.hero-sub {font-size: 14px; color: #94a3b8; margin-top: 4px;}
.user-row {display: flex; justify-content: flex-end; margin: 10px 0;}
.user-bubble {background: #5b21b6; color: #ffffff; max-width: 75%; padding: 10px 16px;
              border-radius: 18px 18px 4px 18px; line-height: 1.55;}
.file-chip {display: inline-block; background: rgba(255,255,255,0.18); border-radius: 12px;
            padding: 2px 10px; margin: 8px 6px 0 0; font-size: 12px;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------
#  3. TALKING TO OLLAMA
# ---------------------------------------------------------------------
def installed_models():
    """Names of the models installed in Ollama, or None if Ollama is not running."""
    try:
        reply = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        reply.raise_for_status()
        return [m["name"] for m in reply.json().get("models", [])]
    except Exception:
        return None


def get_embedding(text):
    """Turn a text into a list of numbers that represents its meaning."""
    response = requests.post(f"{OLLAMA_URL}/api/embeddings",
                             json={"model": EMBED_MODEL, "prompt": text[:2000]}, timeout=120)
    response.raise_for_status()
    return response.json()["embedding"]


def stream_chat(messages, temperature=0.3):
    """Send messages to the model and yield the answer piece by piece."""
    request_data = {
        "model": CHAT_MODEL, "messages": messages, "stream": True, "keep_alive": "10m",
        "options": {"temperature": temperature, "num_predict": MAX_ANSWER_TOKENS, "num_ctx": 4096},
    }
    with requests.post(f"{OLLAMA_URL}/api/chat", json=request_data, stream=True, timeout=(10, 900)) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            if "error" in data:
                raise RuntimeError(data["error"])
            piece = data.get("message", {}).get("content", "")
            if piece:
                yield piece
            if data.get("done"):
                break


# ---------------------------------------------------------------------
#  4. PDF ENGINE  (read -> chunk -> embed -> save in the cache folder)
# ---------------------------------------------------------------------
def split_text(text):
    """Cut a long text into chunks of about CHUNK_SIZE characters (never cutting a word)."""
    chunks, current = [], ""
    for word in text.split():
        if len(current) + len(word) + 1 > CHUNK_SIZE and current:
            chunks.append(current)
            current = word
        else:
            current = (current + " " + word).strip()
    if current:
        chunks.append(current)
    return chunks


def read_pdf_pages(data):
    """Return [{"page": 1, "text": "..."}, ...]. Pages without text are skipped."""
    pages = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": number, "text": text})
    return pages


def prepare_pdf(file_id, data, on_progress=None):
    """Read and embed a PDF once and save it in the cache. Returns False if it has no text."""
    cache_file = CACHE_DIR / f"{file_id}.json"
    if cache_file.exists():
        return True

    pages = read_pdf_pages(data)
    if not pages:
        return False

    chunks = [{"page": p["page"], "text": piece, "emb": None}
              for p in pages for piece in split_text(p["text"])]
    for number, chunk in enumerate(chunks, start=1):
        chunk["emb"] = get_embedding(chunk["text"])          # emb = embedding (numbers)
        if on_progress:
            on_progress(number / len(chunks))

    cache_file.write_text(json.dumps({"pages": pages, "chunks": chunks}), encoding="utf-8")
    return True


def load_doc_data(file_id):
    """Get the pages and chunks of a PDF (from memory, or from the cache file)."""
    store = st.session_state.doc_store
    if file_id not in store:
        cache_file = CACHE_DIR / f"{file_id}.json"
        if not cache_file.exists():
            return None
        store[file_id] = json.loads(cache_file.read_text(encoding="utf-8"))
    return store[file_id]


def attach_files(chat, files):
    """Add the PDFs attached in the chat box to this chat. Returns (names added, problems)."""
    chat["batch"] += 1                                       # all files of one message = one batch
    added, problems = [], []
    for uploaded in files:
        data = uploaded.getvalue()
        file_id = hashlib.sha256(data).hexdigest()[:16]
        progress = st.progress(0.0, text=f"Reading {uploaded.name}...")
        try:
            ok = prepare_pdf(file_id, data, on_progress=lambda v: progress.progress(v, text=f"Reading {uploaded.name}..."))
        finally:
            progress.empty()
        if not ok:
            problems.append(f"{uploaded.name} has no selectable text (it may be a scanned PDF, which needs OCR).")
            continue
        chat["docs"] = [d for d in chat["docs"] if d["id"] != file_id]      # re-attached -> becomes the latest
        chat["docs"].append({"id": file_id, "name": uploaded.name, "batch": chat["batch"]})
        added.append(uploaded.name)
    return added, problems


def get_chat_docs(chat):
    """All PDFs of this chat as full documents (name, batch, pages, chunks), oldest first."""
    docs = []
    for record in chat["docs"]:
        data = load_doc_data(record["id"])
        if data:
            docs.append({**record, **data})
    return docs


# ---------------------------------------------------------------------
#  5. KNOWLEDGE USED FOR ROUTING  (your original skill keywords)
# ---------------------------------------------------------------------
SKILLS = {                                    # skill name -> how it is written in text
    "Python": r"python", "Pandas": r"pandas", "NumPy": r"numpy", "Matplotlib": r"matplotlib",
    "Seaborn": r"seaborn", "Plotly": r"plotly", "Scikit-learn": r"scikit[- ]?learn|sklearn",
    "Machine Learning": r"machine learning|ml", "Decision Tree": r"decision trees?",
    "Classification": r"classification", "NLP": r"nlp|natural language processing",
    "TF-IDF": r"tf-?idf", "Cosine Similarity": r"cosine similarity",
    "Recommendation Systems": r"recommendation systems?", "Generative AI": r"generative ai",
    "Streamlit": r"streamlit", "Joblib": r"joblib", "Pickle": r"pickle", "Jupyter Notebook": r"jupyter",
    "MySQL": r"mysql", "SQL": r"sql", "Power BI": r"power ?bi", "Tableau": r"tableau", "Excel": r"excel",
    "Data Analysis": r"data analysis", "Data Cleaning": r"data cleaning",
    "EDA": r"eda|exploratory data analysis", "Feature Engineering": r"feature engineering",
    "Model Evaluation": r"model evaluation", "Data Visualization": r"data visuali[sz]ation",
    "Dashboard Development": r"dashboards?", "Data Preprocessing": r"data preprocessing",
    "Statistical Analysis": r"statistical analysis", "Outlier Detection": r"outlier detection", "DAX": r"dax",
}
SKILL_PATTERNS = {name: re.compile(r"\b(?:" + pattern + r")\b", re.I) for name, pattern in SKILLS.items()}

# When you ASK about a skill, related names count too (asking about SQL also finds MySQL)
RELATED = {"SQL": r"|mysql|postgresql|sqlite"}
CHECK_PATTERNS = {name: re.compile(r"\b(?:" + pattern + RELATED.get(name, "") + r")\b", re.I)
                  for name, pattern in SKILLS.items()}

STOP_WORDS = {
    "the", "is", "are", "was", "were", "what", "which", "who", "when", "where", "how", "why", "my", "in",
    "on", "of", "to", "and", "a", "an", "for", "did", "do", "does", "me", "about", "this", "that", "these",
    "those", "pdf", "pdfs", "document", "documents", "file", "tell", "used", "use", "any", "there", "it",
    "with", "from", "both", "all", "each", "give", "please", "can", "you", "i", "be", "by", "as", "at",
}
GENERAL_START = re.compile(
    r"^(what is|what are|what's|whats|define|meaning of|difference between|who is|who was|how does|"
    r"how do|why is|why do|full form of|hi|hello|hey|thanks|thank you|write|translate|calculate)\b")
DOC_WORDS = {"pdf", "pdfs", "file", "files", "document", "documents", "doc", "docs", "project", "projects",
             "resume", "notes", "upload", "uploaded", "attached", "attachment", "this", "these", "both",
             "skills", "skill", "tools", "technologies", "tables", "dataset", "objective", "conclusion",
             "findings", "insights", "results", "mentioned"}
SUMMARY_WORDS = {"explain", "summarize", "summarise", "summary", "describe", "overview", "brief"}
LATEST_PHRASES = ["this project", "this pdf", "this file", "this document", "latest pdf", "last pdf",
                  "latest project", "last project", "latest file", "latest document", "recent pdf"]
ALL_PHRASES = ["all pdf", "all the pdf", "all my pdf", "all documents", "all the documents", "all files",
               "all the files", "every pdf", "each pdf", "according to all", "across all", "all uploaded"]
BROAD_WORDS = ["summar", "overview", "compare", "both", "each", "every", "describe", "list", "about"]


def words_of(text):
    """Split a text into a set of lowercase words."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def named_docs(question, docs):
    """PDFs whose file-name words (like 'metro') appear in the question."""
    common = {"notes", "interview", "project", "projects", "final", "draft", "copy", "file", "data",
              "dataset", "analysis", "analytics", "report", "study"}
    question_words = words_of(question)
    found = []
    for doc in docs:
        name_words = [w for w in words_of(Path(doc["name"]).stem) if len(w) >= 4 and w not in common]
        if any(w in question_words for w in name_words):
            found.append(doc)
    return found


def skills_in(text):
    """Skill names (Python, SQL ...) written in the text."""
    return [name for name, pattern in SKILL_PATTERNS.items() if pattern.search(text)]


# ---------------------------------------------------------------------
#  6. ROUTING  (which PDFs? or no PDF at all?)
# ---------------------------------------------------------------------
def is_general_question(question, docs):
    """True for questions like 'what is AI?' that do not need a PDF."""
    q = question.lower().strip()
    words = words_of(q)
    if words & DOC_WORDS or named_docs(question, docs):      # it talks about a PDF / project
        return False
    if GENERAL_START.match(q):
        return True
    if words & SUMMARY_WORDS:                                # 'explain machine learning' = general
        return len(words - STOP_WORDS - SUMMARY_WORDS) > 0   # plain 'explain' = explain my PDFs
    return False


def pick_scope(question, docs, is_summary):
    """Rule: named PDF -> this/latest PDF -> all PDFs -> latest upload batch -> latest PDF."""
    q = question.lower()
    words = words_of(q)

    named = named_docs(question, docs)
    if named:
        return named
    if any(phrase in q for phrase in LATEST_PHRASES):
        return [docs[-1]]

    across = (any(p in q for p in ALL_PHRASES)
              or re.search(r"\bwhich (project|projects|pdf|pdfs|file|files|document|documents)\b", q)
              or "any project" in q or words & {"both", "compare", "comparison"})
    if across:
        return list(docs)

    if is_summary:                                           # 'explain' = every PDF of the latest upload
        newest = max(doc["batch"] for doc in docs)
        return [doc for doc in docs if doc["batch"] == newest]
    return [docs[-1]]


def route(question, docs):
    """Decide what to do. Returns (action, docs_to_use, skill_terms)."""
    if is_general_question(question, docs):
        return "general", [], []
    if not docs:
        return "need_pdf", [], []

    words = words_of(question)
    terms = skills_in(question)
    is_summary = bool(words & SUMMARY_WORDS)
    scope = pick_scope(question, docs, is_summary)

    if is_summary:
        return "summary", scope, terms
    if terms:
        return "skill_check", scope, terms          # e.g. 'which project used Python?'
    if words & {"skills", "skill", "tools", "technologies", "tech"}:
        return "skill_list", scope, []              # e.g. 'which skills are used in this project?'
    return "qa", scope, []


# ---------------------------------------------------------------------
#  7. FINDING THE BEST CHUNKS  (meaning score + keyword score)
# ---------------------------------------------------------------------
def cosine_similarity(a, b):
    """1.0 = same meaning, 0.0 = unrelated."""
    a, b = np.array(a), np.array(b)
    length = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / length) if length else 0.0


def find_best_chunks(question, docs):
    """For each PDF find its best chunks. Returns ([(doc, chunks)], best_score)."""
    question_vector = get_embedding(question)
    keywords = words_of(question) - STOP_WORDS
    chunks_per_doc = max(2, 6 // len(docs))          # fewer chunks per PDF when many PDFs are used

    results, best_score = [], 0.0
    for doc in docs:
        scored = []
        for chunk in doc["chunks"]:
            meaning = cosine_similarity(question_vector, chunk["emb"])
            keyword = len(keywords & words_of(chunk["text"])) / len(keywords) if keywords else 0.0
            scored.append((0.75 * meaning + 0.25 * keyword, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)          # best first
        top = scored[:chunks_per_doc]
        if top:
            best_score = max(best_score, top[0][0])
            results.append((doc, [chunk for score, chunk in top]))
    return results, best_score


def build_context(results):
    """Join the chunks into one text. Every PDF gets an equal share, so none is cut off."""
    share = max(800, MAX_CONTEXT_CHARS // len(results))
    blocks, sources = [], []
    for doc, chunks in results:
        chunks = sorted(chunks, key=lambda c: c["page"])
        body = "\n".join(f"(page {c['page']}) {c['text']}" for c in chunks)[:share]
        blocks.append(f"=== DOCUMENT: {doc['name']} ===\n{body}")
        for c in chunks:
            label = f"{doc['name']} (page {c['page']})"
            if label not in sources:
                sources.append(label)
    return "\n\n".join(blocks), sources


def history_for_model(chat, count):
    """The last few messages (long ones are shortened so the model stays fast)."""
    return [{"role": m["role"], "content": m["content"][:700]} for m in chat["messages"][-count:]]


# ---------------------------------------------------------------------
#  8. THE ANSWERS  (each one draws in the AI bubble and returns (reply, note))
# ---------------------------------------------------------------------
def answer_general(chat, question):
    messages = ([{"role": "system", "content": SYSTEM_PROMPT}]
                + history_for_model(chat, MAX_HISTORY_MESSAGES)
                + [{"role": "user", "content": question}])
    return st.write_stream(stream_chat(messages, temperature=0.3)), ""


def answer_summary(docs):
    """Explain every PDF in scope separately (one model call per PDF)."""
    parts = []
    for doc in docs:
        st.markdown(f"**{doc['name']}**")
        text = " ".join(page["text"] for page in doc["pages"])[:SUMMARY_CHARS]
        messages = [{"role": "system", "content": SUMMARY_RULES}, {"role": "user", "content": text}]
        summary = st.write_stream(stream_chat(messages, temperature=0.0))
        parts.append(f"**{doc['name']}**\n\n{summary}")
    return "\n\n".join(parts), "Explained separately: " + ", ".join(d["name"] for d in docs)


def answer_skill_check(terms, docs):
    """'Which project used Python?' -> read the text of every PDF directly (no model guessing)."""
    lines = []
    for term in terms:
        used, missing = [], []
        for doc in docs:
            hits = []
            for page in doc["pages"]:
                match = CHECK_PATTERNS[term].search(page["text"])
                if match:
                    text = page["text"]
                    snippet = " ".join(text[max(0, match.start() - 50): match.end() + 70].split())
                    hits.append((page["page"], snippet))
            if hits:
                pages = ", ".join(str(p) for p, _ in hits)
                used.append(f"- **{doc['name']}** (page {pages}): ...{hits[0][1]}...")
            else:
                missing.append(doc["name"])
        if used:
            lines.append(f"**{term}** is used in:\n" + "\n".join(used))
            if missing:
                lines.append("Not mentioned in: " + ", ".join(missing))
        else:
            lines.append(f"**{term}** is not mentioned in " + ", ".join(d["name"] for d in docs) + ".")
    reply = "\n\n".join(lines)
    st.markdown(reply)
    return reply, "Checked the text of: " + ", ".join(d["name"] for d in docs)


def answer_skill_list(docs):
    """'Which skills are used in this project?' -> skill keywords found in each PDF."""
    lines = []
    for doc in docs:
        found = skills_in(" ".join(page["text"] for page in doc["pages"]))
        lines.append(f"**{doc['name']}**: " + (", ".join(found) if found else "no known skill keywords found."))
    reply = "\n\n".join(lines)
    st.markdown(reply)
    return reply, "Checked the text of: " + ", ".join(d["name"] for d in docs)


def answer_qa(chat, question, docs):
    """Normal PDF question: find the best chunks, ask the model, show the sources."""
    names = ", ".join(doc["name"] for doc in docs)
    st.caption("Searching in: " + names)
    with st.spinner("Finding the best passages..."):
        results, best_score = find_best_chunks(question, docs)

    # Broad questions (compare / list / about): always include the first chunk of each PDF
    is_broad = any(word in question.lower() for word in BROAD_WORDS)
    if is_broad:
        for doc in docs:
            for found_doc, chunks in results:
                if found_doc is doc and doc["chunks"][0] not in chunks:
                    chunks.insert(0, doc["chunks"][0])

    if not results or (best_score < MIN_SCORE and not is_broad):       # not enough evidence
        st.markdown(NOT_FOUND_TEXT)
        return NOT_FOUND_TEXT, "Searched in: " + names

    context, sources = build_context(results)
    messages = ([{"role": "system", "content": PDF_RULES + "\n\nDOCUMENT EXCERPTS:\n" + context}]
                + history_for_model(chat, 4) + [{"role": "user", "content": question}])
    reply = st.write_stream(stream_chat(messages, temperature=0.0))
    st.caption("Sources: " + ", ".join(sources))
    return reply, f"Searched in: {names}  |  Sources: {', '.join(sources)}"


def answer(chat, question, docs):
    """Route the question and run the right answer function."""
    action, scope, terms = route(question, docs)
    if action == "general":
        return answer_general(chat, question)
    if action == "need_pdf":
        text = "I do not see a PDF in this chat yet. Attach one with the paperclip in the chat box, or ask me a general question."
        st.markdown(text)
        return text, ""
    if action == "summary":
        return answer_summary(scope)
    if action == "skill_check":
        return answer_skill_check(terms, scope)
    if action == "skill_list":
        return answer_skill_list(scope)
    return answer_qa(chat, question, scope)


# ---------------------------------------------------------------------
#  9. SAVED CHATS
# ---------------------------------------------------------------------
def load_chats():
    chats = {}
    if HISTORY_FILE.exists():
        try:
            saved = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            saved = {}
        for chat_id, chat in saved.items():
            chats[chat_id] = {"title": chat.get("title", "Chat"), "created": chat.get("created", 0),
                              "messages": chat.get("messages", []), "docs": chat.get("docs", []),
                              "batch": chat.get("batch", 0)}
    return chats


def save_chats():
    keep = {cid: chat for cid, chat in st.session_state.chats.items() if chat["messages"]}
    HISTORY_FILE.write_text(json.dumps(keep, ensure_ascii=False, indent=2), encoding="utf-8")


def new_chat():
    st.session_state.current_id = uuid.uuid4().hex[:8]


def select_chat(chat_id):
    st.session_state.current_id = chat_id


def delete_current_chat():
    st.session_state.chats.pop(st.session_state.current_id, None)
    save_chats()
    new_chat()


def show_user_message(text, file_names):
    """Draw your message on the RIGHT side."""
    chips = "".join(f'<span class="file-chip">{html.escape(name)}</span>' for name in file_names)
    body = html.escape(text).replace("\n", "<br>")
    st.markdown(f'<div class="user-row"><div class="user-bubble">{body}{chips}</div></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------
#  10. THE SCREEN
# ---------------------------------------------------------------------
models = installed_models()
if models is None:
    st.error("Ollama is not running. Open the Ollama app, then refresh this page.")
    st.stop()
if not any(CHAT_MODEL == m or CHAT_MODEL + ":latest" == m for m in models):
    st.error(f"The chat model is not installed. Open a terminal and run:  ollama pull {CHAT_MODEL}")
    st.stop()
if not any(EMBED_MODEL in m for m in models):
    st.warning(f"PDF questions need the embedding model. Open a terminal and run:  ollama pull {EMBED_MODEL}")

if "chats" not in st.session_state:                 # app memory that survives clicks and typing
    st.session_state.chats = load_chats()
    st.session_state.current_id = uuid.uuid4().hex[:8]
    st.session_state.doc_store = {}

chat = st.session_state.chats.setdefault(
    st.session_state.current_id,
    {"title": "New chat", "created": time.time(), "messages": [], "docs": [], "batch": 0},
)

# ----- sidebar: new chat, PDFs of this chat, saved chats -----
with st.sidebar:
    st.markdown("### Soumya's AI")
    st.button("+ New chat", on_click=new_chat, use_container_width=True, type="primary")

    if chat["docs"]:
        st.markdown("**PDFs in this chat**")
        for record in chat["docs"]:
            st.caption(record["name"])

    st.markdown("**Your chats**")
    saved = [(cid, c) for cid, c in st.session_state.chats.items() if c["messages"]]
    saved.sort(key=lambda item: item[1]["created"], reverse=True)
    for cid, c in saved[:15]:
        st.button(c["title"][:30], key=f"chat_{cid}", on_click=select_chat, args=(cid,),
                  use_container_width=True, type="primary" if cid == st.session_state.current_id else "secondary")
    if chat["messages"]:
        st.button("Delete this chat", on_click=delete_current_chat, use_container_width=True)
    st.caption("Running locally with Ollama")

# ----- header and earlier messages -----
st.markdown("""<div class="hero"><div class="hero-title">Soumya's AI</div>
<div class="hero-sub">Ask anything, or attach PDFs with the paperclip in the chat box and ask questions about them.</div></div>""",
            unsafe_allow_html=True)

for message in chat["messages"]:
    if message["role"] == "user":
        show_user_message(message["content"], message.get("files", []))
    else:
        with st.chat_message("assistant"):
            st.markdown(message["content"])
            if message.get("note"):
                st.caption(message["note"])

# ----- the chat box (PDFs are attached here) -----
submission = st.chat_input("Message Soumya's AI...", accept_file="multiple", file_type=["pdf"])

if submission:
    text = (submission["text"] or "").strip()
    files = list(submission["files"] or [])
    file_names = [f.name for f in files]
    show_user_message(text, file_names)

    reply, note, failed = "", "", False
    with st.chat_message("assistant"):
        try:
            added, problems = attach_files(chat, files) if files else ([], [])
            notice = "\n\n".join("Note: " + problem for problem in problems)    # e.g. a scanned PDF
            if notice:
                st.warning(notice)

            if text:
                reply, note = answer(chat, text, get_chat_docs(chat))
            elif added:
                reply = "I have read: " + ", ".join(added) + ". Ask me anything about them."
                st.markdown(reply)
            else:
                reply = notice or "I could not read any text from the attached file(s)."
            if notice and reply != notice:
                reply = notice + "\n\n" + reply                  # keep the note in the saved chat
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach Ollama. Open the Ollama app and try again.")
            failed = True
        except Exception as error:
            st.error(f"Something went wrong: {error}")
            failed = True

    if not failed:
        chat["messages"].append({"role": "user", "content": text, "files": file_names})
        chat["messages"].append({"role": "assistant", "content": reply, "note": note})
        if len(chat["messages"]) == 2:
            chat["title"] = (text or file_names[0] if file_names else text)[:40] or "New chat"
        save_chats()
        st.rerun()                                   # redraw so the sidebar shows the new chat
