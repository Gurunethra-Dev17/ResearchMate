import os
import re

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

# ---------- Config ----------
LLM_MODEL = "openai/gpt-oss-120b"   # check console.groq.com/docs/models if this errors
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 1000      # characters
CHUNK_OVERLAP = 200
TOP_K = 5
HISTORY_TURNS = 4
NOT_FOUND = "I couldn't find this in the paper."

SYSTEM_PROMPT = f"""You are ResearchMate, an assistant that answers questions about ONE research paper.

Rules:
1. Use ONLY the provided context excerpts. Never use outside knowledge.
2. Every excerpt is labelled with its page, like [Page 4]. Mention the pages you used, e.g. (Page 4).
3. If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
4. Never invent findings, numbers, authors, or citations.
5. Explain in simple, clear language unless asked otherwise.
6. Mathematical formatting:
   - Use standard LaTeX math: `$...$` for inline math and `$$...$$` for display equations.
   - ALWAYS ensure delimiters are balanced and closed. Never leave an unclosed `$` or `$$`, and never output a closing delimiter without an opening delimiter.
   - Keep markdown formatting (bullets `*`, bold `**`, list numbers) and introductory/explanatory prose OUTSIDE math blocks.
   - Keep punctuation like commas, colons, and phrases (e.g. "as follows:") OUTSIDE display math delimiters.
   - For indexed sequences, write `$(E_t)_{{t \\in \\mathbb{{N}}}}$` instead of `${{E_t}}_{{t \\in \\mathbb{{N}}}}$`.
   - Never use raw LaTeX layout commands like `\\qquad`, `\\quad`, or `\\hspace` at the beginning of equations or outside display math.
   - Example: $\\frac{{\\Delta x_t}}{{x_t}} \\le \\frac{{\\Delta y_t}}{{y_t}}$."""

# Targeted queries for the sidebar buttons
SECTION_QUERIES = {
    "Summary": (
        "abstract overview main contribution conclusion of the paper",
        "Write a short summary of this paper in 5-6 sentences: the problem, the approach, the key result.",
    ),
    "Objectives": (
        "aim objective purpose goal research question of the study",
        "What are the objectives of this paper? List them as short bullet points.",
    ),
    "Methodology": (
        "methodology method approach dataset experiment setup model architecture",
        "Explain the methodology used by the researchers in simple language.",
    ),
    "Results": (
        "results findings accuracy performance evaluation comparison",
        "What are the main results and findings? Include key numbers if present.",
    ),
    "Limitations": (
        "limitations future work weaknesses drawbacks challenges",
        "What limitations does the paper mention? If none are stated, say so.",
    ),
}


# ---------- Cached resources ----------
@st.cache_resource(show_spinner="Loading embedding model (first run downloads it)...")
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


def get_groq_client():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    return Groq(api_key=key)


# ---------- PDF processing ----------
def extract_pages(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i, "text": text})
    return pages


def chunk_pages(pages):
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for p in pages:
        text = p["text"]
        for start in range(0, len(text), step):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"page": p["page"], "text": piece})
    return chunks


def build_index(chunks, embedder):
    vectors = embedder.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product == cosine (normalized)
    index.add(vectors)
    return index


# ---------- RAG ----------
def clean_query_for_retrieval(query):
    """Normalize LaTeX math expressions in queries to plain text/symbols for semantic search."""
    if not query:
        return ""
    q = query
    q = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"\1 / \2", q)
    symbols = {
        r"\Delta": "Δ", r"\delta": "δ", r"\alpha": "α", r"\beta": "β",
        r"\le": "≤", r"\ge": "≥", r"\in": "∈", r"\ne": "≠",
        r"\times": "×", r"\pm": "±", r"\infty": "∞",
    }
    for cmd, sym in symbols.items():
        q = q.replace(cmd, sym)
    q = re.sub(r"\\[a-zA-Z]+", " ", q)
    q = q.replace("$", " ")
    q = re.sub(r"[{}^_]", " ", q)
    return " ".join(q.split())


def retrieve(query, index, chunks, embedder, k=TOP_K):
    q = embedder.encode([query], normalize_embeddings=True).astype("float32")
    _, ids = index.search(q, min(k, len(chunks)))
    hits = [chunks[i] for i in ids[0] if i != -1]
    return sorted(hits, key=lambda c: c["page"])  # reading order


def format_context(hits):
    return "\n\n".join(f"[Page {h['page']}]\n{h['text']}" for h in hits)


def ask_llm(client, question, hits, history):
    context = format_context(hits)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # recent turns for follow-up questions
    messages += [
        {"role": m["role"], "content": m["content"]}
        for m in history[-HISTORY_TURNS * 2:]
    ]
    messages.append({
        "role": "user",
        "content": f"Context from the paper:\n\n{context}\n\nQuestion: {question}",
    })
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.1,
        max_tokens=1200,
    )
    return resp.choices[0].message.content.strip()


def clean_math_content(s):
    """Clean and normalize LaTeX math expressions for KaTeX rendering."""
    s = s.strip()
    # Strip leading/trailing \qquad, \quad, and edge punctuation
    s = re.sub(r"^(?:\\qquad|\\quad|\s)+", "", s)
    s = re.sub(r"(?:\\qquad|\\quad|\s)+$", "", s)
    # Fix double backslashes before LaTeX command names (e.g. \\le -> \le)
    s = re.sub(r"\\\\(?=[A-Za-z])", r"\\", s)
    # Restore escaped underscores if erroneously escaped in subscripts
    s = re.sub(r"\\_", "_", s)

    # Convert Unicode math glyphs to KaTeX supported commands
    symbols = {
        "Δ": r"\Delta", "δ": r"\delta", "α": r"\alpha", "β": r"\beta",
        "γ": r"\gamma", "θ": r"\theta", "λ": r"\lambda", "μ": r"\mu",
        "π": r"\pi", "σ": r"\sigma", "ω": r"\omega", "∈": r"\in",
        "≤": r"\le", "≥": r"\ge", "≠": r"\ne", "×": r"\times",
        "±": r"\pm", "∞": r"\infty", "→": r"\to", "⇒": r"\implies",
        "⇔": r"\iff", "∑": r"\sum", "∏": r"\prod", "√": r"\sqrt",
        "·": r"\cdot", "∘": r"\circ", "∼": r"\sim", "≈": r"\approx",
    }
    for symbol, command in symbols.items():
        s = s.replace(symbol, command)

    # Remove interior single dollars accidentally trapped inside
    s = s.replace("$", "")
    # Normalize \tag{...} to plain label spacing
    s = re.sub(r"\\tag\{([^}]*)\}", r"\\quad(\1)", s)
    return s


def fix_math(text):
    """
    Robustly repair LaTeX math delimiters, environments, and syntax so that
    Streamlit's KaTeX renderer does not fail or display error spans in red.
    """
    if not text:
        return ""

    # 1. Convert standard LaTeX environments into display math $$...$$
    def replace_env(m):
        env = m.group(1)
        body = m.group(2).strip()
        if "align" in env or "gather" in env:
            return f"\n\n$$\\begin{{aligned}}\n{body}\n\\end{{aligned}}$$\n\n"
        return f"\n\n$${body}$$\n\n"

    text = re.sub(
        r"\\begin\{(equation\*?|align\*?|gather\*?)\}([\s\S]*?)\\end\{\1\}",
        replace_env,
        text,
    )

    # 2. Convert LaTeX bracket delimiters \[ ... \] and \( ... \)
    text = re.sub(
        r"\\\[([\s\S]*?)\\\]",
        lambda m: f"\n\n$${m.group(1).strip()}$$\n\n",
        text,
    )
    text = re.sub(
        r"\\\(([\s\S]*?)\\\)",
        lambda m: f"${m.group(1).strip()}$",
        text,
    )

    # 3. Fix sequence subscript syntax errors like ${E_t}_{t\in\mathbb N}$ -> $(E_t)_{t\in\mathbb N}$
    text = re.sub(
        r"\$\{([^{}]+)\}_\{([^{}]+)\}\$?",
        lambda m: f"$({m.group(1)})_{{{m.group(2)}}}$",
        text,
    )

    # 4. Handle lines with dangling/unmatched $$ openers or closers
    def fix_dangling_line(line):
        stripped = line.strip()
        # Line starting with \qquad or \quad and ending with $$ or $$ followed by text
        m = re.match(r"^(?:\\qquad|\\quad|\s)+([^\n$]+)\$\$(.*)$", stripped)
        if m:
            expr, rest = m.group(1).strip(), m.group(2).strip()
            expr = expr.rstrip(" ,;")
            if rest:
                return f"${clean_math_content(expr)}$ {rest}"
            else:
                return f"$${clean_math_content(expr)}$$"

        # Standalone equation line ending in $$ without an opening $$
        if stripped.endswith("$$") and stripped.count("$$") == 1:
            content = stripped[:-2].strip().rstrip(" ,;")
            return f"$${clean_math_content(content)}$$"

        # Standalone equation line starting with $$ without a closing $$
        if stripped.startswith("$$") and stripped.count("$$") == 1:
            content = stripped[2:].strip().rstrip(" ,;")
            return f"$${clean_math_content(content)}$$"

        return line

    lines = [fix_dangling_line(l) for l in text.split("\n")]
    text = "\n".join(lines)

    # 5. Fix collapsed list items following a colon or period in prose
    text = re.sub(r"([.:;])\s*\*\s+\*\*", r"\1\n\n* **", text)

    # 6. Process paragraphs separately to prevent math blocks from swallowing prose
    paragraphs = text.split("\n\n")
    cleaned_paragraphs = []

    for para in paragraphs:
        if not para.strip():
            continue

        # Balance $$ on paragraph level if count is odd
        if para.count("$$") % 2 != 0:
            plines = para.split("\n")
            in_disp = False
            for idx, pl in enumerate(plines):
                c = pl.count("$$")
                if in_disp:
                    if c % 2 == 1:
                        in_disp = False
                else:
                    if c % 2 == 1:
                        if pl.strip().startswith("$$") and not pl.strip().endswith("$$"):
                            in_disp = True
                        elif pl.strip().endswith("$$") and not pl.strip().startswith("$$"):
                            plines[idx] = f"$${pl.strip()[:-2].strip()}$$"
                        else:
                            plines[idx] = pl.replace("$$", "$")
            if in_disp:
                plines[-1] = plines[-1] + "$$"
            para = "\n".join(plines)

        # Stash display math $$...$$
        disp_stash = []
        def stash_disp(m):
            body = clean_math_content(m.group(1))
            disp_stash.append(f"$${body}$$")
            return f"\x00D{len(disp_stash)-1}\x00"

        para = re.sub(r"\$\$(.+?)\$\$", stash_disp, para, flags=re.S)

        # In prose: fix escaped asterisks and doubled backslashes
        para = re.sub(r"\\([*])", r"\1", para)
        para = re.sub(r"\\\\\s*\n", "\n\n", para)
        # Protect currency like $10 or $ 100
        para = re.sub(r"(?<=\s)\$(?=\d)", r"\\$", para)

        # Check inline single $ parity
        unescaped_dollars = len(re.findall(r"(?<!\\)\$", para))
        if unescaped_dollars % 2 != 0:
            matches = list(re.finditer(r"(?<!\\)\$", para))
            if matches:
                last_m = matches[-1]
                pos = last_m.start()
                after = para[pos+1:]
                if any(c in after for c in [r"\in", r"\le", r"\ge", "=", "_", "^", r"\frac"]):
                    para = para + "$"
                else:
                    para = para[:pos] + para[pos+1:]

        # Clean inline math
        def replace_inline(m):
            body = clean_math_content(m.group(1))
            return f"${body}$"

        para = re.sub(r"(?<!\$)\$(?!\$)([^\n$]+?)(?<!\$)\$(?!\$)", replace_inline, para)

        # Restore display math
        para = re.sub(r"\x00D(\d+)\x00", lambda m: disp_stash[int(m.group(1))], para)

        cleaned_paragraphs.append(para)

    return "\n\n".join(cleaned_paragraphs)


def answer(question, retrieval_query=None):
    """Retrieve, ask the LLM, store in chat history."""
    client = get_groq_client()
    if client is None:
        st.error("GROQ_API_KEY not found. Add it to your .env file and restart.")
        return
    search_query = retrieval_query or clean_query_for_retrieval(question)
    hits = retrieve(
        search_query,
        st.session_state.index,
        st.session_state.chunks,
        load_embedder(),
    )
    with st.spinner("Thinking..."):
        try:
            reply = ask_llm(client, question, hits, st.session_state.messages)
            reply = fix_math(reply)
        except Exception as e:
            st.session_state.last_error = f"Groq API error: {e}"
            return
    pages = sorted({h["page"] for h in hits}) if reply != NOT_FOUND else []
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "pages": pages}
    )


# ---------- UI ----------
st.set_page_config(page_title="ResearchMate", page_icon="📄", layout="wide")
st.title("📄 ResearchMate")
st.caption("Ask questions about a research paper. Answers come only from the paper.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("1. Upload paper")
    pdf = st.file_uploader("Research paper (PDF)", type="pdf")

    if pdf and st.session_state.get("file_name") != pdf.name:
        with st.spinner("Reading and indexing the paper..."):
            pages = extract_pages(pdf)
            if not pages:
                st.error("No text found. This PDF may be a scanned image.")
            else:
                chunks = chunk_pages(pages)
                st.session_state.chunks = chunks
                st.session_state.index = build_index(chunks, load_embedder())
                st.session_state.file_name = pdf.name
                st.session_state.n_pages = len(pages)
                st.session_state.messages = []

    ready = "index" in st.session_state
    if ready:
        st.success(
            f"{st.session_state.file_name}\n\n"
            f"{st.session_state.n_pages} pages, {len(st.session_state.chunks)} chunks"
        )

    st.header("2. Quick actions")
    for label, (rq, prompt) in SECTION_QUERIES.items():
        if st.button(label, use_container_width=True, disabled=not ready):
            answer(prompt, retrieval_query=rq)

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "index" not in st.session_state:
    st.info("Upload a PDF in the sidebar to get started.")
else:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(fix_math(m["content"]))
            if m.get("pages"):
                st.caption("Sources: pages " + ", ".join(map(str, m["pages"])))
    if st.session_state.get("last_error"):
        st.error(st.session_state.pop("last_error"))
    if q := st.chat_input("Ask a question about the paper..."):
        answer(q)
        st.rerun()
