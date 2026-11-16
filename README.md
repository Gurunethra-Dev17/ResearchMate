# 📄 ResearchMate

**ResearchMate** is a GenAI-powered research assistant designed to parse, index, and answer questions about academic research papers (PDFs) with strict source grounding and robust mathematical rendering.

Powered by **Streamlit**, **FAISS**, **SentenceTransformers**, and **Groq**.

---

## ✨ Features

- **Document Grounding (RAG)**: Answers questions strictly from the uploaded PDF context excerpts without hallucinations.
- **Fast Semantic Search**: Extracts, chunks, and indexes text using `all-MiniLM-L6-v2` embeddings and FAISS inner-product (cosine) search.
- **Robust LaTeX & Math Support**:
  - Automatically sanitizes and repairs malformed math delimiters (`$...$` and `$$...$$`).
  - Converts standard LaTeX environments (`equation`, `align`, `\[...\]`, `\(...\)`) for KaTeX rendering without parse errors.
  - Normalizes math symbols in user search queries for accurate retrieval against PDF extracted text.
  - Prevents math blocks from swallowing markdown lists, bold text, or prose.
- **Quick Actions**: One-click summary, objectives, methodology, results, and limitations extraction.
- **Source Page Tracking**: Every answer cites the exact pages used.
- **Multi-turn Chat**: Retains recent conversation context for natural follow-up questions.

---

## 🛠️ Tech Stack

- **Frontend & App Framework**: [Streamlit](https://streamlit.io/)
- **LLM Provider**: [Groq Cloud](https://console.groq.com/)
- **Embeddings**: [SentenceTransformers](https://sbert.net/) (`all-MiniLM-L6-v2`)
- **Vector Search**: [FAISS](https://github.com/facebookresearch/faiss)
- **PDF Extraction**: [pypdf](https://pypdf.readthedocs.io/)

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.10+ installed
- A free [Groq API Key](https://console.groq.com/keys)

### 2. Installation

Clone or extract the project, then install the dependencies:

```bash
pip install -r requirements.txt
```

### 3. Environment Setup

Create a `.env` file in the project root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
