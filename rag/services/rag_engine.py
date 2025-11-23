import os
import uuid
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from pathlib import Path

# LangChain loaders
from langchain_community.document_loaders import TextLoader, PyPDFLoader

# Document import (compatible with newer LangChain)
try:
    from langchain_core.documents import Document
except Exception:
    from langchain.schema import Document

# Optional loaders (only if you installed unstructured)
try:
    from langchain_community.document_loaders import (
        UnstructuredWordDocumentLoader,
        UnstructuredMarkdownLoader,
    )
    _HAS_UNSTRUCTURED = True
except Exception:
    _HAS_UNSTRUCTURED = False


# Ensure env is loaded even if Django imported us early
BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

# ----------------------------
# Singletons
# ----------------------------
_embedder = None
_chroma_client = None
_collection = None
_llm_client = None


# ----------------------------
# Config getters (lazy read)
# ----------------------------
def cfg(name: str, default=None):
    return os.getenv(name, default)

def cfg_int(name: str, default: int):
    return int(os.getenv(name, str(default)))


# ----------------------------
# Clients
# ----------------------------
def get_embedder():
    global _embedder
    if _embedder is None:
        model_name = cfg("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
        _embedder = SentenceTransformer(model_name)
    return _embedder


def get_chroma_collection():
    global _chroma_client, _collection
    if _chroma_client is None:
        persist_dir = cfg("CHROMA_PERSIST_DIR", "./chroma_store")
        _chroma_client = chromadb.PersistentClient(path=persist_dir)
    if _collection is None:
        _collection = _chroma_client.get_or_create_collection(name="policy_rag")
    return _collection


def get_llm_client():
    global _llm_client
    if _llm_client is None:
        api_key = cfg("OPENROUTER_API_KEY")
        base_url = cfg("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set in .env")

        _llm_client = OpenAI(
            base_url=base_url,
            api_key=api_key
        )
    return _llm_client


# ----------------------------
# File loading (txt/pdf + optional docx/md)
# ----------------------------
SUPPORTED_EXTS = {".txt", ".pdf", ".docx", ".md"}

def extract_text_and_meta(file_path: str):
    """
    Load a file (txt/pdf/docx/md) into LangChain Documents.
    Returns (full_text, extra_metadata).
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt":
        docs = TextLoader(file_path, encoding="utf-8").load()

    elif ext == ".pdf":
        # requires: pip install pypdf
        docs = PyPDFLoader(file_path).load()

    elif ext == ".docx":
        if not _HAS_UNSTRUCTURED:
            raise ValueError(
                "DOCX support requires `pip install \"unstructured[all-docs]\"`"
            )
        docs = UnstructuredWordDocumentLoader(file_path).load()

    elif ext == ".md":
        if not _HAS_UNSTRUCTURED:
            raise ValueError(
                "Markdown support requires `pip install \"unstructured[all-docs]\"`"
            )
        docs = UnstructuredMarkdownLoader(file_path).load()

    else:
        raise ValueError(f"Unsupported file type: {ext}")

    full_text = "\n\n".join(d.page_content for d in docs)

    extra_meta = {}
    if docs and docs[0].metadata:
        extra_meta.update(docs[0].metadata)

    return full_text, extra_meta


# ----------------------------
# Chunking
# ----------------------------
def chunk_text(text: str):
    chunk_size = cfg_int("CHUNK_SIZE", 500)
    chunk_overlap = cfg_int("CHUNK_OVERLAP", 120)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    doc = Document(page_content=text, metadata={})
    chunks = splitter.split_documents([doc])
    return [c.page_content for c in chunks]


# ----------------------------
# Indexing
# ----------------------------
def index_document(doc_id: int, title: str, text: str, metadata: dict):
    collection = get_chroma_collection()
    embedder = get_embedder()

    # Prevent duplicates when re-uploading same doc
    collection.delete(where={"doc_id": doc_id})

    chunks = chunk_text(text)
    print("INDEXING", title, "chunks =", len(chunks)) 

    ids = [str(uuid.uuid4()) for _ in chunks]
    metas = []
    for i, _ in enumerate(chunks):
        m = dict(metadata)
        m.update({"source": title, "doc_id": doc_id, "chunk_index": i})
        metas.append(m)

    embeddings = embedder.encode(chunks, normalize_embeddings=True).tolist()

    collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metas,
        embeddings=embeddings
    )
    print("COLLECTION COUNT =", collection.count())

    return len(chunks)


# ----------------------------
# Filtering helper
# ----------------------------
def _normalize_filters(filters: dict | None):
    if not filters:
        return None

    if any(k.startswith("$") for k in filters.keys()):
        return filters

    items = list(filters.items())
    if len(items) == 1:
        k, v = items[0]
        return {k: v}

    return {"$and": [{k: v} for k, v in items]}


# ----------------------------
# Retrieval
# ----------------------------
def retrieve(question: str, filters: dict | None = None):
    collection = get_chroma_collection()
    embedder = get_embedder()
    top_k = cfg_int("TOP_K", 5)

    q_emb = embedder.encode([question], normalize_embeddings=True)[0].tolist()
    where = _normalize_filters(filters)

    res = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
        where=where
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    hits = []
    for doc, meta, dist in zip(docs, metas, dists):
        hits.append({
            "text": doc,
            "meta": meta or {},
            "distance": float(dist)
        })
    return hits


def format_context(hits):
    lines = []
    for i, h in enumerate(hits, start=1):
        src = h["meta"].get("source", "unknown")
        cidx = h["meta"].get("chunk_index", -1)
        lines.append(f"[{i}] Source: {src} (chunk {cidx})\n{h['text']}")
    return "\n\n".join(lines)


# ----------------------------
# Generation
# ----------------------------
def generate_answer(question: str, context: str):
    client = get_llm_client()
    model = cfg("GEN_MODEL", "x-ai/grok-4.1-fast:free")

    system_msg = (
        "You are a careful RAG assistant. "
        "Answer only using the provided context. "
        "If the context is insufficient, say: "
        "\"I don't know from the provided documents.\""
    )

    user_msg = f"""Context:
{context}

Question:
{question}

Instructions:
- Use ONLY the context above.
- If you can't find the answer, say: "I don't know from the provided documents."
- Be concise but complete.
"""

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ],
        temperature=0.2
    )

    return resp.choices[0].message.content


# ----------------------------
# Full RAG pipeline
# ----------------------------
def ask(question: str, filters: dict | None = None):
    hits = retrieve(question, filters=filters)
    context = format_context(hits)
    answer = generate_answer(question, context)

    citations = [
        {
            "source": h["meta"].get("source"),
            "chunk_index": h["meta"].get("chunk_index"),
            "distance": h["distance"],
            "access_level": h["meta"].get("access_level")
        }
        for h in hits
    ]

    return answer, citations
