import os
from typing import List
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import numpy as np
import json

# Optional faiss: not required but faster for semantic search
try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

# Model choices (free)
CLASSIFIER_MODEL = os.environ.get("CLASSIFIER_MODEL", "distilbert-base-uncased-finetuned-sst-2-english")
GEN_MODEL = os.environ.get("GEN_MODEL", "google/flan-t5-small")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")

# Global pipelines / models (loaded once)
print("Loading LLMs (this may take a while the first time)...")
_classifier = pipeline("text-classification", model=CLASSIFIER_MODEL, top_k=None)
_generator = pipeline("text2text-generation", model=GEN_MODEL)
_embedder = SentenceTransformer(EMBED_MODEL)

# Semantic memory files
SEM_INDEX_FILE = "semantic.index"
SEM_STORE_FILE = "semantic_store.json"

# In-memory semantic store
semantic_texts: List[str] = []
semantic_index = None
if HAS_FAISS:
    dim = _embedder.get_sentence_embedding_dimension()
    try:
        if os.path.exists(SEM_INDEX_FILE):
            semantic_index = faiss.read_index(SEM_INDEX_FILE)
        else:
            semantic_index = faiss.IndexFlatL2(dim)
    except Exception:
        semantic_index = faiss.IndexFlatL2(dim)
else:
    semantic_index = None

if os.path.exists(SEM_STORE_FILE):
    try:
        semantic_texts = json.load(open(SEM_STORE_FILE, "r", encoding="utf-8"))
    except Exception:
        semantic_texts = []

# Optional: map classifier labels to marketing categories
LABEL_MAP = {
    "LABEL_0": "Cold Lead",
    "LABEL_1": "Campaign Qualified",
    "NEGATIVE": "Cold Lead",
    "POSITIVE": "Campaign Qualified"
}

def classify_text(text: str):
    """Classify input text into marketing categories using HF pipeline"""
    out = _classifier(text)

    # Normalize output: if nested list, take first inner list
    if isinstance(out, list) and len(out) > 0 and isinstance(out[0], list):
        out = out[0]

    # At this point, out is a list of dicts like [{'label': 'POSITIVE', 'score': 0.98}]
    if isinstance(out, list) and len(out) > 0 and isinstance(out[0], dict):
        best = max(out, key=lambda x: x["score"])
    elif isinstance(out, dict):
        best = out
    else:
        return {"label": "UNKNOWN", "score": 0.0}

    # Map generic labels to marketing categories
    label = LABEL_MAP.get(best["label"], best["label"])
    return {"label": label, "score": float(best["score"])}


def generate_text(prompt: str, max_length: int = 150) -> str:
    """Use text2text generation (FLAN-T5-like)."""
    if not prompt:
        return ""
    out = _generator(prompt, max_length=max_length, do_sample=False)
    if isinstance(out, list) and len(out) > 0:
        return out[0].get("generated_text") or out[0].get("text") or ""
    return ""


def embed_texts(texts: List[str]):
    """Return numpy array of embeddings (float32)."""
    if not texts:
        return np.zeros((0, _embedder.get_sentence_embedding_dimension()), dtype=np.float32)
    embs = _embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=False)
    return embs.astype(np.float32)


def semantic_add(text: str):
    """Add a single text to semantic memory (FAISS if available, else append to list)."""
    global semantic_texts, semantic_index
    if not text:
        return
    idx = len(semantic_texts)
    semantic_texts.append(text)
    emb = embed_texts([text])
    if HAS_FAISS and semantic_index is not None:
        semantic_index.add(emb)
        try:
            faiss.write_index(semantic_index, SEM_INDEX_FILE)
        except Exception:
            pass
    try:
        with open(SEM_STORE_FILE, "w", encoding="utf-8") as f:
            json.dump(semantic_texts, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return idx


def semantic_search(query: str, top_k: int = 3):
    """Return top_k texts from semantic memory relevant to query."""
    if not semantic_texts:
        return []
    q_emb = embed_texts([query])
    if HAS_FAISS and semantic_index is not None:
        D, I = semantic_index.search(q_emb, top_k)
        idxs = I[0].tolist()
    else:
        embs = embed_texts(semantic_texts)
        if embs.shape[0] == 0:
            return []
        diffs = embs - q_emb[0]
        dists = np.sum(diffs ** 2, axis=1)
        idxs = list(np.argsort(dists)[:top_k])
    results = []
    for i in idxs:
        if i < len(semantic_texts):
            results.append({"idx": i, "text": semantic_texts[i]})
    return results
