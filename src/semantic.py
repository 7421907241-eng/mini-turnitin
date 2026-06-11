from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Optional
from nltk.tokenize import sent_tokenize
from collections import OrderedDict
import threading

# Cache de modelos y embeddings para evitar recargas y recomputos
_MODEL_LOCK = threading.Lock()
_MODELS = {}

def _get_model(name: Optional[str] = None):
    name = name or 'paraphrase-multilingual-MiniLM-L12-v2'
    with _MODEL_LOCK:
        if name in _MODELS:
            return _MODELS[name]
        m = SentenceTransformer(name)
        _MODELS[name] = m
        return m

class EmbeddingCache:
    def __init__(self, maxsize=512):
        self.maxsize = maxsize
        self._data = OrderedDict()

    def get(self, key):
        try:
            val = self._data.pop(key)
            self._data[key] = val
            return val
        except KeyError:
            return None

    def set(self, key, val):
        if key in self._data:
            self._data.pop(key)
        self._data[key] = val
        if len(self._data) > self.maxsize:
            self._data.popitem(last=False)


_EMB_CACHE = EmbeddingCache(maxsize=1024)

def _embed(text: str, model_name: Optional[str] = None) -> np.ndarray:
    if text is None:
        return np.zeros((1,))
    key = f"{model_name or 'default'}::{hash(text)}"
    cached = _EMB_CACHE.get(key)
    if cached is not None:
        return cached
    model = _get_model(model_name)
    emb = model.encode(text, normalize_embeddings=True)
    _EMB_CACHE.set(key, emb)
    return emb

def semantic_similarity(doc1: str, doc2: str, model_name: Optional[str] = None) -> float:
    emb1 = _embed(doc1, model_name)
    emb2 = _embed(doc2, model_name)
    # embeddings already normalizados -> producto punto == cosine
    return float(np.dot(emb1, emb2))

def _sentence_local_similarity(sents1: List[str], sents2: List[str], model_name: Optional[str] = None) -> float:
    if not sents1 or not sents2:
        return 0.0
    model = _get_model(model_name)
    embs1 = model.encode(sents1, normalize_embeddings=True)
    embs2 = model.encode(sents2, normalize_embeddings=True)
    sims = np.dot(embs1, embs2.T)
    max_scores = sims.max(axis=1)
    return float(np.mean(max_scores))

def _sliding_window_similarity(doc1: str, doc2: str, window: int = 5, model_name: Optional[str] = None) -> float:
    words1 = doc1.split()
    words2 = doc2.split()
    if len(words1) < window or len(words2) < window:
        return semantic_similarity(doc1, doc2, model_name)
    windows1 = [' '.join(words1[i:i+window]) for i in range(0, len(words1), window)]
    windows2 = [' '.join(words2[i:i+window]) for i in range(0, len(words2), window)]
    model = _get_model(model_name)
    embs1 = model.encode(windows1, normalize_embeddings=True)
    embs2 = model.encode(windows2, normalize_embeddings=True)
    sims = np.dot(embs1, embs2.T)
    top_k = min(5, sims.shape[0] * sims.shape[1])
    scores = np.sort(sims.flatten())[-top_k:]
    return float(np.mean(scores))

def similarity_multilevel(doc1: str, doc2: str, model_name: Optional[str] = None) -> float:
    global_score = semantic_similarity(doc1, doc2, model_name)
    sents1 = sent_tokenize(doc1, language='spanish')
    sents2 = sent_tokenize(doc2, language='spanish')
    if len(sents1) > 1 and len(sents2) > 1:
        local_score = _sentence_local_similarity(sents1, sents2, model_name)
    else:
        local_score = global_score
    window_score = _sliding_window_similarity(doc1, doc2, model_name=model_name)
    return float(np.clip(0.50 * global_score + 0.25 * local_score + 0.25 * window_score, 0.0, 1.0))

def find_similar_fragments(doc1: str, doc2: str, model_name: Optional[str] = None) -> List[dict]:
    sents1 = sent_tokenize(doc1, language='spanish')
    sents2 = sent_tokenize(doc2, language='spanish')
    if not sents1 or not sents2:
        return []
    model = _get_model(model_name)
    embs1 = model.encode(sents1, normalize_embeddings=True)
    embs2 = model.encode(sents2, normalize_embeddings=True)
    sim_matrix = np.dot(embs1, embs2.T)
    results = []
    used_j = set()
    for i in range(len(sents1)):
        if sim_matrix.shape[1] == 0:
            break
        j = int(sim_matrix[i].argmax())
        score = float(sim_matrix[i][j])
        if score > 0.78 and j not in used_j:
            results.append({
                "frag_doc1": sents1[i],
                "frag_doc2": sents2[j],
                "score": round(score, 3)
            })
            used_j.add(j)
    return sorted(results, key=lambda x: -x["score"])
