from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datasketch import MinHash, MinHashLSH
import numpy as np

TFIDF_WEIGHT = 0.40
MINHASH_WEIGHT = 0.20
CHAR_NGRAM_WEIGHT = 0.40
MINHASH_PERM = 256

def _char_ngram_similarity(doc1: str, doc2: str, n: int = 4) -> float:
    if not doc1.strip() or not doc2.strip() or len(doc1) < n or len(doc2) < n:
        return 0.0
    try:
        vec = CountVectorizer(analyzer='char', ngram_range=(n, n), max_features=5000)
        matrix = vec.fit_transform([doc1, doc2])
        sim = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return float(sim)
    except ValueError:
        return 0.0

def tfidf_similarity(doc1: str, doc2: str) -> float:
    if not doc1.strip() or not doc2.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(
            ngram_range=(1, 4),
            max_features=10000,
            sublinear_tf=True,
            max_df=1.0,
            min_df=1
        )
        matrix = vec.fit_transform([doc1, doc2])
        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    except ValueError:
        return 0.0

def minhash_similarity(doc1: str, doc2: str) -> float:
    def to_minhash(text):
        m = MinHash(num_perm=MINHASH_PERM)
        for word in text.split():
            m.update(word.encode('utf8'))
        for i in range(len(text) - 3):
            m.update(text[i:i+3].encode('utf8'))
        return m
    return to_minhash(doc1).jaccard(to_minhash(doc2))

def minhash_lsh_similarity(doc1: str, doc2: str, threshold: float = 0.5) -> float:
    def to_minhash(text):
        m = MinHash(num_perm=MINHASH_PERM)
        for word in text.split():
            m.update(word.encode('utf8'))
        for i in range(len(text) - 3):
            m.update(text[i:i+3].encode('utf8'))
        return m
    m1 = to_minhash(doc1)
    m2 = to_minhash(doc2)
    lsh = MinHashLSH(threshold=threshold, num_perm=MINHASH_PERM)
    lsh.insert("doc1", m1)
    return 1.0 if "doc1" in lsh.query(m2) else m1.jaccard(m2)

def ensemble_lexical_similarity(doc1: str, doc2: str) -> float:
    if not doc1.strip() or not doc2.strip():
        return 0.0
    try:
        tfidf = tfidf_similarity(doc1, doc2)
        mh = minhash_similarity(doc1, doc2)
        char_sim = _char_ngram_similarity(doc1, doc2, n=4)
        score = (
            TFIDF_WEIGHT * tfidf +
            MINHASH_WEIGHT * mh +
            CHAR_NGRAM_WEIGHT * char_sim
        )
        return float(np.clip(score, 0.0, 1.0))
    except Exception:
        return 0.0
