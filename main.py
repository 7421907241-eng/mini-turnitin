from src.preprocess import preprocess
from src.lexical    import ensemble_lexical_similarity, tfidf_similarity, minhash_similarity
from src.semantic   import similarity_multilevel, find_similar_fragments, semantic_similarity
from src.detector_ia import ai_probability
from src.corpus     import load_corpus



def analyze(doc1: str, doc2: str, config: dict | None = None) -> dict:
    cfg = config or {}
    model_name = cfg.get("model_name") if isinstance(cfg, dict) else None

    p1, p2 = preprocess(doc1), preprocess(doc2)

    lex = ensemble_lexical_similarity(p1, p2)
    sem = similarity_multilevel(doc1, doc2, model_name=model_name)
    final = round(0.35 * lex + 0.65 * sem, 3)

    return {
        "doc_name": "Documento B",
        "score_lexico":    round(lex, 3),
        "score_tfidf":     round(tfidf_similarity(p1, p2), 3),
        "score_minhash":   round(minhash_similarity(p1, p2), 3),
        "score_semantico": round(semantic_similarity(doc1, doc2, model_name=model_name), 3),
        "score_semantico_multinivel": round(sem, 3),
        "score_final":     final,
        "nivel": "Alto" if final > 0.75 else "Medio" if final > 0.45 else "Bajo",
        "fragmentos_similares": find_similar_fragments(doc1, doc2, model_name=model_name),
        "analisis_ia": ai_probability(doc1)
    }

def compare_with_corpus(doc_text: str, config: dict | None = None) -> list[dict]:
    corpus = load_corpus()
    results = []
    for doc in corpus:
        result = analyze(doc_text, doc["text"], config=config)
        result["doc_name"] = doc["name"]
        results.append(result)
    results.sort(key=lambda x: -x["score_final"])
    return results
