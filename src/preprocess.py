import re
import spacy

# Cargar el modelo de spaCy una sola vez
_NLP = spacy.load("es_core_news_sm")

def _clean_text(text: str) -> str:
    # Normalizaciones básicas: quitar caracteres no alfabéticos, normalizar espacios
    text = text or ""
    text = text.strip()
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"[^\w\sáéíóúüñÁÉÍÓÚÜÑ\.,;:\-()¿?¡!']", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower()

def preprocess(text: str) -> str:
    text = _clean_text(text)
    doc = _NLP(text)
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and len(token.text) > 2
    ]
    return " ".join(tokens)
