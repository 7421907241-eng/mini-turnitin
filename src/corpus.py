import os
from src.file_utils import extract_text_from_file

CORPUS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "corpus")

def load_corpus() -> list[dict]:
    documents = []
    if not os.path.isdir(CORPUS_DIR):
        return documents
    for fname in sorted(os.listdir(CORPUS_DIR)):
        fpath = os.path.join(CORPUS_DIR, fname)
        if os.path.isfile(fpath) and not fname.startswith("."):
            text = extract_text_from_file(fpath)
            if text.strip():
                documents.append({"name": fname, "path": fpath, "text": text})
    return documents
