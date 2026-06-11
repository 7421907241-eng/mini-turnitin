from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import numpy as np
from nltk.tokenize import sent_tokenize
from collections import Counter

# Intentar cargar el modelo, pero soportar fallback si no está disponible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_AVAILABLE = True
try:
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    model_lm = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
except Exception:
    tokenizer = None
    model_lm = None
    _MODEL_AVAILABLE = False

def perplexity(text: str) -> float:
    if not _MODEL_AVAILABLE:
        # Fallback: estimación simple basada en longitud media de oraciones
        sents = sent_tokenize(text)
        if not sents:
            return 0.0
        avg_len = np.mean([len(s.split()) for s in sents])
        return float(max(1.0, min(500.0, 100.0 / (avg_len + 1e-9))))
    inputs = tokenizer(
        text, return_tensors="pt",
        max_length=512, truncation=True,
        padding=True
    ).to(device)
    with torch.no_grad():
        loss = model_lm(**inputs, labels=inputs["input_ids"]).loss
    return float(torch.exp(loss))

def _sentence_perplexities(text: str) -> np.ndarray:
    sents = sent_tokenize(text)
    if not sents:
        return np.array([])
    ppls = []
    for s in sents:
        if len(s.strip()) < 5:
            continue
        if not _MODEL_AVAILABLE:
            # fallback por oración
            ppls.append(perplexity(s))
            continue
        inputs = tokenizer(s, return_tensors="pt", max_length=128, truncation=True).to(device)
        with torch.no_grad():
            loss = model_lm(**inputs, labels=inputs["input_ids"]).loss
        ppls.append(float(torch.exp(loss)))
    return np.array(ppls)

def burstiness(text: str) -> float:
    lengths = np.array([len(s.split()) for s in sent_tokenize(text) if s.strip()])
    if len(lengths) < 2:
        return 0.0
    mean_l = lengths.mean()
    if mean_l < 1e-9:
        return 0.0
    return float(np.std(lengths) / mean_l)

def _repetitiveness(text: str) -> float:
    words = text.lower().split()
    if not words:
        return 0.0
    freqs = Counter(words)
    top5 = sum(count for _, count in freqs.most_common(5))
    return top5 / len(words)

def _entropy(text: str) -> float:
    words = text.lower().split()
    if not words:
        return 0.0
    freqs = Counter(words)
    total = len(words)
    probs = np.array([c / total for c in freqs.values()])
    return float(-np.sum(probs * np.log2(probs + 1e-12)))

def _ppl_variability(ppl_sentence: np.ndarray) -> float:
    if len(ppl_sentence) < 2:
        return 0.0
    return float(np.std(ppl_sentence) / (np.mean(ppl_sentence) + 1e-9))

def ai_probability(text: str) -> dict:
    text_stripped = text.strip()
    if not text_stripped:
        return {
            "perplexity": 0.0,
            "burstiness": 0.0,
            "repetitiveness": 0.0,
            "entropy": 0.0,
            "ppl_variability": 0.0,
            "score": 0.0,
            "label": "Sin texto"
        }
    ppl = perplexity(text_stripped)
    bst = burstiness(text_stripped)
    rep = _repetitiveness(text_stripped)
    ent = _entropy(text_stripped)
    sent_ppls = _sentence_perplexities(text_stripped)
    ppl_var = _ppl_variability(sent_ppls)
    ppl_norm = min(ppl / 300, 1.0)
    bst_norm = min(bst, 1.0)
    rep_norm = min(rep, 1.0)
    ent_norm = max(0.0, min(ent / 10, 1.0))
    ppl_var_norm = min(ppl_var, 1.0)
    score_ai = (
        0.35 * ppl_norm +
        0.15 * bst_norm +
        0.20 * rep_norm +
        0.20 * (1 - ent_norm) +
        0.10 * ppl_var_norm
    )
    score_ai = float(np.clip(1 - score_ai, 0.0, 1.0))
    if score_ai > 0.65:
        label = "Alta probabilidad IA"
    elif score_ai > 0.40:
        label = "Posible IA"
    elif score_ai > 0.20:
        label = "Probable humano"
    else:
        label = "Muy probable humano"
    return {
        "perplexity": round(ppl, 2),
        "burstiness": round(bst, 3),
        "repetitiveness": round(rep, 3),
        "entropy": round(ent, 3),
        "ppl_variability": round(ppl_var, 3),
        "score": round(score_ai, 3),
        "label": label
    }
