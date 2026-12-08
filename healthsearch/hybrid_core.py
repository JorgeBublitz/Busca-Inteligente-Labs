"""Núcleo puro de busca híbrida (RRF) e métricas offline de IR (Recall@k, MRR, NDCG@k)."""

import math
import re
import unicodedata
from typing import Dict, List, Sequence, Set

STOPWORDS = {
    "a", "o", "as", "os", "de", "da", "do", "das", "dos", "e", "em", "no", "na",
    "para", "com", "por", "um", "uma", "que", "se", "ao", "aos", "às", "ou", "até",
}


def normalizar(texto: str) -> List[str]:
    sem_acento = "".join(
        c for c in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(c) != "Mn"
    )
    return re.findall(r"[a-z0-9]+", sem_acento)


def preprocessar(texto: str) -> List[str]:
    return [token for token in normalizar(texto) if token not in STOPWORDS]


def similaridade_cosseno(vetor_a: Sequence[float], vetor_b: Sequence[float]) -> float:
    norm_a = math.sqrt(sum(x * x for x in vetor_a))
    norm_b = math.sqrt(sum(y * y for y in vetor_b))
    denom = norm_a * norm_b
    if denom == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(vetor_a, vetor_b)) / denom


def fusao_rrf(
    ranks_lexico: Dict[str, int],
    ranks_semantico: Dict[str, int],
    alpha: float = 0.5,
    k: int = 60,
) -> Dict[str, float]:
    """Reciprocal Rank Fusion ponderado entre ranking léxico (BM25) e semântico."""
    doc_ids = set(ranks_lexico) | set(ranks_semantico)
    fallback = len(doc_ids) + 1
    return {
        doc_id: alpha * (1.0 / (k + ranks_lexico.get(doc_id, fallback)))
        + (1.0 - alpha) * (1.0 / (k + ranks_semantico.get(doc_id, fallback)))
        for doc_id in doc_ids
    }


def recall_at_k(ranked_ids: Sequence[str], relevantes: Set[str], k: int) -> float:
    if not relevantes:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevantes)
    return hits / len(relevantes)


def mean_reciprocal_rank(rankings: Sequence[Sequence[str]], relevantes_por_query: Sequence[Set[str]]) -> float:
    if not rankings:
        return 0.0
    total = 0.0
    for ranked, rels in zip(rankings, relevantes_por_query):
        rr = 0.0
        for pos, doc_id in enumerate(ranked, start=1):
            if doc_id in rels:
                rr = 1.0 / pos
                break
        total += rr
    return total / len(rankings)


def ndcg_at_k(ranked_ids: Sequence[str], relevantes: Set[str], k: int) -> float:
    if not relevantes or k <= 0:
        return 0.0
    dcg = sum(
        1.0 / math.log2(pos + 1)
        for pos, doc_id in enumerate(ranked_ids[:k], start=1)
        if doc_id in relevantes
    )
    ideal_hits = min(len(relevantes), k)
    idcg = sum(1.0 / math.log2(pos + 1) for pos in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0
