"""Benchmark offline reproduzível: Baseline Léxico (TF-IDF) vs. Fusão Híbrida (RRF).

Uso:
    python benchmark_ir.py
"""

import sys
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "agrosearch"))
sys.path.insert(0, str(ROOT / "healthsearch"))

import ir_core  # noqa: E402
import hybrid_core  # noqa: E402

CORPUS: Dict[str, str] = {
    "D1": "Pacientes com dor precordial aguda e suspeita de sindrome coronariana realizam eletrocardiograma COD-ECG-12D.",
    "D2": "Acido acetilsalicilico e antiagregantes plaquetarios reduzem mortalidade no infarto agudo do miocardio.",
    "D3": "Crise hipertensiva severa requer anti-hipertensivos venosos e monitoramento continuo na UTI.",
    "D4": "Acidente vascular cerebral isquemico agudo tratado com tromboliticos venosos em ate 4h30.",
    "D5": "Parada cardiorrespiratoria exige compressoes toracicas continuas e desfibrilacao precoce codigo azul.",
    "D6": "Protocolo COD-ECG-12D para arritmias complexas com monitorizacao cardiaca por telemetria na UTI.",
}

# Dataset de avaliação versionado (query, documentos relevantes, ranking semântico simulado de sinônimos clínicos)
EVAL_QUERIES: List[Dict[str, object]] = [
    {
        "query": "protocolo COD-ECG-12D arritmia",
        "relevant": {"D1", "D6"},
        "semantic_rank": {"D6": 1, "D1": 2, "D3": 3, "D5": 4, "D2": 5, "D4": 6},
    },
    {
        "query": "ataque cardiaco aspirina infarto",
        "relevant": {"D2", "D1"},
        "semantic_rank": {"D2": 1, "D1": 2, "D5": 3, "D6": 4, "D3": 5, "D4": 6},
    },
    {
        "query": "derrame cerebral trombolitico",
        "relevant": {"D4"},
        "semantic_rank": {"D4": 1, "D3": 2, "D1": 3, "D2": 4, "D5": 5, "D6": 6},
    },
    {
        "query": "pressao alta grave UTI",
        "relevant": {"D3"},
        "semantic_rank": {"D3": 1, "D6": 2, "D1": 3, "D4": 4, "D2": 5, "D5": 6},
    },
]


def run_benchmark() -> Dict[str, Dict[str, float]]:
    tfidf_rankings: List[List[str]] = []
    rrf_rankings: List[List[str]] = []
    relevants: List[Set[str]] = []

    for item in EVAL_QUERIES:
        q = str(item["query"])
        rel = set(item["relevant"])  # type: ignore[arg-type]
        sem_rank = dict(item["semantic_rank"])  # type: ignore[arg-type]
        relevants.append(rel)

        # Baseline Léxico (TF-IDF)
        lex_scored = ir_core.buscar_tfidf_cosseno(q, CORPUS)
        lex_ids = [doc_id for doc_id, _ in lex_scored] + [
            doc_id for doc_id in sorted(CORPUS) if doc_id not in {d for d, _ in lex_scored}
        ]
        tfidf_rankings.append(lex_ids)

        # Fusão Híbrida (RRF alpha=0.5)
        lex_rank = {doc_id: pos for pos, doc_id in enumerate(lex_ids, start=1)}
        rrf_scores = hybrid_core.fusao_rrf(lex_rank, sem_rank, alpha=0.5)
        rrf_ids = [doc_id for doc_id, _ in sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        rrf_rankings.append(rrf_ids)

    def summarize(rankings: List[List[str]]) -> Dict[str, float]:
        n = len(rankings)
        return {
            "Recall@3": round(
                sum(hybrid_core.recall_at_k(r, rel, 3) for r, rel in zip(rankings, relevants)) / n,
                4,
            ),
            "MRR": round(hybrid_core.mean_reciprocal_rank(rankings, relevants), 4),
            "NDCG@3": round(
                sum(hybrid_core.ndcg_at_k(r, rel, 3) for r, rel in zip(rankings, relevants)) / n,
                4,
            ),
        }

    return {
        "Baseline_TFIDF": summarize(tfidf_rankings),
        "Hybrid_RRF": summarize(rrf_rankings),
    }


if __name__ == "__main__":
    results = run_benchmark()
    print("| Pipeline | Recall@3 | MRR | NDCG@3 |")
    print("|---|---:|---:|---:|")
    for name, metrics in results.items():
        print(f"| {name} | {metrics['Recall@3']:.4f} | {metrics['MRR']:.4f} | {metrics['NDCG@3']:.4f} |")
