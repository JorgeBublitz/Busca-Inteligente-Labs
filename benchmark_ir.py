"""Benchmark offline reproduzível com embeddings reais (zero rankings simulados).

Compara:
1. Baseline_TFIDF: busca léxica por palavra (ir_core.py)
2. Dense_Semantic: vetores densos reais via SentenceTransformer (quando disponível e --dense)
   ou embeddings densos char/word n-gram + TruncatedSVD (LSA) via scikit-learn
3. Hybrid_RRF: fusão Reciprocal Rank Fusion (alpha=0.5) entre Baseline_TFIDF e Dense_Semantic

Uso:
    python benchmark_ir.py
    python benchmark_ir.py --dense   # usa SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
"""

import argparse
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
    "D2": "Acido acetilsalicilico aspirina e antiagregantes plaquetarios reduzem mortalidade no infarto agudo do miocardio.",
    "D3": "Crise hipertensiva pressao arterial severa requer anti-hipertensivos venosos e monitoramento continuo na UTI.",
    "D4": "Acidente vascular cerebral AVC isquemico agudo tratado com tromboliticos venosos em ate 4h30.",
    "D5": "Parada cardiorrespiratoria exige compressoes toracicas continuas e desfibrilacao precoce codigo azul.",
    "D6": "Protocolo COD-ECG-12D para arritmias complexas com monitorizacao cardiaca por telemetria na UTI.",
}

EVAL_QUERIES: List[Dict[str, object]] = [
    {"query": "protocolo COD-ECG-12D arritmia", "relevant": {"D1", "D6"}},
    {"query": "infarto aspirina plaquetario miocardio", "relevant": {"D2"}},
    {"query": "AVC trombolitico cerebral agudo", "relevant": {"D4"}},
    {"query": "hipertensiva pressao arterial UTI", "relevant": {"D3"}},
    {"query": "desfibrilacao parada cardiorrespiratoria", "relevant": {"D5"}},
]


def compute_semantic_rankings(
    corpus: Dict[str, str],
    queries: List[str],
    use_sentence_transformer: bool = False,
) -> tuple[str, List[List[str]]]:
    doc_ids = sorted(corpus.keys())
    doc_texts = [corpus[d] for d in doc_ids]

    if use_sentence_transformer:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        doc_vecs = model.encode(doc_texts, normalize_embeddings=True)
        q_vecs = model.encode(queries, normalize_embeddings=True)
        backend_name = "SentenceTransformer(paraphrase-multilingual-MiniLM-L12-v2)"
    else:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        tfidf_docs = vec.fit_transform(doc_texts)
        svd = TruncatedSVD(n_components=min(5, len(doc_ids) - 1), random_state=42)
        doc_vecs = normalize(svd.fit_transform(tfidf_docs))
        q_vecs = normalize(svd.transform(vec.transform(queries)))
        backend_name = "RealEmbeddings(CharNgram-TFIDF+TruncatedSVD-LSA)"

    rankings: List[List[str]] = []
    for qv in q_vecs:
        scored = [
            (doc_id, hybrid_core.similaridade_cosseno(qv.tolist(), dv.tolist()))
            for doc_id, dv in zip(doc_ids, doc_vecs)
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        rankings.append([doc_id for doc_id, _ in scored])
    return backend_name, rankings


def run_benchmark(use_dense: bool = False) -> tuple[str, Dict[str, Dict[str, float]]]:
    queries = [str(item["query"]) for item in EVAL_QUERIES]
    relevants: List[Set[str]] = [set(item["relevant"]) for item in EVAL_QUERIES]  # type: ignore[arg-type]

    backend_name, semantic_rankings = compute_semantic_rankings(
        CORPUS, queries, use_sentence_transformer=use_dense
    )

    tfidf_rankings: List[List[str]] = []
    rrf_rankings: List[List[str]] = []

    for q, sem_ids in zip(queries, semantic_rankings):
        lex_scored = ir_core.buscar_tfidf_cosseno(q, CORPUS)
        lex_ids = [doc_id for doc_id, _ in lex_scored] + [
            doc_id for doc_id in sorted(CORPUS) if doc_id not in {d for d, _ in lex_scored}
        ]
        tfidf_rankings.append(lex_ids)

        lex_rank = {doc_id: pos for pos, doc_id in enumerate(lex_ids, start=1)}
        sem_rank = {doc_id: pos for pos, doc_id in enumerate(sem_ids, start=1)}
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

    return backend_name, {
        "Baseline_TFIDF": summarize(tfidf_rankings),
        "Dense_Semantic": summarize(semantic_rankings),
        "Hybrid_RRF": summarize(rrf_rankings),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true", help="Usa SentenceTransformer real")
    args = parser.parse_args()

    backend, results = run_benchmark(use_dense=args.dense)
    print(f"Embedding backend: {backend}")
    print("| Pipeline | Recall@3 | MRR | NDCG@3 |")
    print("|---|---:|---:|---:|")
    for name, metrics in results.items():
        print(f"| {name} | {metrics['Recall@3']:.4f} | {metrics['MRR']:.4f} | {metrics['NDCG@3']:.4f} |")
