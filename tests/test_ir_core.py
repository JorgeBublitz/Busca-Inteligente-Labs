import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agrosearch"))
sys.path.insert(0, str(ROOT / "healthsearch"))

import ir_core  # noqa: E402
import hybrid_core  # noqa: E402


def test_remover_acentos_e_tokenizar():
    assert ir_core.remover_acentos("Irrigação e Controle Biológico") == "Irrigacao e Controle Biologico"
    assert ir_core.normalizar_e_tokenizar("Soja 123, irrigação!") == ["soja", "irrigacao"]


def test_stemming_manual_e_stopwords():
    tokens = ir_core.preprocessar_texto("A irrigação das plantações de soja")
    assert "a" not in tokens
    assert "de" not in tokens
    assert "irrig" in tokens
    assert "soja" in tokens


def test_idf_suavizado_nunca_e_zero():
    idf_comum = ir_core.calcular_idf(total_docs=5, docs_com_termo=5)
    idf_raro = ir_core.calcular_idf(total_docs=5, docs_com_termo=1)
    assert idf_comum == 1.0
    assert idf_raro > idf_comum


def test_busca_tfidf_ranqueia_documento_relevante_em_primeiro():
    corpus = {
        "doc1": "Irrigação por gotejamento aumenta eficiência hídrica na soja.",
        "doc2": "Controle biológico de lagartas no algodão e milho.",
        "doc3": "Adubação verde para recuperação de solo no milho.",
    }
    resultados = ir_core.buscar_tfidf_cosseno("irrigação soja", corpus)
    assert resultados[0][0] == "doc1"
    assert 0.0 < resultados[0][1] <= 1.0 + 1e-9


def test_similaridade_cosseno_identidade_e_ortogonalidade():
    assert math.isclose(hybrid_core.similaridade_cosseno([1.0, 2.0], [1.0, 2.0]), 1.0)
    assert math.isclose(hybrid_core.similaridade_cosseno([1.0, 0.0], [0.0, 1.0]), 0.0)
    assert hybrid_core.similaridade_cosseno([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_fusao_rrf_respeita_peso_alpha():
    lex = {"docA": 1, "docB": 3}
    sem = {"docA": 3, "docB": 1}

    com_foco_lexico = hybrid_core.fusao_rrf(lex, sem, alpha=0.8)
    assert com_foco_lexico["docA"] > com_foco_lexico["docB"]

    com_foco_semantico = hybrid_core.fusao_rrf(lex, sem, alpha=0.2)
    assert com_foco_semantico["docB"] > com_foco_semantico["docA"]


def test_metricas_offline_recall_mrr_ndcg():
    ranking = ["d2", "d1", "d3", "d4"]
    relevantes = {"d1", "d3"}

    assert hybrid_core.recall_at_k(ranking, relevantes, k=1) == 0.0
    assert hybrid_core.recall_at_k(ranking, relevantes, k=2) == 0.5
    assert hybrid_core.recall_at_k(ranking, relevantes, k=3) == 1.0

    mrr = hybrid_core.mean_reciprocal_rank(
        [["d1", "d2"], ["d2", "d1"]],
        [{"d1"}, {"d1"}],
    )
    assert math.isclose(mrr, 0.75)

    assert math.isclose(hybrid_core.ndcg_at_k(["d1", "d3"], relevantes, k=2), 1.0)
    assert 0.0 < hybrid_core.ndcg_at_k(ranking, relevantes, k=3) < 1.0
