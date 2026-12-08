"""Núcleo puro de Recuperação de Informação (TF-IDF + Índice Invertido + Cosseno) do AgroSearch."""

from collections import Counter, defaultdict
import math
import re
import unicodedata
from typing import Dict, List, Sequence, Tuple

STOPWORDS = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas",
    "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "num", "numa",
    "por", "pelo", "pela", "pelos", "pelas", "para", "com", "sem", "sobre", "sob",
    "até", "entre", "através", "durante",
    "e", "ou", "mas", "porém", "contudo", "todavia", "portanto", "pois", "porque",
    "que", "se", "como", "logo",
    "seu", "sua", "seus", "suas", "este", "esta", "estes", "estas", "esse", "essa",
    "esses", "essas", "isso", "aquilo", "ele", "ela", "eles", "elas", "qual", "quais",
    "quem", "cada", "algum", "alguma", "qualquer", "aos", "às", "ao", "à",
    "é", "são", "foi", "foram", "ser", "sendo", "sido", "está", "estão", "estar",
    "esteve", "tem", "têm", "tinha", "ter", "tendo", "há", "houve", "pode", "podem",
    "podendo", "deve", "devem",
    "não", "sim", "mais", "menos", "muito", "pouco", "apenas", "também", "já",
    "ainda", "além", "mesmo", "mesma", "onde", "quando", "assim", "então",
}


def remover_acentos(texto: str) -> str:
    return "".join(
        caractere
        for caractere in unicodedata.normalize("NFD", texto)
        if unicodedata.category(caractere) != "Mn"
    )


STOPWORDS_NORMALIZADAS = {remover_acentos(p).lower() for p in STOPWORDS}


def normalizar_e_tokenizar(texto: str) -> List[str]:
    return re.findall(r"\b[a-z]+\b", remover_acentos(texto).lower())


def aplicar_stemming_manual(token: str) -> str:
    sufixos = ("acao", "coes", "ando", "endo", "indo", "mente", "dade", "iva", "ivo")
    for sufixo in sufixos:
        if token.endswith(sufixo) and len(token) > len(sufixo) + 2:
            return token[: -len(sufixo)]
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def preprocessar_texto(texto: str) -> List[str]:
    return [
        aplicar_stemming_manual(tok)
        for tok in normalizar_e_tokenizar(texto)
        if tok not in STOPWORDS_NORMALIZADAS
    ]


def calcular_idf(total_docs: int, docs_com_termo: int) -> float:
    """IDF suavizado: evita peso zero quando o termo aparece em todo o corpus."""
    return math.log10((total_docs + 1) / (docs_com_termo + 1)) + 1.0


def construir_indice_invertido(
    documentos: Dict[str, str],
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, float]]:
    indice: Dict[str, Dict[str, int]] = defaultdict(dict)
    for doc_id, texto in documentos.items():
        freqs = Counter(preprocessar_texto(texto))
        for termo, tf in freqs.items():
            indice[termo][doc_id] = tf

    total_docs = len(documentos)
    idf = {
        termo: calcular_idf(total_docs, len(postings))
        for termo, postings in indice.items()
    }
    return dict(indice), idf


def buscar_tfidf_cosseno(
    consulta: str,
    documentos: Dict[str, str],
) -> List[Tuple[str, float]]:
    """Retorna lista ordenada de (doc_id, similaridade_cosseno) em ordem decrescente."""
    if not documentos:
        return []

    indice, idf = construir_indice_invertido(documentos)
    tokens_q = preprocessar_texto(consulta)
    if not tokens_q:
        return []

    tf_q = Counter(tokens_q)
    vetor_q = {t: freq * idf[t] for t, freq in tf_q.items() if t in idf}
    norma_q = math.sqrt(sum(v * v for v in vetor_q.values()))
    if norma_q == 0.0:
        return []

    pontuacoes: List[Tuple[str, float]] = []
    for doc_id in documentos:
        vetor_d = {
            termo: postings[doc_id] * idf[termo]
            for termo, postings in indice.items()
            if doc_id in postings
        }
        norma_d = math.sqrt(sum(v * v for v in vetor_d.values()))
        if norma_d == 0.0:
            continue
        produto = sum(vetor_q[t] * vetor_d.get(t, 0.0) for t in vetor_q)
        score = produto / (norma_q * norma_d)
        if score > 0.0:
            pontuacoes.append((doc_id, score))

    pontuacoes.sort(key=lambda item: (-item[1], item[0]))
    return pontuacoes
