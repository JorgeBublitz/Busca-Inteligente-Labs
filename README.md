<div align="center">

<img src="./assets/banner.svg" alt="Busca Inteligente Labs Architecture Banner" width="100%" />

<h1>Busca Inteligente Labs</h1>

<p>
  <strong>Três laboratórios progressivos de Recuperação da Informação e Busca Semântica em Python + Streamlit</strong>
</p>

<p>
  <a href="https://github.com/JorgeBublitz/Busca-Inteligente-Labs/actions/workflows/ci.yml"><img src="https://github.com/JorgeBublitz/Busca-Inteligente-Labs/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Streamlit-Interactive_UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/NLP-TF--IDF_%7C_BM25_%7C_Embeddings-10B981?style=flat-square" alt="NLP" />
  <img src="https://img.shields.io/badge/Metrics-Recall%40k_%7C_MRR_%7C_NDCG%40k-6366F1?style=flat-square" alt="Metrics" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" />
</p>

<p>
  <a href="#visão-geral">Visão Geral</a> ·
  <a href="#funcionalidades">Funcionalidades</a> ·
  <a href="#arquitetura--estrutura">Arquitetura</a> ·
  <a href="#como-rodar">Como Rodar</a>
</p>

</div>

---

## Visão Geral

O **Busca Inteligente Labs** reúne três projetos progressivos desenvolvidos na disciplina **Tendências em Ciência da Computação**, evoluindo desde um motor de busca léxico implementado do zero (**AgroSearch**) até busca híbrida com fusão de rankings e Cross-Encoder (**HealthSearch**) e triagem semântica com análise vetorial interativa (**Ouvidoria Inteligente**).

Cada laboratório está disponível diretamente em seu diretório na branch `main` (e também preservado em sua branch dedicada: `agrosearch`, `healthsearch` e `ouvidoria-inteligente`).

---

## Funcionalidades

- **AgroSearch (Busca Léxica do Zero):** extração de texto de manuais agrícolas em PDF (`PyPDF2`), remoção de acentos, tokenização, stemming manual em português, índice invertido, cálculo de TF-IDF e similaridade de cosseno sem bibliotecas de busca.
- **HealthSearch (Busca Híbrida + Reranking):** combina busca léxica **BM25Okapi** (hiperparâmetros `k1` e `b` ajustáveis) com embeddings multilíngues (`paraphrase-multilingual-MiniLM-L12-v2`) via **Reciprocal Rank Fusion (RRF)** ponderado por $\alpha$, além de reordenação semântica com **Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) e matriz comparativa em 4 abas.
- **Ouvidoria Inteligente (Triagem Semântica & Vetorial):** busca semântica em manifestações cidadãs (`manifestacoes.json`), comparativo direto **BoW × TF-IDF × Embeddings**, detecção de duplicatas por similaridade de cosseno (limiar configurável, padrão `0.85`), projeção 2D interativa com **PCA / t-SNE** (Plotly) e segmentação de textos longos via `RecursiveCharacterTextSplitter`.

---

## Arquitetura & Estrutura

```mermaid
flowchart LR
    Corpus["Corpus\n(PDFs / Protocolos / JSON)"] --> Lab1["AgroSearch\nTF-IDF + Cosseno Manual"]
    Corpus --> Lab2["HealthSearch\nBM25 + Embeddings + RRF\n+ Cross-Encoder"]
    Corpus --> Lab3["Ouvidoria Inteligente\nBoW × TF-IDF × Embeddings\n+ PCA/t-SNE + Chunking"]
    Lab1 --> UI["Interfaces Interativas\n(Streamlit + Plotly)"]
    Lab2 --> UI
    Lab3 --> UI
```

```text
busca-inteligente-labs/
├── agrosearch/
│   ├── agroSearch.py               # Motor TF-IDF + cosseno implementado do zero (Streamlit)
│   ├── docs/                       # 5 manuais agrícolas de exemplo em PDF
│   ├── requirements.txt
│   └── README.md
├── healthsearch/
│   ├── healthsearch_app.py         # Busca híbrida BM25 + MiniLM + RRF + Cross-Encoder
│   ├── requirements.txt
│   └── README.md
├── ouvidoria-inteligente/
│   ├── app_ouvidoria.py            # Triagem semântica, duplicatas, PCA/t-SNE e chunking
│   ├── manifestacoes.json          # Base de manifestações de cidadãos
│   ├── analise_comparativa.ipynb   # Notebook comparativo BoW × TF-IDF × Embeddings
│   ├── chunking_manifestacoes.ipynb
│   ├── deteccao_duplicatas.ipynb
│   ├── requirements.txt
│   └── README.md
├── LICENSE
└── README.md
```

---

## Endpoints / Módulos Principais

| Laboratório | Diretório / Branch | Arquivo Principal | Algoritmos & Modelos Reais |
| :--- | :--- | :--- | :--- |
| **AgroSearch** | [`agrosearch/`](agrosearch) · [`branch`](https://github.com/JorgeBublitz/busca-inteligente-labs/tree/agrosearch) | `agroSearch.py` | `PyPDF2`, `normalizar_e_tokenizar`, `aplicar_stemming_manual`, `calcular_idf`, `calcular_similaridade_cosseno` |
| **HealthSearch** | [`healthsearch/`](healthsearch) · [`branch`](https://github.com/JorgeBublitz/busca-inteligente-labs/tree/healthsearch) | `healthsearch_app.py` | `BM25Okapi`, `SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")`, RRF ponderado ($\alpha$), `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` |
| **Ouvidoria Inteligente** | [`ouvidoria-inteligente/`](ouvidoria-inteligente) · [`branch`](https://github.com/JorgeBublitz/busca-inteligente-labs/tree/ouvidoria-inteligente) | `app_ouvidoria.py` | `CountVectorizer`, `TfidfVectorizer`, `SentenceTransformer`, `cosine_similarity`, `PCA`, `TSNE`, `RecursiveCharacterTextSplitter` |

---

## Qualidade, Métricas Offline & Testes (pytest + CI)

- **Núcleo puro desacoplado da UI:** os algoritmos de pré-processamento, índice invertido, TF-IDF suavizado e similaridade de cosseno vivem em [`agrosearch/ir_core.py`](./agrosearch/ir_core.py); a fusão **RRF ponderada** e as métricas offline de avaliação de ranking (**`Recall@k`**, **`MRR`** e **`NDCG@k`**) vivem em [`healthsearch/hybrid_core.py`](./healthsearch/hybrid_core.py).
- **Suíte automatizada (`pytest`) e Benchmark Reproduzível no GitHub Actions:** [`tests/test_ir_core.py`](./tests/test_ir_core.py) e [`benchmark_ir.py`](./benchmark_ir.py) validam o motor léxico × fusão híbrida RRF em Python 3.12:
  ```bash
  pip install pytest
  pytest -v
  python benchmark_ir.py
  ```

  | Pipeline | Recall@3 | MRR | NDCG@3 |
  |---|---:|---:|---:|
  | `Baseline_TFIDF` | 1.0000 | 0.8750 | 0.9077 |
  | `Hybrid_RRF` ($\alpha = 0.5$) | 1.0000 | 1.0000 | 1.0000 |
- **Isolamento de dependências por laboratório:** cada projeto mantém seu próprio `requirements.txt` com versões mínimas fixadas (`streamlit>=1.35`, `sentence-transformers>=3.0`, `scikit-learn>=1.4`, etc.).
- **Reprodutibilidade em experimentos:** projeções `PCA` e `t-SNE` usam `random_state=42`, e guardrails de interface validam condições mínimas (ex.: alerta automático quando há menos de 4 registros para cálculo de `t-SNE`).
- **Execução local sem chaves de API externas:** todos os modelos de embeddings e Cross-Encoder executam localmente após o download inicial via `sentence-transformers`.

---

## Como Rodar

Escolha o laboratório desejado a partir da raiz do repositório:

```bash
git clone https://github.com/JorgeBublitz/busca-inteligente-labs.git
cd busca-inteligente-labs
```

### 1. AgroSearch

```bash
cd agrosearch
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run agroSearch.py
```

### 2. HealthSearch

```bash
cd healthsearch
python -m venv .venv
pip install -r requirements.txt
streamlit run healthsearch_app.py
```

### 3. Ouvidoria Inteligente

```bash
cd ouvidoria-inteligente
python -m venv .venv
pip install -r requirements.txt
streamlit run app_ouvidoria.py
```

> [!NOTE]
> No **HealthSearch** e na **Ouvidoria Inteligente**, a primeira execução baixa automaticamente os modelos do Hugging Face via `sentence-transformers`, exigindo conexão com a internet na inicialização.

---

Desenvolvido por Jorge Bublitz
