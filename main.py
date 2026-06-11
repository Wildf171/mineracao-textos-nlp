"""
main.py
-------
Orquestrador da pipeline completa de Mineração de Textos.

Executa as etapas na ordem correta:
  1. Coleta       — scraping + tradução (motor_preprocessamento.py)
  2. Filtragem    — filtra corpus por palavras-tema (filtro.py)
  3. Pré-proc     — tokenização, stopwords, stemming (pipeline_nlp.py)
  4. Vetorização  — TF-IDF e Word2Vec (representacao.py)
  5. K-Means A    — clustering com TF-IDF
  6. K-Means B    — clustering com Word2Vec
  7. LDA          — modelagem de tópicos (modelagem_lda.py)
  8. Benchmark    — comparação completa (benchmark.py)

Uso:
    python main.py
    python main.py --forcar-coleta      # recoleta mesmo se corpus existir
    python main.py --sem-coleta         # pula coleta (usa corpus existente)
    python main.py --n-clusters 5       # define número de clusters/tópicos
"""

import argparse
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

# ---------------------------------------------------------------------------
# Caminhos dos arquivos do projeto
# ---------------------------------------------------------------------------
CORPUS_BRUTO_PATH    = "corpus_final_filtrado.txt"
CORPUS_STEM_PATH     = "corpus_preprocessado_stem.txt"
CORPUS_NOSTEM_PATH   = "corpus_preprocessado_nostem.txt"
CSV_KMEANS_TFIDF     = "resultados_clusters.csv"
CSV_KMEANS_W2V       = "resultados_clusters_w2v.csv"
CSV_LDA              = "resultados_lda.csv"
JSON_BENCHMARK       = "resultados_benchmark.json"
TXT_ANALISE          = "analise_benchmark.txt"


# ===========================================================================
# Utilitários de log
# ===========================================================================

def _sep(char: str = "─", n: int = 62) -> str:
    return char * n


def _cabecalho(texto: str):
    print(f"\n{'═' * 62}")
    print(f"  {texto}")
    print(f"{'═' * 62}")


def _etapa(numero: int, total: int, descricao: str):
    print(f"\n[{numero}/{total}] {descricao}")
    print(_sep())


def _ok(msg: str):
    print(f"  ✓ {msg}")


def _info(msg: str):
    print(f"  · {msg}")


def _aviso(msg: str):
    print(f"  ⚠  {msg}")


def _erro(msg: str):
    print(f"  ✗ ERRO: {msg}", file=sys.stderr)


# ===========================================================================
# Etapa 1 — Coleta (scraping + tradução)
# ===========================================================================

def etapa_coleta(forcar: bool = False):
    """
    Executa o scraper do AP News somente se o corpus ainda não existir
    (ou se --forcar-coleta foi passado).
    """
    if os.path.exists(CORPUS_BRUTO_PATH) and not forcar:
        _ok(f"Corpus já existe: '{CORPUS_BRUTO_PATH}' — coleta ignorada.")
        _info("Use --forcar-coleta para re-coletar os dados.")
        return True

    _info("Iniciando coleta de notícias do AP News...")
    _info("Isso pode levar alguns minutos (scraping + tradução).")

    try:
        # Importa e executa a pipeline do motor existente
        from motor_preprocessamento import executar_pipeline
        executar_pipeline()

        # Executa o filtro temático
        _info("Aplicando filtro temático...")
        exec(open("filtro.py", encoding="utf-8").read())

        if os.path.exists(CORPUS_BRUTO_PATH):
            n = sum(1 for l in open(CORPUS_BRUTO_PATH, encoding="utf-8") if l.strip())
            _ok(f"Coleta concluída: {n} documentos em '{CORPUS_BRUTO_PATH}'")
            return True
        else:
            _erro("motor_preprocessamento.py não gerou o arquivo de corpus.")
            return False

    except Exception as e:
        _erro(f"Falha na coleta: {e}")
        traceback.print_exc()
        return False


# ===========================================================================
# Etapa 2 — Pré-processamento formal com NLTK
# ===========================================================================

def etapa_preprocessamento(corpus_bruto: list[str]) -> tuple[list[str], list[str], float, float]:
    """
    Retorna (corpus_stem, corpus_nostem, tempo_stem, tempo_nostem).
    corpus_stem   → para TF-IDF + K-Means
    corpus_nostem → para Word2Vec + LDA
    """
    from pipeline_nlp import preprocessar_corpus

    _info("Pré-processando COM stemming (para TF-IDF)...")
    corpus_stem, t_stem = preprocessar_corpus(
        corpus_bruto, aplicar_stemming=True, verbose=True
    )

    _info("Pré-processando SEM stemming (para Word2Vec / LDA)...")
    corpus_nostem, t_nostem = preprocessar_corpus(
        corpus_bruto, aplicar_stemming=False, verbose=True
    )

    # Remove documentos vazios mantendo alinhamento
    corpus_stem   = [d for d in corpus_stem   if d.strip()]
    corpus_nostem = [d for d in corpus_nostem if d.strip()]

    _ok(f"Stem:   {len(corpus_stem)} docs válidos  ({t_stem:.2f}s)")
    _ok(f"No-stem:{len(corpus_nostem)} docs válidos ({t_nostem:.2f}s)")

    return corpus_stem, corpus_nostem, t_stem, t_nostem


# ===========================================================================
# Etapa 3 — Vetorização TF-IDF e Word2Vec
# ===========================================================================

def etapa_vetorizacao(
    corpus_stem: list[str],
    corpus_nostem: list[str],
) -> tuple:
    """
    Retorna (X_tfidf, vectorizer, t_tfidf, X_w2v, model_w2v, t_w2v).
    """
    from representacao import vetorizar_tfidf, vetorizar_word2vec

    _info("Vetorizando com TF-IDF...")
    X_tfidf, vectorizer, t_tfidf = vetorizar_tfidf(corpus_stem, verbose=True)
    _ok(f"TF-IDF: matriz {X_tfidf.shape} em {t_tfidf:.3f}s")

    # Força retreinamento limpo do Word2Vec
    if os.path.exists("modelo_word2vec.bin"):
        os.remove("modelo_word2vec.bin")

    _info("Treinando e vetorizando com Word2Vec...")
    X_w2v, model_w2v, t_w2v = vetorizar_word2vec(
        corpus_nostem, carregar_existente=False, verbose=True
    )
    _ok(f"Word2Vec: matriz {X_w2v.shape} em {t_w2v:.3f}s")

    return X_tfidf, vectorizer, t_tfidf, X_w2v, model_w2v, t_w2v


# ===========================================================================
# Etapas 4 e 5 — K-Means (TF-IDF e Word2Vec)
# ===========================================================================

def _nomear_cluster_kmeans(palavras_top: list[tuple]) -> str:
    """Reutiliza a lógica de nomeação do clustering_noticias original."""
    from clustering_noticias import sugerir_nome_cluster
    # sugerir_nome_cluster espera list[(palavra, contagem)]
    return sugerir_nome_cluster(palavras_top)


def _salvar_kmeans(
    corpus: list[str],
    labels: np.ndarray,
    caminho_csv: str,
    prefixo_log: str,
):
    """Salva resultado do K-Means em CSV com nome de cluster sugerido."""
    from collections import Counter
    import re

    df = pd.DataFrame({"texto": corpus, "cluster": labels})

    # Extrai top-10 palavras por cluster para nomeação
    nomes = {}
    for cid in sorted(df["cluster"].unique()):
        texto_cluster = " ".join(df[df["cluster"] == cid]["texto"])
        palavras = re.findall(r"\b[a-zà-ú]{3,}\b", texto_cluster.lower())
        freq = Counter(palavras).most_common(10)
        nomes[cid] = _nomear_cluster_kmeans(freq)

    df["nome_cluster"] = df["cluster"].map(nomes)
    df.to_csv(caminho_csv, index=False, encoding="utf-8")

    _ok(f"{prefixo_log}: CSV salvo em '{caminho_csv}'")
    for cid, nome in nomes.items():
        n = (df["cluster"] == cid).sum()
        _info(f"  Cluster {cid} [{nome}]: {n} doc(s)")

    return df, nomes


def etapa_kmeans_tfidf(
    corpus_stem: list[str],
    X_tfidf,
    n_clusters: int,
) -> tuple:
    """Modelo A — K-Means sobre vetores TF-IDF."""
    t0 = time.perf_counter()
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X_tfidf)
    t_mod = time.perf_counter() - t0

    df, nomes = _salvar_kmeans(
        corpus_stem, labels, CSV_KMEANS_TFIDF, "K-Means TF-IDF"
    )
    _ok(f"Modelagem concluída em {t_mod:.3f}s")
    return labels, nomes, t_mod


def etapa_kmeans_w2v(
    corpus_nostem: list[str],
    X_w2v: np.ndarray,
    n_clusters: int,
) -> tuple:
    """Modelo B — K-Means sobre vetores Word2Vec (média de embeddings)."""
    t0 = time.perf_counter()
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X_w2v)
    t_mod = time.perf_counter() - t0

    df, nomes = _salvar_kmeans(
        corpus_nostem, labels, CSV_KMEANS_W2V, "K-Means Word2Vec"
    )
    _ok(f"Modelagem concluída em {t_mod:.3f}s")
    return labels, nomes, t_mod


# ===========================================================================
# Etapa 6 — LDA
# ===========================================================================

def etapa_lda(corpus_nostem: list[str], n_topicos: int) -> dict:
    """Modelo C — LDA com gensim."""
    from modelagem_lda import executar_lda

    resultado = executar_lda(
        corpus_nostem,
        n_topicos=n_topicos,
        caminho_csv=CSV_LDA,
        verbose=True,
    )

    _ok(f"Coherence Score (c_v): {resultado['coherence_score']:.4f}")
    _ok(f"Tempo: {resultado['tempo_execucao']:.2f}s")
    return resultado


# ===========================================================================
# Etapa 7 — Benchmark
# ===========================================================================

def etapa_benchmark(n_clusters: int, n_topicos: int) -> dict:
    """Executa o benchmark completo e salva JSON + TXT."""
    from benchmark import executar_benchmark

    resultado = executar_benchmark(
        corpus_path=CORPUS_BRUTO_PATH,
        n_clusters=n_clusters,
        n_topicos=n_topicos,
        json_path=JSON_BENCHMARK,
        txt_path=TXT_ANALISE,
        verbose=True,
    )
    return resultado


# ===========================================================================
# Orquestrador principal
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline completa de Mineração de Textos."
    )
    parser.add_argument(
        "--forcar-coleta",
        action="store_true",
        help="Recoleta dados mesmo que corpus_final_filtrado.txt exista.",
    )
    parser.add_argument(
        "--sem-coleta",
        action="store_true",
        help="Pula a etapa de coleta (usa corpus existente).",
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=4,
        help="Número de clusters/tópicos (padrão: 4).",
    )
    args = parser.parse_args()

    inicio_total = time.perf_counter()
    TOTAL_ETAPAS = 8

    _cabecalho("PIPELINE — MINERAÇÃO DE TEXTOS")
    print(f"  Clusters/Tópicos : {args.n_clusters}")
    print(f"  Forçar coleta    : {args.forcar_coleta}")
    print(f"  Pular coleta     : {args.sem_coleta}")

    # -----------------------------------------------------------------------
    # ETAPA 1 — Coleta
    # -----------------------------------------------------------------------
    _etapa(1, TOTAL_ETAPAS, "Coleta de notícias (AP News)")

    if args.sem_coleta:
        _aviso("Coleta ignorada por --sem-coleta.")
        if not os.path.exists(CORPUS_BRUTO_PATH):
            _erro(f"'{CORPUS_BRUTO_PATH}' não encontrado. Execute sem --sem-coleta.")
            sys.exit(1)
        n = sum(1 for l in open(CORPUS_BRUTO_PATH, encoding="utf-8") if l.strip())
        _ok(f"Usando corpus existente: {n} documentos.")
    else:
        ok = etapa_coleta(forcar=args.forcar_coleta)
        if not ok:
            _aviso("Coleta falhou ou foi ignorada. Continuando com corpus existente.")
            if not os.path.exists(CORPUS_BRUTO_PATH):
                _erro(f"'{CORPUS_BRUTO_PATH}' não encontrado. Impossível continuar.")
                sys.exit(1)

    # Carrega corpus bruto
    with open(CORPUS_BRUTO_PATH, "r", encoding="utf-8") as f:
        corpus_bruto = [l.strip() for l in f if l.strip()]

    n_docs = len(corpus_bruto)
    _info(f"Corpus carregado: {n_docs} documentos")

    # Ajusta n_clusters ao tamanho do corpus
    n_clusters = min(args.n_clusters, max(2, n_docs - 1))
    n_topicos  = min(args.n_clusters, max(2, n_docs - 1))
    if n_clusters != args.n_clusters:
        _aviso(
            f"n_clusters ajustado de {args.n_clusters} para {n_clusters} "
            f"(corpus tem apenas {n_docs} documentos)."
        )

    # -----------------------------------------------------------------------
    # ETAPA 2 — Pré-processamento formal
    # -----------------------------------------------------------------------
    _etapa(2, TOTAL_ETAPAS, "Pré-processamento formal com NLTK (tokenização + stemming)")
    try:
        corpus_stem, corpus_nostem, t_stem, t_nostem = etapa_preprocessamento(corpus_bruto)
    except Exception as e:
        _erro(f"Pré-processamento falhou: {e}")
        traceback.print_exc()
        sys.exit(1)

    # -----------------------------------------------------------------------
    # ETAPA 3 — Vetorização
    # -----------------------------------------------------------------------
    _etapa(3, TOTAL_ETAPAS, "Vetorização — TF-IDF e Word2Vec")
    try:
        X_tfidf, vectorizer, t_tfidf, X_w2v, model_w2v, t_w2v = etapa_vetorizacao(
            corpus_stem, corpus_nostem
        )
    except Exception as e:
        _erro(f"Vetorização falhou: {e}")
        traceback.print_exc()
        sys.exit(1)

    # -----------------------------------------------------------------------
    # ETAPA 4 — K-Means com TF-IDF
    # -----------------------------------------------------------------------
    _etapa(4, TOTAL_ETAPAS, f"Modelagem A — K-Means + TF-IDF ({n_clusters} clusters)")
    try:
        labels_a, nomes_a, t_km_a = etapa_kmeans_tfidf(corpus_stem, X_tfidf, n_clusters)
    except Exception as e:
        _erro(f"K-Means TF-IDF falhou: {e}")
        traceback.print_exc()
        sys.exit(1)

    # -----------------------------------------------------------------------
    # ETAPA 5 — K-Means com Word2Vec
    # -----------------------------------------------------------------------
    _etapa(5, TOTAL_ETAPAS, f"Modelagem B — K-Means + Word2Vec ({n_clusters} clusters)")
    try:
        labels_b, nomes_b, t_km_b = etapa_kmeans_w2v(corpus_nostem, X_w2v, n_clusters)
    except Exception as e:
        _erro(f"K-Means Word2Vec falhou: {e}")
        traceback.print_exc()
        sys.exit(1)

    # -----------------------------------------------------------------------
    # ETAPA 6 — LDA
    # -----------------------------------------------------------------------
    _etapa(6, TOTAL_ETAPAS, f"Modelagem C — LDA ({n_topicos} tópicos)")
    try:
        resultado_lda = etapa_lda(corpus_nostem, n_topicos)
    except Exception as e:
        _erro(f"LDA falhou: {e}")
        traceback.print_exc()
        sys.exit(1)

    # -----------------------------------------------------------------------
    # ETAPA 7 — Benchmark completo
    # -----------------------------------------------------------------------
    _etapa(7, TOTAL_ETAPAS, "Benchmark experimental — comparação dos 3 modelos")
    try:
        resultado_bench = etapa_benchmark(n_clusters, n_topicos)
    except Exception as e:
        _erro(f"Benchmark falhou: {e}")
        traceback.print_exc()
        sys.exit(1)

    # -----------------------------------------------------------------------
    # ETAPA 8 — Resumo final
    # -----------------------------------------------------------------------
    _etapa(8, TOTAL_ETAPAS, "Resumo final")

    tempo_total = time.perf_counter() - inicio_total
    resumo = resultado_bench.get("payload", {}).get("analise_resumo", {})

    print()
    print(_sep("═"))
    print("  PIPELINE CONCLUÍDA COM SUCESSO")
    print(_sep("═"))
    print(f"  Tempo total          : {tempo_total:.1f}s")
    print(f"  Documentos no corpus : {n_docs}")
    print(f"  Clusters K-Means     : {n_clusters}")
    print(f"  Tópicos LDA          : {n_topicos}")
    print()
    print("  Resultados do benchmark:")
    print(f"    Melhor Silhouette  : {resumo.get('melhor_silhouette', '—')}")
    print(f"    Melhor Davis-Bouldin: {resumo.get('melhor_davies_bouldin', '—')}")
    print(f"    Modelo mais rápido : {resumo.get('mais_rapido', '—')}")
    print()
    print("  Arquivos gerados:")
    arquivos = [
        CSV_KMEANS_TFIDF,
        CSV_KMEANS_W2V,
        CSV_LDA,
        JSON_BENCHMARK,
        TXT_ANALISE,
        "modelo_word2vec.bin",
        "resultados_clusters.txt",
    ]
    for arq in arquivos:
        existe = "✓" if os.path.exists(arq) else "✗"
        print(f"    {existe} {arq}")

    print()
    print(_sep("═"))
    print("  PRÓXIMO PASSO — Abrir o dashboard interativo:")
    print()
    print("      streamlit run dashboard.py")
    print()
    print("  Para acessar o dashboard Flask original:")
    print()
    print("      python app.py   →   http://127.0.0.1:5000")
    print(_sep("═"))
    print()


if __name__ == "__main__":
    main()
