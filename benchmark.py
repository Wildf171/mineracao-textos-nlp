"""
benchmark.py
------------
Benchmark experimental comparando três abordagens de NLP/clustering:

  Modelo A — TF-IDF  + K-Means  (projeto original, agora com pipeline formal)
  Modelo B — Word2Vec + K-Means  (novo)
  Modelo C — LDA     + TF-IDF   (novo — modelagem probabilística de tópicos)

Métricas coletadas por modelo:
  • Qualidade     : Silhouette Score, Davies-Bouldin Index, Coherence (LDA)
  • Desempenho    : tempo de pré-processamento, vetorização, modelagem, total
  • Qualitativas  : top-10 palavras, n_docs e % por cluster/tópico

Saídas geradas:
  resultados_benchmark.json  — dados estruturados para o dashboard Streamlit
  analise_benchmark.txt      — interpretação automática em linguagem natural

Uso:
    python benchmark.py
    # ou importe a função principal:
    from benchmark import executar_benchmark
    resultado = executar_benchmark()
"""

import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from modelagem_lda import executar_lda, topicos_para_dict_serializable
from pipeline_nlp import preprocessar_corpus
from representacao import vetorizar_tfidf, vetorizar_word2vec

# ---------------------------------------------------------------------------
# Caminhos de saída
# ---------------------------------------------------------------------------
JSON_PATH = "resultados_benchmark.json"
TXT_PATH  = "analise_benchmark.txt"
CORPUS_PATH = "corpus_final_filtrado.txt"


# ===========================================================================
# Helpers internos
# ===========================================================================

def _ajustar_n_clusters(n_docs: int, n_pedido: int = 4) -> int:
    """Garante que n_clusters ≤ n_docs - 1 (restrição do Silhouette)."""
    return min(n_pedido, max(2, n_docs - 1))


def _top10_palavras_kmeans(corpus: list[str], labels: np.ndarray) -> dict:
    """
    Extrai as 10 palavras mais frequentes por cluster do K-Means.
    Usa contagem bruta de tokens (sem TF-IDF) para ser legível no relatório.
    """
    df = pd.DataFrame({"texto": corpus, "cluster": labels})
    resultado = {}
    for cid in sorted(df["cluster"].unique()):
        textos_cluster = " ".join(df[df["cluster"] == cid]["texto"])
        tokens = textos_cluster.split()
        frequencia = Counter(tokens).most_common(10)
        resultado[int(cid)] = [{"palavra": p, "frequencia": f} for p, f in frequencia]
    return resultado


def _distribuicao_clusters(labels: list | np.ndarray) -> dict:
    """Retorna {cluster_id: {n_docs, percentual}} para qualquer lista de labels."""
    total = len(labels)
    contagem = Counter(int(l) for l in labels)
    return {
        cid: {
            "n_docs": cnt,
            "percentual": round(cnt / total * 100, 1),
        }
        for cid, cnt in sorted(contagem.items())
    }


def _silhouette_seguro(X, labels) -> float:
    """
    Calcula Silhouette Score tratando casos degenerados:
      - menos de 2 clusters únicos → retorna -1.0 (pior valor possível)
      - matriz esparsa → converte para densa automaticamente
    """
    labels_array = np.array(labels)
    if len(set(labels_array)) < 2:
        return -1.0
    try:
        X_denso = X.toarray() if hasattr(X, "toarray") else X
        return float(silhouette_score(X_denso, labels_array))
    except Exception:
        return float("nan")


def _davies_bouldin_seguro(X, labels) -> float:
    """Davies-Bouldin com proteção contra corpus degenerado."""
    labels_array = np.array(labels)
    if len(set(labels_array)) < 2:
        return float("inf")
    try:
        X_denso = X.toarray() if hasattr(X, "toarray") else X
        return float(davies_bouldin_score(X_denso, labels_array))
    except Exception:
        return float("nan")


# ===========================================================================
# Runners de cada modelo
# ===========================================================================

def _rodar_modelo_a(
    corpus_stem: list[str],
    corpus_bruto_stem: list[str],
    n_clusters: int,
    t_preprocessamento: float,
    verbose: bool,
) -> dict:
    """
    Modelo A — TF-IDF + K-Means

    O corpus com stemming é o ideal para TF-IDF porque consolida variações
    morfológicas ('guerras', 'guerreiro' → 'guerr'), aumentando o peso dos
    termos relevantes sem duplicação.
    """
    if verbose:
        print("\n  ── Modelo A: TF-IDF + K-Means ──")

    # Vetorização
    X, vectorizer, t_vec = vetorizar_tfidf(corpus_stem, verbose=verbose)

    # Modelagem
    t0_mod = time.perf_counter()
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    t_mod = time.perf_counter() - t0_mod

    t_total = t_preprocessamento + t_vec + t_mod

    # Métricas
    sil  = _silhouette_seguro(X, labels)
    db   = _davies_bouldin_seguro(X, labels)

    # Qualitativas
    top10     = _top10_palavras_kmeans(corpus_stem, labels)
    distrib   = _distribuicao_clusters(labels)

    nomes = {
        cid: info["palavra"]
        for cid, palavras in top10.items()
        for i, info in enumerate(palavras[:1])
    }

    if verbose:
        print(f"    Silhouette Score   : {sil:.4f}")
        print(f"    Davies-Bouldin     : {db:.4f}")
        print(f"    Tempo total        : {t_total:.3f}s")

    return {
        "nome":                "TF-IDF + K-Means",
        "sigla":               "A",
        "tipo":                "clustering",
        "n_grupos":            n_clusters,
        "silhouette_score":    round(sil,  4),
        "davies_bouldin":      round(db,   4),
        "coherence_score":     None,
        "t_preprocessamento":  round(t_preprocessamento, 4),
        "t_vetorizacao":       round(t_vec,  4),
        "t_modelagem":         round(t_mod,  4),
        "t_total":             round(t_total, 4),
        "top10_por_grupo":     top10,
        "distribuicao":        distrib,
        "labels":              [int(l) for l in labels],
    }


def _rodar_modelo_b(
    corpus_nostem: list[str],
    n_clusters: int,
    t_preprocessamento: float,
    verbose: bool,
) -> dict:
    """
    Modelo B — Word2Vec + K-Means

    Usa corpus SEM stemming porque o Word2Vec aprende relações semânticas
    entre formas de palavras distintas — colapsá-las com stemming destruiria
    parte da informação contextual aprendida.
    """
    if verbose:
        print("\n  ── Modelo B: Word2Vec + K-Means ──")

    # Força retreinamento para benchmark limpo
    if os.path.exists("modelo_word2vec.bin"):
        os.remove("modelo_word2vec.bin")

    # Vetorização
    X, model_w2v, t_vec = vetorizar_word2vec(
        corpus_nostem, carregar_existente=False, verbose=verbose
    )

    # Modelagem
    t0_mod = time.perf_counter()
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    t_mod = time.perf_counter() - t0_mod

    t_total = t_preprocessamento + t_vec + t_mod

    # Métricas
    sil  = _silhouette_seguro(X, labels)
    db   = _davies_bouldin_seguro(X, labels)

    # Qualitativas
    top10   = _top10_palavras_kmeans(corpus_nostem, labels)
    distrib = _distribuicao_clusters(labels)

    # Bônus: palavras similares para 5 termos-chave (vai para o dashboard)
    termos_chave = ["trump", "guerra", "israel", "militar", "russia"]
    similares = {}
    for termo in termos_chave:
        try:
            similares[termo] = [
                {"palavra": p, "similaridade": round(float(s), 4)}
                for p, s in model_w2v.wv.most_similar(termo, topn=5)
            ]
        except KeyError:
            similares[termo] = []

    if verbose:
        print(f"    Silhouette Score   : {sil:.4f}")
        print(f"    Davies-Bouldin     : {db:.4f}")
        print(f"    Tempo total        : {t_total:.3f}s")

    return {
        "nome":                "Word2Vec + K-Means",
        "sigla":               "B",
        "tipo":                "clustering",
        "n_grupos":            n_clusters,
        "silhouette_score":    round(sil,  4),
        "davies_bouldin":      round(db,   4),
        "coherence_score":     None,
        "t_preprocessamento":  round(t_preprocessamento, 4),
        "t_vetorizacao":       round(t_vec,  4),
        "t_modelagem":         round(t_mod,  4),
        "t_total":             round(t_total, 4),
        "top10_por_grupo":     top10,
        "distribuicao":        distrib,
        "labels":              [int(l) for l in labels],
        "similares_w2v":       similares,
    }


def _rodar_modelo_c(
    corpus_nostem: list[str],
    n_topicos: int,
    t_preprocessamento: float,
    verbose: bool,
) -> dict:
    """
    Modelo C — LDA (Latent Dirichlet Allocation)

    LDA é um modelo probabilístico generativo: cada documento é representado
    como uma MISTURA de tópicos, não atribuído a um único cluster.
    A vetorização interna usa BoW (Bag-of-Words) via gensim Dictionary.
    O Silhouette é calculado sobre os vetores de distribuição tópico/doc
    para comparação justa com os modelos A e B.
    """
    if verbose:
        print("\n  ── Modelo C: LDA ──")

    # Modelagem (inclui vetorização BoW internamente)
    t0_mod = time.perf_counter()
    res_lda = executar_lda(
        corpus_nostem,
        n_topicos=n_topicos,
        verbose=verbose,
    )
    t_mod = time.perf_counter() - t0_mod

    # Tempo de vetorização = parte do LDA (BoW interno)
    # Aproximamos como 20% do tempo de modelagem (Dictionary + doc2bow)
    t_vec = round(t_mod * 0.20, 4)
    t_mod_puro = round(t_mod * 0.80, 4)
    t_total = t_preprocessamento + t_mod

    # Constrói matriz de distribuições tópico/doc para Silhouette
    modelo_lda  = res_lda["modelo"]
    dicionario  = res_lda["dicionario"]
    tokenizado  = [doc.split() for doc in corpus_nostem if doc.strip()]
    corpus_bow  = [dicionario.doc2bow(doc) for doc in tokenizado]

    n_topicos_reais = modelo_lda.num_topics
    matriz_topicos  = np.zeros(
        (len(corpus_bow), n_topicos_reais), dtype=np.float32
    )
    for i, bow in enumerate(corpus_bow):
        for tid, prob in modelo_lda.get_document_topics(bow, minimum_probability=0):
            matriz_topicos[i, tid] = float(prob)

    labels_lda = np.array(res_lda["topicos_por_doc"])

    # Silhouette e DB sobre a matriz de distribuições (espaço probabilístico)
    sil  = _silhouette_seguro(matriz_topicos, labels_lda)
    db   = _davies_bouldin_seguro(matriz_topicos, labels_lda)

    # Coerência (c_v) já calculada dentro do executar_lda
    coherence = res_lda["coherence_score"]

    # Qualitativas — converte formato LDA para padrão do benchmark
    top10 = {
        tid: [{"palavra": p, "probabilidade": round(float(prob), 4)}
              for p, prob in palavras]
        for tid, palavras in res_lda["topicos"].items()
    }
    distrib = _distribuicao_clusters(labels_lda)

    # Serializa para JSON (remove objetos gensim)
    lda_serial = topicos_para_dict_serializable(res_lda)

    if verbose:
        print(f"    Silhouette Score   : {sil:.4f}")
        print(f"    Davies-Bouldin     : {db:.4f}")
        print(f"    Coherence (c_v)    : {coherence:.4f}")
        print(f"    Tempo total        : {t_total:.3f}s")

    return {
        "nome":                "LDA",
        "sigla":               "C",
        "tipo":                "topicos",
        "n_grupos":            n_topicos_reais,
        "silhouette_score":    round(sil,       4),
        "davies_bouldin":      round(db,        4),
        "coherence_score":     round(coherence, 4)
                               if coherence == coherence else None,
        "t_preprocessamento":  round(t_preprocessamento, 4),
        "t_vetorizacao":       t_vec,
        "t_modelagem":         t_mod_puro,
        "t_total":             round(t_total, 4),
        "top10_por_grupo":     top10,
        "distribuicao":        distrib,
        "labels":              [int(l) for l in labels_lda],
        "nomes_topicos":       {str(k): v
                                for k, v in res_lda["nomes_topicos"].items()},
        "lda_detalhes":        lda_serial,
    }


# ===========================================================================
# Gerador de análise textual
# ===========================================================================

def _gerar_analise_textual(modelos: list[dict], n_docs: int) -> str:
    """
    Produz interpretação automática do benchmark em linguagem natural.
    Usada para popular analise_benchmark.txt e o painel do dashboard.
    """
    A = next(m for m in modelos if m["sigla"] == "A")
    B = next(m for m in modelos if m["sigla"] == "B")
    C = next(m for m in modelos if m["sigla"] == "C")

    # --- Silhouette: maior = melhor ---
    sil_vals = {
        m["nome"]: m["silhouette_score"]
        for m in modelos
        if m["silhouette_score"] == m["silhouette_score"]  # exclui NaN
    }
    melhor_sil_nome = max(sil_vals, key=sil_vals.get)
    melhor_sil_val  = sil_vals[melhor_sil_nome]

    # --- Davies-Bouldin: menor = melhor ---
    db_vals = {
        m["nome"]: m["davies_bouldin"]
        for m in modelos
        if m["davies_bouldin"] == m["davies_bouldin"]
        and m["davies_bouldin"] != float("inf")
    }
    melhor_db_nome = min(db_vals, key=db_vals.get)
    melhor_db_val  = db_vals[melhor_db_nome]

    # --- Tempo: menor = mais rápido ---
    tempo_vals = {m["nome"]: m["t_total"] for m in modelos}
    mais_rapido_nome = min(tempo_vals, key=tempo_vals.get)
    mais_rapido_val  = tempo_vals[mais_rapido_nome]
    mais_lento_nome  = max(tempo_vals, key=tempo_vals.get)
    mais_lento_val   = tempo_vals[mais_lento_nome]

    # --- Coerência LDA ---
    coh = C["coherence_score"]
    coh_interp = (
        "excelente (> 0.6)"  if coh is not None and coh > 0.6  else
        "bom (0.4–0.6)"      if coh is not None and coh > 0.4  else
        "fraco (< 0.4)"      if coh is not None                else
        "não calculado"
    )

    # --- Diferença Silhouette A vs B ---
    delta_sil_ab = B["silhouette_score"] - A["silhouette_score"]
    vantagem_w2v = (
        f"Word2Vec superou TF-IDF em {delta_sil_ab:+.4f} no Silhouette Score."
        if delta_sil_ab > 0.01 else
        f"TF-IDF superou Word2Vec em {-delta_sil_ab:+.4f} no Silhouette Score."
        if delta_sil_ab < -0.01 else
        "TF-IDF e Word2Vec apresentaram desempenho equivalente no Silhouette."
    )

    linhas = [
        "=" * 70,
        "ANÁLISE AUTOMÁTICA DO BENCHMARK — MINERAÇÃO DE TEXTOS",
        "=" * 70,
        "",
        f"Corpus analisado  : {n_docs} documentos",
        f"Modelos avaliados : {len(modelos)} (A = TF-IDF+KMeans, B = W2V+KMeans, C = LDA)",
        "",
        "─" * 70,
        "1. MELHOR QUALIDADE DE AGRUPAMENTO (Silhouette Score)",
        "─" * 70,
        "",
        f"  Vencedor: {melhor_sil_nome} (Silhouette = {melhor_sil_val:.4f})",
        "",
        "  O Silhouette Score mede o quão bem cada documento se encaixa no seu",
        "  próprio cluster em comparação aos demais. Varia de -1 (pior) a +1 (melhor).",
        f"  Valores próximos de 0 indicam sobreposição — esperado em corpus pequenos.",
        "",
        f"  A: {A['nome']:<22} Silhouette = {A['silhouette_score']:.4f}",
        f"  B: {B['nome']:<22} Silhouette = {B['silhouette_score']:.4f}",
        f"  C: {C['nome']:<22} Silhouette = {C['silhouette_score']:.4f}",
        "",
        "─" * 70,
        "2. MELHOR COMPACTAÇÃO (Davies-Bouldin Index)",
        "─" * 70,
        "",
        f"  Vencedor: {melhor_db_nome} (DB = {melhor_db_val:.4f})",
        "",
        "  O Davies-Bouldin Index mede a razão entre dispersão interna e separação",
        "  entre clusters. Quanto menor, mais compactos e separados os grupos.",
        "",
        f"  A: {A['nome']:<22} DB = {A['davies_bouldin']:.4f}",
        f"  B: {B['nome']:<22} DB = {B['davies_bouldin']:.4f}",
        f"  C: {C['nome']:<22} DB = {C['davies_bouldin']:.4f}",
        "",
        "─" * 70,
        "3. COERÊNCIA SEMÂNTICA DOS TÓPICOS — LDA (c_v)",
        "─" * 70,
        "",
        f"  Score: {coh:.4f} — {coh_interp}" if coh is not None else "  Score: não calculado",
        "",
        "  A coerência c_v mede a co-ocorrência semântica das palavras mais",
        "  prováveis de cada tópico em janelas de contexto do corpus.",
        "  É exclusiva do LDA e não comparável com Silhouette/DB.",
        "",
        "─" * 70,
        "4. DESEMPENHO COMPUTACIONAL",
        "─" * 70,
        "",
        f"  Mais rápido : {mais_rapido_nome} ({mais_rapido_val:.3f}s)",
        f"  Mais lento  : {mais_lento_nome} ({mais_lento_val:.3f}s)",
        "",
        f"  A: {A['nome']:<22} pré={A['t_preprocessamento']:.3f}s  "
        f"vec={A['t_vetorizacao']:.3f}s  mod={A['t_modelagem']:.3f}s  "
        f"total={A['t_total']:.3f}s",
        f"  B: {B['nome']:<22} pré={B['t_preprocessamento']:.3f}s  "
        f"vec={B['t_vetorizacao']:.3f}s  mod={B['t_modelagem']:.3f}s  "
        f"total={B['t_total']:.3f}s",
        f"  C: {C['nome']:<22} pré={C['t_preprocessamento']:.3f}s  "
        f"vec={C['t_vetorizacao']:.3f}s  mod={C['t_modelagem']:.3f}s  "
        f"total={C['t_total']:.3f}s",
        "",
        "─" * 70,
        "5. COMPARAÇÃO QUALITATIVA: TF-IDF vs Word2Vec",
        "─" * 70,
        "",
        "  TF-IDF (Modelo A):",
        "  • Representa cada documento como um vetor ESPARSO de pesos de termos.",
        "  • O peso TF-IDF penaliza palavras muito comuns (baixo IDF) e valoriza",
        "    termos raros e específicos de cada documento (alto IDF).",
        "  • Não captura relação semântica: 'guerra' e 'conflito' são palavras",
        "    completamente distintas para o TF-IDF, mesmo sendo sinônimos.",
        "  • Vantagem: determinístico, extremamente rápido, interpretável.",
        "  • Limitação: ignora ordem, contexto e polissemia das palavras.",
        "",
        "  Word2Vec (Modelo B):",
        "  • Representa cada palavra como um vetor DENSO em espaço semântico.",
        "  • Palavras que aparecem em contextos similares ficam próximas no espaço.",
        "  • Documentos são representados como a MÉDIA dos vetores de suas palavras.",
        "  • Captura analogias: 'presidente' - 'EUA' + 'Rússia' ≈ 'Putin'.",
        "  • Vantagem: semântica rica, captura sinonímia e relações contextuais.",
        "  • Limitação: requer corpus grande para vetores de qualidade; a média de",
        "    vetores pode perder informações posicionais do documento.",
        "",
        vantagem_w2v,
        "",
        "─" * 70,
        "6. QUANDO USAR CADA ABORDAGEM",
        "─" * 70,
        "",
        "  TF-IDF + K-Means   → Corpus com vocabulário técnico estável; quando",
        "                        interpretabilidade dos termos é prioridade.",
        "",
        "  Word2Vec + K-Means → Corpus grande com linguagem variada; quando",
        "                        capturar sinônimos e contexto é importante.",
        "",
        "  LDA                → Quando documentos podem tratar de MÚLTIPLOS temas",
        "                        simultaneamente; análise exploratória de corpus;",
        "                        descoberta de temas latentes sem rótulos prévios.",
        "",
        "=" * 70,
        "FIM DA ANÁLISE",
        "=" * 70,
    ]

    return "\n".join(linhas)


# ===========================================================================
# Função principal
# ===========================================================================

def executar_benchmark(
    corpus_path: str  = CORPUS_PATH,
    n_clusters: int   = 4,
    n_topicos: int    = 4,
    json_path: str    = JSON_PATH,
    txt_path: str     = TXT_PATH,
    verbose: bool     = True,
) -> dict:
    """
    Executa o benchmark completo dos 3 modelos e persiste os resultados.

    Parâmetros
    ----------
    corpus_path : str    Caminho do corpus pré-filtrado (uma linha = um doc).
    n_clusters  : int    N° de clusters para K-Means (A e B).
    n_topicos   : int    N° de tópicos para LDA (C).
    json_path   : str    Caminho de saída do JSON.
    txt_path    : str    Caminho de saída da análise textual.
    verbose     : bool   Imprime progresso detalhado.

    Retorna
    -------
    dict com chaves 'modelos', 'analise_texto', 'json_path', 'txt_path'.
    """
    inicio_total = time.perf_counter()

    if verbose:
        print("\n" + "=" * 60)
        print("BENCHMARK EXPERIMENTAL — MINERAÇÃO DE TEXTOS")
        print("=" * 60)

    # ------------------------------------------------------------------
    # Carrega corpus
    # ------------------------------------------------------------------
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(
            f"Corpus não encontrado: '{corpus_path}'\n"
            "Execute motor_preprocessamento.py e filtro.py antes do benchmark."
        )

    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus_bruto = [linha.strip() for linha in f if linha.strip()]

    n_docs = len(corpus_bruto)

    if verbose:
        print(f"\nCorpus carregado: {n_docs} documentos de '{corpus_path}'")

    # Ajusta n_clusters e n_topicos ao tamanho real do corpus
    n_clusters = _ajustar_n_clusters(n_docs, n_clusters)
    n_topicos  = _ajustar_n_clusters(n_docs, n_topicos)

    if verbose:
        print(f"n_clusters (A,B): {n_clusters}  |  n_topicos (C): {n_topicos}")

    # ------------------------------------------------------------------
    # Pré-processamento — duas variantes do corpus
    # ------------------------------------------------------------------
    if verbose:
        print("\n[1/7] Pré-processamento COM stemming (→ TF-IDF / Modelo A)...")
    corpus_stem, t_pre_stem = preprocessar_corpus(
        corpus_bruto, aplicar_stemming=True, verbose=verbose
    )

    if verbose:
        print("\n[2/7] Pré-processamento SEM stemming (→ W2Vec / LDA)...")
    corpus_nostem, t_pre_nostem = preprocessar_corpus(
        corpus_bruto, aplicar_stemming=False, verbose=verbose
    )

    # Descarta documentos que ficaram vazios após pré-processamento
    pares_stem   = [(s, r) for s, r in zip(corpus_stem,   corpus_bruto) if s.strip()]
    pares_nostem = [(n, r) for n, r in zip(corpus_nostem, corpus_bruto) if n.strip()]
    corpus_stem   = [p[0] for p in pares_stem]
    corpus_nostem = [p[0] for p in pares_nostem]

    if verbose:
        print(f"\n  Docs válidos após pré-proc: "
              f"stem={len(corpus_stem)} | nostem={len(corpus_nostem)}")

    # ------------------------------------------------------------------
    # Roda os 3 modelos
    # ------------------------------------------------------------------
    if verbose:
        print("\n[3/7] Rodando Modelo A — TF-IDF + K-Means...")
    resultado_a = _rodar_modelo_a(
        corpus_stem, corpus_bruto, n_clusters, t_pre_stem, verbose
    )

    if verbose:
        print("\n[4/7] Rodando Modelo B — Word2Vec + K-Means...")
    resultado_b = _rodar_modelo_b(
        corpus_nostem, n_clusters, t_pre_nostem, verbose
    )

    if verbose:
        print("\n[5/7] Rodando Modelo C — LDA...")
    resultado_c = _rodar_modelo_c(
        corpus_nostem, n_topicos, t_pre_nostem, verbose
    )

    modelos = [resultado_a, resultado_b, resultado_c]

    # ------------------------------------------------------------------
    # Geração da análise textual
    # ------------------------------------------------------------------
    if verbose:
        print("\n[6/7] Gerando análise textual...")

    analise_texto = _gerar_analise_textual(modelos, n_docs)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(analise_texto)

    if verbose:
        print(f"  Análise salva em '{txt_path}'")

    # ------------------------------------------------------------------
    # Serialização JSON
    # ------------------------------------------------------------------
    if verbose:
        print("\n[7/7] Salvando JSON...")

    payload = {
        "meta": {
            "corpus_path":   corpus_path,
            "n_docs":        n_docs,
            "n_clusters_ab": n_clusters,
            "n_topicos_c":   n_topicos,
            "timestamp":     time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "modelos": {
            m["sigla"]: {k: v for k, v in m.items() if k != "labels"}
            for m in modelos
        },
        # Labels separados para uso no dashboard (reconstrução de CSV)
        "labels": {
            "A": resultado_a["labels"],
            "B": resultado_b["labels"],
            "C": resultado_c["labels"],
        },
        "analise_resumo": {
            "melhor_silhouette": max(
                modelos, key=lambda m: m["silhouette_score"]
                if m["silhouette_score"] == m["silhouette_score"] else -999
            )["nome"],
            "melhor_davies_bouldin": min(
                (m for m in modelos
                 if m["davies_bouldin"] == m["davies_bouldin"]
                 and m["davies_bouldin"] != float("inf")),
                key=lambda m: m["davies_bouldin"]
            )["nome"],
            "mais_rapido": min(modelos, key=lambda m: m["t_total"])["nome"],
        },
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    tempo_benchmark = time.perf_counter() - inicio_total

    if verbose:
        print(f"  JSON salvo em '{json_path}'")
        print(f"\n{'=' * 60}")
        print(f"BENCHMARK CONCLUÍDO em {tempo_benchmark:.1f}s")
        print(f"{'=' * 60}")
        print(f"\n  Melhor Silhouette  : {payload['analise_resumo']['melhor_silhouette']}")
        print(f"  Melhor Davis-Bouldin: {payload['analise_resumo']['melhor_davies_bouldin']}")
        print(f"  Modelo mais rápido : {payload['analise_resumo']['mais_rapido']}")
        print(f"\n  Arquivos gerados:")
        print(f"    {json_path}")
        print(f"    {txt_path}")
        if os.path.exists("resultados_lda.csv"):
            print(f"    resultados_lda.csv")

    return {
        "modelos":       modelos,
        "payload":       payload,
        "analise_texto": analise_texto,
        "json_path":     json_path,
        "txt_path":      txt_path,
    }


# ===========================================================================
# Execução direta
# ===========================================================================
if __name__ == "__main__":
    resultado = executar_benchmark(verbose=True)

    # Imprime análise completa no terminal
    print("\n" + resultado["analise_texto"])
