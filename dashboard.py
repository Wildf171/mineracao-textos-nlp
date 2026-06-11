"""
dashboard.py
------------
Dashboard interativo em Streamlit para o projeto de Mineração de Textos.

Abas:
  1 — Visão Geral          : cards de métricas + distribuição de clusters
  2 — Benchmark de Modelos : tabela comparativa + gráficos Plotly
  3 — Tópicos e Clusters   : WordCloud K-Means + barras LDA
  4 — Semântica TF-IDF/W2V : similaridade Word2Vec + explicação conceitual

Como rodar:
    streamlit run dashboard.py
"""

import io
import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuração da página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Mineração de Textos — Dashboard",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Paleta de cores consistente entre todos os gráficos
# ---------------------------------------------------------------------------
CORES_MODELOS = {
    "TF-IDF + K-Means":   "#4C78A8",
    "Word2Vec + K-Means": "#F58518",
    "LDA":                "#54A24B",
}
CORES_GRUPOS = px.colors.qualitative.Safe


# ===========================================================================
# Carregamento de dados — com cache para não recarregar a cada interação
# ===========================================================================

@st.cache_data(show_spinner="Carregando dados do benchmark…")
def carregar_dados():
    """
    Carrega e valida todos os arquivos gerados pelo benchmark.py.
    Retorna dicionário com DataFrames e estruturas prontas para uso.
    """
    erros = []

    # --- JSON do benchmark ---
    bench = {}
    if os.path.exists("resultados_benchmark.json"):
        with open("resultados_benchmark.json", encoding="utf-8") as f:
            bench = json.load(f)
    else:
        erros.append("resultados_benchmark.json não encontrado. Execute benchmark.py primeiro.")

    # --- CSV K-Means (projeto original) ---
    df_kmeans = pd.DataFrame()
    if os.path.exists("resultados_clusters.csv"):
        df_kmeans = pd.read_csv("resultados_clusters.csv", encoding="utf-8")
    else:
        erros.append("resultados_clusters.csv não encontrado.")

    # --- CSV LDA ---
    df_lda = pd.DataFrame()
    if os.path.exists("resultados_lda.csv"):
        df_lda = pd.read_csv("resultados_lda.csv", encoding="utf-8")
    else:
        erros.append("resultados_lda.csv não encontrado.")

    # --- Análise textual ---
    analise_txt = ""
    if os.path.exists("analise_benchmark.txt"):
        with open("analise_benchmark.txt", encoding="utf-8") as f:
            analise_txt = f.read()

    return {
        "bench":      bench,
        "df_kmeans":  df_kmeans,
        "df_lda":     df_lda,
        "analise":    analise_txt,
        "erros":      erros,
    }


def _modelos_para_df(bench: dict) -> pd.DataFrame:
    """Converte a seção 'modelos' do JSON em DataFrame comparativo."""
    rows = []
    for sig in ["A", "B", "C"]:
        m = bench.get("modelos", {}).get(sig, {})
        if not m:
            continue
        rows.append({
            "Modelo":              m.get("nome", sig),
            "Silhouette ↑":        m.get("silhouette_score"),
            "Davies-Bouldin ↓":    m.get("davies_bouldin"),
            "Coherence c_v ↑":     m.get("coherence_score"),
            "Pré-proc (s)":        m.get("t_preprocessamento"),
            "Vetorização (s)":     m.get("t_vetorizacao"),
            "Modelagem (s)":       m.get("t_modelagem"),
            "Tempo total (s)":     m.get("t_total"),
            "N° grupos":           m.get("n_grupos"),
        })
    return pd.DataFrame(rows)


# ===========================================================================
# Componentes reutilizáveis
# ===========================================================================

def _card(col, titulo: str, valor: str, delta: str = "", cor: str = "#4C78A8"):
    """Renderiza card de métrica estilizado com HTML."""
    col.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, {cor}18, {cor}08);
            border: 1px solid {cor}40;
            border-left: 4px solid {cor};
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 4px;
        ">
            <p style="margin:0; font-size:12px; color:#888; font-weight:600;
                      text-transform:uppercase; letter-spacing:0.5px;">{titulo}</p>
            <p style="margin:4px 0 0; font-size:28px; font-weight:700;
                      color:{cor}; line-height:1.1;">{valor}</p>
            {'<p style="margin:2px 0 0; font-size:12px; color:#666;">' + delta + '</p>' if delta else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _wordcloud_para_imagem(
    palavras: list[dict],
    chave_palavra: str = "palavra",
    chave_peso: str    = "frequencia",
    largura: int       = 600,
    altura: int        = 280,
    colormap: str      = "Blues",
) -> bytes:
    """
    Gera WordCloud a partir de lista de dicts e retorna PNG como bytes.
    Compatível com a estrutura do top10 tanto do K-Means quanto do LDA.
    """
    freq = {}
    for item in palavras:
        p = item.get(chave_palavra, "")
        w = item.get(chave_peso, 1)
        if p:
            freq[p] = float(w)

    if not freq:
        return b""

    wc = WordCloud(
        width=largura,
        height=altura,
        background_color="white",
        colormap=colormap,
        max_words=40,
        prefer_horizontal=0.85,
        margin=6,
        random_state=42,
    ).generate_from_frequencies(freq)

    buf = io.BytesIO()
    plt.figure(figsize=(largura / 100, altura / 100), facecolor="white")
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return buf.read()


# ===========================================================================
# ABA 1 — Visão Geral
# ===========================================================================

def aba_visao_geral(dados: dict):
    bench     = dados["bench"]
    df_kmeans = dados["df_kmeans"]
    df_lda    = dados["df_lda"]
    meta      = bench.get("meta", {})
    resumo    = bench.get("analise_resumo", {})
    modelos   = bench.get("modelos", {})

    st.markdown("### 📊 Visão Geral do Projeto")
    st.caption(
        f"Corpus: **{meta.get('n_docs', '—')} documentos** · "
        f"Gerado em {meta.get('timestamp', '—')} · "
        f"Arquivo: `{meta.get('corpus_path', '—')}`"
    )
    st.divider()

    # --- Cards de métricas ---
    c1, c2, c3, c4 = st.columns(4)
    _card(c1, "Total de documentos",
          str(meta.get("n_docs", "—")), "corpus analisado", "#4C78A8")
    _card(c2, "Clusters K-Means",
          str(meta.get("n_clusters_ab", "—")), "modelos A e B", "#F58518")
    _card(c3, "Tópicos LDA",
          str(meta.get("n_topicos_c", "—")), "modelo C", "#54A24B")
    _card(c4, "Melhor Silhouette",
          resumo.get("melhor_silhouette", "—"), "maior separação de grupos", "#E45756")

    st.divider()

    # --- Distribuição de documentos por cluster (Modelo A — K-Means TF-IDF) ---
    col_esq, col_dir = st.columns(2)

    with col_esq:
        st.markdown("#### Distribuição por Cluster — K-Means (TF-IDF)")
        if not df_kmeans.empty and "cluster" in df_kmeans.columns:
            dist_km = (
                df_kmeans.groupby(["cluster", "nome_cluster"])
                .size()
                .reset_index(name="n_docs")
                .sort_values("cluster")
            )
            dist_km["percentual"] = (dist_km["n_docs"] / dist_km["n_docs"].sum() * 100).round(1)
            dist_km["label"] = dist_km["nome_cluster"].apply(
                lambda x: x if len(x) <= 28 else x[:25] + "…"
            )
            fig = px.bar(
                dist_km, x="n_docs", y="label", orientation="h",
                color="n_docs",
                color_continuous_scale="Blues",
                text="percentual",
                labels={"n_docs": "Documentos", "label": ""},
            )
            fig.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
            )
            fig.update_layout(
                height=300, margin=dict(l=0, r=40, t=10, b=10),
                coloraxis_showscale=False,
                xaxis_title="Nº de documentos",
                font=dict(size=12),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("resultados_clusters.csv não encontrado.")

    with col_dir:
        st.markdown("#### Distribuição por Tópico — LDA")
        if not df_lda.empty and "topico_dominante" in df_lda.columns:
            dist_lda = (
                df_lda.groupby(["topico_dominante", "nome_topico"])
                .size()
                .reset_index(name="n_docs")
                .sort_values("topico_dominante")
            )
            dist_lda["percentual"] = (dist_lda["n_docs"] / dist_lda["n_docs"].sum() * 100).round(1)
            dist_lda["label"] = dist_lda["nome_topico"].apply(
                lambda x: x if len(x) <= 28 else x[:25] + "…"
            )
            fig2 = px.bar(
                dist_lda, x="n_docs", y="label", orientation="h",
                color="n_docs",
                color_continuous_scale="Greens",
                text="percentual",
                labels={"n_docs": "Documentos", "label": ""},
            )
            fig2.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
            )
            fig2.update_layout(
                height=300, margin=dict(l=0, r=40, t=10, b=10),
                coloraxis_showscale=False,
                xaxis_title="Nº de documentos",
                font=dict(size=12),
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("resultados_lda.csv não encontrado.")

    # --- Probabilidade média de tópico dominante (confiança do LDA) ---
    if not df_lda.empty and "probabilidade_maxima" in df_lda.columns:
        st.divider()
        st.markdown("#### Confiança do LDA por Documento (Probabilidade do Tópico Dominante)")
        fig3 = px.histogram(
            df_lda, x="probabilidade_maxima",
            nbins=10,
            color_discrete_sequence=["#54A24B"],
            labels={"probabilidade_maxima": "Probabilidade do tópico dominante"},
        )
        fig3.update_layout(
            height=220, margin=dict(l=0, r=0, t=10, b=10),
            yaxis_title="Nº documentos",
        )
        st.plotly_chart(fig3, use_container_width=True)
        media_conf = df_lda["probabilidade_maxima"].mean()
        st.caption(
            f"Confiança média: **{media_conf:.2%}** — valores próximos de 1 indicam "
            "atribuição de tópico muito clara (documento trata de um único tema)."
        )


# ===========================================================================
# ABA 2 — Benchmark de Modelos
# ===========================================================================

def aba_benchmark(dados: dict):
    bench   = dados["bench"]
    analise = dados["analise"]

    st.markdown("### ⚡ Benchmark Experimental — Comparação dos 3 Modelos")
    st.caption(
        "Modelo A = TF-IDF + K-Means · "
        "Modelo B = Word2Vec + K-Means · "
        "Modelo C = LDA"
    )
    st.divider()

    df_bench = _modelos_para_df(bench)
    if df_bench.empty:
        st.error("JSON de benchmark não carregado. Execute benchmark.py primeiro.")
        return

    # --- Tabela comparativa ---
    st.markdown("#### Tabela Comparativa de Métricas")

    def _destacar_melhor(col):
        """Destaca em verde o melhor valor de cada coluna métrica."""
        estilos = [""] * len(col)
        try:
            vals_num = pd.to_numeric(col, errors="coerce")
            if col.name in ("Silhouette ↑", "Coherence c_v ↑"):
                idx = vals_num.idxmax()
            elif col.name in ("Davies-Bouldin ↓", "Tempo total (s)"):
                idx = vals_num.idxmin()
            else:
                return estilos
            estilos[idx] = "background-color: #d4edda; font-weight: bold;"
        except Exception:
            pass
        return estilos

    colunas_fmt = {
        "Silhouette ↑":     "{:.4f}",
        "Davies-Bouldin ↓": "{:.4f}",
        "Coherence c_v ↑":  lambda x: f"{x:.4f}" if pd.notna(x) else "—",
        "Pré-proc (s)":     "{:.3f}",
        "Vetorização (s)":  "{:.3f}",
        "Modelagem (s)":    "{:.3f}",
        "Tempo total (s)":  "{:.3f}",
        "N° grupos":        "{:.0f}",
    }

    st.dataframe(
        df_bench.style
            .apply(_destacar_melhor)
            .format(colunas_fmt, na_rep="—"),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("🟢 Célula destacada = melhor valor da coluna para aquela métrica.")

    st.divider()

    # --- Gráficos Plotly lado a lado ---
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Silhouette Score por Modelo")
        st.caption("Maior = melhor separação entre grupos (−1 a +1)")
        fig_sil = px.bar(
            df_bench,
            x="Modelo", y="Silhouette ↑",
            color="Modelo",
            color_discrete_map=CORES_MODELOS,
            text="Silhouette ↑",
            labels={"Silhouette ↑": "Silhouette Score"},
        )
        fig_sil.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_sil.add_hline(y=0, line_dash="dot", line_color="gray", annotation_text="limite zero")
        fig_sil.update_layout(
            height=340, showlegend=False,
            margin=dict(l=0, r=0, t=10, b=10),
            font=dict(size=12),
        )
        st.plotly_chart(fig_sil, use_container_width=True)

    with col2:
        st.markdown("#### Tempo Total de Execução por Modelo")
        st.caption("Menor = mais eficiente computacionalmente")
        fig_tempo = px.bar(
            df_bench,
            x="Modelo", y="Tempo total (s)",
            color="Modelo",
            color_discrete_map=CORES_MODELOS,
            text="Tempo total (s)",
            labels={"Tempo total (s)": "Segundos"},
        )
        fig_tempo.update_traces(texttemplate="%{text:.3f}s", textposition="outside")
        fig_tempo.update_layout(
            height=340, showlegend=False,
            margin=dict(l=0, r=0, t=10, b=10),
            font=dict(size=12),
        )
        st.plotly_chart(fig_tempo, use_container_width=True)

    st.divider()

    # --- Gráfico de dispersão: qualidade vs velocidade ---
    st.markdown("#### Qualidade vs Velocidade")
    st.caption("Ideal: canto superior esquerdo (alta qualidade, baixo tempo)")

    fig_scatter = px.scatter(
        df_bench,
        x="Tempo total (s)",
        y="Silhouette ↑",
        color="Modelo",
        size=[60] * len(df_bench),
        text="Modelo",
        color_discrete_map=CORES_MODELOS,
        labels={
            "Tempo total (s)": "Tempo total (s) ← mais rápido",
            "Silhouette ↑":    "Silhouette Score ↑ maior = melhor",
        },
    )
    fig_scatter.update_traces(
        textposition="top center",
        marker=dict(size=20, line=dict(width=2, color="white")),
    )
    fig_scatter.update_layout(
        height=380,
        showlegend=False,
        margin=dict(l=0, r=0, t=10, b=10),
        font=dict(size=12),
        xaxis=dict(zeroline=False),
        yaxis=dict(zeroline=True, zerolinecolor="lightgray"),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # --- Detalhamento dos tempos por etapa ---
    st.divider()
    st.markdown("#### Decomposição do Tempo por Etapa")

    df_tempo_long = pd.melt(
        df_bench[["Modelo", "Pré-proc (s)", "Vetorização (s)", "Modelagem (s)"]],
        id_vars="Modelo",
        var_name="Etapa",
        value_name="Segundos",
    )
    fig_stack = px.bar(
        df_tempo_long,
        x="Modelo", y="Segundos",
        color="Etapa",
        barmode="stack",
        color_discrete_sequence=["#4C78A8", "#F58518", "#54A24B"],
        text_auto=".3f",
    )
    fig_stack.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        font=dict(size=12),
    )
    st.plotly_chart(fig_stack, use_container_width=True)

    # --- Análise textual automática ---
    if analise:
        st.divider()
        with st.expander("📄 Ver análise textual completa (analise_benchmark.txt)", expanded=False):
            st.code(analise, language=None)


# ===========================================================================
# ABA 3 — Tópicos e Clusters
# ===========================================================================

def aba_topicos_clusters(dados: dict):
    bench    = dados["bench"]
    df_lda   = dados["df_lda"]
    modelos  = bench.get("modelos", {})

    st.markdown("### 🗂️ Tópicos e Clusters")
    st.divider()

    # -----------------------------------------------------------------------
    # Seção K-Means (Modelos A e B)
    # -----------------------------------------------------------------------
    st.markdown("#### K-Means — Top 10 Palavras por Cluster")
    st.caption(
        "As palavras foram contadas diretamente nos documentos de cada cluster. "
        "Modelo A usa corpus com stemming (RSLPStemmer); Modelo B usa sem stemming."
    )

    tab_a, tab_b = st.tabs(["Modelo A — TF-IDF + K-Means", "Modelo B — Word2Vec + K-Means"])

    for tab, sig, colormap in [(tab_a, "A", "Blues"), (tab_b, "B", "Oranges")]:
        with tab:
            m = modelos.get(sig, {})
            top10 = m.get("top10_por_grupo", {})
            distrib = m.get("distribuicao", {})

            if not top10:
                st.info(f"Dados do Modelo {sig} não encontrados.")
                continue

            colunas = st.columns(min(len(top10), 2))
            for i, (gid, palavras) in enumerate(sorted(top10.items(), key=lambda x: int(x[0]))):
                col = colunas[i % 2]
                n_docs = distrib.get(str(gid), {}).get("n_docs", "?")
                pct    = distrib.get(str(gid), {}).get("percentual", 0)

                with col:
                    st.markdown(f"**Cluster {gid}** · {n_docs} doc(s) ({pct}%)")

                    # WordCloud
                    chave_peso = "frequencia" if sig == "A" else "frequencia"
                    img_bytes = _wordcloud_para_imagem(
                        palavras,
                        chave_palavra="palavra",
                        chave_peso=chave_peso,
                        colormap=colormap,
                    )
                    if img_bytes:
                        st.image(img_bytes, use_container_width=True)

                    # Barras horizontais
                    df_p = pd.DataFrame(palavras)
                    if not df_p.empty and "frequencia" in df_p.columns:
                        fig = px.bar(
                            df_p.sort_values("frequencia"),
                            x="frequencia", y="palavra", orientation="h",
                            color="frequencia",
                            color_continuous_scale=colormap,
                            labels={"frequencia": "Freq.", "palavra": ""},
                        )
                        fig.update_layout(
                            height=280,
                            margin=dict(l=0, r=0, t=5, b=5),
                            coloraxis_showscale=False,
                            font=dict(size=11),
                        )
                        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -----------------------------------------------------------------------
    # Seção LDA
    # -----------------------------------------------------------------------
    st.markdown("#### LDA — Top 10 Palavras por Tópico (com Probabilidades)")
    st.caption(
        "Probabilidade = peso da palavra na distribuição do tópico. "
        "Diferente do K-Means, o LDA retorna probabilidades, não frequências."
    )

    m_c   = modelos.get("C", {})
    top10 = m_c.get("top10_por_grupo", {})
    nomes = m_c.get("nomes_topicos", {})
    distrib_c = m_c.get("distribuicao", {})

    if not top10:
        st.info("Dados do Modelo C (LDA) não encontrados.")
        return

    colunas_lda = st.columns(min(len(top10), 2))
    for i, (tid, palavras) in enumerate(sorted(top10.items(), key=lambda x: int(x[0]))):
        col = colunas_lda[i % 2]
        nome   = nomes.get(str(tid), f"Tópico {tid}")
        n_docs = distrib_c.get(str(tid), {}).get("n_docs", "?")
        pct    = distrib_c.get(str(tid), {}).get("percentual", 0)

        with col:
            st.markdown(f"**Tópico {tid} — {nome}** · {n_docs} doc(s) ({pct}%)")

            df_p = pd.DataFrame(palavras)
            if df_p.empty:
                continue

            # Barra horizontal com probabilidades
            fig = px.bar(
                df_p.sort_values("probabilidade"),
                x="probabilidade", y="palavra", orientation="h",
                color="probabilidade",
                color_continuous_scale="Greens",
                labels={"probabilidade": "Probabilidade", "palavra": ""},
                text="probabilidade",
            )
            fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig.update_layout(
                height=320,
                margin=dict(l=0, r=60, t=5, b=5),
                coloraxis_showscale=False,
                font=dict(size=11),
                xaxis=dict(tickformat=".4f"),
            )
            st.plotly_chart(fig, use_container_width=True)

            # WordCloud LDA
            img_bytes = _wordcloud_para_imagem(
                palavras,
                chave_palavra="palavra",
                chave_peso="probabilidade",
                colormap="Greens",
            )
            if img_bytes:
                st.image(img_bytes, use_container_width=True)


# ===========================================================================
# ABA 4 — Comparação Semântica TF-IDF vs Word2Vec
# ===========================================================================

def aba_semantica(dados: dict):
    bench   = dados["bench"]
    modelos = bench.get("modelos", {})

    st.markdown("### 🔍 Comparação Semântica: TF-IDF vs Word2Vec")
    st.divider()

    # --- Explicação conceitual ---
    col_exp1, col_exp2 = st.columns(2)

    with col_exp1:
        st.markdown(
            """
            #### 📊 TF-IDF — Representação por Frequência

            O **TF-IDF** (Term Frequency–Inverse Document Frequency) representa
            cada documento como um vetor **esparso** onde cada dimensão corresponde
            a uma palavra do vocabulário.

            O peso de cada termo é calculado por:

            $$w(d,t) = TF(d,t) \\times IDF(t)$$

            - **TF** (Term Frequency): frequência relativa da palavra no documento
            - **IDF** (Inverse Document Frequency): penaliza palavras comuns em
              todo o corpus e valoriza as específicas de cada documento

            **Limitações:**
            - `"guerra"` e `"conflito"` são dimensões **completamente independentes**,
              mesmo sendo sinônimos
            - Não captura ordem, contexto ou polissemia
            - Matriz esparsa: a maioria dos valores é zero

            **Quando usar:** corpus com vocabulário técnico estável; quando
            a interpretabilidade dos termos é prioridade.
            """
        )

    with col_exp2:
        st.markdown(
            """
            #### 🧠 Word2Vec — Representação por Contexto Semântico

            O **Word2Vec** aprende vetores **densos** de 100 dimensões para cada
            palavra, treinados para prever palavras vizinhas (janela de contexto).

            Palavras que aparecem nos **mesmos contextos** ficam próximas no espaço
            vetorial — capturando relações semânticas:

            $$\\vec{rei} - \\vec{homem} + \\vec{mulher} \\approx \\vec{rainha}$$

            Documentos são representados como a **média** dos vetores de suas palavras.

            **Vantagens:**
            - `"guerra"` e `"conflito"` ficarão próximos no espaço
            - Captura sinonímia, analogias e relações contextuais
            - Vetor denso: todas as dimensões têm valor significativo

            **Limitações:**
            - Requer corpus grande para vetores de qualidade
            - A média de vetores pode perder informações posicionais
            - Menos interpretável que o TF-IDF

            **Quando usar:** corpus grande com linguagem variada; quando capturar
            sinônimos e contexto é importante para a tarefa.
            """
        )

    st.divider()

    # --- Tabela de palavras similares Word2Vec ---
    st.markdown("#### Similaridade Semântica Word2Vec — Palavras-Chave do Corpus")
    st.caption(
        "Para cada palavra-chave, as 5 palavras mais similares segundo o modelo "
        "Word2Vec treinado no corpus. Similaridade por cosseno (0 = sem relação, 1 = idêntica)."
    )

    similares = modelos.get("B", {}).get("similares_w2v", {})

    if not similares:
        st.info("Dados de similaridade Word2Vec não encontrados. Execute benchmark.py.")
        return

    # Tabela pivot: linhas = rank (1–5), colunas = palavra-chave
    max_rank = max(len(v) for v in similares.values()) if similares else 0

    if max_rank == 0:
        st.warning(
            "O corpus atual é muito pequeno para gerar similaridades "
            "significativas. Execute o scraper para coletar mais notícias."
        )
    else:
        rows = []
        for rank in range(max_rank):
            row = {"Ranking": f"#{rank + 1}"}
            for palavra_chave, lista in similares.items():
                if rank < len(lista):
                    item = lista[rank]
                    row[f'"{palavra_chave}"'] = (
                        f"{item['palavra']} ({item['similaridade']:.3f})"
                    )
                else:
                    row[f'"{palavra_chave}"'] = "—"
            rows.append(row)

        df_sim = pd.DataFrame(rows)
        st.dataframe(df_sim, use_container_width=True, hide_index=True)

    st.divider()

    # --- Gráfico de barras de similaridade por palavra-chave ---
    st.markdown("#### Força da Similaridade por Palavra-Chave")
    st.caption("Cada grupo de barras mostra as 5 palavras mais similares e seu score.")

    palavras_com_dados = {
        k: v for k, v in similares.items() if v
    }

    if palavras_com_dados:
        selecionada = st.selectbox(
            "Selecionar palavra-chave para detalhar:",
            options=list(palavras_com_dados.keys()),
        )

        lista_sim = palavras_com_dados[selecionada]
        df_sim_detalhe = pd.DataFrame(lista_sim).sort_values("similaridade")

        fig = px.bar(
            df_sim_detalhe,
            x="similaridade", y="palavra", orientation="h",
            color="similaridade",
            color_continuous_scale="Oranges",
            range_color=[0, 1],
            text="similaridade",
            labels={"similaridade": "Similaridade por cosseno", "palavra": ""},
            title=f'Palavras mais similares a "{selecionada}"',
        )
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig.update_layout(
            height=300,
            margin=dict(l=0, r=80, t=40, b=10),
            coloraxis_showscale=False,
            font=dict(size=12),
            xaxis=dict(range=[0, 1.1]),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "ℹ️ Valores de similaridade baixos (< 0.5) são esperados em corpus pequenos. "
            "Com o corpus completo (40–60 documentos), o Word2Vec produz "
            "relações semânticas muito mais ricas e precisas."
        )

    st.divider()

    # --- Comparação visual das representações ---
    st.markdown("#### Visualização Conceitual das Representações")

    col_v1, col_v2 = st.columns(2)

    with col_v1:
        st.markdown("**TF-IDF — Vetor esparso (exemplo com 6 termos)**")
        termos_ex = ["trump", "guerra", "israel", "baleia", "tribunal", "energia"]
        vals_ex   = [0.82, 0.0, 0.0, 0.0, 0.61, 0.0]
        fig_tfidf = px.bar(
            x=termos_ex, y=vals_ex,
            labels={"x": "Termo", "y": "Peso TF-IDF"},
            color=vals_ex,
            color_continuous_scale="Blues",
        )
        fig_tfidf.update_layout(
            height=260,
            margin=dict(l=0, r=0, t=10, b=10),
            coloraxis_showscale=False,
            showlegend=False,
            font=dict(size=11),
        )
        st.plotly_chart(fig_tfidf, use_container_width=True)
        st.caption("A maioria dos valores é zero (esparso). Cada dimensão = 1 palavra.")

    with col_v2:
        st.markdown("**Word2Vec — Vetor denso (primeiras 6 dimensões de 100)**")
        dims_ex = [f"dim_{i}" for i in range(1, 7)]
        vals_w2v = [0.23, -0.41, 0.67, 0.12, -0.55, 0.38]
        fig_w2v = px.bar(
            x=dims_ex, y=vals_w2v,
            labels={"x": "Dimensão", "y": "Valor"},
            color=vals_w2v,
            color_continuous_scale="RdBu",
        )
        fig_w2v.update_layout(
            height=260,
            margin=dict(l=0, r=0, t=10, b=10),
            coloraxis_showscale=False,
            showlegend=False,
            font=dict(size=11),
        )
        st.plotly_chart(fig_w2v, use_container_width=True)
        st.caption("Todas as dimensões têm valores (denso). Cada dimensão = feature semântica latente.")


# ===========================================================================
# App principal
# ===========================================================================

def main():
    # Cabeçalho
    st.markdown(
        """
        <div style="
            background: linear-gradient(90deg, #1a1a2e, #16213e, #0f3460);
            border-radius: 12px;
            padding: 24px 32px;
            margin-bottom: 24px;
        ">
            <h1 style="color:white; margin:0; font-size:28px;">
                📰 Mineração de Textos — Dashboard NLP
            </h1>
            <p style="color:#aaa; margin:6px 0 0; font-size:14px;">
                Benchmark experimental · TF-IDF · Word2Vec · LDA ·
                Corpus: AP News (política internacional)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Carrega dados
    dados = carregar_dados()

    # Exibe erros de carregamento se houver
    if dados["erros"]:
        for erro in dados["erros"]:
            st.error(f"⚠️ {erro}")
        if not dados["bench"]:
            st.stop()

    # Abas principais
    aba1, aba2, aba3, aba4 = st.tabs([
        "📊 Visão Geral",
        "⚡ Benchmark de Modelos",
        "🗂️ Tópicos e Clusters",
        "🔍 Semântica TF-IDF vs W2V",
    ])

    with aba1:
        aba_visao_geral(dados)

    with aba2:
        aba_benchmark(dados)

    with aba3:
        aba_topicos_clusters(dados)

    with aba4:
        aba_semantica(dados)

    # Rodapé
    st.divider()
    st.caption(
        "Projeto Final — Mineração de Textos · "
        "Pipeline: NLTK (RSLPStemmer) · TF-IDF (sklearn) · "
        "Word2Vec (gensim) · LDA (gensim) · "
        "Visualização: Streamlit + Plotly"
    )


if __name__ == "__main__":
    main()
