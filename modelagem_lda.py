"""
modelagem_lda.py
----------------
Segunda abordagem de modelagem: LDA (Latent Dirichlet Allocation).

Diferença conceitual em relação ao K-Means (para o relatório):
  • K-Means     → atribuição HARD: cada documento pertence a exatamente 1 cluster.
                  Trabalha sobre vetores TF-IDF ou Word2Vec no espaço euclidiano.
  • LDA         → atribuição SOFT: cada documento é uma MISTURA de tópicos com
                  probabilidades. Modelo probabilístico generativo que descobre
                  distribuições de palavras latentes no corpus.

Pipeline interno do LDA:
  corpus_texto → tokenização → Dictionary (gensim) → doc2bow (bag-of-words esparso)
  → LdaModel (inferência variacional EM) → distribuição tópico/palavra + doc/tópico
  → CoherenceModel (c_v) → score de qualidade semântica dos tópicos

Uso rápido:
    from modelagem_lda import executar_lda
    from pipeline_nlp import preprocessar_corpus

    corpus_proc, _ = preprocessar_corpus(textos, aplicar_stemming=False)
    resultado = executar_lda(corpus_proc, n_topicos=4)

    print(resultado['coherence_score'])
    print(resultado['topicos'])          # dict: topico_id → [(palavra, peso), ...]
    print(resultado['topicos_por_doc'])  # list: topico dominante de cada doc
"""

import os
import re
import time

import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import LdaModel, CoherenceModel

# ---------------------------------------------------------------------------
# Dicionário de nomeação automática de tópicos
# Palavras-sinal → nome legível para o relatório e dashboard
# ---------------------------------------------------------------------------
_REGRAS_NOMES = [
    # Ordem importa: mais específico primeiro
    ({"ira", "iran", "irao", "teera", "guarda", "revolucionari", "resgat",
      "aviador", "piloto", "caca", "aeronav", "helicopt"},
     "Conflito EUA–Irã e Operações Militares"),

    ({"ucrani", "ukrain", "russ", "putin", "otan", "nato", "energi",
      "gas", "hungri", "sanc", "kiev", "moscou"},
     "Guerra Rússia–Ucrânia e Energia"),

    ({"trump", "president", "senad", "congress", "elei", "campan",
      "democrat", "republic", "administr", "biden", "govern", "cas", "branc"},
     "Política e Governo EUA"),

    ({"israel", "hamas", "palestin", "gaza", "cessar", "fogo", "negoci",
      "tribunal", "sentenc", "olp", "autoridad", "atac", "civil"},
     "Israel, Hamas e Direito Internacional"),

    ({"cia", "inteligenc", "factbook", "agenc", "espionagg", "secret",
      "informac", "world", "mapa", "dado", "publ"},
     "Inteligência e Informação"),

    ({"bale", "baleia", "peixe", "ocean", "aliment", "especi", "pesquis",
      "ambient", "climat", "agua", "mari"},
     "Meio Ambiente e Fauna"),

    ({"caminha", "tanqu", "incendi", "chamas", "colisa", "acident",
      "bombeiro", "motor", "gasolin", "veiculo"},
     "Acidentes e Emergências"),
]

_NOME_FALLBACK = "Tema Geral"


def _nomear_topico(palavras_top: list[tuple[str, float]]) -> str:
    """
    Atribui nome legível ao tópico com base nas suas palavras mais prováveis.

    Parâmetros
    ----------
    palavras_top : list[tuple[str, float]]
        Lista de (palavra_stemada_ou_processada, probabilidade) do LDA.

    Retorna
    -------
    str — nome do tópico mais específico que fizer match, ou _NOME_FALLBACK.
    """
    tokens_topico = {p for p, _ in palavras_top}

    melhor_match = 0
    melhor_nome = _NOME_FALLBACK

    for palavras_regra, nome in _REGRAS_NOMES:
        intersecao = len(tokens_topico & palavras_regra)
        if intersecao > melhor_match:
            melhor_match = intersecao
            melhor_nome = nome

    return melhor_nome


def _ajustar_parametros(n_docs: int, n_topicos: int) -> dict:
    """
    Ajusta parâmetros do LDA automaticamente conforme o tamanho do corpus.

    Corpus pequeno (< 20 docs) exige passes maiores e alpha/eta mais suavizados
    para não convergir para tópicos degenerados (onde 1 doc domina 1 tópico).
    """
    if n_docs < 20:
        # Corpus muito pequeno: mais passes, priors simétricos
        return dict(passes=30, alpha="symmetric", eta="auto", iterations=200)
    elif n_docs < 50:
        return dict(passes=20, alpha="auto", eta="auto", iterations=100)
    else:
        # Corpus grande: configuração padrão eficiente
        return dict(passes=15, alpha="auto", eta="auto", iterations=50)


# ===========================================================================
# Função principal
# ===========================================================================

def executar_lda(
    corpus: list[str],
    n_topicos: int = 4,
    topn_palavras: int = 10,
    caminho_csv: str = "resultados_lda.csv",
    verbose: bool = True,
) -> dict:
    """
    Executa pipeline completo de LDA sobre o corpus pré-processado.

    Parâmetros
    ----------
    corpus : list[str]
        Lista de textos já pré-processados POR pipeline_nlp (sem stemming
        é preferível para o LDA, pois preserva semântica das palavras).
    n_topicos : int
        Número de tópicos latentes a descobrir (padrão: 4).
    topn_palavras : int
        Palavras mais prováveis retornadas por tópico (padrão: 10).
    caminho_csv : str
        Caminho do CSV de saída com os resultados por documento.
    verbose : bool
        Imprime progresso detalhado no terminal.

    Retorna
    -------
    dict com chaves:
        'topicos'          → dict {topico_id: [(palavra, prob), ...]}
        'nomes_topicos'    → dict {topico_id: str nome legível}
        'topicos_por_doc'  → list[int] tópico dominante de cada documento
        'probs_por_doc'    → list[float] probabilidade do tópico dominante
        'coherence_score'  → float score c_v (0–1, maior = tópicos mais coerentes)
        'tempo_execucao'   → float segundos totais
        'dicionario'       → Dictionary gensim (para reuso)
        'modelo'           → LdaModel gensim treinado (para reuso)
        'n_docs_validos'   → int documentos com ao menos 1 token no vocabulário
    """
    if verbose:
        print(f"\n[modelagem_lda] Iniciando LDA com {n_topicos} tópicos")
        print(f"  Corpus recebido: {len(corpus)} documentos")

    inicio = time.perf_counter()

    # ------------------------------------------------------------------
    # ETAPA 1 — Tokenização: string → list[str]
    # ------------------------------------------------------------------
    # O LDA do gensim opera sobre listas de tokens, não strings
    tokenizado = [doc.split() for doc in corpus if doc.strip()]

    # Remove documentos que ficaram vazios após o pré-processamento
    tokenizado = [doc for doc in tokenizado if len(doc) >= 3]
    n_docs_validos = len(tokenizado)

    if verbose:
        print(f"  Documentos válidos (≥3 tokens): {n_docs_validos}")

    if n_docs_validos < n_topicos:
        raise ValueError(
            f"Corpus insuficiente: {n_docs_validos} documentos válidos para "
            f"{n_topicos} tópicos. Reduza n_topicos ou colete mais dados."
        )

    # ------------------------------------------------------------------
    # ETAPA 2 — Dictionary + doc2bow (formato interno do gensim)
    # ------------------------------------------------------------------
    # Dictionary mapeia cada palavra a um ID inteiro
    dicionario = Dictionary(tokenizado)

    # Filtragem adaptativa: preserva termos raros em corpus pequenos
    n_vocab_antes = len(dicionario)
    if n_docs_validos >= 15:
        # Corpus médio/grande: filtra extremos
        dicionario.filter_extremes(no_below=2, no_above=0.90)
    elif n_docs_validos >= 8:
        # Corpus pequeno: filtragem mínima
        dicionario.filter_extremes(no_below=1, no_above=0.98)
    # < 8 docs: sem filtro — preserva todo vocabulário

    n_vocab_depois = len(dicionario)

    # doc2bow (bag-of-words): converte tokens → lista de (id_termo, frequência)
    corpus_bow = [dicionario.doc2bow(doc) for doc in tokenizado]

    if verbose:
        print(f"  Vocabulário: {n_vocab_antes} → {n_vocab_depois} termos (após filtro)")
        print(f"  Corpus BoW : {len(corpus_bow)} documentos")

    # ------------------------------------------------------------------
    # ETAPA 3 — Treinamento do LdaModel
    # ------------------------------------------------------------------
    params = _ajustar_parametros(n_docs_validos, n_topicos)

    if verbose:
        print(f"  Parâmetros LDA: passes={params['passes']} | "
              f"alpha={params['alpha']} | eta={params['eta']} | "
              f"iterations={params['iterations']}")
        print("  Treinando modelo LDA...")

    modelo = LdaModel(
        corpus=corpus_bow,
        id2word=dicionario,
        num_topics=n_topicos,
        passes=params["passes"],
        alpha=params["alpha"],
        eta=params["eta"],
        iterations=params["iterations"],
        random_state=42,        # reprodutibilidade
        minimum_probability=0,  # retorna probabilidade para TODOS os tópicos
        per_word_topics=False,
    )

    if verbose:
        print("  Modelo treinado.")

    # ------------------------------------------------------------------
    # ETAPA 4 — Extração dos tópicos e palavras-chave
    # ------------------------------------------------------------------
    topicos = {}
    nomes_topicos = {}

    for tid in range(n_topicos):
        palavras_top = modelo.show_topic(tid, topn=topn_palavras)
        # palavras_top = [(palavra, probabilidade), ...]
        topicos[tid] = palavras_top
        nomes_topicos[tid] = _nomear_topico(palavras_top)

    if verbose:
        print(f"\n  Tópicos descobertos:")
        for tid, nome in nomes_topicos.items():
            palavras_fmt = " | ".join(
                f"{p}({prob:.3f})" for p, prob in topicos[tid][:5]
            )
            print(f"    Tópico {tid} [{nome}]: {palavras_fmt}")

    # ------------------------------------------------------------------
    # ETAPA 5 — Tópico dominante por documento
    # ------------------------------------------------------------------
    topicos_por_doc = []
    probs_por_doc = []

    for bow in corpus_bow:
        # get_document_topics retorna [(topico_id, probabilidade), ...]
        distribuicao = modelo.get_document_topics(bow, minimum_probability=0)

        if distribuicao:
            # Tópico com maior probabilidade
            topico_dom, prob_dom = max(distribuicao, key=lambda x: x[1])
        else:
            # Fallback: tópico 0 com prob 0 se doc vazio
            topico_dom, prob_dom = 0, 0.0

        topicos_por_doc.append(int(topico_dom))
        probs_por_doc.append(float(prob_dom))

    # ------------------------------------------------------------------
    # ETAPA 6 — Score de coerência (c_v)
    # ------------------------------------------------------------------
    # CoherenceModel c_v: mede co-ocorrência semântica das palavras top de
    # cada tópico. Escala 0–1 (típico bom: > 0.4; excelente: > 0.6).
    if verbose:
        print("\n  Calculando coerência (c_v)...")

    try:
        coherence_model = CoherenceModel(
            model=modelo,
            texts=tokenizado,
            dictionary=dicionario,
            coherence="c_v",
        )
        coherence_score = float(coherence_model.get_coherence())
    except Exception as e:
        # Corpus muito pequeno pode falhar no cálculo de co-ocorrência
        if verbose:
            print(f"  Aviso: coerência c_v falhou ({e}). Usando u_mass como fallback.")
        try:
            coherence_model = CoherenceModel(
                model=modelo,
                corpus=corpus_bow,
                dictionary=dicionario,
                coherence="u_mass",
            )
            coherence_score = float(coherence_model.get_coherence())
        except Exception:
            coherence_score = float("nan")

    tempo_execucao = time.perf_counter() - inicio

    if verbose:
        print(f"  Coherence Score (c_v): {coherence_score:.4f}")
        print(f"  Tempo total          : {tempo_execucao:.2f}s")

    # ------------------------------------------------------------------
    # ETAPA 7 — Salvar CSV com resultado por documento
    # ------------------------------------------------------------------
    # Reconstrói textos originais (antes do pré-processamento) se disponível
    # Usa os textos tokenizados como fallback (já processados)
    textos_csv = [" ".join(doc) for doc in tokenizado]

    df_resultado = pd.DataFrame({
        "texto": textos_csv,
        "topico_dominante": topicos_por_doc,
        "nome_topico": [nomes_topicos[t] for t in topicos_por_doc],
        "probabilidade_maxima": [round(p, 4) for p in probs_por_doc],
    })

    df_resultado.to_csv(caminho_csv, index=False, encoding="utf-8")

    if verbose:
        print(f"\n  CSV salvo em '{caminho_csv}'")
        print(f"\n  Distribuição por tópico:")
        contagem = df_resultado.groupby(["topico_dominante", "nome_topico"]).size()
        for (tid, nome), qtd in contagem.items():
            pct = qtd / n_docs_validos * 100
            print(f"    Tópico {tid} [{nome}]: {qtd} doc(s) ({pct:.0f}%)")

    # ------------------------------------------------------------------
    # Retorno estruturado — tudo que o benchmark e o dashboard precisam
    # ------------------------------------------------------------------
    return {
        "topicos":          topicos,          # {id: [(palavra, prob), ...]}
        "nomes_topicos":    nomes_topicos,    # {id: str}
        "topicos_por_doc":  topicos_por_doc,  # [int, ...]
        "probs_por_doc":    probs_por_doc,    # [float, ...]
        "coherence_score":  coherence_score,  # float
        "tempo_execucao":   tempo_execucao,   # float
        "dicionario":       dicionario,       # Dictionary gensim
        "modelo":           modelo,           # LdaModel gensim
        "n_docs_validos":   n_docs_validos,   # int
        "df_resultado":     df_resultado,     # DataFrame completo
    }


# ===========================================================================
# Funções auxiliares — para dashboard e relatório
# ===========================================================================

def topicos_para_dict_serializable(resultado: dict) -> dict:
    """
    Converte o resultado de executar_lda() para um formato JSON-serializável,
    removendo os objetos gensim (não serializáveis via json.dumps).

    Útil para salvar em benchmark.json.
    """
    return {
        "topicos": {
            str(tid): [{"palavra": p, "probabilidade": round(float(prob), 4)}
                       for p, prob in palavras]
            for tid, palavras in resultado["topicos"].items()
        },
        "nomes_topicos": {
            str(k): v for k, v in resultado["nomes_topicos"].items()
        },
        "topicos_por_doc":  resultado["topicos_por_doc"],
        "probs_por_doc":    [round(p, 4) for p in resultado["probs_por_doc"]],
        "coherence_score":  round(resultado["coherence_score"], 4)
                            if resultado["coherence_score"] == resultado["coherence_score"]
                            else None,
        "tempo_execucao":   round(resultado["tempo_execucao"], 4),
        "n_docs_validos":   resultado["n_docs_validos"],
    }


def imprimir_topicos_formatados(resultado: dict) -> None:
    """Imprime os tópicos em formato legível para o terminal / relatório."""
    print("\n" + "=" * 65)
    print("TÓPICOS DESCOBERTOS PELO LDA")
    print("=" * 65)
    for tid, palavras in resultado["topicos"].items():
        nome = resultado["nomes_topicos"][tid]
        n_docs = resultado["topicos_por_doc"].count(tid)
        print(f"\nTópico {tid} — {nome}  ({n_docs} documento(s))")
        print("-" * 65)
        for palavra, prob in palavras:
            barra = "█" * int(prob * 200)
            print(f"  {palavra:<20} {prob:.4f}  {barra}")
    print()


# ===========================================================================
# Execução direta — teste com corpus real
# ===========================================================================
if __name__ == "__main__":
    from pipeline_nlp import preprocessar_corpus

    CORPUS_PATH = "corpus_final_filtrado.txt"

    # Carrega corpus
    if os.path.exists(CORPUS_PATH):
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            textos_brutos = [linha.strip() for linha in f if linha.strip()]
        print(f"Corpus carregado: {len(textos_brutos)} documentos")
    else:
        print("corpus_final_filtrado.txt não encontrado — usando exemplos.")
        textos_brutos = [
            "Trump anunciou novas sanções contra o Irã após o abate do caça americano na fronteira do país",
            "Rússia intensificou bombardeios na Ucrânia enquanto a OTAN avaliava envio de mais armas",
            "Israel e Hamas retomaram negociações de cessar-fogo mediadas pelo Egito e pelo Catar",
            "Senado americano votou o pacote bilionário de ajuda militar para a Ucrânia e Israel",
            "Irã negou envolvimento direto no ataque com drones contra base americana no Oriente Médio",
            "Trump criticou aliados da OTAN por não cumprirem metas de gastos com defesa militar",
            "Rússia ameaçou suspender acordo de exportação de grãos pelo mar Negro pela Ucrânia",
            "Tribunal internacional abriu investigação sobre ataques israelenses em Gaza e Cisjordânia",
            "EUA enviaram porta-aviões ao Mediterrâneo em resposta à escalada de tensões no Oriente Médio",
        ]

    # Pré-processa sem stemming (preserva semântica para o LDA)
    print("\nPré-processando corpus (sem stemming)...")
    corpus_proc, t_pre = preprocessar_corpus(textos_brutos, aplicar_stemming=False)

    n_topicos = min(4, max(2, len(corpus_proc) // 2))
    print(f"\nn_topicos ajustado automaticamente: {n_topicos}")

    # Executa LDA
    resultado = executar_lda(corpus_proc, n_topicos=n_topicos)

    # Imprime tópicos formatados
    imprimir_topicos_formatados(resultado)

    # Verifica CSV gerado
    if os.path.exists("resultados_lda.csv"):
        df = pd.read_csv("resultados_lda.csv")
        print("CSV gerado — primeiras linhas:")
        print(df[["topico_dominante", "nome_topico", "probabilidade_maxima"]].to_string())

    # Verifica serialização JSON
    import json
    serial = topicos_para_dict_serializable(resultado)
    json_str = json.dumps(serial, ensure_ascii=False, indent=2)
    print(f"\nSerialização JSON OK ({len(json_str)} chars)")
    print(f"\nCoherence Score final: {resultado['coherence_score']:.4f}")
    print(f"Tempo de execução    : {resultado['tempo_execucao']:.2f}s")
