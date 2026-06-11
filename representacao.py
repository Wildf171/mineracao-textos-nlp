"""
representacao.py
----------------
Módulo de representação vetorial de texto.

Oferece duas estratégias comparáveis para vetorizar o corpus:

  vetorizar_tfidf()    — TF-IDF (sklearn) — representação esparsa por frequência
  vetorizar_word2vec() — Word2Vec (gensim) — representação densa por semântica

Ambas registram o tempo de execução para uso no módulo de benchmark.

Diferença conceitual (para o relatório):
  • TF-IDF   → pondera palavras por frequência local (no doc) e raridade global
               (no corpus). Não captura relação semântica entre palavras.
  • Word2Vec → aprende vetores de contexto: palavras que aparecem nos mesmos
               contextos ficam próximas no espaço vetorial. Captura sinonímia
               e analogias (ex.: 'rei' - 'homem' + 'mulher' ≈ 'rainha').

Uso rápido:
    from representacao import vetorizar_tfidf, vetorizar_word2vec

    X_tfidf,  vec,   t1 = vetorizar_tfidf(corpus)
    X_w2v,    model, t2 = vetorizar_word2vec(corpus)
"""

import os
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec

# Caminho padrão onde o modelo Word2Vec será salvo/carregado
W2V_MODEL_PATH = "modelo_word2vec.bin"


# ===========================================================================
# TF-IDF
# ===========================================================================

def vetorizar_tfidf(
    corpus: list[str],
    max_features: int = 1000,
    ngram_range: tuple = (1, 1),
    verbose: bool = True,
) -> tuple:
    """
    Vetoriza o corpus usando TF-IDF (Term Frequency–Inverse Document Frequency).

    Parâmetros
    ----------
    corpus : list[str]
        Lista de textos já pré-processados (saída de pipeline_nlp).
    max_features : int
        Número máximo de termos no vocabulário (padrão: 1000).
    ngram_range : tuple
        Intervalo de n-gramas. (1,1) = unigramas apenas.
    verbose : bool
        Imprime resumo no terminal.

    Retorna
    -------
    tuple(scipy.sparse.csr_matrix, TfidfVectorizer, float)
        - matriz esparsa (n_docs × max_features)
        - vectorizer treinado (para transformar novos textos)
        - tempo de execução em segundos
    """
    if verbose:
        print(f"\n[representacao] TF-IDF — {len(corpus)} documentos | max_features={max_features}")

    inicio = time.perf_counter()

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,      # aplica log(1+TF) — suaviza documentos longos
        min_df=2,               # ignora termos que aparecem em menos de 2 docs
        max_df=0.95,            # ignora termos em mais de 95% dos docs (muito comuns)
        token_pattern=r"(?u)\b[a-z]{3,}\b",  # só termos com 3+ letras
    )

    X = vectorizer.fit_transform(corpus)

    tempo = time.perf_counter() - inicio

    if verbose:
        vocab = vectorizer.get_feature_names_out()
        print(f"  Vocabulário      : {len(vocab)} termos")
        print(f"  Forma da matriz  : {X.shape[0]} docs × {X.shape[1]} features")
        print(f"  Sparsidade       : {(1 - X.nnz / (X.shape[0] * X.shape[1])):.1%}")
        print(f"  Tempo            : {tempo:.4f}s")

    return X, vectorizer, tempo


# ===========================================================================
# Word2Vec
# ===========================================================================

def _tokenizar_para_w2v(corpus: list[str]) -> list[list[str]]:
    """
    Converte cada documento (string) numa lista de tokens.
    O Word2Vec do gensim espera list[list[str]].
    """
    return [doc.split() for doc in corpus if doc.strip()]


def _doc_para_vetor(doc_tokens: list[str], model: Word2Vec) -> np.ndarray:
    """
    Representa um documento como a média dos vetores Word2Vec de seus tokens.

    Tokens ausentes no vocabulário são ignorados.
    Se nenhum token do documento estiver no vocabulário, retorna vetor zero.
    """
    dim = model.vector_size
    vetores = []

    for token in doc_tokens:
        if token in model.wv:
            vetores.append(model.wv[token])

    if not vetores:
        return np.zeros(dim, dtype=np.float32)

    return np.mean(vetores, axis=0).astype(np.float32)


def vetorizar_word2vec(
    corpus: list[str],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 1,
    workers: int = 4,
    epochs: int = 10,
    carregar_existente: bool = True,
    verbose: bool = True,
) -> tuple:
    """
    Vetoriza o corpus usando Word2Vec (gensim) com média de vetores por documento.

    Estratégia de representação de documento:
      Cada documento vira um vetor de tamanho `vector_size` calculado como
      a média aritmética dos vetores de todas as suas palavras.
      Documentos sem nenhuma palavra no vocabulário recebem vetor zero.

    Parâmetros
    ----------
    corpus : list[str]
        Lista de textos já pré-processados (sem stemming — preserva semântica).
    vector_size : int
        Dimensão dos vetores de palavra (padrão: 100).
    window : int
        Janela de contexto: quantas palavras vizinhas considera (padrão: 5).
    min_count : int
        Ignora palavras com frequência total menor que este valor (padrão: 1).
    workers : int
        Threads paralelas para treinamento (padrão: 4).
    epochs : int
        Número de épocas de treinamento (padrão: 10).
    carregar_existente : bool
        Se True e o arquivo W2V_MODEL_PATH existir, carrega em vez de retreinar.
    verbose : bool
        Imprime resumo no terminal.

    Retorna
    -------
    tuple(np.ndarray, Word2Vec, float)
        - matriz densa (n_docs × vector_size)
        - modelo Word2Vec treinado
        - tempo de execução em segundos
    """
    if verbose:
        print(f"\n[representacao] Word2Vec — {len(corpus)} documentos")
        print(f"  vector_size={vector_size} | window={window} | min_count={min_count} | epochs={epochs}")

    # Tokeniza cada documento para o formato gensim
    sentencas = _tokenizar_para_w2v(corpus)
    tokens_totais = sum(len(s) for s in sentencas)

    if verbose:
        print(f"  Total de tokens no corpus: {tokens_totais}")

    inicio = time.perf_counter()

    # Carrega modelo existente ou treina do zero
    if carregar_existente and os.path.exists(W2V_MODEL_PATH):
        if verbose:
            print(f"  Carregando modelo existente de '{W2V_MODEL_PATH}'...")
        model = Word2Vec.load(W2V_MODEL_PATH)
    else:
        if verbose:
            print("  Treinando novo modelo Word2Vec...")

        model = Word2Vec(
            sentences=sentencas,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=workers,
            epochs=epochs,
            seed=42,           # reprodutibilidade
            sg=0,              # 0 = CBOW (mais rápido), 1 = Skip-gram
        )

        # Salva o modelo para reuso posterior (benchmark, dashboard)
        model.save(W2V_MODEL_PATH)
        if verbose:
            print(f"  Modelo salvo em '{W2V_MODEL_PATH}'")

    # Constrói a matriz de documentos
    matriz = np.array([
        _doc_para_vetor(tokens, model)
        for tokens in sentencas
    ], dtype=np.float32)

    tempo = time.perf_counter() - inicio

    if verbose:
        vocab_size = len(model.wv)
        docs_zero = np.sum(np.all(matriz == 0, axis=1))
        print(f"  Vocabulário W2V  : {vocab_size} palavras")
        print(f"  Forma da matriz  : {matriz.shape[0]} docs × {matriz.shape[1]} features")
        print(f"  Docs vetor-zero  : {docs_zero} (sem palavras no vocabulário)")
        print(f"  Tempo            : {tempo:.4f}s")

    return matriz, model, tempo


# ===========================================================================
# Funções auxiliares — para uso no dashboard e benchmark
# ===========================================================================

def palavras_similares(model: Word2Vec, palavra: str, topn: int = 5) -> list[tuple]:
    """
    Retorna as `topn` palavras mais similares a `palavra` segundo o modelo W2V.

    Retorna lista vazia se a palavra não estiver no vocabulário.
    """
    try:
        return model.wv.most_similar(palavra, topn=topn)
    except KeyError:
        return []


def carregar_modelo_w2v(caminho: str = W2V_MODEL_PATH) -> Word2Vec | None:
    """Carrega um modelo Word2Vec salvo. Retorna None se o arquivo não existir."""
    if os.path.exists(caminho):
        return Word2Vec.load(caminho)
    return None


# ===========================================================================
# Execução direta — testa ambas as funções com o corpus real
# ===========================================================================
if __name__ == "__main__":
    from pipeline_nlp import preprocessar_corpus

    CORPUS_PATH = "corpus_final_filtrado.txt"

    # Carrega corpus
    if os.path.exists(CORPUS_PATH):
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            corpus_bruto = [linha.strip() for linha in f if linha.strip()]
        print(f"Corpus carregado: {len(corpus_bruto)} documentos de '{CORPUS_PATH}'")
    else:
        print("corpus_final_filtrado.txt não encontrado — usando exemplos.")
        corpus_bruto = [
            "Trump anunciou sanções contra Irã após abate de caça americano na fronteira",
            "Rússia intensificou ataques na Ucrânia enquanto OTAN avaliava resposta diplomática",
            "Israel e Hamas retomaram negociações de cessar-fogo mediadas pelo Egito",
            "Senado americano votou pacote de ajuda militar para a Ucrânia governo Biden",
            "Irã negou envolvimento no ataque drone contra base americana no Oriente Médio",
        ]

    # -----------------------------------------------------------------------
    # Pré-processamento com stemming (para TF-IDF)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PRÉ-PROCESSAMENTO com stemming  →  para TF-IDF")
    print("=" * 60)
    corpus_stem, t_pre_stem = preprocessar_corpus(corpus_bruto, aplicar_stemming=True)

    # -----------------------------------------------------------------------
    # Pré-processamento sem stemming (para Word2Vec — preserva forma original)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PRÉ-PROCESSAMENTO sem stemming  →  para Word2Vec")
    print("=" * 60)
    corpus_nostem, t_pre_nostem = preprocessar_corpus(corpus_bruto, aplicar_stemming=False)

    # -----------------------------------------------------------------------
    # TF-IDF
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("VETORIZAÇÃO — TF-IDF")
    print("=" * 60)
    X_tfidf, vectorizer, t_tfidf = vetorizar_tfidf(corpus_stem)

    print("\n  Top 10 termos mais relevantes (maior IDF médio):")
    feature_names = vectorizer.get_feature_names_out()
    medias = np.asarray(X_tfidf.mean(axis=0)).flatten()
    top10_idx = medias.argsort()[-10:][::-1]
    for idx in top10_idx:
        print(f"    '{feature_names[idx]}' — peso médio: {medias[idx]:.4f}")

    # -----------------------------------------------------------------------
    # Word2Vec
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("VETORIZAÇÃO — Word2Vec")
    print("=" * 60)
    # Força retreinamento no teste para garantir resultado fresco
    if os.path.exists(W2V_MODEL_PATH):
        os.remove(W2V_MODEL_PATH)

    X_w2v, model_w2v, t_w2v = vetorizar_word2vec(corpus_nostem, carregar_existente=False)

    # Testa similaridade semântica
    palavras_teste = ["trump", "guerra", "israel", "militar", "iran"]
    print("\n  Similaridade semântica (Word2Vec):")
    for palavra in palavras_teste:
        similares = palavras_similares(model_w2v, palavra, topn=3)
        if similares:
            fmt = " | ".join(f"{p} ({s:.2f})" for p, s in similares)
            print(f"    '{palavra}' → {fmt}")
        else:
            print(f"    '{palavra}' → não encontrada no vocabulário")

    # -----------------------------------------------------------------------
    # Resumo comparativo
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("RESUMO COMPARATIVO")
    print("=" * 60)
    print(f"  TF-IDF   — shape: {X_tfidf.shape} | tipo: esparso  | tempo: {t_tfidf:.4f}s")
    print(f"  Word2Vec — shape: {X_w2v.shape}  | tipo: denso    | tempo: {t_w2v:.4f}s")
    print(f"\n  TF-IDF  captura: frequência relativa de termos (sem semântica)")
    print(f"  Word2Vec captura: relações semânticas de contexto entre palavras")
