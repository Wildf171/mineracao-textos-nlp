"""
pipeline_nlp.py
---------------
Módulo de pré-processamento formal de texto usando NLTK.

Etapas executadas em ordem:
  1. Normalização inicial  — lowercase, remoção de URLs, números, padrões AP News
  2. Tokenização          — word_tokenize do NLTK (tokenizador estatístico para PT)
  3. Remoção de stopwords — stopwords NLTK (PT) + lista customizada do projeto original
  4. Remoção de pontuação — descarta tokens não-alfabéticos
  5. Remoção de acentos   — unicode → ASCII via unicodedata
  6. Stemming             — RSLPStemmer do NLTK (único stemmer nativo para português)

Uso rápido:
    from pipeline_nlp import preprocessar, preprocessar_corpus

    texto_limpo = preprocessar("O presidente foi ao Congresso.")
    corpus_limpo, tempo = preprocessar_corpus(lista_de_textos)
"""

import re
import time
import unicodedata

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer

# ---------------------------------------------------------------------------
# Garantia de recursos NLTK — baixa automaticamente se não estiver presente
# ---------------------------------------------------------------------------
for recurso, caminho in [
    ("tokenizers/punkt",         "punkt"),
    ("tokenizers/punkt_tab",     "punkt_tab"),
    ("corpora/stopwords",        "stopwords"),
    ("stemmers/rslp",            "rslp"),
]:
    try:
        nltk.data.find(recurso)
    except LookupError:
        print(f"  [NLTK] Baixando recurso '{caminho}'...")
        nltk.download(caminho, quiet=True)

# ---------------------------------------------------------------------------
# Padrões ruidosos específicos do corpus AP News (herdados do projeto original)
# ---------------------------------------------------------------------------
_PADROES_REMOVER = [
    r"copyright the associated press all rights reserved",
    r"all rights reserved",
    r"associated press",
    r"ap photo",
    r"photo\s+[a-zà-ú0-9\s\-\.\,\/]+",
    r"video\s+[a-zà-ú0-9\s\-\.\,\/]+",
    r"this image provided by.*",
    r"follow ap.?s coverage.*",
    r"the associated press receives support.*",
    r"direitos autorais todos direitos reservados",
    r"direitos reservados",
]

# ---------------------------------------------------------------------------
# Stopwords — NLTK (PT) unificado com lista customizada do projeto original
# ---------------------------------------------------------------------------
_STOPWORDS_NLTK = set(stopwords.words("portuguese"))

_STOPWORDS_CUSTOM = {
    # lista original do motor_preprocessamento.py
    "a", "o", "e", "de", "da", "do", "em", "um", "uma", "para", "pra",
    "com", "que", "os", "as", "na", "no", "por", "mais", "muito", "muita",
    "não", "nao", "mas", "como", "isso", "essa", "esse", "dos", "das",
    "foi", "ser", "ter", "ao", "até", "ate", "se", "sem", "já", "ja",
    "sobre", "entre", "também", "tambem", "após", "apos", "desde", "quando",
    "ele", "ela", "eles", "elas", "seu", "sua", "seus", "suas",
    # extras relevantes para corpus de notícias
    "disse", "diz", "segundo", "afirmou", "declarou", "informou",
    "notícias", "noticias", "direitos", "autorais", "reservados",
    "via", "foto", "arquivo", "página",
}

STOPWORDS_COMPLETAS = _STOPWORDS_NLTK | _STOPWORDS_CUSTOM

# ---------------------------------------------------------------------------
# Stemmer — instância única reutilizada (evita overhead de recriação)
# ---------------------------------------------------------------------------
_stemmer = RSLPStemmer()


# ===========================================================================
# Funções auxiliares
# ===========================================================================

def _remover_padroes_ap(texto: str) -> str:
    """Remove boilerplate específico do AP News antes da tokenização."""
    for padrao in _PADROES_REMOVER:
        texto = re.sub(padrao, " ", texto, flags=re.IGNORECASE)
    return texto


def _remover_acentos(token: str) -> str:
    """
    Converte caracteres acentuados para ASCII equivalente.
    Ex.: 'ucrânia' → 'ucrania', 'são' → 'sao'
    """
    nfkd = unicodedata.normalize("NFKD", token)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _normalizar_inicial(texto: str) -> str:
    """
    Primeira passada de limpeza antes da tokenização:
      - lowercase
      - remove URLs e e-mails
      - remove dígitos isolados
      - remove padrões AP News
      - colapsa espaços
    """
    texto = texto.lower()
    texto = re.sub(r"http\S+|www\S+|\S+@\S+", " ", texto)   # URLs e e-mails
    texto = re.sub(r"\b\d+\b", " ", texto)                   # números isolados
    texto = re.sub(r"_", " ", texto)                          # underscores
    texto = _remover_padroes_ap(texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


# ===========================================================================
# Função principal
# ===========================================================================

def preprocessar(texto: str, aplicar_stemming: bool = True) -> str:
    """
    Executa o pipeline completo de pré-processamento NLP em um único texto.

    Parâmetros
    ----------
    texto : str
        Texto bruto (pode ser em português ou parcialmente em inglês).
    aplicar_stemming : bool
        Se True (padrão), aplica RSLPStemmer ao final.
        Passe False para manter as formas originais (útil para Word2Vec).

    Retorna
    -------
    str
        Texto normalizado, tokenizado, sem stopwords, sem pontuação,
        sem acentos e (opcionalmente) com stemming aplicado.
    """
    if not isinstance(texto, str) or not texto.strip():
        return ""

    # 1. Normalização inicial
    texto = _normalizar_inicial(texto)

    # 2. Tokenização estatística (NLTK — treinado para português)
    try:
        tokens = word_tokenize(texto, language="portuguese")
    except Exception:
        # fallback simples se o tokenizador falhar
        tokens = texto.split()

    # 3. Manter apenas tokens alfabéticos com tamanho mínimo de 3 caracteres
    tokens = [t for t in tokens if t.isalpha() and len(t) >= 3]

    # 4. Remoção de stopwords (NLTK + customizada)
    tokens = [t for t in tokens if t not in STOPWORDS_COMPLETAS]

    # 5. Remoção de acentos (normalização Unicode → ASCII)
    tokens = [_remover_acentos(t) for t in tokens]

    # 6. Segunda passada de stopwords pós-desacentuação
    #    (ex.: "após" vira "apos", que também deve ser removido)
    tokens = [t for t in tokens if t not in STOPWORDS_COMPLETAS]

    # 7. Stemming com RSLPStemmer (opcional)
    if aplicar_stemming:
        tokens = [_stemmer.stem(t) for t in tokens]

    return " ".join(tokens)


def preprocessar_corpus(
    corpus: list[str],
    aplicar_stemming: bool = True,
    verbose: bool = True,
) -> tuple[list[str], float]:
    """
    Aplica `preprocessar()` a cada documento de uma lista.

    Parâmetros
    ----------
    corpus : list[str]
        Lista de textos brutos.
    aplicar_stemming : bool
        Repassado para `preprocessar()`.
    verbose : bool
        Se True, imprime barra de progresso simples no terminal.

    Retorna
    -------
    tuple[list[str], float]
        (corpus_processado, tempo_total_segundos)
        — tempo_total é salvo para uso no benchmark.
    """
    if verbose:
        print(f"\n[pipeline_nlp] Iniciando pré-processamento de {len(corpus)} documentos...")
        print(f"  Stemming: {'RSLPStemmer (NLTK)' if aplicar_stemming else 'desativado'}")
        print(f"  Stopwords: {len(STOPWORDS_COMPLETAS)} palavras (NLTK PT + customizada)")

    inicio = time.perf_counter()
    resultado = []

    for i, texto in enumerate(corpus, start=1):
        doc_processado = preprocessar(texto, aplicar_stemming=aplicar_stemming)
        resultado.append(doc_processado)

        if verbose and i % max(1, len(corpus) // 10) == 0:
            pct = (i / len(corpus)) * 100
            print(f"  {i}/{len(corpus)} documentos processados ({pct:.0f}%)")

    tempo_total = time.perf_counter() - inicio

    # Filtra documentos que ficaram vazios após o processamento
    validos = [d for d in resultado if d.strip()]
    descartados = len(resultado) - len(validos)

    if verbose:
        print(f"\n[pipeline_nlp] Concluído em {tempo_total:.2f}s")
        print(f"  Documentos válidos : {len(validos)}")
        print(f"  Documentos vazios  : {descartados} (descartados)")

    return resultado, tempo_total


# ===========================================================================
# Execução direta — testa o módulo com uma amostra do corpus real
# ===========================================================================
if __name__ == "__main__":
    import os

    CORPUS_PATH = "corpus_final_filtrado.txt"

    if not os.path.exists(CORPUS_PATH):
        print(f"Arquivo '{CORPUS_PATH}' não encontrado. Executando teste com texto de exemplo.")
        textos_teste = [
            "O presidente Donald Trump anunciou novas sanções contra o Irã após o abate do caça americano.",
            "A Rússia intensificou os ataques na Ucrânia enquanto a OTAN avalia resposta diplomática.",
            "Israel e Hamas retomaram as negociações de cessar-fogo mediadas pelo Egito e Catar.",
        ]
    else:
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            textos_teste = [linha.strip() for linha in f if linha.strip()][:5]
        print(f"Carregados {len(textos_teste)} documentos de '{CORPUS_PATH}' (primeiros 5)")

    print("\n" + "=" * 60)
    print("TESTE — preprocessar() com stemming")
    print("=" * 60)
    for i, texto in enumerate(textos_teste, 1):
        resultado = preprocessar(texto, aplicar_stemming=True)
        print(f"\nDoc {i} original  (100 chars): {texto[:100]}...")
        print(f"Doc {i} processado (100 chars): {resultado[:100]}...")

    print("\n" + "=" * 60)
    print("TESTE — preprocessar_corpus() sem stemming (para Word2Vec)")
    print("=" * 60)
    corpus_proc, tempo = preprocessar_corpus(textos_teste, aplicar_stemming=False)
    print(f"\nTempo total registrado: {tempo:.4f}s")
    print(f"Tempo médio por doc   : {tempo / len(textos_teste):.4f}s")
