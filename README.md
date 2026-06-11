# 📰 Mineração de Textos — Projeto Final

Benchmark experimental comparando três abordagens de NLP aplicadas a notícias de política internacional coletadas do **AP News** (Rússia-Ucrânia, Trump, Irã, Israel/Hamas).

## Abordagens comparadas

| Modelo | Representação | Algoritmo | Métricas |
|--------|--------------|-----------|---------|
| **A** | TF-IDF | K-Means | Silhouette, Davies-Bouldin |
| **B** | Word2Vec | K-Means | Silhouette, Davies-Bouldin |
| **C** | Bag-of-Words | LDA | Silhouette, Davies-Bouldin, Coherence c_v |

---

## Como rodar

### Passo 1 — Instalar dependências

```bash
pip install -r requirements.txt
```

### Passo 2 — Baixar recursos NLTK

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('rslp')"
```

> **O que cada recurso faz:**
> - `punkt` / `punkt_tab` — tokenizador estatístico treinado para português
> - `stopwords` — lista de 207 stopwords em português
> - `rslp` — RSLPStemmer, único stemmer nativo para o português no NLTK

### Passo 3 — Executar a pipeline

```bash
python main.py
```

O script executa automaticamente todas as etapas:
coleta → pré-processamento → vetorização → K-Means (×2) → LDA → benchmark

**Opções disponíveis:**

```bash
python main.py --sem-coleta        # Usa corpus existente (sem fazer scraping)
python main.py --forcar-coleta     # Recoleta dados mesmo que corpus já exista
python main.py --n-clusters 5      # Define número de clusters/tópicos (padrão: 4)
```

> **Nota:** A coleta faz scraping do AP News e traduz os textos via Google Translate.
> Isso pode levar **5 a 15 minutos** dependendo da conexão.
> Se o arquivo `corpus_final_filtrado.txt` já existir, a coleta é ignorada automaticamente.

### Passo 4 — Abrir o dashboard interativo

```bash
streamlit run dashboard.py
```

Acesse em: **http://localhost:8501**

**Para o dashboard Flask original:**

```bash
python app.py
```

Acesse em: **http://127.0.0.1:5000**

---

## Arquitetura do projeto

```
projeto/
│
├── main.py                      # Orquestrador da pipeline completa
│
├── motor_preprocessamento.py    # Coleta: scraping AP News + tradução
├── filtro.py                    # Filtra corpus por palavras-tema
│
├── pipeline_nlp.py              # Pré-processamento formal (NLTK)
│                                #   tokenização → stopwords → stemming
│
├── representacao.py             # Vetorização
│                                #   TF-IDF (sklearn) + Word2Vec (gensim)
│
├── clustering_noticias.py       # K-Means original (Modelo A)
├── modelagem_lda.py             # LDA — modelagem de tópicos (Modelo C)
│
├── benchmark.py                 # Benchmark: compara A, B e C
│
├── dashboard.py                 # Dashboard Streamlit (4 abas)
├── app.py                       # Dashboard Flask (projeto original)
│
├── requirements.txt             # Dependências Python
└── README.md                    # Este arquivo
```

### Arquivos gerados pela pipeline

```
resultados_clusters.csv          # K-Means com TF-IDF (Modelo A)
resultados_clusters_w2v.csv      # K-Means com Word2Vec (Modelo B)
resultados_lda.csv               # LDA — tópico dominante por documento
resultados_benchmark.json        # Todas as métricas (para o dashboard)
analise_benchmark.txt            # Interpretação automática em texto
modelo_word2vec.bin              # Modelo Word2Vec salvo (gensim)
corpus_preprocessado_stem.txt    # Corpus com stemming (para TF-IDF)
corpus_preprocessado_nostem.txt  # Corpus sem stemming (para W2V/LDA)
```

---

## Pipeline de pré-processamento

```
Texto bruto (em inglês)
        │
        ▼  GoogleTranslator (deep-translator)
Texto em português
        │
        ▼  Normalização inicial
           - lowercase
           - remoção de URLs, números, padrões AP News
        │
        ▼  word_tokenize (NLTK, language='portuguese')
Tokens
        │
        ▼  Remoção de stopwords
           - 207 palavras NLTK (PT) + 37 customizadas = 233 total
        │
        ▼  Remoção de pontuação e tokens curtos (< 3 chars)
        │
        ▼  Remoção de acentos (unicodedata NFKD → ASCII)
        │
        ┌─────────────────────┬─────────────────────┐
        ▼                     ▼                     │
  RSLPStemmer            Forma original             │
  (para TF-IDF)         (para W2V e LDA)            │
        │                     │                     │
        ▼                     ▼                     │
  corpus_stem          corpus_nostem                │
```

---

## Comparação conceitual dos modelos

### TF-IDF (Modelo A)
Representa cada documento como vetor **esparso** de pesos.

$$w(d,t) = TF(d,t) \times \log\frac{N}{df(t)}$$

- Valoriza termos raros e específicos de cada documento
- Não captura relação semântica: `"guerra"` e `"conflito"` são independentes
- Determinístico, rápido, interpretável

### Word2Vec (Modelo B)
Aprende vetores **densos** de 100 dimensões por contexto de janela.

- Palavras em contextos similares ficam próximas no espaço vetorial
- Documentos = média dos vetores de suas palavras
- Captura sinonímia: `"guerra"` e `"conflito"` ficam próximos

### LDA — Latent Dirichlet Allocation (Modelo C)
Modelo probabilístico **generativo**: cada documento é uma **mistura** de tópicos.

- Atribuição *soft*: probabilidade em todos os tópicos, não só no dominante
- Métrica extra: Coherence Score c_v (co-ocorrência semântica das top-10 palavras)
- Ideal para corpus onde documentos tratam de múltiplos assuntos

---

## Métricas do benchmark

| Métrica | Descrição | Melhor valor |
|---------|-----------|-------------|
| **Silhouette Score** | Separação entre clusters | Próximo de +1 |
| **Davies-Bouldin Index** | Compactação e separação | Próximo de 0 |
| **Coherence c_v** | Coerência semântica (só LDA) | Próximo de 1 |
| **Tempo total** | Eficiência computacional | Menor = melhor |

---

## Tecnologias utilizadas

| Categoria | Biblioteca | Uso |
|-----------|-----------|-----|
| Coleta | `requests`, `beautifulsoup4` | Scraping AP News |
| Tradução | `deep-translator` | EN → PT (Google Translate) |
| NLP | `nltk` | Tokenização, stopwords, stemming (RSLP) |
| Embeddings | `gensim` | Word2Vec, LDA, CoherenceModel |
| ML | `scikit-learn` | TF-IDF, K-Means, Silhouette, Davies-Bouldin |
| Dados | `pandas`, `numpy` | Manipulação e persistência |
| Dashboard | `streamlit`, `plotly` | Visualização interativa |
| Nuvem de palavras | `wordcloud`, `matplotlib` | WordCloud por cluster |
| API web | `flask` | Dashboard original |

---

## Disciplina

**Mineração de Textos** — Ciência de Dados  
Prof. Marcelo Carboni Gomes
