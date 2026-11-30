"""
Etapa 2 - Recuperação (o "R" do RAG).

Quatro recuperadores, todos com a mesma interface:
    buscar(pergunta, k) -> lista de (indice_do_documento, score)

  - TFIDF   : vetores TF-IDF + similaridade do cosseno (scikit-learn)
  - BM25    : ranqueamento probabilístico Okapi BM25 (rank_bm25)
  - Denso   : embeddings + cosseno. Dois backends:
                * "spacy"  -> média dos vetores de palavras do pt_core_news_lg
                * "st"     -> sentence-transformers multilíngue (precisa de internet
                              para baixar o modelo do Hugging Face na 1a execução)
  - Hibrido : funde os rankings de BM25 e Denso com Reciprocal Rank Fusion (RRF)
"""
import json
import os
import re
import unicodedata

import numpy as np

PASTA_DADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ---------------------------------------------------------------- dados
def carregar_corpus():
    with open(os.path.join(PASTA_DADOS, "corpus.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def carregar_perguntas():
    with open(os.path.join(PASTA_DADOS, "perguntas.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def texto_do_documento(doc, usar_titulo=True):
    """O título do artigo é prefixado ao parágrafo: ajuda a recuperação
    quando a pergunta cita o assunto mas o parágrafo não o repete."""
    return f"{doc['titulo']}. {doc['texto']}" if usar_titulo else doc["texto"]


# ---------------------------------------------------------- pré-processamento
try:
    from spacy.lang.pt.stop_words import STOP_WORDS as _SW
except ImportError:  # lista mínima caso o spaCy não esteja instalado
    _SW = set("a o as os de da do das dos e em no na nos nas um uma uns umas que para por com "
              "se ao aos à às é foi ser são como mais mas ou qual quais quem quando onde "
              "quanto quantos quantas seu sua seus suas ele ela eles elas isso este esta".split())


def _sem_acento(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


STOPWORDS = {_sem_acento(w.lower()) for w in _SW}
_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenizar(texto, remover_stopwords=True):
    """minúsculas -> remove acentos -> tokeniza -> remove stopwords"""
    tokens = _TOKEN.findall(_sem_acento(texto.lower()))
    if remover_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


# ---------------------------------------------------------------- recuperadores
class RecuperadorTFIDF:
    nome = "TF-IDF"

    def __init__(self, textos, remover_stopwords=True):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(
            tokenizer=lambda t: tokenizar(t, remover_stopwords),
            lowercase=False, token_pattern=None, sublinear_tf=True,
        )
        self.matriz = self.vec.fit_transform(textos)  # já normalizada (L2)

    def buscar(self, pergunta, k=5):
        q = self.vec.transform([pergunta])
        scores = (self.matriz @ q.T).toarray().ravel()
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


class RecuperadorBM25:
    nome = "BM25"

    def __init__(self, textos, remover_stopwords=True, k1=1.5, b=0.75):
        from rank_bm25 import BM25Okapi
        self.rm = remover_stopwords
        self.bm25 = BM25Okapi([tokenizar(t, remover_stopwords) for t in textos], k1=k1, b=b)

    def buscar(self, pergunta, k=5):
        scores = self.bm25.get_scores(tokenizar(pergunta, self.rm))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


class RecuperadorDenso:
    def __init__(self, textos, backend="spacy",
                 modelo_st="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.backend = backend
        if backend == "spacy":
            import spacy
            self.nome = "Denso (vetores spaCy)"
            self.nlp = spacy.load("pt_core_news_lg", disable=["parser", "ner", "tagger",
                                                              "morphologizer", "lemmatizer",
                                                              "attribute_ruler"])
        elif backend == "st":
            from sentence_transformers import SentenceTransformer
            self.nome = "Denso (sentence-transformers)"
            self.modelo = SentenceTransformer(modelo_st)
        else:
            raise ValueError("backend deve ser 'spacy' ou 'st'")
        self.matriz = self._embed(textos)

    def _embed(self, textos):
        if self.backend == "st":
            return self.modelo.encode(textos, batch_size=64, normalize_embeddings=True,
                                      show_progress_bar=True)
        vetores = []
        for doc in self.nlp.pipe(textos, batch_size=256):
            vs = [t.vector for t in doc
                  if t.has_vector and not t.is_stop and not t.is_punct]
            v = np.mean(vs, axis=0) if vs else np.zeros(self.nlp.vocab.vectors.shape[1])
            vetores.append(v / (np.linalg.norm(v) + 1e-9))
        return np.vstack(vetores).astype(np.float32)

    def buscar(self, pergunta, k=5):
        q = self._embed([pergunta])[0]
        scores = self.matriz @ q
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


class RecuperadorHibrido:
    """Reciprocal Rank Fusion: score(d) = soma 1/(c + posição de d em cada ranking)."""

    def __init__(self, recuperadores, c=60, profundidade=100):
        self.recs, self.c, self.prof = recuperadores, c, profundidade
        self.nome = "Híbrido (" + " + ".join(r.nome.split(" ")[0] for r in recuperadores) + ")"

    def buscar(self, pergunta, k=5):
        fusao = {}
        for r in self.recs:
            for pos, (i, _) in enumerate(r.buscar(pergunta, self.prof)):
                fusao[i] = fusao.get(i, 0.0) + 1.0 / (self.c + pos + 1)
        top = sorted(fusao.items(), key=lambda x: -x[1])[:k]
        return top
