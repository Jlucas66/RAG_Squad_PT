"""Métricas de avaliação da recuperação e da geração."""
import re
import string
import unicodedata
from collections import Counter


# ------------------------------------------------------------- recuperação
def avaliar_ranking(ranking_ids, id_ouro, ks=(1, 3, 5, 10)):
    """ranking_ids: ids dos documentos recuperados, em ordem.
    Retorna acerto@k para cada k e o reciprocal rank (para o MRR)."""
    res = {f"Recall@{k}": float(id_ouro in ranking_ids[:k]) for k in ks}
    rr = 0.0
    for pos, d in enumerate(ranking_ids, 1):
        if d == id_ouro:
            rr = 1.0 / pos
            break
    res["MRR"] = rr
    return res


# ---------------------------------------------------------------- geração
_ARTIGOS = {"o", "a", "os", "as", "um", "uma", "uns", "umas", "the"}


def normalizar(s):
    """Normalização no estilo SQuAD, adaptada ao português."""
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = "".join(c for c in s if c not in set(string.punctuation) | {"«", "»", "“", "”"})
    return " ".join(t for t in s.split() if t not in _ARTIGOS)


def exact_match(pred, ouro):
    return float(normalizar(pred) == normalizar(ouro))


def f1(pred, ouro):
    p, g = normalizar(pred).split(), normalizar(ouro).split()
    comum = Counter(p) & Counter(g)
    n = sum(comum.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


def contem(pred, ouro):
    """1 se a resposta correta aparece dentro da resposta gerada."""
    g = normalizar(ouro)
    return float(bool(g) and g in normalizar(pred))


def melhor(fn, pred, respostas):
    """SQuAD tem várias respostas válidas: usa a de maior pontuação."""
    return max(fn(pred, r) for r in respostas)
