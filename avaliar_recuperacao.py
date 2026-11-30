"""
Etapa 4a - Avaliação da recuperação.

Para cada pergunta do SQuAD-pt sabemos qual parágrafo contém a resposta
(o "documento-ouro"). Medimos se cada recuperador traz esse parágrafo
entre os k primeiros (Recall@k) e em que posição (MRR).

Uso:
    python avaliar_recuperacao.py                 # todas as perguntas
    python avaliar_recuperacao.py --n 2000        # amostra (mais rápido)
    python avaliar_recuperacao.py --st            # inclui sentence-transformers (precisa de internet)
"""
import argparse
import csv
import os
import random
import time

import numpy as np

from metricas import avaliar_ranking
from recuperadores import (RecuperadorBM25, RecuperadorDenso, RecuperadorHibrido,
                           RecuperadorTFIDF, carregar_corpus, carregar_perguntas,
                           texto_do_documento)

PASTA_RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")


def avaliar(rec, perguntas, ids, nome=None, k_max=10):
    soma, tempos = {}, []
    for p in perguntas:
        t0 = time.perf_counter()
        ranking = rec.buscar(p["pergunta"], k_max)
        tempos.append(time.perf_counter() - t0)
        r = avaliar_ranking([ids[i] for i, _ in ranking], p["doc_id"])
        for m, v in r.items():
            soma[m] = soma.get(m, 0.0) + v
    res = {"Recuperador": nome or rec.nome}
    res.update({m: v / len(perguntas) for m, v in soma.items()})
    res["ms/consulta"] = 1000 * float(np.mean(tempos))
    linha = "  ".join(f"{m}={v:.3f}" if isinstance(v, float) else str(v) for m, v in res.items())
    print(linha, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="nº de perguntas (0 = todas)")
    ap.add_argument("--st", action="store_true", help="incluir sentence-transformers")
    ap.add_argument("--sem-spacy", action="store_true", help="não usar vetores do spaCy")
    args = ap.parse_args()

    corpus, perguntas = carregar_corpus(), carregar_perguntas()
    if args.n:
        random.Random(42).shuffle(perguntas)
        perguntas = perguntas[: args.n]
    ids = [d["id"] for d in corpus]
    textos = [texto_do_documento(d) for d in corpus]
    print(f"{len(corpus)} documentos | {len(perguntas)} perguntas\n")

    resultados = []

    # --- experimento principal: comparação de recuperadores
    print("== Comparação de recuperadores")
    tfidf = RecuperadorTFIDF(textos)
    bm25 = RecuperadorBM25(textos)
    resultados.append(avaliar(tfidf, perguntas, ids))
    resultados.append(avaliar(bm25, perguntas, ids))

    densos = []
    if not args.sem_spacy:
        densos.append(RecuperadorDenso(textos, backend="spacy"))
    if args.st:
        densos.append(RecuperadorDenso(textos, backend="st"))
    for d in densos:
        resultados.append(avaliar(d, perguntas, ids))
        resultados.append(avaliar(RecuperadorHibrido([bm25, d]), perguntas, ids,
                                  nome=f"Híbrido BM25 + {d.nome}"))

    # --- ablação: efeito do pré-processamento no BM25
    print("\n== Ablação do BM25")
    ablacao = [
        avaliar(RecuperadorBM25([texto_do_documento(d, usar_titulo=False) for d in corpus]),
                perguntas, ids, nome="BM25 sem título no documento"),
        avaliar(RecuperadorBM25(textos, remover_stopwords=False),
                perguntas, ids, nome="BM25 sem remover stopwords"),
    ]

    os.makedirs(PASTA_RES, exist_ok=True)
    for nome_arq, linhas in [("recuperacao.csv", resultados), ("ablacao_bm25.csv", ablacao)]:
        with open(os.path.join(PASTA_RES, nome_arq), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
            w.writeheader()
            w.writerows(linhas)
    print(f"\nResultados salvos em {PASTA_RES}/")


if __name__ == "__main__":
    main()
