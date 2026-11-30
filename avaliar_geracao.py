"""
Etapa 4b - Avaliação da geração (RAG completo) com Ollama.

Compara, numa amostra de perguntas, três configurações do mesmo LLM:
  1. Sem contexto      -> o LLM responde só com o que "sabe"
  2. RAG (BM25 top-k)  -> o LLM recebe os k parágrafos recuperados pelo BM25
  3. Oráculo           -> o LLM recebe o parágrafo correto (limite superior)

Métricas (estilo SQuAD): Exact Match, F1 de tokens e "Contém"
(a resposta correta aparece dentro do texto gerado).

Uso:
    ollama pull qwen2.5:3b
    python avaliar_geracao.py --n 100 --modelo qwen2.5:3b --k 3
"""
import argparse
import csv
import os
import random
import time

from gerador import MODELO_PADRAO, responder_com_rag, responder_sem_contexto
from metricas import contem, exact_match, f1, melhor
from recuperadores import (RecuperadorBM25, carregar_corpus, carregar_perguntas,
                           texto_do_documento)

PASTA_RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="nº de perguntas da amostra")
    ap.add_argument("--k", type=int, default=3, help="nº de parágrafos enviados ao LLM")
    ap.add_argument("--modelo", default=MODELO_PADRAO)
    args = ap.parse_args()

    corpus, perguntas = carregar_corpus(), carregar_perguntas()
    pos = {d["id"]: i for i, d in enumerate(corpus)}
    random.Random(7).shuffle(perguntas)
    amostra = perguntas[: args.n]
    bm25 = RecuperadorBM25([texto_do_documento(d) for d in corpus])

    modos = ["Sem contexto", f"RAG (BM25 top-{args.k})", "Oráculo (parágrafo correto)"]
    soma = {m: {"EM": 0.0, "F1": 0.0, "Contém": 0.0, "seg": 0.0} for m in modos}
    exemplos = []
    t_ini = time.time()

    for n, p in enumerate(amostra, 1):
        docs_rag = [corpus[i] for i, _ in bm25.buscar(p["pergunta"], args.k)]
        entradas = {
            modos[0]: lambda: responder_sem_contexto(p["pergunta"], args.modelo),
            modos[1]: lambda: responder_com_rag(p["pergunta"], docs_rag, args.modelo),
            modos[2]: lambda: responder_com_rag(p["pergunta"], [corpus[pos[p["doc_id"]]]], args.modelo),
        }
        linha = {"pergunta": p["pergunta"], "resposta_correta": " | ".join(p["respostas"]),
                 "doc_ouro_recuperado": p["doc_id"] in [d["id"] for d in docs_rag]}
        for m, fn in entradas.items():
            t0 = time.time()
            pred = fn()
            soma[m]["seg"] += time.time() - t0
            soma[m]["EM"] += melhor(exact_match, pred, p["respostas"])
            soma[m]["F1"] += melhor(f1, pred, p["respostas"])
            soma[m]["Contém"] += melhor(contem, pred, p["respostas"])
            linha[m] = pred
        exemplos.append(linha)
        if n % 10 == 0 or n == len(amostra):
            parcial = "  ".join(f"{m.split(' (')[0]}: F1={s['F1']/n:.2f}" for m, s in soma.items())
            print(f"[{n}/{len(amostra)}] {parcial}  ({time.time()-t_ini:.0f}s)", flush=True)

    print(f"\nModelo: {args.modelo} | {len(amostra)} perguntas\n")
    resultados = []
    for m, s in soma.items():
        r = {"Configuração": m, "EM": s["EM"] / len(amostra), "F1": s["F1"] / len(amostra),
             "Contém": s["Contém"] / len(amostra), "seg/pergunta": s["seg"] / len(amostra)}
        resultados.append(r)
        print(f"{m:32s} EM={r['EM']:.3f}  F1={r['F1']:.3f}  Contém={r['Contém']:.3f}  "
              f"({r['seg/pergunta']:.1f}s/pergunta)")

    os.makedirs(PASTA_RES, exist_ok=True)
    with open(os.path.join(PASTA_RES, "geracao.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(resultados[0].keys()))
        w.writeheader()
        w.writerows(resultados)
    with open(os.path.join(PASTA_RES, "exemplos_geracao.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(exemplos[0].keys()))
        w.writeheader()
        w.writerows(exemplos)
    print(f"\nResultados em {PASTA_RES}/geracao.csv e exemplos_geracao.csv")


if __name__ == "__main__":
    main()
