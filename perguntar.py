"""
Demonstração interativa do RAG: digite uma pergunta, veja os trechos
recuperados e a resposta gerada pelo LLM.

Uso:
    python perguntar.py                       # BM25 + qwen2.5:3b
    python perguntar.py --modelo llama3.2:3b --k 3
    python perguntar.py --sem-llm             # só mostra a recuperação
"""
import argparse

from gerador import MODELO_PADRAO, responder_com_rag
from recuperadores import RecuperadorBM25, carregar_corpus, texto_do_documento

EXEMPLOS = [
    "Qual time da NFL representou o AFC no Super Bowl 50?",
    "Qual é o maior bioma de floresta tropical do mundo?",
    "Quando nasceu Nikola Tesla?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--modelo", default=MODELO_PADRAO)
    ap.add_argument("--sem-llm", action="store_true")
    args = ap.parse_args()

    corpus = carregar_corpus()
    rec = RecuperadorBM25([texto_do_documento(d) for d in corpus])
    print(f"Índice BM25 pronto ({len(corpus)} parágrafos). Exemplos de pergunta:")
    for e in EXEMPLOS:
        print("  -", e)

    while True:
        try:
            pergunta = input("\nPergunta (enter para sair): ").strip()
        except EOFError:
            break
        if not pergunta:
            break
        resultados = rec.buscar(pergunta, args.k)
        docs = [corpus[i] for i, _ in resultados]
        print("\nTrechos recuperados:")
        for n, ((_, score), d) in enumerate(zip(resultados, docs), 1):
            print(f"  [{n}] {d['titulo']} (score {score:.1f}): {d['texto'][:160]}...")
        if not args.sem_llm:
            try:
                print("\nResposta:", responder_com_rag(pergunta, docs, args.modelo))
            except OSError as e:
                print(f"\n[Erro ao chamar o Ollama: {e}. Ele está rodando? `ollama serve`]")


if __name__ == "__main__":
    main()
