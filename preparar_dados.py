"""
Etapa 1 - Preparação da base de dados.

Baixa o SQuAD v1.1 traduzido para português (conjunto de desenvolvimento)
e gera dois arquivos:
  - data/corpus.jsonl    -> um parágrafo por linha (os "documentos" do RAG)
  - data/perguntas.jsonl -> perguntas com as respostas e o id do parágrafo-ouro

Fonte: https://github.com/nunorc/squad-v1.1-pt (tradução automática do SQuAD).
"""
import json
import os
import urllib.request

URL = "https://raw.githubusercontent.com/nunorc/squad-v1.1-pt/master/dev-v1.1-pt.json"
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ARQ_BRUTO = os.path.join(PASTA, "dev-v1.1-pt.json")


def baixar():
    os.makedirs(PASTA, exist_ok=True)
    if not os.path.exists(ARQ_BRUTO):
        print(f"Baixando {URL} ...")
        urllib.request.urlretrieve(URL, ARQ_BRUTO)
    else:
        print("Arquivo bruto já existe, pulando download.")


def preparar():
    with open(ARQ_BRUTO, encoding="utf-8") as f:
        artigos = json.load(f)["data"]

    corpus, perguntas = [], []
    for artigo in artigos:
        titulo = artigo["title"].replace("_", " ")
        for i, par in enumerate(artigo["paragraphs"]):
            doc_id = f"{artigo['title']}#{i}"
            corpus.append({"id": doc_id, "titulo": titulo, "texto": par["context"].strip()})
            for qa in par["qas"]:
                respostas = sorted({a["text"].strip() for a in qa["answers"] if a["text"].strip()})
                if not respostas:
                    continue
                perguntas.append({
                    "id": qa["id"],
                    "pergunta": qa["question"].strip(),
                    "respostas": respostas,
                    "doc_id": doc_id,
                })

    with open(os.path.join(PASTA, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for d in corpus:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(os.path.join(PASTA, "perguntas.jsonl"), "w", encoding="utf-8") as f:
        for p in perguntas:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    n_palavras = [len(d["texto"].split()) for d in corpus]
    print(f"Artigos da Wikipedia: {len(artigos)}")
    print(f"Parágrafos (documentos do corpus): {len(corpus)}")
    print(f"Perguntas: {len(perguntas)}")
    print(f"Palavras por parágrafo: média {sum(n_palavras)/len(n_palavras):.0f}, "
          f"mín {min(n_palavras)}, máx {max(n_palavras)}")


if __name__ == "__main__":
    baixar()
    preparar()
