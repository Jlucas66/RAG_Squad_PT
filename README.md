# RAG em português sobre o SQuAD-pt

Projeto da disciplina de Mineração de Texto. Um sistema de **Retrieval-Augmented Generation (RAG)**
que responde perguntas sobre 2.067 parágrafos da Wikipedia em português, comparando
diferentes métodos de recuperação e medindo o ganho de dar contexto a um LLM local (Ollama).

## Base de dados
**SQuAD v1.1-pt**, conjunto de desenvolvimento (tradução automática do SQuAD para o português,
<https://github.com/nunorc/squad-v1.1-pt>).

| | |
|---|---|
| Artigos da Wikipedia | 48 |
| Parágrafos (documentos do corpus) | 2.067 (média de 130 palavras) |
| Perguntas com resposta anotada | 10.570 |

Cada pergunta vem com o parágrafo que contém a resposta, o que permite avaliar a recuperação automaticamente.

## Pipeline
```
pergunta ──► pré-processamento ──► recuperador (top-k parágrafos) ──► prompt ──► LLM (Ollama) ──► resposta
```
- **Pré-processamento:** minúsculas, remoção de acentos, tokenização, remoção de stopwords.
- **Recuperadores** (`recuperadores.py`): TF-IDF + cosseno, BM25, denso (embeddings) e híbrido (Reciprocal Rank Fusion).
- **Geração** (`gerador.py`): prompt que obriga o LLM a responder só com base nos trechos, e a dizer "não sei" caso contrário.

## Como rodar
```bash
pip install -r requirements.txt
python -m spacy download pt_core_news_lg     # vetores de palavras (recuperador denso)

python preparar_dados.py                     # baixa e prepara a base
python avaliar_recuperacao.py                # compara os recuperadores (~2 min)
python avaliar_recuperacao.py --st           # opcional: inclui sentence-transformers

# Geração (precisa do Ollama instalado e rodando)
ollama pull qwen2.5:3b
python avaliar_geracao.py --n 100            # sem contexto vs RAG vs oráculo
python perguntar.py                          # demo interativa
```

## Arquivos
| Arquivo | Função |
|---|---|
| `preparar_dados.py` | Download e conversão do SQuAD-pt em `corpus.jsonl` e `perguntas.jsonl` |
| `recuperadores.py` | Pré-processamento e os quatro recuperadores |
| `gerador.py` | Prompts e chamada ao Ollama |
| `metricas.py` | Recall@k, MRR, Exact Match, F1 e Contém |
| `avaliar_recuperacao.py` | Experimento de recuperação + ablação do BM25 |
| `avaliar_geracao.py` | Experimento de geração com o LLM |
| `perguntar.py` | Demo interativa |
| `resultados/` | CSVs com os resultados |

## Resultados da recuperação (10.570 perguntas)
| Recuperador | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| TF-IDF | 0,657 | 0,855 | 0,902 | 0,743 |
| **BM25** | **0,695** | **0,871** | **0,908** | **0,772** |
| Denso (média de vetores spaCy) | 0,224 | 0,444 | 0,542 | 0,318 |
| Híbrido BM25 + Denso (RRF) | 0,415 | 0,682 | 0,786 | 0,528 |

## Limitações
- A tradução é automática: algumas perguntas ficam truncadas ("Quando foi Nikola Tesla nasceu?") e algumas respostas não aparecem literalmente no parágrafo.
- No SQuAD as perguntas foram escritas olhando o parágrafo, então compartilham muitas palavras com ele, o que favorece métodos lexicais como o BM25.
