"""
Etapa 3 - Geração (o "G" do RAG) com um LLM local via Ollama.

Pré-requisitos:
    1. Instalar o Ollama: https://ollama.com
    2. Baixar um modelo:  ollama pull qwen2.5:3b
    3. O Ollama fica servindo em http://localhost:11434
"""
import json
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/generate"
MODELO_PADRAO = "qwen2.5:3b"

PROMPT_RAG = """Você é um assistente que responde perguntas usando SOMENTE os trechos abaixo.
Responda de forma curta, apenas com o trecho da resposta (poucas palavras), sem frase completa.
Se a resposta não estiver nos trechos, responda exatamente: não sei

Trechos:
{contexto}

Pergunta: {pergunta}
Resposta:"""

PROMPT_SEM_CONTEXTO = """Responda à pergunta de forma curta, apenas com a resposta (poucas palavras), sem frase completa.

Pergunta: {pergunta}
Resposta:"""


def montar_contexto(docs):
    return "\n\n".join(f"[{n}] ({d['titulo']}) {d['texto']}" for n, d in enumerate(docs, 1))


def gerar(prompt, modelo=MODELO_PADRAO, timeout=120):
    corpo = json.dumps({
        "model": modelo,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 48},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=corpo, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resposta = json.loads(r.read())["response"]
    return resposta.strip().split("\n")[0].strip()


def responder_com_rag(pergunta, docs, modelo=MODELO_PADRAO):
    prompt = PROMPT_RAG.format(contexto=montar_contexto(docs), pergunta=pergunta)
    return gerar(prompt, modelo)


def responder_sem_contexto(pergunta, modelo=MODELO_PADRAO):
    return gerar(PROMPT_SEM_CONTEXTO.format(pergunta=pergunta), modelo)
