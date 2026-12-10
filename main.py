import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI(title="JARVIS AI Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str

@app.get("/")
def home():
    return {"status": "online", "service": "JARVIS AI"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY não configurada."
        )

    if not body.message.strip():
        raise HTTPException(
            status_code=400,
            detail="A mensagem está vazia."
        )

    try:
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

        result = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Você é JARVIS, um assistente virtual inteligente. "
                        "Responda em português do Brasil, de forma educada "
                        "e objetiva."
                    )
                },
                {
                    "role": "user",
                    "content": body.message.strip()
                }
            ]
        )

        answer = (
            result.choices[0].message.content or ""
        ).strip()

        if not answer:
            answer = "Não consegui responder agora. Tente novamente."

        return ChatResponse(response=answer)

    except Exception as exc:
        print(f"Erro Groq: {type(exc).__name__}: {exc}")
        raise HTTPException(
            status_code=502,
            detail="Erro ao obter resposta do Groq. Verifique a chave, o modelo e os limites da conta."
    )
