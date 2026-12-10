
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI(title="JARVIS AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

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
    key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL")

    if not key or not model:
        raise HTTPException(status_code=500, detail="Configuração da IA incompleta.")

    try:
        client = OpenAI(api_key=key)
        result = client.responses.create(
            model=model,
            instructions="Você é JARVIS, um assistente virtual. Responda em português do Brasil.",
            input=body.message
        )
        return {"response": result.output_text}
    except Exception:
        raise HTTPException(status_code=502, detail="Erro ao consultar a inteligência artificial.")
