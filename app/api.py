# fastapi server exposing the rag pipeline

from fastapi import FastAPI
from pydantic import BaseModel

from app.rag import RagPipeline


app = FastAPI(title="RAG QA API")

# load the pipeline once at startup
rag = RagPipeline()


class Question(BaseModel):
    question: str


class Answer(BaseModel):
    answer: str
    sources: list[str]


@app.get("/")
def root():
    # simple health check
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(payload: Question):
    # send the question to the rag pipeline
    result = rag.ask(payload.question)
    return Answer(**result)
