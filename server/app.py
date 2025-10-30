# server/app.py
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import os, requests

OPTIMIZER_URL = os.getenv("OPTIMIZER_URL", "http://localhost:7001")  # 先指向本机假服务
RAG_URL = os.getenv("RAG_URL", "http://localhost:7002")
FRONTEND_ORIGINS = os.getenv("FRONTEND_ORIGINS", "http://localhost:4200").split(",")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in FRONTEND_ORIGINS],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class OptimizeReq(BaseModel):
    survey: dict
    prefs: dict | None = None
    mode: str | None = "target_vol"  # or "max_sharpe"

@app.post("/api/optimize")
def optimize(req: OptimizeReq):
    return requests.post(f"{OPTIMIZER_URL}/optimize", json=req.dict(), timeout=30).json()

class ExplainReq(BaseModel):
    portfolio: list
    questions: list[str]

@app.post("/api/explain")
def explain(req: ExplainReq):
    return requests.post(f"{RAG_URL}/qa", json=req.dict(), timeout=45).json()
