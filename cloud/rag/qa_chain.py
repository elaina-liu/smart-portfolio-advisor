# cloud/rag/qa_chain.py
import json, random
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict

# —— 行业/β 静态映射（MVP 占位；后续可用回归估计/持仓穿透）——
TICKER_FACTORS = {
    "VOO": {"beta": 1.00, "sectors": {"Tech":0.30,"Health":0.13,"Financials":0.12}},
    "VEA": {"beta": 0.95, "sectors": {"Industrials":0.18,"Financials":0.16,"Consumer":0.14}},
    "VWO": {"beta": 1.10, "sectors": {"Financials":0.18,"Materials":0.14,"Tech":0.13}},
    "VB":  {"beta": 1.20, "sectors": {"Industrials":0.20,"Tech":0.16,"Health":0.10}},
    "AGG": {"beta": 0.05, "sectors": {"Bonds":1.00}},
    "BNDX":{"beta": 0.03, "sectors": {"Bonds":1.00}},
    "IEF": {"beta": 0.00, "sectors": {"Bonds":1.00}},
    "VNQ": {"beta": 0.60, "sectors": {"REIT":1.00}},
    "GLD": {"beta": 0.00, "sectors": {"Gold":1.00}},
    "BIL": {"beta": 0.00, "sectors": {"Cash":1.00}},
}

# 假“库”：从 jsonl 里采样几条作为引用（真实场景换成 VS 的相似度搜索结果）
def sample_citations(n=2):
    # 如果有 data/vector_index.jsonl 就抽两条；没有就返回固定样例
    path = "data/vector_index.jsonl"
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        for r in random.sample(rows, k=min(n, len(rows))):
            out.append({"doc_id": r.get("doc_id","doc"), "page": r.get("page",1), "snippet": r.get("text","")[:160]})
    except Exception:
        out = [
            {"doc_id":"AGG_prospectus","page":3,"snippet":"Bonds reduce overall portfolio volatility via low correlation with equities..."},
            {"doc_id":"VOO_prospectus","page":5,"snippet":"The fund seeks to track the S&P 500 Index, providing broad US large-cap exposure."}
        ]
    return out

class Weight(BaseModel):
    ticker: str
    weight: float

class ExplainReq(BaseModel):
    portfolio: List[Weight]
    questions: List[str]

app = FastAPI()

@app.post("/qa")
def qa(req: ExplainReq) -> Dict:
    # 1) 计算组合 β 与行业敞口
    beta = 0.0
    sectors: Dict[str, float] = {}
    for w in req.portfolio:
        facts = TICKER_FACTORS.get(w.ticker, {"beta": 0.8, "sectors": {"Other":1.0}})
        beta += w.weight * facts["beta"]
        for sec, pct in facts["sectors"].items():
            sectors[sec] = sectors.get(sec, 0.0) + w.weight * pct
    # 2) 文案与引用
    answers = []
    cites = sample_citations(n=2)
    for q in req.questions:
        text = (
            f"本组合估计 β ≈ {beta:.2f}，主要行业敞口："
            + ", ".join([f"{k} {v*100:.1f}%" for k,v in sorted(sectors.items(), key=lambda kv: -kv[1])[:4]])
            + "。债券/现金与黄金配置有助于降低波动与回撤，提升防守性。"
        )
        answers.append({"q": q, "text": text, "citations": cites})
    return {"answers": answers}

if __name__ == "__main__":
    # 本地启动： uvicorn cloud.rag.qa_chain:app --port 7002 --reload
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7002)
