# cloud/rag/index_builder.py
import os, glob, json
from pathlib import Path
from typing import List, Dict
from pydantic import BaseModel

# 你可替换为任意 embeddings（Azure/OpenAI/DBRX）；此处留接口位
class Embeddings:
    def embed(self, texts: List[str]) -> List[List[float]]:
        # TODO: 调用实际向量接口
        return [[0.0]*768 for _ in texts]

class DocChunk(BaseModel):
    doc_id: str
    page: int
    text: str
    vector: List[float]

def simple_chunk(text: str, chunk_size=1200, overlap=200) -> List[str]:
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i+chunk_size])
        i += chunk_size - overlap
    return out

def build_index(pdf_txt_dir: str, out_path: str):
    emb = Embeddings()
    rows: List[Dict] = []
    for fp in glob.glob(os.path.join(pdf_txt_dir, "*.txt")):
        doc_id = Path(fp).stem
        with open(fp, "r", encoding="utf-8") as f:
            raw = f.read()
        chunks = simple_chunk(raw)
        vecs = emb.embed(chunks)
        for i, (c, v) in enumerate(zip(chunks, vecs), start=1):
            rows.append(DocChunk(doc_id=doc_id, page=i, text=c, vector=v).model_dump())
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    # 假设先用pdf转txt（例如`pdftotext`），目录下是一堆 .txt
    build_index(pdf_txt_dir="data/pdfs_txt", out_path="data/vector_index.jsonl")
