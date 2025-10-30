# cloud/optimizer/serve.py
import os, math
import pandas as pd
import numpy as np
import cvxpy as cp
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict

ETF_CSV = os.getenv("ETF_CSV", "data/etf_universe.csv")
RISK_FREE = float(os.getenv("RISK_FREE", "0.02"))  # 年化无风险利率（示例）
DEFAULT_MAX_WEIGHT = float(os.getenv("DEFAULT_MAX_WEIGHT", "0.5"))

# ---------- 优化内核 ----------
def mean_variance(mu, Sigma, target_vol=None, max_weight=0.5, long_only=True, rf=0.0, mode="target_vol"):
    n = len(mu)
    w = cp.Variable(n)
    risk = cp.quad_form(w, Sigma)
    ret = mu @ w
    cons = [cp.sum(w) == 1]
    if long_only:
        cons += [w >= 0]
    cons += [w <= max_weight]

    if mode == "target_vol" and target_vol is not None:
        cons += [cp.sqrt(risk) <= target_vol]
        prob = cp.Problem(cp.Maximize(ret), cons)
        prob.solve(solver=cp.OSQP)
        return np.array(w.value).flatten(), float(ret.value), float(np.sqrt(risk.value)), ["long_only", f"max_weight<={max_weight}", f"target_vol<={target_vol}"]

    # 最大夏普：简单网格 target_vol
    best = (None, -1e9, None)
    grid = np.linspace(0.05, 0.30, 26)  # 5%~30%
    for tv in grid:
        cons_tv = cons + [cp.sqrt(risk) <= tv]
        prob = cp.Problem(cp.Maximize(ret - rf * cp.sum(w)), cons_tv)
        try:
            prob.solve(solver=cp.OSQP)
            if w.value is None:
                continue
            vol = float(np.sqrt(risk.value))
            sharpe = float((ret.value - rf) / max(vol, 1e-9))
            if sharpe > best[1]:
                best = (np.array(w.value).flatten(), sharpe, vol)
        except Exception:
            continue
    if best[0] is None:
        raise ValueError("No feasible solution found for max_sharpe grid.")
    w_star, sharpe, vol = best
    return w_star, float(sharpe), float(vol), ["long_only", f"max_weight<={max_weight}", "mode=max_sharpe"]

# ---------- I/O 模型 ----------
class RiskSurvey(BaseModel):
    age: int
    horizon_years: int
    max_drawdown_ok: float  # 0.1=10%
    experience: str
    income_stability: str

class Prefs(BaseModel):
    exclude: Optional[List[str]] = None
    target_vol: Optional[float] = None
    max_weight: Optional[float] = None
    class_caps: Optional[Dict[str, float]] = None  # 资产类上限：{"Commodity":0.1}

class OptimizeReq(BaseModel):
    survey: Dict
    prefs: Optional[Prefs] = None
    mode: Optional[str] = "target_vol"  # or "max_sharpe"

app = FastAPI()

# 读ETF表（懒加载）
_df_cache = None
def load_universe():
    global _df_cache
    if _df_cache is None:
        _df_cache = pd.read_csv(ETF_CSV)
    return _df_cache.copy()

@app.post("/optimize")
def optimize(req: OptimizeReq):
    df = load_universe()
    # 排除资产
    excluded = set((req.prefs.exclude if req.prefs and req.prefs.exclude else []))
    if excluded:
        df = df[~df["ticker"].isin(excluded)]
    if df.empty:
        raise HTTPException(status_code=400, detail="Universe empty after exclusions.")

    mu = df["exp_return"].to_numpy(float)
    stdev = df["stdev"].to_numpy(float)
    Sigma = np.diag(stdev ** 2)  # MVP：对角协方差；后续可换滚动估计

    max_weight = (req.prefs.max_weight if req.prefs and req.prefs.max_weight is not None else DEFAULT_MAX_WEIGHT)
    mode = req.mode or "target_vol"
    target_vol = req.prefs.target_vol if (req.prefs and req.prefs.target_vol is not None) else None

    try:
        w, obj, vol, cons_list = mean_variance(mu, Sigma,
                                               target_vol=target_vol,
                                               max_weight=max_weight,
                                               long_only=True,
                                               rf=RISK_FREE,
                                               mode=mode)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Optimization failed: {e}")

    # 归一化/清理
    if w is None or np.any(np.isnan(w)):
        raise HTTPException(status_code=422, detail="Solver returned invalid weights.")
    # 防止数值误差
    w = np.maximum(w, 0)
    s = w.sum()
    if s <= 0:
        raise HTTPException(status_code=422, detail="All-zero weights.")
    w = w / s

    # 资产类上限（简单二次修正，可升级为约束直接入模型）
    caps = (req.prefs.class_caps if req.prefs and req.prefs.class_caps else None)
    if caps:
        alloc_by_class = (df[["asset_class"]]
                          .assign(weight=w)
                          .groupby("asset_class")["weight"].sum())
        touched = []
        for cls, cap in caps.items():
            if cls in alloc_by_class.index and alloc_by_class.loc[cls] > cap + 1e-6:
                # 简单比例缩放该类并把多余分配给现金/票据（若存在）；否则按权重比例摊回
                idx_cls = df.index[df["asset_class"] == cls].to_list()
                excess = alloc_by_class.loc[cls] - cap
                w[idx_cls] *= cap / (alloc_by_class.loc[cls] + 1e-9)
                # 回收的权重重新分配到非该类（按原权重）
                idx_other = [i for i in range(len(w)) if i not in idx_cls]
                denom = w[idx_other].sum()
                if denom > 0:
                    w[idx_other] += excess * (w[idx_other] / denom)
                touched.append(f"class_cap:{cls}<={cap}")
        if touched:
            cons_list += touched
        # 重新归一化
        w = w / w.sum()

    exp_ret = float(mu @ w)
    exp_vol = float(math.sqrt(w @ Sigma @ w))

    weights = [{"ticker": t, "weight": round(float(x), 6)} for t, x in zip(df["ticker"].tolist(), w.tolist())]
    return {
        "weights": weights,
        "exp_return": round(exp_ret, 6),
        "exp_vol": round(exp_vol, 6),
        "meta": {"constraints_applied": cons_list}
    }

if __name__ == "__main__":
    # 本地启动：  uvicorn cloud.optimizer.serve:app --port 7001 --reload
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7001)
