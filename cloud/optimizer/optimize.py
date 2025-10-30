# cloud/optimizer/optimize.py
import numpy as np
import cvxpy as cp

def mean_variance(mu, Sigma, target_vol=None, max_weight=0.5, long_only=True, rf=0.0, mode="target_vol"):
    """
    mu: (n,) 预期收益
    Sigma: (n,n) 协方差
    target_vol: 目标波动（mode="target_vol"时生效）
    mode: "target_vol" | "max_sharpe"
    """
    n = len(mu)
    w = cp.Variable(n)
    risk = cp.quad_form(w, Sigma)
    ret = mu @ w
    cons = [cp.sum(w) == 1]
    if long_only: cons += [w >= 0]
    cons += [w <= max_weight]

    if mode == "target_vol" and target_vol is not None:
        cons += [cp.sqrt(risk) <= target_vol]
        prob = cp.Problem(cp.Maximize(ret), cons)
        prob.solve(solver=cp.OSQP)
        return np.array(w.value).round(6), float(ret.value), float(np.sqrt(risk.value))

    # 最大夏普（简单网格搜目标波动）
    grid = np.linspace(0.05, 0.30, 26)  # 5%~30% 波动，按需调整
    best = (None, -1e9, None)
    for tv in grid:
        cons_tv = cons + [cp.sqrt(risk) <= tv]
        prob = cp.Problem(cp.Maximize(ret - rf*cp.sum(w)), cons_tv)
        try:
            prob.solve(solver=cp.OSQP)
            if w.value is None: 
                continue
            vol = float(np.sqrt(risk.value))
            sharpe = float((ret.value - rf) / max(vol, 1e-9))
            if sharpe > best[1]:
                best = (np.array(w.value).round(6), sharpe, vol)
        except Exception:
            continue
    w_star, sharpe, vol = best
    return w_star, float(sharpe), float(vol)
