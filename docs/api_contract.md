POST /api/optimize
req: { survey: RiskSurvey, prefs?: { exclude?: string[], target_vol?: number, max_weight?: number }, mode?: "target_vol"|"max_sharpe" }
res: { weights:[{ticker,weight}], exp_return:number, exp_vol:number, meta:{constraints_applied:string[]} }

POST /api/explain
req: { portfolio:[{ticker,weight}], questions:string[] }
res: { answers:[{q,text,citations:[{doc_id,page,snippet}]}] }
