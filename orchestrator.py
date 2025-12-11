from agents.alpha_generator import generate_alphas
from backtest.engine import AlphaBacktester

AUC_THRESHOLD = 0.55
IC_THRESHOLD = 0.02

def auto_research(llm_client, data, fields, operators_docs):
    bt = AlphaBacktester(data)

    # Generate candidate alphas
    alphas = generate_alphas(
        llm_client,
        fields,
        operators_docs,
        constraints={"max_window": 60}
    )

    results = []
    for alpha in alphas:
        res = bt.evaluate_alpha(alpha)
        results.append({
            "name": alpha.name,
            "expr": alpha.expr,
            "metrics": res.metrics
        })

    # Filter good ones
    good = [
        r for r in results
        if r["metrics"]["auc"] >= AUC_THRESHOLD
        and r["metrics"]["ic"] >= IC_THRESHOLD
    ]

    return results, good
