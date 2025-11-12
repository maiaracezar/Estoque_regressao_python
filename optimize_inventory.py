import argparse
import os
import pandas as pd
import numpy as np
from joblib import load
from utils import make_features, z_from_service_level, eoq

def main(args):
    df = pd.read_csv(args.data)
    df = make_features(df)

    # parâmetros
    K = float(args.ordering_cost)     # custo por pedido
    holding_rate = float(args.holding_rate)  # taxa anual (ex.: 0.25)
    L = int(args.lead_time_days)      # lead time em dias
    sl = float(args.service_level)    # nível de serviço (0-1)
    z = z_from_service_level(sl)

    # aproximamos custo de posse/anual por unidade = holding_rate * preço_médio SKU
    price_mean_per_sku = df.groupby("sku")["price"].mean()

    # previsão diária usando todos os registros + resíduo como proxy sigma_d
    recs = []
    for sku, g in df.groupby("sku"):
        model_path = os.path.join(args.models_dir, f"{sku}_ridge.joblib")
        if not os.path.exists(model_path):
            print(f"Modelo não encontrado para {sku}. Pulei.")
            continue
        pipe = load(model_path)
        X = g[["price","promo","dow","is_weekend","month_sin","month_cos"]]
        y = g["sales"]
        y_hat = pipe.predict(X)

        # demanda diária média prevista (d)
        d = float(np.mean(y_hat))
        # desvio padrão diário baseado nos resíduos
        sigma_d = float(np.std(y - y_hat, ddof=1)) if len(y) > 2 else 0.0

        D_annual = d * 365.0
        h = holding_rate * price_mean_per_sku.loc[sku]

        Q_star = eoq(D_annual, K, h)
        mu_L = d * L
        sigma_L = sigma_d * np.sqrt(L)
        safety_stock = max(0.0, z * sigma_L)
        rop = mu_L + safety_stock

        recs.append({
            "sku": sku,
            "daily_forecast": round(d, 3),
            "annual_demand_forecast": round(D_annual, 1),
            "avg_price": round(price_mean_per_sku.loc[sku], 2),
            "ordering_cost_K": K,
            "holding_rate": holding_rate,
            "holding_cost_h": round(h, 4),
            "lead_time_days": L,
            "service_level": sl,
            "z_score": round(z, 3),
            "sigma_daily": round(sigma_d, 3),
            "eoq": round(Q_star, 2),
            "safety_stock": round(safety_stock, 2),
            "rop": round(rop, 2),
            "reorder_level": round(rop, 2)  # alias
        })

    out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.DataFrame(recs).to_csv(out_path, index=False)
    print("Plano de estoque salvo em", out_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--models_dir", default="models")
    parser.add_argument("--out", default="data/inventory_plan.csv")
    parser.add_argument("--ordering_cost", default=120, help="Custo por pedido (K)")
    parser.add_argument("--holding_rate", default=0.25, help="Taxa anual de posse")
    parser.add_argument("--lead_time_days", default=7, help="Lead time (dias)")
    parser.add_argument("--service_level", default=0.95, help="Nível de serviço (0-1)")
    args = parser.parse_args()
    main(args)
