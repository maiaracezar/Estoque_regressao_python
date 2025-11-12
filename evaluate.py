import argparse
import os
import pandas as pd
import numpy as np
from joblib import load
from utils import make_features, metrics

def main(args):
    df = pd.read_csv(args.data)
    df = make_features(df)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []

    for sku, g in df.groupby("sku"):
        model_path = os.path.join(args.models_dir, f"{sku}_ridge.joblib")
        if not os.path.exists(model_path):
            print(f"Modelo não encontrado para {sku}. Pulei.")
            continue
        pipe = load(model_path)
        X = g[["price","promo","dow","is_weekend","month_sin","month_cos"]]
        y = g["sales"]
        y_hat = pipe.predict(X)
        m = metrics(y, y_hat)
        rows.append({"sku": sku, **m, "n": len(g)})
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("Métricas salvas em", args.out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--models_dir", default="models")
    parser.add_argument("--out", default="data/eval_metrics.csv")
    args = parser.parse_args()
    main(args)
