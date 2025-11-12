import argparse
import os
import pandas as pd
from joblib import dump
from sklearn.model_selection import train_test_split
from utils import make_features, get_model_pipeline, metrics

def main(args):
    df = pd.read_csv(args.data)
    df = make_features(df)
    os.makedirs(args.models_dir, exist_ok=True)

    results = []
    for sku, g in df.groupby("sku"):
        X = g[["price","promo","dow","is_weekend","month_sin","month_cos"]]
        y = g["sales"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, shuffle=False)
        pipe = get_model_pipeline()
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        m = metrics(y_test, y_pred)
        results.append({"sku": sku, **m})
        dump(pipe, os.path.join(args.models_dir, f"{sku}_ridge.joblib"))

    pd.DataFrame(results).to_csv(os.path.join(args.models_dir, "train_metrics.csv"), index=False)
    print("Modelos treinados por SKU em", args.models_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Caminho do CSV de vendas")
    parser.add_argument("--models_dir", default="models", help="Diretório para salvar modelos")
    args = parser.parse_args()
    main(args)
