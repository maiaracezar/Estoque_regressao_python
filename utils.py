import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from joblib import dump, load
from math import sqrt
from scipy.stats import norm

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria features de data e de negócio para regressão."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = df["dow"].isin([5,6]).astype(int)
    # sazonalidade simples seno/cosseno
    df["month_sin"] = np.sin(2*np.pi*df["month"]/12)
    df["month_cos"] = np.cos(2*np.pi*df["month"]/12)
    return df

def get_model_pipeline():
    """Pipeline com encoder para categóricas e regressão Ridge."""
    numeric = ["price", "promo", "dow", "is_weekend", "month_sin", "month_cos"]
    categorical = []  # sku é tratado fora (modelo por SKU)
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    model = Ridge(alpha=1.0, random_state=42)
    pipe = Pipeline(steps=[("pre", pre), ("model", model)])
    return pipe

def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}

def z_from_service_level(p: float) -> float:
    """Converte nível de serviço para z-score (aprox Normal)."""
    p = min(max(p, 1e-6), 1-1e-6)
    return norm.ppf(p)

def eoq(D_annual: float, K: float, h: float) -> float:
    """Quantidade econômica de pedido (EOQ)."""
    if D_annual <= 0 or K <= 0 or h <= 0:
        return 0.0
    return sqrt((2 * D_annual * K) / h)
