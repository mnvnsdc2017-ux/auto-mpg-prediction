"""
Entrena un Random Forest sobre mpg.csv (UCI Auto MPG) y exporta los arboles a
model.json para que el prototipo web (index.html) haga las predicciones en el navegador.

Uso:  python train_model.py
Requiere: pandas, scikit-learn  (pip install pandas scikit-learn)
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

# 1) Cargar datos. 'name' es solo identificador y 'mpg' es el objetivo.
df = pd.read_csv("mpg.csv")
y = df["mpg"]

# 2) Variables: las numericas tal cual y 'origin' convertida a 0/1 (one-hot),
#    igual que "Continuize" en Orange.
X = pd.get_dummies(df.drop(columns=["mpg", "name"]), columns=["origin"], dtype=float)
FEATURES = list(X.columns)

# 3) Los 6 vacios de 'horsepower' se rellenan con el promedio (widget Impute de Orange).
hp_mean = float(df["horsepower"].mean())
X["horsepower"] = X["horsepower"].fillna(hp_mean)

# 4) Evaluacion con validacion cruzada de 10 folds (igual que Test and Score).
cv = KFold(n_splits=10, shuffle=True, random_state=0)
rf = RandomForestRegressor(n_estimators=200, min_samples_split=5, random_state=0)
lr = LinearRegression()
r2_rf = cross_val_score(rf, X, y, cv=cv, scoring="r2")
r2_lr = cross_val_score(lr, X, y, cv=cv, scoring="r2")
rmse_rf = -cross_val_score(rf, X, y, cv=cv, scoring="neg_root_mean_squared_error")
mae_rf = -cross_val_score(rf, X, y, cv=cv, scoring="neg_mean_absolute_error")
print(f"Random Forest  R2={r2_rf.mean():.3f}  RMSE={rmse_rf.mean():.2f}  MAE={mae_rf.mean():.2f}")
print(f"Reg. lineal    R2={r2_lr.mean():.3f}")

# 5) Entrenar con todos los datos y exportar cada arbol de forma compacta.
rf.fit(X, y)
trees = []
for est in rf.estimators_:
    t = est.tree_
    trees.append({
        "l": t.children_left.tolist(),          # hijo izquierdo (-1 = hoja)
        "r": t.children_right.tolist(),         # hijo derecho
        "f": t.feature.tolist(),                # variable usada para dividir
        "t": [round(float(v), 4) for v in t.threshold],   # umbral
        "v": [round(float(v), 3) for v in t.value[:, 0, 0]],  # prediccion del nodo
    })

model = {
    "features": FEATURES,
    "hp_mean": round(hp_mean, 2),
    "ranges": {c: [float(X[c].min()), float(X[c].max())] for c in X.columns if not c.startswith("origin_")},
    "metrics": {"r2_rf": round(float(r2_rf.mean()), 3), "rmse_rf": round(float(rmse_rf.mean()), 2),
                "mae_rf": round(float(mae_rf.mean()), 2), "r2_lr": round(float(r2_lr.mean()), 3),
                "n": int(len(df)), "mpg_mean": round(float(y.mean()), 2)},
    "importance": {f: round(float(i), 4) for f, i in zip(FEATURES, rf.feature_importances_)},
    "trees": trees,
}
with open("model.json", "w") as f:
    json.dump(model, f, separators=(",", ":"))

# 6) Archivo de prueba para comprobar que el navegador da lo mismo que scikit-learn.
sample = X.sample(25, random_state=1)
check = [{"x": row.tolist(), "pred": float(p)} for (_, row), p in zip(sample.iterrows(), rf.predict(sample))]
with open("check.json", "w") as f:
    json.dump(check, f)
print("Listo: model.json generado con", len(trees), "arboles")
