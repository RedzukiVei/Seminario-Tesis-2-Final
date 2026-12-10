"""Paso 2 – Línea base con características de color + controles de confusión.

Requiere resultados/inventario.csv (paso 1). Uso:
    python scripts/02_baseline.py --inventario resultados/inventario.csv --salida resultados

Evalúa, con validación cruzada AGRUPADA (nunca se separan copias/duplicados):
  color      : 6 características colorimétricas sobre los píxeles de la conjuntiva
  forma      : solo tamaño/forma del recorte (control de confusión: si rinde alto, el modelo aprende el recorte)
  azar       : etiquetas mezcladas (debe dar AUC ≈ 0.5)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from anemia import datos as D  # noqa: E402
from anemia.preprocesamiento import extraer_caracteristicas  # noqa: E402

COLOR = ["media_L", "media_a", "media_b", "media_R", "media_G", "diferencia_R_G"]
FORMA = ["ancho", "alto", "area_mascara", "fraccion_mascara", "aspecto"]


def un_representante_por_grupo(df: pd.DataFrame) -> pd.DataFrame:
    """Una sola imagen por grupo final (preferencia: original sin sufijo ni copia)."""
    df = df[~df["grupo_conflicto"]].copy()          # se descartan grupos con etiqueta contradictoria
    df["_pref"] = (~df["es_original"]).astype(int) * 2 + df["es_copy"].astype(int)
    return df.sort_values(["grupo_final", "_pref", "archivo"]).groupby("grupo_final").head(1).reset_index(drop=True)


def agregar_caracteristicas(df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for ruta in df["ruta"]:
        bgr, m = D.bgr_y_mascara(D.leer_rgba(ruta))
        filas.append(extraer_caracteristicas(bgr, m))
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(filas)], axis=1)
    out["aspecto"] = out["ancho"] / out["alto"]
    return out


def metricas(y, p, umbral):
    pred = p >= umbral
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {"sens": tp / max(tp + fn, 1), "esp": tn / max(tn + fp, 1)}


def umbral_para_sensibilidad(y, p, objetivo=0.85):
    """Mayor umbral que aún logra la sensibilidad objetivo (máxima especificidad)."""
    for u in sorted(set(p), reverse=True):
        if metricas(y, p, u)["sens"] >= objetivo:
            return float(u)
    return float(min(p))


def ic_bootstrap(y, p, n=1000, semilla=0):
    rng = np.random.default_rng(semilla); idx = np.arange(len(y)); aucs = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        if len(set(y[s])) == 2:
            aucs.append(roc_auc_score(y[s], p[s]))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def ic_wilson(exitos, n, z=1.96):
    """IC 95% de Wilson para una proporción (sensibilidad, especificidad)."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = exitos / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def validar(df, cols, modelo, mezclar=False, k=5, repeticiones=5):
    X = df[cols].to_numpy(float); y = df["y"].to_numpy(); g = df["grupo_final"].to_numpy()
    aucs, oof_todos = [], []
    for rep in range(repeticiones):
        yy = np.random.default_rng(rep).permutation(y) if mezclar else y
        oof = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=rep).split(X, yy, g):
            m = modelo(); m.fit(X[tr], yy[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(yy, oof)); oof_todos.append((yy, oof))
    yy, oof = oof_todos[0]
    u = umbral_para_sensibilidad(yy, oof)
    # Umbral ANIDADO (honesto): en cada pliegue se elige con predicciones internas del entrenamiento
    pred = np.zeros(len(y), bool)
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=0).split(X, yy, g):
        interno = np.zeros(len(tr))
        for itr, ite in StratifiedGroupKFold(4, shuffle=True, random_state=1).split(X[tr], yy[tr], g[tr]):
            mi = modelo(); mi.fit(X[tr][itr], yy[tr][itr]); interno[ite] = mi.predict_proba(X[tr][ite])[:, 1]
        pred[te] = oof[te] >= umbral_para_sensibilidad(yy[tr], interno)
    tp = int((pred & (yy == 1)).sum()); fn = int((~pred & (yy == 1)).sum())
    tn = int((~pred & (yy == 0)).sum()); fp = int((pred & (yy == 0)).sum())
    return {"_oof": np.stack([yy, oof]), "sens_anidada": tp / max(tp + fn, 1), "esp_anidada": tn / max(tn + fp, 1),
            "sens_anidada_ic95": ic_wilson(tp, tp + fn), "esp_anidada_ic95": ic_wilson(tn, tn + fp),"auc_media": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
            "auc_ic95_rep0": ic_bootstrap(yy, oof), "umbral_sens85": u, **metricas(yy, oof, u),
            "sens_en_0.5": metricas(yy, oof, 0.5)["sens"], "esp_en_0.5": metricas(yy, oof, 0.5)["esp"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventario", default="resultados/inventario.csv")
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()
    inv = pd.read_csv(a.inventario)
    inv = inv[inv["clase"].isin(["anemico", "no_anemico"])]
    rep = un_representante_por_grupo(inv)
    rep["y"] = (rep["clase"] == "anemico").astype(int)
    print(f"Grupos usados: {len(rep)} (anémicos {int(rep['y'].sum())}, no anémicos {int((1-rep['y']).sum())})")
    df = agregar_caracteristicas(rep)
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    rf = lambda: RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=-1)
    res = {"n_grupos": len(rep), "n_anemicos": int(rep["y"].sum()),
           "color_logistica": validar(df, COLOR, lr), "color_rf": validar(df, COLOR, rf),
           "forma_logistica": validar(df, FORMA, lr), "forma_rf": validar(df, FORMA, rf),
           "azar_color": validar(df, COLOR, lr, mezclar=True)}
    out = Path(a.salida); out.mkdir(exist_ok=True, parents=True)
    np.save(out / "oof_color_rf.npy", res["color_rf"]["_oof"])
    for k in list(res):
        if isinstance(res[k], dict):
            res[k].pop("_oof", None)
    (out / "resultados_baseline.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    L = ["# Línea base (validación cruzada agrupada, 5 pliegues × 5 repeticiones)\n",
         f"Grupos: {res['n_grupos']} (anémicos {res['n_anemicos']}).\n",
         "| Modelo | AUC (media ± DE) | IC95% AUC | Sens. (umbral anidado) | Esp. (umbral anidado) |", "|---|---|---|---|---|"]
    for k in ("color_logistica", "color_rf", "forma_logistica", "forma_rf", "azar_color"):
        r = res[k]
        L.append(f"| {k} | {r['auc_media']:.3f} ± {r['auc_sd']:.3f} | {r['auc_ic95_rep0'][0]:.3f}–{r['auc_ic95_rep0'][1]:.3f} | {r['sens_anidada']:.3f} | {r['esp_anidada']:.3f} |")
    L.append("\n**Cómo leerlo:** 'azar' debe ser ≈ 0.5. Si 'forma' (solo tamaño/recorte) se acerca a 'color', "
             "el conjunto permite acertar sin mirar la palidez: las métricas de un CNN no serían evidencia diagnóstica.")
    (out / "resultados_baseline.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    # Exporta el modelo colorimétrico (el mejor en CP-AnemiC) para la demo
    import joblib
    mdir = Path(__file__).resolve().parents[1] / "modelos"; mdir.mkdir(exist_ok=True)
    final = rf(); final.fit(df[COLOR].to_numpy(float), df["y"].to_numpy())
    joblib.dump({"modelo": final, "columnas": COLOR, "umbral": res["color_rf"]["umbral_sens85"],
                 "auc_cv": res["color_rf"]["auc_media"]}, mdir / "modelo_color_rf.joblib")
    print("Modelo colorimétrico exportado a", mdir / "modelo_color_rf.joblib")


if __name__ == "__main__":
    main()
