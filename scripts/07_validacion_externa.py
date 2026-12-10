"""Paso 7 – Validación EXTERNA: evalúa los modelos entrenados con CP-AnemiC sobre datos que nunca vieron.

Modo 1, Eyes-defy-anemia (Kaggle / IEEE DataPort; adultos de Italia e India con Hb de laboratorio):
    python scripts/07_validacion_externa.py --eyes-defy "C:/ruta/dataset anemia"
  Usa palpebral.png (conjuntiva segmentada a mano), etiqueta anemia con los umbrales OMS para adultos
  (Hb < 12 g/dL mujeres, < 13 g/dL hombres) y reporta AUC, sensibilidad/especificidad con el umbral
  FIJADO en CP-AnemiC (sin reajustar) y la correlación del puntaje con la Hb.

Modo 2, carpeta de imágenes sueltas (recortes de conjuntiva con fondo negro, PNG/JPG):
    python scripts/07_validacion_externa.py --carpeta "C:/ruta/imagenes" [--etiquetas etiquetas.csv]
  etiquetas.csv (opcional): columnas «archivo» y «anemia» (1/0) y/o «hb» (g/dL) y «sexo» (F/M).
  Sin etiquetas solo lista los puntajes por imagen.

Las imágenes NO se copian al repositorio; los resultados se guardan en resultados/externa/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from anemia import datos as D  # noqa: E402
from anemia.inferencia import PredictorTFLite, evaluar_calidad, preparar  # noqa: E402

UMBRAL_OMS = {"F": 12.0, "M": 13.0}       # adultos no gestantes, g/dL (OMS)


normalizar_fondo = D.normalizar_fondo


def recortar(bgra: np.ndarray) -> np.ndarray:
    """Recorta al rectángulo de la conjuntiva (las máscaras de Eyes-defy-anemia vienen a 1067×800)."""
    bgra = normalizar_fondo(bgra)
    bgr, m = D.bgr_y_mascara(bgra)
    ys, xs = np.nonzero(m)
    if not len(ys):
        return bgra
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return np.dstack([bgr, m])[y0:y1, x0:x1]


def a_numero(serie: pd.Series) -> pd.Series:
    """Convierte Hb a número aceptando coma decimal («15,1»); valores como «_» quedan vacíos."""
    return pd.to_numeric(serie.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")


def leer_planilla(ruta: Path) -> pd.DataFrame:
    df = pd.read_excel(ruta)
    df.columns = [str(c).strip().lower() for c in df.columns]
    col = lambda *cands: next((c for c in df.columns if any(k in c for k in cands)), None)
    num, hb, sexo, edad = col("number", "numero", "n°"), col("hgb", "hb", "hemo"), col("sex", "gender"), col("age", "edad")
    if num is None or hb is None:
        raise SystemExit(f"No reconozco las columnas de {ruta.name}: {list(df.columns)}")
    out = pd.DataFrame({"num": df[num], "hb": a_numero(df[hb])})
    out["sexo"] = df[sexo].astype(str).str.strip().str.upper().str[0] if sexo else np.nan
    out["edad"] = df[edad] if edad else np.nan
    return out


def casos_eyes_defy(raiz: Path) -> pd.DataFrame:
    filas = []
    for pais in ("Italy", "India"):
        carpeta = next((p for p in raiz.rglob(pais) if p.is_dir()), None)
        if carpeta is None:
            print(f"  (no encontré la carpeta {pais})"); continue
        planilla = next(iter(sorted(carpeta.glob("*.xls*"))), None)
        if planilla is None:
            print(f"  (no encontré la planilla de {pais})"); continue
        meta = leer_planilla(planilla)
        for _, r in meta.iterrows():
            sub = carpeta / str(int(r["num"]))
            # «palpebral.png» o «<fecha>_palpebral.png» (no «..._forniceal_palpebral.png»)
            cands = [p for p in sub.glob("*palpebral.png") if "forniceal" not in p.name.lower()] if sub.is_dir() else []
            img = cands[0] if cands else None
            if img is not None:
                filas.append({"pais": pais, "id": f"{pais}-{int(r['num'])}", "ruta": str(img), "hb": r["hb"],
                              "sexo": r["sexo"], "edad": r["edad"]})
    df = pd.DataFrame(filas)
    df["anemia"] = [int(h < UMBRAL_OMS.get(s, 12.0)) if pd.notna(h) else np.nan for h, s in zip(df["hb"], df["sexo"])]
    return df


def casos_carpeta(carpeta: Path, etiquetas: Path | None) -> pd.DataFrame:
    df = pd.DataFrame({"ruta": [str(p) for p in D.listar_imagenes(carpeta)]})
    df["id"] = [Path(r).name for r in df["ruta"]]
    if etiquetas:
        et = pd.read_csv(etiquetas).rename(columns=str.lower)
        df = df.merge(et, left_on="id", right_on="archivo", how="left")
        if "anemia" not in df and "hb" in df:
            df["anemia"] = [int(h < UMBRAL_OMS.get(str(s).upper()[:1], 12.0)) if pd.notna(h) else np.nan
                            for h, s in zip(df["hb"], df.get("sexo", pd.Series(["F"] * len(df))))]
    return df


COLOR = ["media_L", "media_a", "media_b", "media_R", "media_G", "diferencia_R_G"]


def analisis_dominio(e: pd.DataFrame, inventario: Path) -> dict:
    """Explica el resultado externo: (1) desplazamiento de color entre datasets, (2) señal de color DENTRO del
    dataset externo, (3) calibración SIN etiquetas: se estandarizan las 6 características con las fotos del propio
    sitio (z-score) y se aplica una regresión logística entrenada con CP-AnemiC estandarizado."""
    import importlib.util
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.ensemble import RandomForestClassifier
    from anemia.preprocesamiento import extraer_caracteristicas
    if not inventario.exists():
        return {}
    spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent / "02_baseline.py")
    B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
    feats = lambda b: [extraer_caracteristicas(*D.bgr_y_mascara(b))[c] for c in COLOR]
    inv = pd.read_csv(inventario); inv = inv[inv["clase"].isin(["anemico", "no_anemico"])]
    rep = B.un_representante_por_grupo(inv)
    Fc = np.array([feats(D.leer_rgba(r)) for r in rep["ruta"]]); yc = (rep["clase"] == "anemico").astype(int).to_numpy()
    Fe = np.array([feats(recortar(D.leer_rgba(r))) for r in e["ruta"]]); ye = e["anemia"].astype(int).to_numpy()
    z = lambda F, ref: (F - ref.mean(0)) / ref.std(0)
    out = {"desplazamiento_color": {c: {"cp_anemic": float(Fc[:, j].mean()), "externo": float(Fe[:, j].mean()),
                                        "dif_en_DE": float((Fe[:, j].mean() - Fc[:, j].mean()) / Fc[:, j].std())}
                                    for j, c in enumerate(COLOR)}}
    if "hb" in e and e["hb"].notna().sum() >= 10:
        out["spearman_caracteristica_vs_hb"] = {c: float(spearmanr(Fe[:, j], e["hb"], nan_policy="omit")[0])
                                                for j, c in enumerate(COLOR)}
    rf = lambda: RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=-1)
    out["auc_entrenado_dentro_del_externo_cv"] = float(np.mean([roc_auc_score(ye, cross_val_predict(
        rf(), Fe, ye, cv=StratifiedKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1]) for s in range(5)]))
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(z(Fc, Fc), yc)
    # Nota (v1.3.0): «logistica_sin_estandarizar» es la cifra 0.38 reportada en v1.2.0; está dominada por la escala
    # de las características. La comparación justa es la logística estandarizada con CP-AnemiC, DENTRO de cada sitio.
    cal = {"logistica_sin_estandarizar": float(roc_auc_score(ye, LogisticRegression(max_iter=2000, class_weight="balanced")
                                                             .fit(Fc, yc).predict_proba(Fe)[:, 1])),
           "calibracion_global": float(roc_auc_score(ye, lr.predict_proba(z(Fe, Fe))[:, 1]))}
    u = B.umbral_para_sensibilidad(yc, lr.predict_proba(z(Fc, Fc))[:, 1], 0.85)
    sens_esp = lambda pr, yy: [float(((pr >= u) & (yy == 1)).sum() / max((yy == 1).sum(), 1)),
                               float(((pr < u) & (yy == 0)).sum() / max((yy == 0).sum(), 1))]
    if "pais" in e:
        for p in np.unique(e["pais"]):
            s = e["pais"].to_numpy() == p
            pu = lr.predict_proba(z(Fe[s], Fc))[:, 1]                  # estandarizada con CP-AnemiC, sin calibrar
            pc = lr.predict_proba(z(Fe[s], Fe[s]))[:, 1]               # calibrada con las fotos del sitio
            cal[f"{p}_sin_calibrar"] = {"auc": float(roc_auc_score(ye[s], pu)), "sens_esp": sens_esp(pu, ye[s])}
            cal[f"{p}_calibrado"] = {"auc": float(roc_auc_score(ye[s], pc)), "sens_esp": sens_esp(pc, ye[s])}
            cal[f"{p}_prevalencia"] = float(ye[s].mean())
        p_sitio = np.zeros(len(ye)); pais = e["pais"].to_numpy()
        for p in np.unique(pais):
            s = pais == p; p_sitio[s] = lr.predict_proba(z(Fe[s], Fe[s]))[:, 1]
            cal[f"auc_dentro_de_{p}"] = float(roc_auc_score(ye[s], p_sitio[s]))
        cal["calibracion_por_sitio"] = float(roc_auc_score(ye, p_sitio))
    out["calibracion_sin_etiquetas_logistica"] = cal
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--eyes-defy", type=Path, help="carpeta raíz de Eyes-defy-anemia (contiene Italy/ e India/)")
    g.add_argument("--carpeta", type=Path, help="carpeta con imágenes sueltas")
    ap.add_argument("--etiquetas", type=Path, default=None)
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados" / "externa")
    ap.add_argument("--inventario", type=Path, default=RAIZ / "resultados" / "inventario.csv",
                    help="inventario de CP-AnemiC (para el análisis de dominio y la calibración)")
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    df = casos_eyes_defy(a.eyes_defy) if a.eyes_defy else casos_carpeta(a.carpeta, a.etiquetas)
    print(f"{len(df)} imágenes")

    M = RAIZ / "modelos"
    modelos = {}
    if (M / "modelo_color.tflite").exists():
        modelos["color"] = PredictorTFLite(M / "modelo_color.tflite", M / "modelo_color.json")
    if (M / "modelo_anemia.tflite").exists():
        modelos["cnn"] = PredictorTFLite(M / "modelo_anemia.tflite", M / "modelo_anemia.json")
    for nombre, pred in modelos.items():
        interp = cv2.INTER_NEAREST if pred.meta.get("interpolacion") == "nearest" else cv2.INTER_AREA
        p, cal = [], []
        for r in df["ruta"]:
            bgra = recortar(D.leer_rgba(r))
            cal.append(evaluar_calidad(bgra).aceptable)
            x, _ = preparar(bgra, pred.tam, "color", pred.preproc, interp)
            p.append(float(pred(x[None])[0]))
        df[f"p_{nombre}"] = p; df[f"riesgo_{nombre}"] = (np.array(p) >= pred.umbral).astype(int)
        df["calidad_ok"] = cal
    df.to_csv(a.salida / "predicciones.csv", index=False, encoding="utf-8")

    res = {"n": int(len(df))}
    if "anemia" in df and df["anemia"].notna().sum() >= 10:
        from scipy.stats import spearmanr
        from sklearn.metrics import roc_auc_score
        e = df[df["anemia"].notna()].copy(); yv = e["anemia"].astype(int).to_numpy()
        res["n_con_etiqueta"] = int(len(e)); res["n_anemia"] = int(yv.sum())
        for nombre, pred in modelos.items():
            p = e[f"p_{nombre}"].to_numpy(); r_ = e[f"riesgo_{nombre}"].to_numpy()
            tp = int(((r_ == 1) & (yv == 1)).sum()); fn = int(((r_ == 0) & (yv == 1)).sum())
            tn = int(((r_ == 0) & (yv == 0)).sum()); fp = int(((r_ == 1) & (yv == 0)).sum())
            d = {"auc": float(roc_auc_score(yv, p)) if 0 < yv.sum() < len(yv) else None,
                 "umbral_cp_anemic": pred.umbral, "sens": tp / max(tp + fn, 1), "esp": tn / max(tn + fp, 1),
                 "matriz": {"tp": tp, "fn": fn, "tn": tn, "fp": fp}}
            if "hb" in e and e["hb"].notna().sum() >= 10:
                rho, pv = spearmanr(e["hb"], p, nan_policy="omit")
                d["spearman_puntaje_vs_hb"] = {"rho": float(rho), "p": float(pv)}   # esperado: negativo
            res[nombre] = d
            if "pais" in e:
                res[nombre]["por_pais"] = {
                    k: float(roc_auc_score(s["anemia"].astype(int), s[f"p_{nombre}"]))
                    for k, s in e.groupby("pais") if 0 < s["anemia"].sum() < len(s)}
        res.update(analisis_dominio(e, a.inventario))
    (a.salida / "resultados_externa.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print("Predicciones por imagen:", a.salida / "predicciones.csv")


if __name__ == "__main__":
    main()
