"""Paso 9 – Modelo calibrable por dispositivo + extractor de características en TFLite.

    python scripts/09_modelo_calibrable.py [--eyes-defy "C:/ruta/dataset anemia"]
Exporta:
  modelos/modelo_color_caracteristicas.tflite  imagen -> 6 características (lo usa la app para calibrar y clasificar)
  modelos/modelo_calibrable.json               regresión logística sobre características estandarizadas
Con --eyes-defy verifica el flujo completo de calibración en un dispositivo/sitio distinto (sin usar su Hb).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from anemia import calibracion as C  # noqa: E402
from anemia import color_tf  # noqa: E402
from anemia import datos as D  # noqa: E402
from anemia.inferencia import preparar  # noqa: E402

_spec = importlib.util.spec_from_file_location("baseline", Path(__file__).resolve().parent / "02_baseline.py")
B = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B)


class Extractor:
    def __init__(self, tfl: bytes):
        self.it = tf.lite.Interpreter(model_content=tfl); self.it.allocate_tensors()
        self.e, self.s = self.it.get_input_details()[0], self.it.get_output_details()[0]

    def __call__(self, x):
        self.it.set_tensor(self.e["index"], x[None].astype(np.float32)); self.it.invoke()
        return self.it.get_tensor(self.s["index"])[0]


def logistica():
    return LogisticRegression(max_iter=2000, class_weight="balanced")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventario", default="resultados/inventario.csv")
    ap.add_argument("--eyes-defy", type=Path, default=None)
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados")
    ap.add_argument("--multidominio", action="store_true", help="entrenar con CP-AnemiC + Eyes-defy-anemia (requiere --eyes-defy)")
    a = ap.parse_args()
    if a.multidominio and not a.eyes_defy:
        raise SystemExit("--multidominio requiere --eyes-defy")

    x_in = tf.keras.Input((224, 224, 3))
    extractor_k = tf.keras.Model(x_in, color_tf.CaracteristicasColor()(x_in))
    tfl = tf.lite.TFLiteConverter.from_keras_model(extractor_k).convert()
    ext = Extractor(tfl)
    caracteristicas = lambda bgra: ext(preparar(bgra, 224, "color", "ninguno", cv2.INTER_NEAREST)[0])

    inv = pd.read_csv(a.inventario); inv = inv[inv["clase"].isin(["anemico", "no_anemico"])]
    rep = B.un_representante_por_grupo(inv)
    y = (rep["clase"] == "anemico").astype(int).to_numpy(); g = rep["grupo_final"].to_numpy()
    F = np.array([caracteristicas(D.leer_rgba(r)) for r in rep["ruta"]])
    media, de = F.mean(0), F.std(0, ddof=1)
    Z = (F - media) / de

    # Evaluación interna (por niño) con umbral anidado, como el resto del proyecto
    oof = np.zeros(len(y)); pred = np.zeros(len(y), bool)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Z, y, g):
        interno = np.zeros(len(tr))
        for itr, ite in StratifiedGroupKFold(4, shuffle=True, random_state=1).split(Z[tr], y[tr], g[tr]):
            interno[ite] = logistica().fit(Z[tr][itr], y[tr][itr]).predict_proba(Z[tr][ite])[:, 1]
        u = B.umbral_para_sensibilidad(y[tr], interno, 0.85)
        oof[te] = logistica().fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]; pred[te] = oof[te] >= u
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum()); fp = int((pred & (y == 0)).sum())
    final = logistica().fit(Z, y)
    interno = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(Z, y, g):
        interno[te] = logistica().fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    umbral = B.umbral_para_sensibilidad(y, interno, 0.85)
    res = {"interno_cp_anemic": {"auc": float(roc_auc_score(y, oof)), "sens": tp / (tp + fn), "esp": tn / (tn + fp),
                                 "sens_ic95": B.ic_wilson(tp, tp + fn), "esp_ic95": B.ic_wilson(tn, tn + fp)}}
    dominios_txt = "CP-AnemiC"

    if a.multidominio:
        # Entrenamiento con 3 dominios (CP-AnemiC, Eyes-Italia, Eyes-India), cada uno estandarizado con SUS fotos
        # (equivale a calibrar cada cámara). Umbral elegido con predicciones FUERA DE DOMINIO (dejar uno fuera),
        # que es la situación de un teléfono nuevo.
        _e = importlib.util.spec_from_file_location("ex", Path(__file__).resolve().parent / "07_validacion_externa.py")
        EX = importlib.util.module_from_spec(_e); _e.loader.exec_module(EX)
        df = EX.casos_eyes_defy(a.eyes_defy); df = df[df["anemia"].notna()].reset_index(drop=True)
        Fe = np.array([caracteristicas(EX.recortar(D.leer_rgba(r))) for r in df["ruta"]])
        ye = df["anemia"].astype(int).to_numpy(); pe = df["pais"].to_numpy()
        zz = lambda Fx: (Fx - Fx.mean(0)) / Fx.std(0, ddof=1)
        dom = {"CP-AnemiC": (Z, y), "Eyes-Italia": (zz(Fe[pe == "Italy"]), ye[pe == "Italy"]),
               "Eyes-India": (zz(Fe[pe == "India"]), ye[pe == "India"])}
        fuera_dom, y_fuera, lodo = [], [], {}
        for k in dom:
            Xtr = np.vstack([dom[j][0] for j in dom if j != k]); ytr = np.concatenate([dom[j][1] for j in dom if j != k])
            p = logistica().fit(Xtr, ytr).predict_proba(dom[k][0])[:, 1]
            lodo[k] = {"auc": float(roc_auc_score(dom[k][1], p)), "n": int(len(p)), "prevalencia": float(dom[k][1].mean())}
            fuera_dom.append(p); y_fuera.append(dom[k][1])
        p_all, y_all = np.concatenate(fuera_dom), np.concatenate(y_fuera)
        umbral = B.umbral_para_sensibilidad(y_all, p_all, 0.85)
        for k, p, yy in zip(dom, fuera_dom, y_fuera):
            lodo[k]["sens"] = float(((p >= umbral) & (yy == 1)).sum() / max((yy == 1).sum(), 1))
            lodo[k]["esp"] = float(((p < umbral) & (yy == 0)).sum() / max((yy == 0).sum(), 1))
        final = logistica().fit(np.vstack([d[0] for d in dom.values()]), np.concatenate([d[1] for d in dom.values()]))
        res["multidominio_dejar_uno_fuera"] = lodo
        dominios_txt = "CP-AnemiC + Eyes-defy-anemia (Italia, India), cada dominio estandarizado con sus fotos"

    mdir = RAIZ / "modelos"; mdir.mkdir(exist_ok=True)
    (mdir / "modelo_color_caracteristicas.tflite").write_bytes(tfl)
    modelo = {"tipo": "logistica_sobre_caracteristicas_estandarizadas", "caracteristicas":
              ["media_L", "media_a", "media_b", "media_R", "media_G", "diferencia_R_G"],
              "coeficientes": final.coef_[0].tolist(), "intercepto": float(final.intercept_[0]), "umbral": umbral,
              "referencia_media": media.tolist(), "referencia_de": de.tolist(), "min_fotos_calibracion": C.MIN_FOTOS,
              "auc_interno_cp_anemic": res["interno_cp_anemic"]["auc"], "fecha": time.strftime("%Y-%m-%d"),
              "dominios_entrenamiento": dominios_txt,
              "auc_fuera_de_dominio": res.get("multidominio_dejar_uno_fuera"),
              "nota": "Usar con calibración del dispositivo; sin calibración se estandariza con CP-AnemiC."}
    (mdir / "modelo_calibrable.json").write_text(json.dumps(modelo, indent=2), encoding="utf-8")
    M = C.ModeloCalibrable(mdir / "modelo_calibrable.json")

    if a.eyes_defy and not a.multidominio:      # con --multidominio Eyes ya NO es externo (está en el entrenamiento)
        _e = importlib.util.spec_from_file_location("ex", Path(__file__).resolve().parent / "07_validacion_externa.py")
        EX = importlib.util.module_from_spec(_e); _e.loader.exec_module(EX)
        df = EX.casos_eyes_defy(a.eyes_defy); df = df[df["anemia"].notna()].reset_index(drop=True)
        Fe = np.array([caracteristicas(EX.recortar(D.leer_rgba(r))) for r in df["ruta"]])
        ye = df["anemia"].astype(int).to_numpy(); pais = df["pais"].to_numpy()
        ext_res = {"sin_calibrar": float(roc_auc_score(ye, M.probabilidad(Fe, None)))}
        p_sitio = np.zeros(len(ye)); rng = np.random.default_rng(0); con20 = []
        for p in np.unique(pais):
            s = np.where(pais == p)[0]
            cal = C.crear(Fe[s], f"sitio_{p}")                         # calibración con TODAS las fotos del sitio
            p_sitio[s] = M.probabilidad(Fe[s], cal)
            ext_res[f"auc_{p}"] = float(roc_auc_score(ye[s], p_sitio[s]))
            ext_res[f"sens_esp_{p}"] = [float(((p_sitio[s] >= M.umbral) & (ye[s] == 1)).sum() / max((ye[s] == 1).sum(), 1)),
                                        float(((p_sitio[s] < M.umbral) & (ye[s] == 0)).sum() / max((ye[s] == 0).sum(), 1))]
        ext_res["calibrado_por_sitio"] = float(roc_auc_score(ye, p_sitio))
        for _ in range(200):                                          # calibración con solo 20 fotos al azar
            pr = np.zeros(len(ye))
            for p in np.unique(pais):
                s = np.where(pais == p)[0]; cal = C.crear(Fe[rng.choice(s, 20, replace=False)], p)
                pr[s] = M.probabilidad(Fe[s], cal)
            con20.append(roc_auc_score(ye, pr))
        ext_res["calibrado_con_20_fotos"] = {"mediana": float(np.median(con20)), "p5": float(np.percentile(con20, 5))}
        pred = p_sitio >= M.umbral
        ext_res["sens_calibrado"] = float((pred & (ye == 1)).sum() / (ye == 1).sum())
        ext_res["esp_calibrado"] = float((~pred & (ye == 0)).sum() / (ye == 0).sum())
        res["externo_eyes_defy"] = ext_res
    nombre = "resultados_calibracion_multidominio.json" if a.multidominio else "resultados_calibracion.json"
    (a.salida / nombre).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
