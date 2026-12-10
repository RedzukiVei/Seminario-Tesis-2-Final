"""Paso 6 – Modelo colorimétrico desplegable (MLP 64-32 en TFLite, características calculadas en el grafo).

    python scripts/06_modelo_color_tflite.py --version v1.1.0
Evalúa con la misma validación cruzada agrupada por niño (umbral elegido en validación interna) y exporta
modelos/modelo_color.tflite + modelos/modelo_color.json, que la demo usa como clasificador principal.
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
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from anemia import color_tf  # noqa: E402
from anemia import datos as D  # noqa: E402
from anemia.inferencia import preparar  # noqa: E402

_spec = importlib.util.spec_from_file_location("baseline", Path(__file__).resolve().parent / "02_baseline.py")
B = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B)


def _ajustar(F, y, semilla, epocas):
    tf.keras.utils.set_random_seed(semilla)
    modelo, cabeza, norm = color_tf.construir(semilla=semilla, l2=1.5e-4)   # ≈ alpha=0.1 de sklearn
    norm.adapt(F)
    pw = {0: len(y) / (2 * max((y == 0).sum(), 1)), 1: len(y) / (2 * max((y == 1).sum(), 1))}
    cabeza.compile(tf.keras.optimizers.Adam(1e-3), "binary_crossentropy")
    cabeza.fit(F, y, epochs=epocas, batch_size=200, class_weight=pw, verbose=0)
    return modelo, cabeza


def entrenar(F, y, g, semilla, epocas):
    """Cabeza MLP con TODOS los datos de entrenamiento. El umbral sale de predicciones internas fuera de pliegue
    (validación cruzada de 4 pliegues por grupos dentro del entrenamiento), como en la línea base.
    Devuelve (modelo, cabeza, predicciones internas, y)."""
    interno = np.zeros(len(y))
    for itr, ite in StratifiedGroupKFold(4, shuffle=True, random_state=semilla).split(F, y, g):
        _, c = _ajustar(F[itr], y[itr], semilla, epocas)
        interno[ite] = c.predict(F[ite], verbose=0).ravel()
        tf.keras.backend.clear_session()
    modelo, cabeza = _ajustar(F, y, semilla, epocas)
    return modelo, cabeza, interno, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventario", default="resultados/inventario.csv")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--epocas", type=int, default=600)
    ap.add_argument("--version", default=None)
    ap.add_argument("--semilla", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.salida)
    inv = pd.read_csv(a.inventario); inv = inv[inv["clase"].isin(["anemico", "no_anemico"])]
    rep = B.un_representante_por_grupo(inv)
    y = (rep["clase"] == "anemico").astype(int).to_numpy(); g = rep["grupo_final"].to_numpy()
    X = np.stack([preparar(D.leer_rgba(r), 224, "color", "ninguno", cv2.INTER_NEAREST)[0] for r in rep["ruta"]])
    F = np.concatenate([color_tf.caracteristicas_tf(X[i:i + 32]).numpy() for i in range(0, len(X), 32)])

    oof = np.zeros(len(y)); pred = np.zeros(len(y), bool); pliegues = []
    for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=a.semilla).split(F, y, g), 1):
        _, cabeza, pv, yv = entrenar(F[tr], y[tr], g[tr], a.semilla + f, a.epocas)
        u = B.umbral_para_sensibilidad(yv, pv, 0.85)
        oof[te] = cabeza.predict(F[te], verbose=0).ravel(); pred[te] = oof[te] >= u
        m = B.metricas(y[te], oof[te], u)
        pliegues.append({"pliegue": f, "auc": float(roc_auc_score(y[te], oof[te])), "sens": m["sens"], "esp": m["esp"],
                         "umbral": u})
        print(f"  pliegue {f}: AUC {pliegues[-1]['auc']:.3f}  sens {m['sens']:.3f}  esp {m['esp']:.3f}", flush=True)
        tf.keras.backend.clear_session()
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum()); fp = int((pred & (y == 0)).sum())
    res = {"nombre": "color_mlp_tflite", "n_grupos": int(len(y)), "auc_oof": float(roc_auc_score(y, oof)),
           "auc_ic95": B.ic_bootstrap(y, oof), "sens_global": tp / (tp + fn), "esp_global": tn / (tn + fp),
           "sens_ic95": B.ic_wilson(tp, tp + fn), "esp_ic95": B.ic_wilson(tn, tn + fp),
           "exactitud": (tp + tn) / len(y), "precision": tp / max(tp + fp, 1),
           "matriz": {"tp": tp, "fn": fn, "tn": tn, "fp": fp}, "pliegues": pliegues}
    np.save(out / "oof_color_mlp_tflite.npy", np.stack([y, oof]))

    modelo, _, pv, yv = entrenar(F, y, g, a.semilla, a.epocas)
    res["umbral_final"] = B.umbral_para_sensibilidad(yv, pv, 0.85)
    tfl = tf.lite.TFLiteConverter.from_keras_model(modelo).convert()
    it = tf.lite.Interpreter(model_content=tfl); it.allocate_tensors()
    ent, sal = it.get_input_details()[0], it.get_output_details()[0]
    p_tfl, t = [], []
    for i in range(len(X)):
        t0 = time.perf_counter(); it.set_tensor(ent["index"], X[i:i + 1]); it.invoke()
        p_tfl.append(float(it.get_tensor(sal["index"]).ravel()[0])); t.append(time.perf_counter() - t0)
    p_keras = modelo.predict(X, verbose=0, batch_size=32).ravel()
    res["tflite_kb"] = len(tfl) / 1024
    res["tflite_ms_mediana_cpu_pc"] = float(np.median(t) * 1000)
    res["dif_max_tflite_keras"] = float(np.max(np.abs(np.array(p_tfl) - p_keras)))
    if a.version:
        mdir = RAIZ / "modelos"; mdir.mkdir(exist_ok=True)
        (mdir / "modelo_color.tflite").write_bytes(tfl)
        meta = {"version": a.version, "tipo": "colorimetrico_mlp", "tam": 224, "preproc": "ninguno",
                "interpolacion": "nearest", "umbral_final": res["umbral_final"], "auc_oof": res["auc_oof"],
                "sens_global": res["sens_global"], "esp_global": res["esp_global"],
                "datos": "CP-AnemiC (Ghana), un archivo por grupo/niño", "fecha": time.strftime("%Y-%m-%d")}
        (mdir / "modelo_color.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("Exportado modelos/modelo_color.tflite", a.version)
    (out / "resultados_color_mlp_tflite.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "pliegues"}, indent=2))


if __name__ == "__main__":
    main()
