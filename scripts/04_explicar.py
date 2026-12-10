"""Paso 4 – Explicabilidad (CP-10): Grad-CAM y LIME sobre el modelo final.

    python scripts/04_explicar.py --modelo resultados/cnn_color_clahe.keras --inventario resultados/inventario.csv
Columnas de la figura: imagen | Grad-CAM (CNN) | LIME (CNN) | LIME (modelo colorimétrico).
Genera resultados/figuras/xai_*.png y resultados/resultados_xai.json con la fracción de relevancia
que cae dentro de la conjuntiva (debería ser alta; si es baja, el modelo mira el borde/fondo).
Nota: el modelo final vio todas las imágenes; las figuras ilustran el método, no son evaluación.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from anemia import datos as D  # noqa: E402
from anemia import xai  # noqa: E402
from anemia.inferencia import PredictorColor, preparar  # noqa: E402

_spec = importlib.util.spec_from_file_location("baseline", Path(__file__).resolve().parent / "02_baseline.py")
B = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="resultados/cnn_color_ninguno.keras")
    ap.add_argument("--inventario", default="resultados/inventario.csv")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--preproc", default="ninguno")
    ap.add_argument("--color", default="modelos/modelo_color_rf.joblib", help="modelo colorimétrico")
    ap.add_argument("--n", type=int, default=6, help="imágenes por clase en la figura")
    ap.add_argument("--n-lime", type=int, default=600)
    a = ap.parse_args()
    out = Path(a.salida); fig = out / "figuras"; fig.mkdir(parents=True, exist_ok=True)
    modelo = tf.keras.models.load_model(a.modelo)
    color = PredictorColor(a.color)
    predecir = lambda lote: modelo.predict(np.asarray(lote, np.float32), verbose=0, batch_size=64).ravel()

    inv = pd.read_csv(a.inventario); inv = inv[inv["clase"].isin(["anemico", "no_anemico"])]
    rep = B.un_representante_por_grupo(inv)
    filas, res = [], {"gradcam": [], "lime": [], "lime_color": [], "area_mascara": []}
    for clase in ("anemico", "no_anemico"):
        sub = rep[rep["clase"] == clase].sample(a.n, random_state=1)
        for ruta in sub["ruta"]:
            x, m = preparar(D.leer_rgba(ruta), modelo.input_shape[1], "color", a.preproc)
            p = float(predecir(x[None])[0])
            cam = xai.gradcam(modelo, x)
            lim = xai.lime_mapa(predecir, x, m, muestras=a.n_lime)
            xn, mn = preparar(D.leer_rgba(ruta), modelo.input_shape[1], "color", "ninguno", cv2.INTER_NEAREST)
            lim_c = xai.lime_mapa(color, xn, mn, muestras=a.n_lime)
            pc = float(color(xn[None])[0])
            res["lime_color"].append(xai.fraccion_en_conjuntiva(lim_c, m))
            res["gradcam"].append(xai.fraccion_en_conjuntiva(cam, m))
            res["lime"].append(xai.fraccion_en_conjuntiva(lim, m))
            res["area_mascara"].append(float((m > 0).mean()))   # referencia: relevancia uniforme
            rgb = x.astype(np.uint8)
            fila = np.hstack([rgb, xai.superponer(rgb, cam), xai.superponer(rgb, lim), xai.superponer(rgb, lim_c)])
            cv2.putText(fila, f"{clase} CNN={p:.2f} color={pc:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            filas.append(fila)
    lienzo = np.vstack(filas)
    cv2.imencode(".png", cv2.cvtColor(lienzo, cv2.COLOR_RGB2BGR))[1].tofile(str(fig / "xai_gradcam_lime.png"))
    resumen = {k: {"media": float(np.nanmean(v)), "min": float(np.nanmin(v)), "n": len(v)} for k, v in res.items()}
    (out / "resultados_xai.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    print(json.dumps(resumen, indent=2))


if __name__ == "__main__":
    main()
