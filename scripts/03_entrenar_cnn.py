"""Paso 3 – CNN (transfer learning, MobileNetV2) con validación cruzada AGRUPADA por niño.

    python scripts/03_entrenar_cnn.py --inventario resultados/inventario.csv --salida resultados
Controles (CP-03, prueba de sanidad):
    --entrada silueta   solo la silueta del recorte (si rinde alto, el CNN aprende la forma, no la palidez)
    --mezclar           etiquetas al azar (debe dar AUC ≈ 0.5)
    --preproc clahe     CLAHE sobre L* (preprocesamiento de la tesis); «ninguno» para comparar
Además mide, con Grad-CAM, qué fracción de la relevancia cae dentro de la conjuntiva.
Con --version vX.Y.Z exporta modelos/modelo_anemia.tflite + .json (lo que usa la demo).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from anemia import datos as D  # noqa: E402
from anemia import xai  # noqa: E402
from anemia.inferencia import preparar  # noqa: E402

_spec = importlib.util.spec_from_file_location("baseline", Path(__file__).resolve().parent / "02_baseline.py")
B = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B)  # reutiliza utilidades


def construir(tam, pesos):
    base = tf.keras.applications.MobileNetV2((tam, tam, 3), include_top=False,
                                             weights=None if pesos == "ninguno" else "imagenet")
    base.trainable = pesos == "ninguno"
    # Solo aumentación geométrica: alterar brillo/color borraría justamente la señal de palidez
    # (v1.0: con RandomBrightness el modelo no aprendía; AUC de entrenamiento ≈ 0.55).
    aug = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal_and_vertical"),
                               tf.keras.layers.RandomRotation(0.08, fill_mode="constant", fill_value=0.0)],
                              name="aumentacion")
    reesc = tf.keras.layers.Rescaling(1 / 127.5, offset=-1.0, name="preproceso_mobilenet")
    gap = tf.keras.layers.GlobalAveragePooling2D()
    bn = tf.keras.layers.BatchNormalization()            # normaliza las 1280 características (como un StandardScaler)
    drop = tf.keras.layers.Dropout(0.5)
    densa = tf.keras.layers.Dense(1, activation="sigmoid", kernel_regularizer=tf.keras.regularizers.l2(1e-2))
    x_in = tf.keras.Input((tam, tam, 3))
    out = densa(drop(bn(gap(base(reesc(aug(x_in)), training=False)))))
    modelo = tf.keras.Model(x_in, out)
    # Modelos auxiliares que COMPARTEN capas (y pesos) con el modelo completo:
    f_in = tf.keras.Input((tam, tam, 3))
    extractor = tf.keras.Model(f_in, gap(base(reesc(f_in), training=False)))
    c_in = tf.keras.Input((base.output_shape[-1],))
    cabeza = tf.keras.Model(c_in, densa(drop(bn(c_in))))
    return modelo, base, extractor, cabeza


def modelo_inferencia(modelo):
    """Mismo modelo sin la capa de aumentación (lo que se despliega en el teléfono)."""
    x_in = tf.keras.Input(modelo.input_shape[1:])
    x = x_in
    for capa in modelo.layers[1:]:
        if capa.name != "aumentacion":
            x = capa(x, training=False) if isinstance(capa, tf.keras.Model) else capa(x)
    return tf.keras.Model(x_in, x)


def entrenar(X, y, g, tam, pesos, ep1, ep2, semilla, lote=16):
    """Entrena con épocas FIJAS (sin early stopping: con ~70 imágenes de validación el AUC por época es ruido).

    Fase 1: backbone congelado; se extraen las características una vez y se entrena la cabeza (rápido en CPU).
    Fase 2 (opcional): ajuste fino de las últimas 30 capas con aumentación geométrica.
    La validación interna (20 % de los grupos) solo se usa para elegir el umbral.
    Devuelve (modelo, predicciones de validación, y_val, historial).
    """
    sp = StratifiedGroupKFold(5, shuffle=True, random_state=semilla)
    tr, va = next(sp.split(X, y, g))
    modelo, base, extractor, cabeza = construir(tam, pesos)
    pw = {0: len(y[tr]) / (2 * max((y[tr] == 0).sum(), 1)), 1: len(y[tr]) / (2 * max((y[tr] == 1).sum(), 1))}
    auc = lambda: [tf.keras.metrics.AUC(name="auc")]
    F_tr = extractor.predict(X[tr], verbose=0, batch_size=32)
    F_va = extractor.predict(X[va], verbose=0, batch_size=32)
    cabeza.compile(tf.keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=auc())
    h1 = cabeza.fit(F_tr, y[tr], validation_data=(F_va, y[va]), epochs=ep1, batch_size=lote,
                    class_weight=pw, verbose=0)
    hist = {"fase1_val_auc": [float(v) for v in h1.history["val_auc"]]}
    if ep2 and pesos != "ninguno":                                   # ajuste fino de las últimas capas
        base.trainable = True
        for capa in base.layers[:-30]:
            capa.trainable = False
        for capa in base.layers:                                     # BN del backbone siempre congeladas
            if isinstance(capa, tf.keras.layers.BatchNormalization):
                capa.trainable = False
        modelo.compile(tf.keras.optimizers.Adam(1e-5), "binary_crossentropy", metrics=auc())
        h2 = modelo.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=ep2, batch_size=lote,
                        class_weight=pw, verbose=0)
        hist["fase2_val_auc"] = [float(v) for v in h2.history["val_auc"]]
    return modelo, modelo.predict(X[va], verbose=0).ravel(), y[va], hist


def gradcam_fracciones(modelo, X, M, n=40, semilla=0):
    idx = np.random.default_rng(semilla).choice(len(X), min(n, len(X)), replace=False)
    fr = [xai.fraccion_en_conjuntiva(xai.gradcam(modelo, X[i]), M[i]) for i in idx]
    return [float(v) for v in fr if not np.isnan(v)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventario", default="resultados/inventario.csv")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--tam", type=int, default=224)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epocas", type=int, default=40, help="épocas de la cabeza con la base congelada")
    ap.add_argument("--epocas-ajuste", type=int, default=0, help="épocas de ajuste fino (0 = no)")
    ap.add_argument("--pesos", choices=["imagenet", "ninguno"], default="imagenet")
    ap.add_argument("--entrada", choices=["color", "silueta", "parches", "agt", "lab_agt"], default="color")
    ap.add_argument("--preproc", choices=["ninguno", "clahe"], default="clahe")
    ap.add_argument("--mezclar", action="store_true")
    ap.add_argument("--sin-modelo-final", action="store_true")
    ap.add_argument("--version", default=None, help="versión del modelo a exportar a modelos/ (p. ej. v1.0.0)")
    ap.add_argument("--semilla", type=int, default=42)
    a = ap.parse_args()
    tf.keras.utils.set_random_seed(a.semilla)
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    nombre = f"cnn_{a.entrada}_{a.preproc}" + ("_azar" if a.mezclar else "")

    inv = pd.read_csv(a.inventario); inv = inv[inv["clase"].isin(["anemico", "no_anemico"])]
    rep = B.un_representante_por_grupo(inv)
    y = (rep["clase"] == "anemico").astype(int).to_numpy(); g = rep["grupo_final"].to_numpy()
    if a.mezclar:
        y = np.random.default_rng(a.semilla).permutation(y)
    print(f"{len(rep)} grupos (anémicos {int(y.sum())}). Preparando imágenes…", flush=True)
    pares = [preparar(D.leer_rgba(r), a.tam, a.entrada, a.preproc) for r in rep["ruta"]]
    X = np.stack([p[0] for p in pares]); M = np.stack([p[1] for p in pares])

    t_ini = time.time()
    oof = np.zeros(len(y)); pred = np.zeros(len(y), bool); pliegues, fr_cam = [], []
    for f, (tr, te) in enumerate(StratifiedGroupKFold(a.folds, shuffle=True, random_state=a.semilla).split(X, y, g), 1):
        modelo, pv, yv, hist = entrenar(X[tr], y[tr], g[tr], a.tam, a.pesos, a.epocas, a.epocas_ajuste, a.semilla + f)
        u = B.umbral_para_sensibilidad(yv, pv, 0.85)                     # umbral elegido SOLO con validación
        oof[te] = modelo.predict(X[te], verbose=0).ravel(); pred[te] = oof[te] >= u
        m = B.metricas(y[te], oof[te], u)
        auc_f = roc_auc_score(y[te], oof[te]) if len(set(y[te])) == 2 else float("nan")
        if a.entrada == "color" and not a.mezclar:
            fr_cam += gradcam_fracciones(modelo, X[te], M[te], n=12, semilla=f)
        pliegues.append({"pliegue": f, "auc": float(auc_f), "sens": m["sens"], "esp": m["esp"], "umbral": u,
                         "n_test": int(len(te)), "epocas_fase1": len(hist["fase1_val_auc"]),
                         "epocas_fase2": len(hist.get("fase2_val_auc", []))})
        print(f"  pliegue {f}: AUC {auc_f:.3f}  sens {m['sens']:.3f}  esp {m['esp']:.3f}  (umbral {u:.3f})", flush=True)
        tf.keras.backend.clear_session()
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum()); fp = int((pred & (y == 0)).sum())
    res = {"nombre": nombre, "n_grupos": int(len(y)), "n_anemicos": int(y.sum()),
           "auc_oof": float(roc_auc_score(y, oof)), "auc_ic95": B.ic_bootstrap(y, oof),
           "sens_global": tp / max(tp + fn, 1), "esp_global": tn / max(tn + fp, 1),
           "sens_ic95": B.ic_wilson(tp, tp + fn), "esp_ic95": B.ic_wilson(tn, tn + fp),
           "exactitud": (tp + tn) / len(y), "precision": tp / max(tp + fp, 1),
           "matriz": {"tp": tp, "fn": fn, "tn": tn, "fp": fp}, "pliegues": pliegues,
           "gradcam_frac_conjuntiva": {"media": float(np.mean(fr_cam)), "n": len(fr_cam),
                                       "referencia_area": float((M > 0).mean())} if fr_cam else None,
           "minutos": (time.time() - t_ini) / 60, "ajustes": vars(a)}
    np.save(out / f"oof_{nombre}.npy", np.stack([y, oof]))

    if not a.sin_modelo_final and not a.mezclar and a.entrada == "color":
        print("Entrenando modelo final con todos los datos…", flush=True)
        modelo, pv, yv, _ = entrenar(X, y, g, a.tam, a.pesos, a.epocas, a.epocas_ajuste, a.semilla)
        res["umbral_final"] = B.umbral_para_sensibilidad(yv, pv, 0.85)
        modelo.save(out / f"{nombre}.keras")
        conv = tf.lite.TFLiteConverter.from_keras_model(modelo_inferencia(modelo))
        conv.optimizations = [tf.lite.Optimize.DEFAULT]; conv.target_spec.supported_types = [tf.float16]
        tfl = conv.convert(); (out / f"{nombre}.tflite").write_bytes(tfl)
        it = tf.lite.Interpreter(model_content=tfl); it.allocate_tensors()
        ent = it.get_input_details()[0]; sal = it.get_output_details()[0]
        t = []
        for i in range(30):
            t0 = time.perf_counter(); it.set_tensor(ent["index"], X[i:i + 1].astype(ent["dtype"])); it.invoke()
            it.get_tensor(sal["index"]); t.append(time.perf_counter() - t0)
        res["tflite_kb"] = len(tfl) / 1024; res["tflite_ms_mediana_cpu_pc"] = float(np.median(t) * 1000)
        if a.version:
            mdir = RAIZ / "modelos"; mdir.mkdir(exist_ok=True)
            shutil.copy(out / f"{nombre}.tflite", mdir / "modelo_anemia.tflite")
            meta = {"version": a.version, "preproc": a.preproc, "tam": a.tam, "umbral_final": res["umbral_final"],
                    "auc_oof": res["auc_oof"], "sens_global": res["sens_global"], "esp_global": res["esp_global"],
                    "datos": "CP-AnemiC (Ghana), un archivo por grupo/niño", "fecha": time.strftime("%Y-%m-%d")}
            (mdir / "modelo_anemia.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"Modelo {a.version} exportado a {mdir}")
    (out / f"resultados_{nombre}.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("ajustes", "pliegues")}, indent=2, default=str))


if __name__ == "__main__":
    main()
