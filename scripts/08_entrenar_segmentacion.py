"""Paso 8 – Segmentación de la conjuntiva palpebral (RF03, CP-02) con LinkNet + MobileNetV2.

    python scripts/08_entrenar_segmentacion.py --eyes-defy "C:/ruta/dataset anemia" --version v1.3.0
Datos: Eyes-defy-anemia (fotos completas del ojo + máscara palpebral hecha a mano; 1 foto por paciente).
Evaluación: validación cruzada de 5 particiones por paciente (estratificada por país): IoU y Dice (CP-02 exige
IoU ≥ 0.80) y efecto aguas abajo (características de color con máscara automática vs manual).
Exporta modelos/segmentacion.tflite + modelos/segmentacion.json.
"""
from __future__ import annotations

import argparse
import glob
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
from sklearn.model_selection import StratifiedKFold  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from anemia import datos as D  # noqa: E402
from anemia import segmentacion as S  # noqa: E402
from anemia.preprocesamiento import extraer_caracteristicas  # noqa: E402

_spec = importlib.util.spec_from_file_location("externa", Path(__file__).resolve().parent / "07_validacion_externa.py")
EX = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(EX)
COLOR = ["media_L", "media_a", "media_b", "media_R", "media_G", "diferencia_R_G"]


def cargar(raiz: Path, cache: Path):
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["Y"], z["fotos"], z["mascaras"], pd.DataFrame(list(z["meta"]))
    X, Y, fotos, mascaras, meta = [], [], [], [], []
    for pais in ("Italy", "India"):
        carpeta = next(p for p in raiz.rglob(pais) if p.is_dir())
        hb = EX.leer_planilla(next(iter(sorted(carpeta.glob("*.xls*"))))).set_index("num")
        for sub in sorted(carpeta.iterdir(), key=lambda p: (len(p.name), p.name)):
            if not sub.is_dir():
                continue
            jpg = sorted(sub.glob("*.jpg")); pal = [p for p in sub.glob("*palpebral.png") if "forniceal" not in p.name.lower()]
            if len(jpg) != 1 or len(pal) != 1:
                continue
            foto = D.leer_rgba(jpg[0])[..., :3]                       # con orientación EXIF (alinea con la máscara)
            _, m = D.bgr_y_mascara(D.normalizar_fondo(D.leer_rgba(pal[0])))
            foto = cv2.resize(foto, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
            media = (m.shape[1] // 2, m.shape[0] // 2)                # media resolución para evaluar (≈ 400×534)
            fotos.append(cv2.resize(foto, media, interpolation=cv2.INTER_AREA))
            mascaras.append(cv2.resize(m, media, interpolation=cv2.INTER_NEAREST))
            X.append(S.a_entrada(foto)); Y.append(cv2.resize(m, (S.TAM, S.TAM), interpolation=cv2.INTER_NEAREST) > 0)
            num = int(sub.name) if sub.name.isdigit() else -1
            r = hb.loc[num] if num in hb.index else None
            meta.append({"pais": pais, "id": f"{pais}-{sub.name}",
                         "hb": float(r["hb"]) if r is not None and pd.notna(r["hb"]) else np.nan,
                         "sexo": r["sexo"] if r is not None else np.nan})
    X = np.stack(X).astype(np.float32); Y = np.stack(Y)[..., None].astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, Y=Y, fotos=np.array(fotos, dtype=object), mascaras=np.array(mascaras, dtype=object),
                        meta=np.array(meta, dtype=object))
    return X, Y, np.array(fotos, dtype=object), np.array(mascaras, dtype=object), pd.DataFrame(meta)


def aumentar(x, y):
    """Aumentación: reflejo, zoom/recorte y variación de luz y color (robustez a cámaras distintas)."""
    if tf.random.uniform(()) > 0.5:
        x, y = tf.image.flip_left_right(x), tf.image.flip_left_right(y)
    esc = tf.random.uniform((), 0.85, 1.0)
    lado = tf.cast(esc * S.TAM, tf.int32)
    xy = tf.image.random_crop(tf.concat([x, y], -1), (lado, lado, 4))
    xy = tf.image.resize(xy, (S.TAM, S.TAM))
    x, y = xy[..., :3], tf.cast(xy[..., 3:] > 0.5, tf.float32)
    x = tf.image.random_brightness(x, 25.0)
    x = tf.image.random_contrast(x, 0.8, 1.2)
    x = tf.image.random_saturation(x, 0.8, 1.2)
    return tf.clip_by_value(x, 0, 255), y


def entrenar(X, Y, ep1, ep2, semilla, lote=8):
    tf.keras.utils.set_random_seed(semilla)
    modelo, codif = S.construir_linknet()
    ds = (tf.data.Dataset.from_tensor_slices((X, Y)).shuffle(len(X), seed=semilla)
          .map(aumentar, num_parallel_calls=tf.data.AUTOTUNE).batch(lote).prefetch(2))
    codif.trainable = False
    modelo.compile(tf.keras.optimizers.Adam(1e-3), S.perdida_bce_dice)
    modelo.fit(ds, epochs=ep1, verbose=0)
    if ep2:
        codif.trainable = True
        modelo.compile(tf.keras.optimizers.Adam(1e-4), S.perdida_bce_dice)
        modelo.fit(ds, epochs=ep2, verbose=0)
    return modelo


def evaluar(modelo, X, fotos, mascaras, umbral=0.5):
    prob = modelo.predict(X, verbose=0, batch_size=8)[..., 0]
    ious, dices, auto = [], [], []
    for p, f, m in zip(prob, fotos, mascaras):
        mm = S.posprocesar(p, m.shape, umbral)
        ious.append(S.iou(mm, m)); dices.append(S.dice(mm, m)); auto.append(mm)
    return ious, dices, auto


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eyes-defy", type=Path, required=True)
    ap.add_argument("--epocas", type=int, default=12, help="épocas con el codificador congelado")
    ap.add_argument("--epocas-ajuste", type=int, default=12, help="épocas con todo el modelo")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--version", default=None)
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados")
    a = ap.parse_args()
    X, Y, fotos, mascaras, meta = cargar(a.eyes_defy, RAIZ / "resultados" / "cache" / f"segmentacion_{S.TAM}.npz")
    print(f"{len(X)} fotos con máscara ({meta['pais'].value_counts().to_dict()})", flush=True)

    t0 = time.time(); ious = np.zeros(len(X)); dices = np.zeros(len(X)); auto = [None] * len(X)
    for f, (tr, te) in enumerate(StratifiedKFold(a.folds, shuffle=True, random_state=0).split(X, meta["pais"]), 1):
        modelo = entrenar(X[tr], Y[tr], a.epocas, a.epocas_ajuste, f)
        i, dd, au = evaluar(modelo, X[te], fotos[te], mascaras[te])
        ious[te], dices[te] = i, dd
        for k, idx in enumerate(te):
            auto[idx] = au[k]
        print(f"  pliegue {f}: IoU {np.mean(i):.3f}  Dice {np.mean(dd):.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        tf.keras.backend.clear_session()

    # Efecto aguas abajo: color con máscara automática (fuera de pliegue) vs manual
    feats = lambda foto, m: [extraer_caracteristicas(foto, m)[c] if (m > 0).any() else np.nan for c in COLOR]
    Fm = np.array([feats(f, m) for f, m in zip(fotos, mascaras)])
    Fa = np.array([feats(f, m) for f, m in zip(fotos, auto)])
    ok = ~np.isnan(Fa).any(1)
    corr = {c: float(np.corrcoef(Fm[ok, j], Fa[ok, j])[0, 1]) for j, c in enumerate(COLOR)}
    res = {"n": int(len(X)), "iou_media": float(ious.mean()), "iou_mediana": float(np.median(ious)),
           "iou_p10": float(np.percentile(ious, 10)), "dice_media": float(dices.mean()),
           "fraccion_iou_ge_0.80": float((ious >= 0.80).mean()),
           "iou_por_pais": {p: float(ious[meta["pais"] == p].mean()) for p in meta["pais"].unique()},
           "correlacion_color_auto_vs_manual": corr, "fallas_sin_mascara": int((~ok).sum())}
    lab = meta["hb"].notna().to_numpy() & ok
    if lab.sum() > 20:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import cross_val_predict
        y = np.array([int(h < EX.UMBRAL_OMS.get(s, 12.0)) for h, s in zip(meta["hb"][lab], meta["sexo"][lab])])
        rf = lambda: RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=-1)
        auc = lambda F: float(np.mean([roc_auc_score(y, cross_val_predict(rf(), F, y, cv=StratifiedKFold(
            5, shuffle=True, random_state=s), method="predict_proba")[:, 1]) for s in range(5)]))
        res["auc_color_mascara_manual"] = auc(Fm[lab]); res["auc_color_mascara_automatica"] = auc(Fa[lab])
    a.salida.mkdir(parents=True, exist_ok=True)
    np.save(a.salida / "iou_segmentacion.npy", ious)
    for k in sorted(np.argsort(ious)[:3].tolist() + np.argsort(ious)[-3:].tolist()):     # 3 peores y 3 mejores
        f = fotos[k].copy(); cont = lambda m, col: cv2.drawContours(f, cv2.findContours(
            (m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, col, 3)
        cont(mascaras[k], (0, 255, 0)); cont(auto[k], (0, 0, 255))
        cv2.putText(f, f"IoU {ious[k]:.2f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        (a.salida / "figuras" / "segmentacion").mkdir(parents=True, exist_ok=True)
        cv2.imencode(".png", f)[1].tofile(str(a.salida / "figuras" / "segmentacion" / f"{meta['id'][k]}.png"))

    print("Entrenando modelo final con todas las fotos…", flush=True)
    modelo = entrenar(X, Y, a.epocas, a.epocas_ajuste, 0)
    conv = tf.lite.TFLiteConverter.from_keras_model(modelo)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]; conv.target_spec.supported_types = [tf.float16]
    tfl = conv.convert()
    it = tf.lite.Interpreter(model_content=tfl); it.allocate_tensors()
    e, s_ = it.get_input_details()[0], it.get_output_details()[0]; t = []
    for i in range(10):
        t1 = time.perf_counter(); it.set_tensor(e["index"], X[i:i + 1]); it.invoke(); it.get_tensor(s_["index"])
        t.append(time.perf_counter() - t1)
    res.update({"tflite_kb": len(tfl) / 1024, "tflite_ms_mediana_cpu_pc": float(np.median(t) * 1000),
                "minutos": (time.time() - t0) / 60, "ajustes": {k: str(v) for k, v in vars(a).items()}})
    if a.version:
        mdir = RAIZ / "modelos"; mdir.mkdir(exist_ok=True)
        (mdir / "segmentacion.tflite").write_bytes(tfl)
        (mdir / "segmentacion.json").write_text(json.dumps({
            "version": a.version, "tam": S.TAM, "umbral": 0.5, "iou_cv": res["iou_media"], "dice_cv": res["dice_media"],
            "datos": "Eyes-defy-anemia (adultos, Italia e India; captura con dispositivo de aumento)",
            "fecha": time.strftime("%Y-%m-%d")}, indent=2), encoding="utf-8")
        print("Exportado modelos/segmentacion.tflite", a.version)
    (a.salida / "resultados_segmentacion.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "ajustes"}, indent=2))


if __name__ == "__main__":
    main()
