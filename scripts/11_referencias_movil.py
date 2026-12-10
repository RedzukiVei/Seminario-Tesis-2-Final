"""Paso 11 – Datos de referencia para verificar que la app móvil (Dart) reproduce el pipeline de Python.

Escribe en movil/test/referencias/:
- prob_seg.bin: probabilidad de la segmentación (320×320 float32) de una foto de ejemplo;
- mascara.png: máscara que produce posprocesar() con esa probabilidad, al tamaño de la foto;
- recorte.png: recorte BGRA de la conjuntiva (sin pérdida);
- esperado.json: tamaño de la foto, calidad del recorte, 6 características y probabilidad del modelo de color.
Las pruebas de Dart parten de estos archivos (las pruebas no pueden ejecutar TFLite), así que comparan
el pos- y preprocesamiento exactos, no la inferencia.

    python scripts/11_referencias_movil.py [--foto datos_externos/ejemplos/foto_italia_40.jpg]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from anemia.datos import decodificar_rgba  # noqa: E402
from anemia.inferencia import PredictorTFLite, evaluar_calidad, preparar  # noqa: E402
from anemia.segmentacion import Segmentador, a_entrada, posprocesar, recorte_bgra  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--foto", default=str(RAIZ.parents[1] / "datos_externos" / "ejemplos" / "foto_italia_40.jpg"))
    ap.add_argument("--lado", type=int, default=1000, help="la foto se reduce a este lado mayor (archivo liviano)")
    a = ap.parse_args()
    out = RAIZ / "movil" / "test" / "referencias"
    out.mkdir(parents=True, exist_ok=True)

    bgra = decodificar_rgba(np.frombuffer(Path(a.foto).read_bytes(), np.uint8))
    h, w = bgra.shape[:2]
    k = a.lado / max(h, w)
    bgr = cv2.resize(bgra[..., :3], (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "foto.png"), bgr)

    M = RAIZ / "modelos"
    seg = Segmentador(M / "segmentacion.tflite", M / "segmentacion.json")
    prob = seg.probabilidad(bgr).astype("<f4")
    prob.tofile(out / "prob_seg.bin")
    mascara = posprocesar(prob, bgr.shape[:2], seg.umbral)
    cv2.imwrite(str(out / "mascara.png"), mascara)
    sel = cv2.resize(mascara, (seg.tam, seg.tam), interpolation=cv2.INTER_NEAREST) > 0
    recorte = recorte_bgra(bgr, mascara)
    cv2.imwrite(str(out / "recorte.png"), recorte)

    cal = evaluar_calidad(recorte, verificar_nitidez=True)
    x, _ = preparar(recorte, 224, "color", "ninguno", cv2.INTER_NEAREST)
    extractor = PredictorTFLite(M / "modelo_color_caracteristicas.tflite")
    it = extractor.it
    it.set_tensor(extractor.ent["index"], x[None].astype(np.float32)); it.invoke()
    feats = it.get_tensor(extractor.sal["index"])[0].tolist()
    color = PredictorTFLite(M / "modelo_color.tflite", M / "modelo_color.json")
    esperado = {
        "foto": Path(a.foto).name, "ancho": bgr.shape[1], "alto": bgr.shape[0], "umbral_seg": seg.umbral,
        "confianza": float(prob[sel].mean()), "area_mascara": float((mascara > 0).mean()),
        "recorte_ancho": recorte.shape[1], "recorte_alto": recorte.shape[0],
        "calidad": {"brillo": cal.brillo, "nitidez": cal.nitidez, "fraccion": cal.fraccion_conjuntiva,
                    "aceptable": cal.aceptable},
        "caracteristicas": feats, "prob_color": float(color(x[None])[0]), "umbral_color": color.umbral,
        "suma_entrada_224": float(x.sum()), "pixeles_conjuntiva_224": int((x.max(axis=2) > 8).sum()),
    }
    # foto pequeña (127 px): la entrada de la segmentación AMPLÍA la imagen; INTER_AREA amplía distinto de como reduce
    peq = cv2.resize(bgr, (127, round(127 * bgr.shape[0] / bgr.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "pequena.png"), peq)
    a_entrada(peq, seg.tam).astype(np.uint8).tofile(out / "pequena_entrada.bin")
    (out / "esperado.json").write_text(json.dumps(esperado, indent=2), encoding="utf-8")
    print(json.dumps(esperado, indent=2))


if __name__ == "__main__":
    main()
