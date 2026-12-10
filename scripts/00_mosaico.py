"""Paso 0 – Mosaico de muestra por clase (inspección visual del dataset).

    python scripts/00_mosaico.py --datos .. --salida resultados/figuras
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from anemia import datos as D  # noqa: E402


def mosaico(rutas, lado=128, columnas=8):
    celdas = []
    for r in rutas:
        bgr, _ = D.bgr_y_mascara(D.leer_rgba(r))
        h, w = bgr.shape[:2]; s = lado / max(h, w)
        peq = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        c = np.full((lado, lado, 3), 255, np.uint8)
        y0, x0 = (lado - peq.shape[0]) // 2, (lado - peq.shape[1]) // 2
        c[y0:y0 + peq.shape[0], x0:x0 + peq.shape[1]] = peq
        celdas.append(c)
    while len(celdas) % columnas:
        celdas.append(np.full((lado, lado, 3), 255, np.uint8))
    filas = [np.hstack(celdas[i:i + columnas]) for i in range(0, len(celdas), columnas)]
    return np.vstack(filas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True)
    ap.add_argument("--salida", default="resultados/figuras")
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    rutas = [r for r in D.listar_imagenes(a.datos) if "codigo_tesis" not in r.parts]
    for clase in ("anemico", "no_anemico"):
        orig = [r for r in rutas if (i := D.parsear_nombre(r.name))["clase"] == clase and i["es_original"]]
        random.Random(0).shuffle(orig)
        img = mosaico(orig[:a.n])
        cv2.imencode(".png", img)[1].tofile(str(out / f"mosaico_{clase}.png"))
        print(clase, len(orig), "originales ->", out / f"mosaico_{clase}.png")


if __name__ == "__main__":
    main()
