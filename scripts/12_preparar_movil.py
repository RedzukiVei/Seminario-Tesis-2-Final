"""Paso 12 – Copia a la app móvil (movil/assets) los modelos, los textos ES/QU y una foto de ejemplo.

Así la app y la demo usan exactamente los mismos modelos y textos. Ejecutar antes de compilar el APK:
    python scripts/12_preparar_movil.py
    cd movil && flutter build apk --release
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "servidor"))
from anemia import VERSION_MODELOS  # noqa: E402
from anemia.datos import decodificar_rgba  # noqa: E402
from servidor_sync import ARCHIVOS_MODELO  # noqa: E402



def main() -> None:
    A = RAIZ / "movil" / "assets"
    (A / "modelos").mkdir(parents=True, exist_ok=True)
    (A / "ejemplo").mkdir(parents=True, exist_ok=True)
    for n in ARCHIVOS_MODELO:
        shutil.copy2(RAIZ / "modelos" / n, A / "modelos" / n)
    (A / "modelos" / "version.txt").write_text(VERSION_MODELOS, encoding="utf-8")
    i18n = json.loads((RAIZ / "app" / "i18n.json").read_text(encoding="utf-8"))
    (A / "i18n.json").write_text(json.dumps(i18n, ensure_ascii=False, indent=1), encoding="utf-8")

    foto = RAIZ.parents[1] / "datos_externos" / "ejemplos" / "foto_italia_40.jpg"   # Eyes-defy-anemia, CC BY-SA 4.0
    bgr = decodificar_rgba(np.frombuffer(foto.read_bytes(), np.uint8))[..., :3]
    k = 1600 / max(bgr.shape[:2])
    bgr = cv2.resize(bgr, (round(bgr.shape[1] * k), round(bgr.shape[0] * k)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(A / "ejemplo" / "ojo_ejemplo.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    total = sum(f.stat().st_size for f in A.rglob("*") if f.is_file())
    print(f"Listo: {len(ARCHIVOS_MODELO)} archivos de modelo (v{VERSION_MODELOS}), textos y foto de ejemplo "
          f"({total / 1e6:.1f} MB en movil/assets).")


if __name__ == "__main__":
    main()
