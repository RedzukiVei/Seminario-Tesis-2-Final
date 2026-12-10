"""Paso 10 – Analizar imágenes desde la línea de comandos (mismo flujo que la demo, sin interfaz).

    python scripts/10_analizar.py foto1.jpg foto2.png [--dispositivo "Telefono posta X"]
    python scripts/10_analizar.py --calibrar "Telefono posta X" carpeta_con_20_fotos/
Acepta fotos completas del ojo (se segmentan automáticamente) o recortes de conjuntiva con fondo negro/transparente.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from anemia import datos as D  # noqa: E402
from anemia.sistema import Sistema  # noqa: E402


def expandir(rutas):
    for r in map(Path, rutas):
        yield from (D.listar_imagenes(r) if r.is_dir() else [r])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("imagenes", nargs="+", help="archivos o carpetas")
    ap.add_argument("--dispositivo", default=None, help="usar la calibración guardada de este dispositivo")
    ap.add_argument("--calibrar", default=None, metavar="NOMBRE", help="crear la calibración de un dispositivo con las imágenes")
    a = ap.parse_args()
    s = Sistema(RAIZ / "modelos", RAIZ / "calibraciones")
    imgs = list(expandir(a.imagenes))
    if a.calibrar:
        cal, resumen = s.crear_calibracion([D.leer_rgba(p) for p in imgs], a.calibrar)
        print(json.dumps({"guardado_en": str(s.guardar_calibracion(cal)), **resumen,
                          "advertencia": cal.get("advertencia")}, indent=2, ensure_ascii=False))
        return
    calib = s.calibraciones().get(a.dispositivo) if a.dispositivo else None
    if a.dispositivo and calib is None:
        raise SystemExit(f"No existe la calibración «{a.dispositivo}». Disponibles: {list(s.calibraciones())}")
    for p in imgs:
        r = s.analizar(D.leer_rgba(p), calib)
        out = {"imagen": p.name, "ok": r.ok, "modo": r.modo_entrada}
        if r.ok:
            out.update({"riesgo_alto": bool(r.riesgo_alto), "probabilidad": round(r.probabilidad, 3),
                        "umbral": round(r.umbral, 3), "modelo": r.modelo,
                        "ms": {k: round(v, 1) for k, v in r.tiempos_ms.items()}})
            if r.confianza_seg is not None:
                out["confianza_segmentacion"] = round(r.confianza_seg, 3)
        else:
            out["motivo"] = r.motivo
        print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
