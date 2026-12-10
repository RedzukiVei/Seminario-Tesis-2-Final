"""Calibración por dispositivo (sin etiquetas): puesta en marcha de un teléfono o cámara nueva.

La validación externa (v1.2.0) mostró que un modelo de color absoluto queda atado a la cámara con que se
entrenó (AUC 0.42 en otra cámara), y que estandarizar las 6 características con fotos del PROPIO dispositivo
recupera parte del desempeño (AUC 0.68 por sitio, Italia 0.87) usando una regresión logística, que se transfiere
mejor que el MLP (0.52). Flujo:

1. Se toman ≥ 20 fotos de conjuntiva con el dispositivo nuevo (de cualquier niño; NO hace falta la Hb).
2. Se guardan la media y la desviación de sus 6 características  ->  calibraciones/<dispositivo>.json
3. Al analizar: z = (f - media_disp) / de_disp ;  p = sigmoide(w · z + b)   (w, b entrenados con CP-AnemiC en z)

Supuesto: la mezcla de niños con y sin anemia de las fotos de calibración se parece a la de la población.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

MIN_FOTOS = 20          # recomendado (con 10 el AUC externo cae de 0.67 a ~0.66 con más variabilidad)
MIN_ABSOLUTO = 10


class ModeloCalibrable:
    """Regresión logística sobre las 6 características estandarizadas (archivo modelos/modelo_calibrable.json)."""

    def __init__(self, ruta: str | Path):
        d = json.loads(Path(ruta).read_text(encoding="utf-8"))
        self.w = np.asarray(d["coeficientes"], float)
        self.b = float(d["intercepto"])
        self.umbral = float(d["umbral"])
        self.ref_media = np.asarray(d["referencia_media"], float)
        self.ref_de = np.asarray(d["referencia_de"], float)
        self.meta = d

    def probabilidad(self, f: np.ndarray, calib: dict | None) -> np.ndarray:
        """f: (n, 6). Sin calibración se estandariza con las estadísticas de CP-AnemiC (la fuente de entrenamiento)."""
        f = np.atleast_2d(np.asarray(f, float))
        media = np.asarray(calib["media"], float) if calib else self.ref_media
        de = np.asarray(calib["de"], float) if calib else self.ref_de
        z = (f - media) / np.where(de > 0, de, 1.0)
        return 1.0 / (1.0 + np.exp(-(z @ self.w + self.b)))


def crear(caracteristicas: np.ndarray, dispositivo: str, notas: str = "") -> dict:
    """Crea la calibración de un dispositivo a partir de las características (n, 6) de sus fotos."""
    f = np.asarray(caracteristicas, float)
    f = f[~np.isnan(f).any(axis=1)]
    if len(f) < MIN_ABSOLUTO:
        raise ValueError(f"Se necesitan al menos {MIN_ABSOLUTO} fotos válidas (hay {len(f)}); se recomiendan {MIN_FOTOS}.")
    de = f.std(axis=0, ddof=1)
    if (de <= 1e-6).any():
        raise ValueError("Las fotos son demasiado parecidas entre sí (desviación ≈ 0): use fotos de niños distintos.")
    return {"dispositivo": dispositivo, "n_fotos": int(len(f)), "media": f.mean(axis=0).tolist(), "de": de.tolist(),
            "fecha": datetime.now().isoformat(timespec="seconds"), "notas": notas,
            "advertencia": None if len(f) >= MIN_FOTOS else f"Menos de {MIN_FOTOS} fotos: calibración poco estable."}


def _archivo(carpeta: Path, dispositivo: str) -> Path:
    nombre = re.sub(r"[^A-Za-z0-9_\-]+", "_", dispositivo.strip()) or "dispositivo"
    return Path(carpeta) / f"{nombre}.json"


def guardar(calib: dict, carpeta: str | Path) -> Path:
    carpeta = Path(carpeta); carpeta.mkdir(parents=True, exist_ok=True)
    ruta = _archivo(carpeta, calib["dispositivo"])
    ruta.write_text(json.dumps(calib, indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta


def listar(carpeta: str | Path) -> dict[str, dict]:
    carpeta = Path(carpeta)
    if not carpeta.exists():
        return {}
    out = {}
    for p in sorted(carpeta.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out[d["dispositivo"]] = d
        except (ValueError, KeyError):
            continue
    return out
