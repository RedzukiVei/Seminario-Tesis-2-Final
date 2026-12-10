"""Flujo completo del sistema (UC-01), independiente de la interfaz: lo usan la demo, la línea de comandos y las pruebas.

foto del ojo (o recorte) -> [segmentación LinkNet] -> recorte de conjuntiva -> control de calidad (RF12)
-> clasificación: MLP de color (sin calibrar) o logística calibrada al dispositivo -> resultado + insumos para XAI
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import calibracion as C
from .inferencia import PredictorTFLite, evaluar_calidad, preparar
from .segmentacion import Segmentador, parece_recorte

AREA_MIN_SEG = 0.005       # la conjuntiva segmentada debe ocupar al menos 0.5 % de la foto
CONFIANZA_MIN_SEG = 0.6    # probabilidad media dentro de la máscara


@dataclass
class Resultado:
    ok: bool
    motivo: str | None = None              # clave de texto i18n si no se pudo analizar
    modo_entrada: str = ""                 # «recorte» o «foto»
    recorte: np.ndarray | None = None      # BGRA de la conjuntiva
    mascara: np.ndarray | None = None      # máscara en la foto original (solo modo «foto»)
    confianza_seg: float | None = None
    calidad: object = None
    x: np.ndarray | None = None            # entrada del modelo (para LIME)
    mascara_x: np.ndarray | None = None
    probabilidad: float | None = None
    umbral: float | None = None
    riesgo_alto: bool | None = None
    modelo: str = ""
    caracteristicas: np.ndarray | None = None
    tiempos_ms: dict = field(default_factory=dict)


class Sistema:
    def __init__(self, modelos: str | Path, calibraciones: str | Path | None = None):
        M = Path(modelos)
        self.color = PredictorTFLite(M / "modelo_color.tflite", M / "modelo_color.json") \
            if (M / "modelo_color.tflite").exists() else None
        self.extractor = PredictorTFLite(M / "modelo_color_caracteristicas.tflite") \
            if (M / "modelo_color_caracteristicas.tflite").exists() else None
        self.calibrable = C.ModeloCalibrable(M / "modelo_calibrable.json") \
            if (M / "modelo_calibrable.json").exists() else None
        self.segmentador = Segmentador(M / "segmentacion.tflite", M / "segmentacion.json") \
            if (M / "segmentacion.tflite").exists() else None
        self.cnn = PredictorTFLite(M / "modelo_anemia.tflite", M / "modelo_anemia.json") \
            if (M / "modelo_anemia.tflite").exists() else None
        self.dir_calib = Path(calibraciones) if calibraciones else M.parent / "calibraciones"

    # ---------------------------------------------------------------- pasos
    def obtener_recorte(self, bgra: np.ndarray, res: Resultado) -> np.ndarray | None:
        if parece_recorte(bgra):
            res.modo_entrada = "recorte"
            return bgra
        res.modo_entrada = "foto"
        if self.segmentador is None:
            res.motivo = "sin_segmentador"
            return None
        t = time.perf_counter()
        mascara, recorte, conf = self.segmentador(bgra[..., :3])
        res.tiempos_ms["segmentacion"] = (time.perf_counter() - t) * 1000
        res.mascara, res.confianza_seg = mascara, conf
        if recorte is None or (mascara > 0).mean() < AREA_MIN_SEG or conf < CONFIANZA_MIN_SEG:
            res.motivo = "sin_conjuntiva"
            return None
        return recorte

    def _feat(self, x: np.ndarray) -> np.ndarray:
        """6 características de color con el extractor TFLite (devuelve 6 valores, no una probabilidad)."""
        it = self.extractor.it
        it.set_tensor(self.extractor.ent["index"], x[None].astype(np.float32)); it.invoke()
        return it.get_tensor(self.extractor.sal["index"])[0].astype(float)

    # ---------------------------------------------------------------- análisis
    def analizar(self, bgra: np.ndarray, calib: dict | None = None) -> Resultado:
        res = Resultado(ok=False)
        if self.color is None:
            res.motivo = "sin_modelo"
            return res
        recorte = self.obtener_recorte(bgra, res)
        if recorte is None:
            return res
        res.recorte = recorte
        res.calidad = evaluar_calidad(recorte, verificar_nitidez=res.modo_entrada == "foto")
        if not res.calidad.aceptable:
            res.motivo = "calidad_mala"
            return res
        t = time.perf_counter()
        x, mx = preparar(recorte, 224, "color", "ninguno", cv2.INTER_NEAREST)
        res.x, res.mascara_x = x, mx
        if calib is not None and self.calibrable is not None and self.extractor is not None:
            f = self._feat(x)
            res.caracteristicas = f
            res.probabilidad = float(self.calibrable.probabilidad(f, calib)[0])
            res.umbral = self.calibrable.umbral
            res.modelo = f"logistica_calibrada:{calib['dispositivo']}"
        else:
            res.probabilidad = float(self.color(x[None])[0])
            res.umbral = self.color.umbral
            res.modelo = f"mlp_color:{self.color.meta.get('version', '?')}"
        res.tiempos_ms["clasificacion"] = (time.perf_counter() - t) * 1000
        res.riesgo_alto = res.probabilidad >= res.umbral
        res.ok = True
        return res

    def predictor_lime(self, calib: dict | None):
        """Función lote -> probabilidad que usa el MISMO modelo que el análisis (para explicar con LIME)."""
        if calib is not None and self.calibrable is not None and self.extractor is not None:
            return lambda lote: np.array([self.calibrable.probabilidad(self._feat(x), calib)[0] for x in lote])
        return self.color

    # ---------------------------------------------------------------- calibración
    def crear_calibracion(self, imagenes_bgra: list[np.ndarray], dispositivo: str) -> tuple[dict, dict]:
        """Calibra con fotos (o recortes) del dispositivo. Devuelve (calibración, resumen de fotos usadas/descartadas)."""
        feats, resumen = [], {"usadas": 0, "sin_conjuntiva": 0, "calidad_mala": 0}
        for bgra in imagenes_bgra:
            r = Resultado(ok=False)
            rec = self.obtener_recorte(bgra, r)
            if rec is None:
                resumen["sin_conjuntiva"] += 1; continue
            if not evaluar_calidad(rec, verificar_nitidez=r.modo_entrada == "foto").aceptable:
                resumen["calidad_mala"] += 1; continue
            x, _ = preparar(rec, 224, "color", "ninguno", cv2.INTER_NEAREST)
            feats.append(self._feat(x)); resumen["usadas"] += 1
        calib = C.crear(np.array(feats) if feats else np.zeros((0, 6)), dispositivo)
        return calib, resumen

    def calibraciones(self) -> dict[str, dict]:
        return C.listar(self.dir_calib)

    def guardar_calibracion(self, calib: dict) -> Path:
        return C.guardar(calib, self.dir_calib)
