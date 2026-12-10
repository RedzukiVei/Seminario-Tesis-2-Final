"""Preprocesamiento de imágenes de la conjuntiva palpebral (RF02).

Etapas: conversión a CIELab -> canal L* en escala de grises -> CLAHE -> AGT
(umbralado gaussiano adaptativo) para resaltar los vasos sanguíneos, más la
extracción de seis características colorimétricas.

Los valores por defecto (clip_limit, tamaño de bloque, constante) son puntos de
partida: deben ajustarse con las imágenes reales de Caylloma.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ResultadoPreprocesamiento:
    lab: np.ndarray            # imagen CIELab (uint8, formato OpenCV)
    gris: np.ndarray           # canal L* en escala de grises
    clahe: np.ndarray          # canal L* tras CLAHE
    agt: np.ndarray            # máscara binaria de vasos (0 o 255)
    caracteristicas: dict      # seis características colorimétricas


def cargar_imagen(ruta: str | Path) -> np.ndarray:
    """Lee una imagen en BGR. Lanza FileNotFoundError si no se puede leer."""
    img = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {ruta}")
    return img


def a_cielab(img_bgr: np.ndarray) -> np.ndarray:
    """Convierte una imagen BGR (uint8) a CIELab (uint8, escala de OpenCV)."""
    _validar_bgr(img_bgr)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)


def aplicar_clahe(gris: np.ndarray, clip_limit: float = 2.0,
                  tam_cuadricula: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Ecualización adaptativa de histograma con límite de contraste."""
    if gris.ndim != 2 or gris.dtype != np.uint8:
        raise ValueError("CLAHE requiere una imagen en escala de grises uint8")
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tam_cuadricula).apply(gris)


def umbral_gaussiano_adaptativo(gris: np.ndarray, tam_bloque: int = 11,
                                constante: float = 2.0) -> np.ndarray:
    """Umbralado gaussiano adaptativo (AGT). Devuelve una máscara 0/255."""
    if tam_bloque < 3 or tam_bloque % 2 == 0:
        raise ValueError("tam_bloque debe ser impar y mayor o igual a 3")
    return cv2.adaptiveThreshold(gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, tam_bloque, constante)


def extraer_caracteristicas(img_bgr: np.ndarray, mascara: np.ndarray | None = None) -> dict:
    """Seis características: medias de L*, a*, b*, rojo, verde y su diferencia.

    L* se reporta en 0-100 y a*, b* en su escala CIELab habitual (centradas en 0).
    Si se entrega una máscara, solo se consideran sus píxeles.
    """
    _validar_bgr(img_bgr)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    sel = np.ones(img_bgr.shape[:2], bool) if mascara is None else mascara > 0
    if not sel.any():
        raise ValueError("La máscara no contiene píxeles")
    b, g, r = (img_bgr[..., i][sel].astype(np.float32).mean() for i in range(3))
    return {
        "media_L": float(lab[..., 0][sel].mean()),
        "media_a": float(lab[..., 1][sel].mean()),
        "media_b": float(lab[..., 2][sel].mean()),
        "media_R": float(r),
        "media_G": float(g),
        "diferencia_R_G": float(r - g),
    }


def preprocesar(img_bgr: np.ndarray, mascara: np.ndarray | None = None,
                clip_limit: float = 2.0, tam_bloque: int = 11,
                constante: float = 2.0) -> ResultadoPreprocesamiento:
    """Pipeline completo. La máscara (p. ej. de LinkNet) limita el análisis a la conjuntiva."""
    lab = a_cielab(img_bgr)
    gris = lab[..., 0].copy()
    if mascara is not None:
        if mascara.shape != gris.shape:
            raise ValueError("La máscara debe tener el mismo tamaño que la imagen")
        mascara = (mascara > 0).astype(np.uint8) * 255
        gris = cv2.bitwise_and(gris, gris, mask=mascara)
    realzada = aplicar_clahe(gris, clip_limit)
    agt = umbral_gaussiano_adaptativo(realzada, tam_bloque, constante)
    if mascara is not None:
        agt = cv2.bitwise_and(agt, agt, mask=mascara)
    return ResultadoPreprocesamiento(lab, gris, realzada, agt,
                                     extraer_caracteristicas(img_bgr, mascara))


def _validar_bgr(img: np.ndarray) -> None:
    if img is None or img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("Se espera una imagen BGR uint8 de forma (alto, ancho, 3)")
