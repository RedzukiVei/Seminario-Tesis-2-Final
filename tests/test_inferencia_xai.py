import numpy as np
import pytest

from anemia import xai
from anemia.inferencia import evaluar_calidad, preparar


def _recorte(h=60, w=120, color=(90, 110, 200), textura=True):
    """Recorte sintético tipo CP-AnemiC: media luna de color sobre fondo negro, BGRA."""
    img = np.zeros((h, w, 3), np.uint8)
    yy, xx = np.mgrid[:h, :w]
    mascara = ((xx - w / 2) ** 2 / (w / 2) ** 2 + (yy - h) ** 2 / (h * 0.9) ** 2 < 1) & (yy > h * 0.3)
    img[mascara] = color
    if textura:
        rng = np.random.default_rng(0)
        ruido = rng.integers(-40, 41, img.shape)
        img = np.where(mascara[..., None], np.clip(img + ruido, 1, 255), 0).astype(np.uint8)
    return np.dstack([img, np.full((h, w), 255, np.uint8)]), mascara


def test_preparar_forma_y_rango():
    bgra, _ = _recorte()
    x, m = preparar(bgra, tam=96)
    assert x.shape == (96, 96, 3) and x.dtype == np.float32 and m.shape == (96, 96)
    assert 0 <= x.min() and x.max() <= 255


def test_preparar_fondo_queda_negro_con_clahe():
    bgra, _ = _recorte()
    x, m = preparar(bgra, tam=96, preproc="clahe")
    import cv2
    lejos = cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0      # fondo lejos del borde (el resize suaviza bordes)
    assert x[lejos].max() == 0


def test_preparar_silueta_no_tiene_color():
    bgra, _ = _recorte()
    x, _ = preparar(bgra, tam=64, entrada="silueta")
    assert np.allclose(x[..., 0], x[..., 1]) and np.allclose(x[..., 1], x[..., 2])   # sin información de color


def test_calidad_acepta_recorte_normal():
    bgra, _ = _recorte()
    assert evaluar_calidad(bgra).aceptable


def test_calidad_rechaza_oscura_y_borrosa():
    bgra, _ = _recorte(color=(8, 9, 12), textura=False)
    c = evaluar_calidad(bgra)
    assert not c.aceptable and "motivo_oscura" in c.motivos and "motivo_borrosa" in c.motivos


def test_fraccion_en_conjuntiva():
    m = np.zeros((10, 10), np.uint8); m[:, :5] = 255
    mapa = np.zeros((10, 10)); mapa[:, :5] = 1.0
    assert xai.fraccion_en_conjuntiva(mapa, m) == pytest.approx(1.0)
    mapa[:, 5:] = 1.0
    assert xai.fraccion_en_conjuntiva(mapa, m) == pytest.approx(0.5)


def test_superponer_conserva_forma():
    rgb = np.zeros((20, 20, 3), np.uint8)
    assert xai.superponer(rgb, np.random.default_rng(0).random((20, 20))).shape == (20, 20, 3)
