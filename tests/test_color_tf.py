import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
from anemia import color_tf  # noqa: E402
from anemia.preprocesamiento import extraer_caracteristicas  # noqa: E402


def test_caracteristicas_tf_coinciden_con_opencv():
    rng = np.random.default_rng(0)
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[16:48, 8:56] = rng.integers(60, 230, (32, 48, 3))
    bgr = rgb[..., ::-1].copy()
    mascara = (rgb.max(axis=2) > 8).astype(np.uint8) * 255
    ref = extraer_caracteristicas(bgr, mascara)
    tf_ = color_tf.caracteristicas_tf(rgb[None].astype(np.float32), paso=1).numpy()[0]
    esperado = [ref[k] for k in ("media_L", "media_a", "media_b", "media_R", "media_G", "diferencia_R_G")]
    assert np.allclose(tf_, esperado, atol=0.6)          # OpenCV cuantiza Lab a 8 bits


def test_imagen_negra_no_falla():
    out = color_tf.caracteristicas_tf(np.zeros((1, 16, 16, 3), np.float32)).numpy()
    assert np.isfinite(out).all()


def test_submuestreo_casi_no_cambia_las_medias():
    yy, xx = np.mgrid[:128, :128]
    rgb = np.zeros((128, 128, 3), np.float32)
    rgb[20:110, 10:120, 0] = 150 + 40 * np.sin(xx[20:110, 10:120] / 9)   # textura suave, como una conjuntiva
    rgb[20:110, 10:120, 1] = 90 + 20 * np.cos(yy[20:110, 10:120] / 7)
    rgb[20:110, 10:120, 2] = 100
    completo = color_tf.caracteristicas_tf(rgb[None], paso=1).numpy()[0]
    sub = color_tf.caracteristicas_tf(rgb[None], paso=2).numpy()[0]
    assert np.allclose(completo, sub, atol=1.0)
