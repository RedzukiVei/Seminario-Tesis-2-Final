from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("tensorflow")
from anemia import calibracion as C  # noqa: E402
from anemia import segmentacion as S  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]


def _recorte(color=(90, 110, 200)):
    h, w = 60, 120
    img = np.zeros((h, w, 3), np.uint8)
    yy, xx = np.mgrid[:h, :w]
    m = ((xx - w / 2) ** 2 / (w / 2) ** 2 + (yy - h) ** 2 / (h * 0.9) ** 2 < 1) & (yy > h * 0.3)
    rng = np.random.default_rng(0)
    img[m] = np.clip(np.array(color) + rng.integers(-40, 41, (m.sum(), 3)), 1, 255)
    return np.dstack([img, np.full((h, w), 255, np.uint8)])


def test_parece_recorte_y_foto():
    assert S.parece_recorte(_recorte())
    foto = np.full((300, 400, 4), 180, np.uint8); foto[..., 3] = 255
    assert not S.parece_recorte(foto)


def test_posprocesar_toma_componente_mayor_y_rellena_huecos():
    p = np.zeros((64, 64), np.float32)
    p[10:30, 10:50] = 0.9; p[18:22, 25:30] = 0.1          # hueco (reflejo)
    p[50:53, 50:53] = 0.9                                   # mancha pequeña separada
    m = S.posprocesar(p, (128, 128))
    assert m.shape == (128, 128) and m[40, 55] == 255 and m[103, 103] == 0


def test_iou_dice():
    a = np.zeros((10, 10), np.uint8); a[:5] = 255
    b = np.zeros((10, 10), np.uint8); b[:5, :5] = 255
    assert S.iou(a, b) == pytest.approx(0.5) and S.dice(a, b) == pytest.approx(2 / 3)


def test_calibracion_crear_y_rechazos(tmp_path):
    rng = np.random.default_rng(1)
    f = rng.normal(50, 5, (25, 6))
    cal = C.crear(f, "Telefono A")
    assert cal["n_fotos"] == 25 and cal["advertencia"] is None
    ruta = C.guardar(cal, tmp_path)
    assert ruta.name == "Telefono_A.json" and "Telefono A" in C.listar(tmp_path)
    with pytest.raises(ValueError):
        C.crear(f[:5], "pocas")
    with pytest.raises(ValueError):
        C.crear(np.ones((15, 6)), "iguales")


def test_modelo_calibrable_desplazamiento_no_cambia_resultado_calibrado():
    ruta = RAIZ / "modelos" / "modelo_calibrable.json"
    if not ruta.exists():
        pytest.skip("modelo_calibrable.json no generado")
    M = C.ModeloCalibrable(ruta)
    rng = np.random.default_rng(2)
    f = rng.normal(M.ref_media, M.ref_de, (30, 6))
    p1 = M.probabilidad(f, C.crear(f, "a"))
    p2 = M.probabilidad(f + 10.0, C.crear(f + 10.0, "b"))   # misma población, otra cámara (sesgo de color)
    assert np.allclose(p1, p2)


def test_sistema_analiza_recorte():
    if not (RAIZ / "modelos" / "modelo_color.tflite").exists():
        pytest.skip("modelos no generados")
    from anemia.sistema import Sistema
    s = Sistema(RAIZ / "modelos")
    r = s.analizar(_recorte())
    assert r.ok and r.modo_entrada == "recorte" and 0 <= r.probabilidad <= 1
    if s.calibrable is not None and s.extractor is not None:
        rec = [_recorte((90 + 3 * k, 110 - k, 200 - 2 * k)) for k in range(12)]
        cal, resumen = s.crear_calibracion(rec, "prueba")
        assert resumen["usadas"] == 12
        r2 = s.analizar(_recorte(), cal)
        assert r2.ok and r2.modelo.startswith("logistica_calibrada")
