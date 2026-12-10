import numpy as np
import pytest

from anemia.preprocesamiento import (a_cielab, aplicar_clahe, cargar_imagen, extraer_caracteristicas,
                                     preprocesar, umbral_gaussiano_adaptativo)


@pytest.fixture
def img():
    rng = np.random.default_rng(1)
    base = np.full((80, 120, 3), (120, 120, 200), np.uint8)
    return np.clip(base + rng.integers(-6, 7, base.shape), 0, 255).astype(np.uint8)


def test_cielab_conserva_forma_y_tipo(img):
    lab = a_cielab(img)
    assert lab.shape == img.shape and lab.dtype == np.uint8


def test_clahe_aumenta_el_contraste():
    rng = np.random.default_rng(2)
    gris = np.clip(rng.normal(120, 3, (64, 64)), 0, 255).astype(np.uint8)  # bajo contraste
    assert aplicar_clahe(gris).std() > gris.std()


def test_agt_devuelve_mascara_binaria(img):
    agt = umbral_gaussiano_adaptativo(a_cielab(img)[..., 0])
    assert set(np.unique(agt)) <= {0, 255}


def test_agt_rechaza_bloque_par(img):
    with pytest.raises(ValueError):
        umbral_gaussiano_adaptativo(a_cielab(img)[..., 0], tam_bloque=10)


def test_caracteristicas_y_rangos(img):
    c = extraer_caracteristicas(img)
    assert set(c) == {"media_L", "media_a", "media_b", "media_R", "media_G", "diferencia_R_G"}
    assert 0 <= c["media_L"] <= 100
    assert c["diferencia_R_G"] == pytest.approx(c["media_R"] - c["media_G"])


def test_mascara_limita_el_analisis(img):
    mascara = np.zeros(img.shape[:2], np.uint8)
    mascara[20:60, 30:90] = 255
    r = preprocesar(img, mascara)
    assert r.agt[mascara == 0].max() == 0


def test_mascara_de_otro_tamano_falla(img):
    with pytest.raises(ValueError):
        preprocesar(img, np.zeros((10, 10), np.uint8))


def test_imagen_invalida_falla():
    with pytest.raises(ValueError):
        a_cielab(np.zeros((10, 10), np.uint8))


def test_archivo_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        cargar_imagen(tmp_path / "no_existe.jpg")
