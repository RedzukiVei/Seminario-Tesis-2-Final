import numpy as np
import cv2
import pytest
from anemia import datos as D


@pytest.mark.parametrize("nombre,clase,num,sufijo,copia,orig", [
    ("Anemic-001.png", "anemico", "1", "", 0, True),
    ("Anemic-001 (10).png", "anemico", "1", "", 10, False),
    ("Anemic-001FV (3).png", "anemico", "1", "FV", 3, False),
    ("Anemic-001RA.png", "anemico", "1", "RA", 0, False),
    ("Anemic-218 (6) - Copy.png", "anemico", "218", "", 6, False),
    ("Non-anemic-012.png", "no_anemico", "12", "", 0, True),
    ("NonAnemic-007RA (2).png", "no_anemico", "7", "RA", 2, False),
])
def test_parsear_nombre(nombre, clase, num, sufijo, copia, orig):
    r = D.parsear_nombre(nombre)
    assert (r["clase"], r["num"], r["sufijo"], r["n_copia"], r["es_original"]) == (clase, num, sufijo, copia, orig)


@pytest.mark.parametrize("nombre,serie,num,orig", [
    ("Anemic-Conj-001.png", "anemic-conj", "1", True),
    ("Anemic-Conj-N-0012.png", "anemic-conj-n", "1", False),
    ("Anemic-Conj-N-001R.png", "anemic-conj-n", "1", False),
    ("Non-anemic-Con-001 (4).png", "non-anemic-con", "1", False),
    ("Anemic-001.png", "anemic", "1", True),
])
def test_series_distintas_no_se_confunden(nombre, serie, num, orig):
    r = D.parsear_nombre(nombre)
    assert (r["serie"], r["num"], r["es_original"]) == (serie, num, orig)


def test_nombre_irregular():
    assert D.parsear_nombre("foto.png")["nombre_irregular"]


def _imagen(semilla, w=60, h=40):
    rng = np.random.default_rng(semilla)
    img = rng.integers(40, 255, (h, w, 3), dtype=np.uint8)
    img[:5] = 0  # fondo negro
    return img


def test_mascara_fondo_negro():
    bgra = np.dstack([_imagen(1), np.full((40, 60), 255, np.uint8)])
    bgr, m = D.bgr_y_mascara(bgra)
    assert m[:5].max() == 0 and m[10:].min() == 255


def test_mascara_alfa():
    bgra = np.dstack([_imagen(1), np.full((40, 60), 255, np.uint8)])
    bgra[:, :30, 3] = 0
    _, m = D.bgr_y_mascara(bgra)
    assert m[:, :30].max() == 0 and m[:, 30:].min() == 255


def test_dhash_invariante_a_reflejos():
    img = _imagen(2)
    assert D.dhash_canonico(img) == D.dhash_canonico(cv2.flip(img, 1)) == D.dhash_canonico(cv2.flip(img, 0))


def test_agrupar_fusiona_copias_y_casi_duplicados():
    a, b = _imagen(3), _imagen(4)
    ruido = a.copy(); ruido[10, 10] = (ruido[10, 10] // 2)
    imgs = [a, cv2.flip(a, 1), ruido, b]
    nino = ["x|1", "x|2", "x|3", "x|4"]               # números distintos, pero 0,1,2 son la misma foto
    pix = [D.huella_pixeles(i) for i in imgs]
    dh = [D.dhash_canonico(i) for i in imgs]
    g = D.agrupar(nino, pix, dh, umbral_hamming=4)
    assert g[0] == g[1] == g[2] and g[3] != g[0]


def test_agrupar_por_nino_aunque_las_fotos_difieran():
    imgs = [_imagen(5), _imagen(6)]
    g = D.agrupar(["a|1", "a|1"], [D.huella_pixeles(i) for i in imgs], [D.dhash_canonico(i) for i in imgs])
    assert g[0] == g[1]
