import pytest

from anemia.division import dividir_por_nino


def _registros(n_ninos=20, fotos=3):
    return [{"id_nino": f"N{i:03d}", "foto": f"{i}_{j}.jpg"} for i in range(n_ninos) for j in range(fotos)]


def test_ningun_nino_en_dos_conjuntos():
    partes = dividir_por_nino(_registros())
    ids = {k: {r["id_nino"] for r in v} for k, v in partes.items()}
    assert not (ids["entrenamiento"] & ids["validacion"])
    assert not (ids["entrenamiento"] & ids["prueba"])
    assert not (ids["validacion"] & ids["prueba"])


def test_no_se_pierden_registros():
    regs = _registros()
    assert sum(len(v) for v in dividir_por_nino(regs).values()) == len(regs)


def test_es_reproducible_con_la_misma_semilla():
    assert dividir_por_nino(_registros(), semilla=7) == dividir_por_nino(_registros(), semilla=7)


def test_pocos_ninos_falla():
    with pytest.raises(ValueError):
        dividir_por_nino(_registros(n_ninos=2))


def test_proporciones_invalidas_fallan():
    with pytest.raises(ValueError):
        dividir_por_nino(_registros(), proporciones=(0.5, 0.5, 0.5))
