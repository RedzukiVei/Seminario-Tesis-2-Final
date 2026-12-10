import json
from pathlib import Path

import numpy as np
import pytest

from anemia.registro import ARCHIVO, RegistroCifrado
from anemia.reporte import generar_pdf

T = json.loads((Path(__file__).resolve().parents[1] / "app" / "i18n.json").read_text(encoding="utf-8"))


def test_registro_cifrado_ida_y_vuelta(tmp_path):
    r = RegistroCifrado(tmp_path, "1234")
    r.guardar({"codigo": "N-001", "edad_meses": 24, "riesgo_alto": True})
    r.guardar({"codigo": "N-002", "edad_meses": 30, "riesgo_alto": False})
    assert [c["codigo"] for c in RegistroCifrado(tmp_path, "1234").leer()] == ["N-001", "N-002"]
    crudo = (tmp_path / ARCHIVO).read_bytes()
    assert b"N-001" not in crudo and b"edad" not in crudo          # nada legible en disco


def test_pin_incorrecto_y_pin_corto(tmp_path):
    RegistroCifrado(tmp_path, "1234").guardar({"codigo": "x"})
    with pytest.raises(PermissionError):
        RegistroCifrado(tmp_path, "9999")
    with pytest.raises(ValueError):
        RegistroCifrado(tmp_path / "otro", "12")


@pytest.mark.parametrize("idioma", ["es", "qu"])
def test_pdf_en_ambos_idiomas(idioma):
    caso = {"codigo": "N-001", "edad_meses": 24, "probabilidad": 0.8, "umbral": 0.24, "riesgo_alto": True,
            "modelo": "mlp_color:v1.1.0", "dispositivo": None}
    img = np.full((120, 200, 3), 180, np.uint8)
    pdf = generar_pdf(T[idioma], caso, img, img)
    assert pdf[:4] == b"%PDF" and len(pdf) > 1000
