import json
from pathlib import Path

TEXTOS = json.loads((Path(__file__).resolve().parents[1] / "app" / "i18n.json").read_text(encoding="utf-8"))


def test_mismas_claves_en_espanol_y_quechua():
    assert set(TEXTOS["es"]) == set(TEXTOS["qu"])


def test_sin_textos_vacios():
    for idioma in ("es", "qu"):
        assert all(isinstance(v, str) and v.strip() for v in TEXTOS[idioma].values()), idioma


def test_motivos_de_calidad_tienen_traduccion():
    for m in ("motivo_oscura", "motivo_clara", "motivo_borrosa", "motivo_pequena"):
        assert m in TEXTOS["es"] and m in TEXTOS["qu"]
