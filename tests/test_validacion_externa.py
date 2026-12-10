import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("tensorflow")
_spec = importlib.util.spec_from_file_location(
    "externa", Path(__file__).resolve().parents[1] / "scripts" / "07_validacion_externa.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)


def test_hb_con_coma_decimal_y_vacios():
    s = E.a_numero(pd.Series([9.3, "15,1", 12, "_", " 13,7 "]))
    assert s.tolist()[:3] == [9.3, 15.1, 12.0] and pd.isna(s[3]) and s[4] == pytest.approx(13.7)


def test_umbral_oms_por_sexo():
    assert E.UMBRAL_OMS == {"F": 12.0, "M": 13.0}
