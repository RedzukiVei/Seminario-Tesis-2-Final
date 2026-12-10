"""Servidor de sincronización (UC-07, RF10, RF13): registro, modelos verificables, casos idempotentes y panel."""
import hashlib
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "servidor"))
import servidor_sync as S  # noqa: E402


@pytest.fixture()
def entorno(tmp_path):
    S.publicar_desde_carpeta(tmp_path, RAIZ / "modelos", "1.3.0", "inicial")
    cli = TestClient(S.crear_app(tmp_path))
    cfg = json.loads((tmp_path / "config.json").read_text())
    r = cli.post("/api/v1/dispositivos/registro", json={"dispositivo": "tel-01", "establecimiento": "Posta prueba",
                                                       "clave_establecimiento": cfg["clave_establecimiento"]})
    assert r.status_code == 200
    return cli, {"Authorization": "Bearer " + r.json()["token"]}, cfg, tmp_path


def caso(uuid="caso-0001", riesgo=True):
    return {"uuid": uuid, "fecha": "2026-12-03T10:00:00", "codigo": "N-17", "edad_meses": 24, "probabilidad": 0.8,
            "umbral": 0.24, "riesgo_alto": riesgo, "modelo": "mlp_color:v1.1.0", "version_modelos": "1.3.0"}


def test_registro_exige_clave(tmp_path):
    cli = TestClient(S.crear_app(tmp_path))
    r = cli.post("/api/v1/dispositivos/registro", json={"dispositivo": "x", "establecimiento": "y",
                                                       "clave_establecimiento": "mala"})
    assert r.status_code == 403
    assert cli.get("/api/v1/modelos/actual").status_code == 401


def test_manifiesto_y_descarga_con_huella(entorno):
    cli, h, _, _ = entorno
    m = cli.get("/api/v1/modelos/actual", headers=h).json()
    assert m["version"] == "1.3.0" and len(m["archivos"]) == len(S.ARCHIVOS_MODELO)
    assert abs(m["parametros"]["umbral_color"] - 0.2412) < 1e-3
    a = next(x for x in m["archivos"] if x["nombre"] == "modelo_color.tflite")
    datos = cli.get("/api/v1/modelos/1.3.0/modelo_color.tflite", headers=h).content
    assert hashlib.sha256(datos).hexdigest() == a["sha256"] and len(datos) == a["bytes"]
    assert cli.get("/api/v1/modelos/1.3.0/..%2Fconfig.json", headers=h).status_code == 404


def test_publicar_nueva_version_y_rechazos(entorno):
    cli, h, cfg, _ = entorno
    archivos = {n: (n, (RAIZ / "modelos" / n).read_bytes()) for n in S.ARCHIVOS_MODELO}
    assert cli.post("/api/v1/admin/modelos", data={"version": "1.4.0"}, files=archivos).status_code == 403
    adm = {"X-Clave-Admin": cfg["clave_admin"]}
    r = cli.post("/api/v1/admin/modelos", headers=adm, data={"version": "1.4.0", "notas": "prueba"}, files=archivos)
    assert r.status_code == 200
    assert cli.get("/api/v1/modelos/actual", headers=h).json()["version"] == "1.4.0"
    r = cli.post("/api/v1/admin/modelos", headers=adm, data={"version": "1.4.0"}, files=archivos)
    assert r.status_code == 400                                     # versión repetida
    incompletos = dict(list(archivos.items())[:2])
    assert cli.post("/api/v1/admin/modelos", headers=adm, data={"version": "1.5.0"}, files=incompletos).status_code == 400


def test_casos_idempotentes_y_panel(entorno):
    cli, h, cfg, _ = entorno
    r = cli.post("/api/v1/casos", headers=h, json={"casos": [caso("caso-0001"), caso("caso-0002", False)]})
    assert r.json()["recibidos"] == ["caso-0001", "caso-0002"]
    cli.post("/api/v1/casos", headers=h, json={"casos": [caso("caso-0001")]})     # reenvío tras corte de red
    html = cli.get("/panel", auth=("admin", cfg["clave_admin"])).text
    assert html.count("N-17") == 2 and "DERIVAR" in html and "1.3.0" in html
    assert cli.get("/panel", auth=("admin", "mala")).status_code == 401


def test_calibracion_ida_y_vuelta(entorno):
    cli, h, _, _ = entorno
    assert cli.get("/api/v1/calibraciones/tel-01", headers=h).status_code == 404
    cal = {"dispositivo": "tel-01", "n_fotos": 20, "media": [50, 20, 15, 180, 120, 60],
           "de": [10, 5, 5, 30, 30, 15], "fecha": "2026-12-03"}
    assert cli.post("/api/v1/calibraciones", headers=h, json=cal).status_code == 200
    assert cli.get("/api/v1/calibraciones/tel-01", headers=h).json()["media"][0] == 50
    cal["n_fotos"] = 5
    assert cli.post("/api/v1/calibraciones", headers=h, json=cal).status_code == 422   # menos de 10 fotos
