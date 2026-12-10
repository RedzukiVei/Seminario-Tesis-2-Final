"""Demo de escritorio -> servidor (RF13): registro, envío sin fotos, sin duplicados y errores claros."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "servidor"))
sys.path.insert(0, str(RAIZ / "src"))
import servidor_sync as S  # noqa: E402
from anemia.sincronizacion import ErrorSync, Sincronizador  # noqa: E402


def cliente_como_red(cli: TestClient):
    """Adapta el TestClient a la firma enviar(metodo, url, cuerpo, token) del sincronizador."""
    def enviar(metodo, url, cuerpo, token):
        ruta = "/" + url.split("/", 3)[3]
        h = {"Authorization": f"Bearer {token}"} if token else {}
        r = cli.request(metodo, ruta, json=cuerpo, headers=h)
        return r.status_code, r.json()
    return enviar


def caso(uuid, foto=False):
    c = {"uuid": uuid, "fecha": "2026-12-10T09:00:00", "codigo": "N-1", "edad_meses": 30, "probabilidad": 0.7,
         "umbral": 0.24, "riesgo_alto": True, "modelo": "mlp_color:v1.1.0", "version_modelos": "1.3.0",
         "calibrado": False, "idioma": "es", "consentimiento": True, "modo_entrada": "foto"}
    if foto:
        c["foto"] = "no debe salir del equipo"
    return c


@pytest.fixture()
def entorno(tmp_path):
    srv = tmp_path / "srv"
    cli = TestClient(S.crear_app(srv))
    clave = json.loads((srv / "config.json").read_text())["clave_establecimiento"]
    return Sincronizador(tmp_path / "casos", enviar=cliente_como_red(cli)), clave, srv


def test_registro_y_envio_sin_duplicar(entorno):
    sync, clave, srv = entorno
    sync.registrar("192.168.1.10:8000", "PC-demo", "Posta prueba", clave)
    assert sync.registrado and sync.config["servidor"] == "http://192.168.1.10:8000"
    casos = [caso("c-000001", foto=True), caso("c-000002"), {"fecha": "antiguo, sin uuid"}]
    assert len(sync.pendientes(casos)) == 2
    assert sync.subir(casos) == 2
    assert sync.pendientes(casos) == [] and sync.subir(casos) == 0
    with S.Almacen(srv).conexion() as c:
        filas = c.execute("SELECT datos FROM casos").fetchall()
    assert len(filas) == 2
    sync.olvidar()
    assert not sync.registrado and sync.pendientes(casos) == []      # olvidar el servidor no reenvía lo ya enviado
    assert all("foto" not in json.loads(f[0]) and "consentimiento" not in json.loads(f[0]) for f in filas)


def test_errores(entorno, tmp_path):
    sync, _, _ = entorno
    with pytest.raises(ErrorSync):
        sync.subir([caso("c-000003")])                  # sin registrar
    with pytest.raises(ErrorSync):
        sync.registrar("localhost:8000", "PC", "Posta", "clave-mala")
    sin_red = Sincronizador(tmp_path / "otro")
    with pytest.raises(ErrorSync):
        sin_red.registrar("127.0.0.1:9", "PC", "Posta", "x")  # puerto cerrado: error claro, no excepción cruda
