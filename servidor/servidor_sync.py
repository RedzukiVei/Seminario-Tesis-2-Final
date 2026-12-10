"""Servidor de sincronización (componentes C8–C11 del Capítulo IV; casos de uso UC-07 y UC-02; RF10 y RF13).

La app móvil funciona sin conexión (RF09). Cuando hay red:
- sube los casos guardados en el teléfono (sin fotos, RNF07) -> RF13;
- en modo administrador, consulta si hay una versión nueva de los modelos, la descarga, verifica su huella
  SHA-256 y solo entonces la activa; si algo falla conserva la versión actual -> RF10 / UC-07 (flujo alterno);
- descarga o sube la calibración de su cámara.
El panel web (/panel) lista los casos para el referente clínico (UC-02) y las versiones publicadas.

Ejecutar (en la misma red Wi-Fi que el teléfono):
    python servidor/servidor_sync.py --puerto 8000
Al primer arranque crea servidor/almacen/config.json con la clave de establecimiento (para registrar teléfonos) y
la clave de administrador (para publicar modelos y ver el panel). Prototipo: HTTP en red local; en producción, HTTPS.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import secrets
import shutil
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from html import escape
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

VERSION_API = "1"
ARCHIVOS_MODELO = ["segmentacion.tflite", "segmentacion.json", "modelo_color.tflite", "modelo_color.json",
                   "modelo_color_caracteristicas.tflite", "modelo_calibrable.json"]


# ------------------------------------------------------------------ almacenamiento
class Almacen:
    def __init__(self, carpeta: str | Path):
        self.dir = Path(carpeta)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "modelos").mkdir(exist_ok=True)
        cfg = self.dir / "config.json"
        if not cfg.exists():
            cfg.write_text(json.dumps({"clave_establecimiento": secrets.token_urlsafe(9),
                                       "clave_admin": secrets.token_urlsafe(12)}, indent=2), encoding="utf-8")
        self.config = json.loads(cfg.read_text(encoding="utf-8"))
        self.db = self.dir / "datos.sqlite"
        with self.conexion() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS dispositivos (token TEXT PRIMARY KEY, dispositivo TEXT, establecimiento TEXT,
                registrado TEXT, ultimo_contacto TEXT);
            CREATE TABLE IF NOT EXISTS casos (uuid TEXT PRIMARY KEY, dispositivo TEXT, recibido TEXT, datos TEXT);
            CREATE TABLE IF NOT EXISTS calibraciones (dispositivo TEXT PRIMARY KEY, datos TEXT, recibido TEXT);
            CREATE TABLE IF NOT EXISTS eventos (fecha TEXT, dispositivo TEXT, tipo TEXT, detalle TEXT);
            """)

    @contextmanager
    def conexion(self):
        c = sqlite3.connect(self.db)
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def evento(self, dispositivo: str, tipo: str, detalle: str = "") -> None:
        with self.conexion() as c:
            c.execute("INSERT INTO eventos VALUES (?,?,?,?)", (ahora(), dispositivo, tipo, detalle))

    # ---- modelos
    def versiones(self) -> list[dict]:
        out = []
        for m in (self.dir / "modelos").glob("*/manifiesto.json"):
            out.append(json.loads(m.read_text(encoding="utf-8")))
        return sorted(out, key=lambda m: (m["publicado"], m["version"]))

    def actual(self) -> dict | None:
        v = self.versiones()
        return v[-1] if v else None

    def publicar(self, version: str, archivos: dict[str, bytes], notas: str = "") -> dict:
        if not version.replace(".", "").replace("-", "").isalnum():
            raise ValueError("Versión inválida (use, por ejemplo, 1.3.0 o 1.4.0-piloto).")
        faltan = [n for n in ARCHIVOS_MODELO if n not in archivos]
        if faltan:
            raise ValueError(f"Faltan archivos: {', '.join(faltan)}")
        destino = self.dir / "modelos" / version
        if destino.exists():
            raise ValueError(f"La versión {version} ya está publicada; use otro número.")
        tmp = self.dir / "modelos" / f".tmp-{version}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        lista = []
        for nombre in ARCHIVOS_MODELO:
            datos = archivos[nombre]
            (tmp / nombre).write_bytes(datos)
            lista.append({"nombre": nombre, "bytes": len(datos), "sha256": hashlib.sha256(datos).hexdigest()})
        param = {}
        for js, clave, dest in [("modelo_color.json", "umbral_final", "umbral_color"),
                                ("modelo_calibrable.json", "umbral", "umbral_calibrable"),
                                ("segmentacion.json", "umbral", "umbral_segmentacion")]:
            try:
                param[dest] = json.loads(archivos[js])[clave]
            except (ValueError, KeyError):
                raise ValueError(f"{js} no es un JSON válido o no trae «{clave}».")
        manifiesto = {"version": version, "publicado": ahora(), "notas": notas, "archivos": lista,
                      "parametros": param}
        (tmp / "manifiesto.json").write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.rename(destino)                                 # la versión aparece completa o no aparece
        return manifiesto


def ahora() -> str:
    return datetime.now().isoformat(timespec="seconds")


def iguales(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


# ------------------------------------------------------------------ modelos de datos
class Registro(BaseModel):
    dispositivo: str = Field(min_length=1, max_length=60)
    establecimiento: str = Field(min_length=1, max_length=80)
    clave_establecimiento: str


class Caso(BaseModel):
    uuid: str = Field(min_length=8, max_length=64)
    fecha: str
    codigo: str = Field(default="", max_length=40)          # código o seudónimo del niño, nunca el nombre
    edad_meses: int | None = None
    probabilidad: float
    umbral: float
    riesgo_alto: bool
    modelo: str
    version_modelos: str = ""
    dispositivo: str = ""
    calibrado: bool = False
    confianza_segmentacion: float | None = None
    tiempos_ms: dict = {}
    idioma: str = "es"


class Lote(BaseModel):
    casos: list[Caso] = Field(max_length=500)


class Calibracion(BaseModel):
    dispositivo: str
    n_fotos: int = Field(ge=10)
    media: list[float] = Field(min_length=6, max_length=6)
    de: list[float] = Field(min_length=6, max_length=6)
    fecha: str


# ------------------------------------------------------------------ aplicación
def crear_app(carpeta: str | Path) -> FastAPI:
    A = Almacen(carpeta)
    app = FastAPI(title="Sincronización – Tamizaje de anemia", version=VERSION_API)
    basico = HTTPBasic()

    def dispositivo(authorization: str = Header(default="")) -> str:
        token = authorization.removeprefix("Bearer ").strip()
        if not token:
            raise HTTPException(401, "Falta el token del dispositivo.")
        with A.conexion() as c:
            fila = c.execute("SELECT dispositivo FROM dispositivos WHERE token=?", (token,)).fetchone()
            if not fila:
                raise HTTPException(401, "Dispositivo no registrado.")
            c.execute("UPDATE dispositivos SET ultimo_contacto=? WHERE token=?", (ahora(), token))
        return fila[0]

    def admin(x_clave_admin: str = Header(default="")) -> None:
        if not iguales(x_clave_admin, A.config["clave_admin"]):
            raise HTTPException(403, "Clave de administrador incorrecta.")

    def admin_panel(cred: HTTPBasicCredentials = Depends(basico)) -> None:
        if not iguales(cred.password, A.config["clave_admin"]):
            raise HTTPException(401, "Clave incorrecta.", headers={"WWW-Authenticate": "Basic"})

    @app.get("/api/v1/salud")
    def salud():
        m = A.actual()
        return {"ok": True, "api": VERSION_API, "version_modelos": m["version"] if m else None, "hora": ahora()}

    @app.post("/api/v1/dispositivos/registro")
    def registrar(r: Registro):
        if not iguales(r.clave_establecimiento, A.config["clave_establecimiento"]):
            raise HTTPException(403, "Clave de establecimiento incorrecta.")
        token = secrets.token_urlsafe(24)
        with A.conexion() as c:
            c.execute("INSERT INTO dispositivos VALUES (?,?,?,?,?)",
                      (token, r.dispositivo, r.establecimiento, ahora(), ahora()))
        A.evento(r.dispositivo, "registro", r.establecimiento)
        return {"token": token}

    # ---- UC-07: modelos
    @app.get("/api/v1/modelos/actual")
    def modelo_actual(disp: str = Depends(dispositivo)):
        m = A.actual()
        if not m:
            raise HTTPException(404, "No hay modelos publicados.")
        return m

    @app.get("/api/v1/modelos/{version}/{nombre}")
    def archivo_modelo(version: str, nombre: str, disp: str = Depends(dispositivo)):
        if nombre not in ARCHIVOS_MODELO or "/" in version or ".." in version:
            raise HTTPException(404, "Archivo desconocido.")
        ruta = A.dir / "modelos" / version / nombre
        if not ruta.exists():
            raise HTTPException(404, "Versión o archivo inexistente.")
        A.evento(disp, "descarga", f"{version}/{nombre}")
        return FileResponse(ruta, media_type="application/octet-stream")

    @app.post("/api/v1/modelos/confirmacion")
    async def confirmar(request: Request, disp: str = Depends(dispositivo)):
        d = await request.json()
        A.evento(disp, "modelo_activado" if d.get("ok") else "modelo_rechazado", json.dumps(d)[:300])
        return {"ok": True}

    @app.post("/api/v1/admin/modelos", dependencies=[Depends(admin)])
    async def publicar(request: Request):
        form = await request.form()
        archivos = {k: await v.read() for k, v in form.items() if hasattr(v, "read")}
        try:
            return A.publicar(str(form.get("version", "")), archivos, str(form.get("notas", "")))
        except ValueError as e:
            raise HTTPException(400, str(e))

    # ---- RF13: casos
    @app.post("/api/v1/casos")
    def subir_casos(lote: Lote, disp: str = Depends(dispositivo)):
        recibidos = []
        with A.conexion() as c:
            for caso in lote.casos:
                c.execute("INSERT OR IGNORE INTO casos VALUES (?,?,?,?)",
                          (caso.uuid, disp, ahora(), caso.model_dump_json()))
                recibidos.append(caso.uuid)                 # idempotente: reenviar un caso no lo duplica
        A.evento(disp, "casos", str(len(recibidos)))
        return {"recibidos": recibidos}

    # ---- calibraciones
    @app.get("/api/v1/calibraciones/{nombre}")
    def bajar_calibracion(nombre: str, disp: str = Depends(dispositivo)):
        with A.conexion() as c:
            fila = c.execute("SELECT datos FROM calibraciones WHERE dispositivo=?", (nombre,)).fetchone()
        if not fila:
            raise HTTPException(404, "Sin calibración para ese dispositivo.")
        return json.loads(fila[0])

    @app.post("/api/v1/calibraciones")
    def subir_calibracion(cal: Calibracion, disp: str = Depends(dispositivo)):
        with A.conexion() as c:
            c.execute("INSERT OR REPLACE INTO calibraciones VALUES (?,?,?)",
                      (cal.dispositivo, cal.model_dump_json(), ahora()))
        A.evento(disp, "calibracion", cal.dispositivo)
        return {"ok": True}

    # ---- C10: panel web (referente clínico y administración)
    @app.get("/panel", response_class=HTMLResponse, dependencies=[Depends(admin_panel)])
    def panel():
        with A.conexion() as c:
            casos = [json.loads(r[0]) | {"_disp": r[1], "_rec": r[2]}
                     for r in c.execute("SELECT datos, dispositivo, recibido FROM casos ORDER BY recibido DESC LIMIT 300")]
            disps = c.execute("SELECT dispositivo, establecimiento, ultimo_contacto FROM dispositivos").fetchall()
            evs = c.execute("SELECT * FROM eventos ORDER BY fecha DESC LIMIT 30").fetchall()
        return panel_html(casos, disps, A.versiones(), evs)

    return app


def panel_html(casos, disps, versiones, eventos) -> str:
    def filas(rows):
        return "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in r) + "</tr>" for r in rows)
    tc = [(c["fecha"][:16].replace("T", " "), c["codigo"] or "—", c.get("edad_meses") or "—",
           f'{c["probabilidad"]:.2f}', f'{c["umbral"]:.2f}', "DERIVAR" if c["riesgo_alto"] else "sin riesgo",
           c["modelo"], c["_disp"]) for c in casos]
    tv = [(v["version"], v["publicado"][:16].replace("T", " "), v.get("notas", ""),
           f'{sum(a["bytes"] for a in v["archivos"]) / 1e6:.1f} MB') for v in reversed(versiones)]
    n_alto = sum(c["riesgo_alto"] for c in casos)
    return f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Panel de tamizaje</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#1d2a2a;background:#f7f8f8}}
h1{{font-size:22px}}h2{{font-size:16px;margin-top:28px}}table{{border-collapse:collapse;width:100%;background:#fff}}
td,th{{border-bottom:1px solid #e3e6e6;padding:6px 8px;text-align:left;font-size:13px}}th{{background:#0f3d3e;color:#fff}}
.k{{display:inline-block;background:#fff;border:1px solid #dfe3e3;border-radius:8px;padding:10px 16px;margin-right:12px}}
.k b{{display:block;font-size:22px}}</style></head><body>
<h1>Panel de tamizaje de anemia · prototipo</h1>
<p>Herramienta de tamizaje: un caso «DERIVAR» requiere confirmación con hemoglobina de laboratorio. No se reciben fotos.</p>
<div><span class="k"><b>{len(casos)}</b>casos recibidos</span><span class="k"><b>{n_alto}</b>para derivar</span>
<span class="k"><b>{len(disps)}</b>dispositivos</span><span class="k"><b>{versiones[-1]["version"] if versiones else "—"}</b>modelo vigente</span></div>
<h2>Casos (UC-02)</h2><table><tr><th>Fecha</th><th>Código</th><th>Edad (m)</th><th>Puntaje</th><th>Umbral</th>
<th>Resultado</th><th>Modelo</th><th>Dispositivo</th></tr>{filas(tc)}</table>
<h2>Versiones de modelos (UC-07)</h2><table><tr><th>Versión</th><th>Publicada</th><th>Notas</th><th>Tamaño</th></tr>{filas(tv)}</table>
<h2>Dispositivos</h2><table><tr><th>Dispositivo</th><th>Establecimiento</th><th>Último contacto</th></tr>{filas(disps)}</table>
<h2>Últimos eventos</h2><table><tr><th>Fecha</th><th>Dispositivo</th><th>Tipo</th><th>Detalle</th></tr>{filas(eventos)}</table>
</body></html>"""


def publicar_desde_carpeta(almacen: str | Path, carpeta_modelos: str | Path, version: str, notas: str = "") -> dict:
    """Publica en el almacén los archivos de modelos/ como una versión nueva (sin pasar por HTTP)."""
    M = Path(carpeta_modelos)
    return Almacen(almacen).publicar(version, {n: (M / n).read_bytes() for n in ARCHIVOS_MODELO}, notas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--almacen", default=str(Path(__file__).parent / "almacen"))
    ap.add_argument("--puerto", type=int, default=8000)
    ap.add_argument("--publicar", metavar="VERSION", help="publica modelos/ como esta versión y termina")
    ap.add_argument("--notas", default="")
    a = ap.parse_args()
    if a.publicar:
        m = publicar_desde_carpeta(a.almacen, Path(__file__).parents[1] / "modelos", a.publicar, a.notas)
        print(f"Publicada la versión {m['version']} ({len(m['archivos'])} archivos).")
        return
    import socket
    import uvicorn
    A = Almacen(a.almacen)
    if A.actual() is None:                                 # primer arranque: publica los modelos del repositorio
        publicar_desde_carpeta(a.almacen, Path(__file__).parents[1] / "modelos", "1.3.0", "Modelos de la v1.3.x")
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("10.255.255.255", 1)); ip = s.getsockname()[0]
    except OSError:
        ip = "127.0.0.1"
    print(f"\nServidor de sincronización en  http://{ip}:{a.puerto}")
    print(f"  Dirección para la app:       http://{ip}:{a.puerto}")
    print(f"  Clave de establecimiento:    {A.config['clave_establecimiento']}")
    print(f"  Panel web:                   http://{ip}:{a.puerto}/panel  (usuario: cualquiera; clave: la de administrador)")
    print(f"  Clave de administrador:      {A.config['clave_admin']}  (en {Path(a.almacen) / 'config.json'})\n")
    uvicorn.run(crear_app(a.almacen), host="0.0.0.0", port=a.puerto, log_level="warning")


if __name__ == "__main__":
    main()
