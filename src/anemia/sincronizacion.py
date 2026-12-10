"""Cliente de sincronización para la demo de escritorio (RF13), igual que la app móvil (movil/lib/datos/sync.dart).

Registra el equipo en el servidor (servidor/servidor_sync.py) con la clave del establecimiento y sube los casos
pendientes SIN fotos. El servidor es idempotente: reenviar un caso no lo duplica. Los uuid ya enviados se anotan en
casos_locales/enviados.txt (no contiene datos del niño) y la configuración (dirección y token) en
casos_locales/sincronizacion.json; ambos quedan fuera de git.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

CONFIG = "sincronizacion.json"
ENVIADOS = "enviados.txt"
LOTE = 200
CAMPOS = ("uuid", "fecha", "codigo", "edad_meses", "probabilidad", "umbral", "riesgo_alto", "modelo",
          "version_modelos", "dispositivo", "calibrado", "confianza_segmentacion", "idioma")

# enviar(metodo, url, cuerpo | None, token | None) -> (estado HTTP, respuesta JSON)
Enviar = Callable[[str, str, dict | None, str | None], tuple[int, dict]]


class ErrorSync(Exception):
    pass


def enviar_http(metodo: str, url: str, cuerpo: dict | None, token: str | None) -> tuple[int, dict]:
    datos = json.dumps(cuerpo).encode("utf-8") if cuerpo is not None else None
    req = urllib.request.Request(url, data=datos, method=metodo, headers={"Content-Type": "application/json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            detalle = json.loads(e.read() or b"{}")
        except ValueError:
            detalle = {}
        return e.code, detalle
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ErrorSync(f"No se pudo conectar con el servidor: {e}") from e


class Sincronizador:
    def __init__(self, carpeta: str | Path, enviar: Enviar = enviar_http):
        self.carpeta = Path(carpeta)
        self.carpeta.mkdir(parents=True, exist_ok=True)
        self.enviar = enviar
        ruta = self.carpeta / CONFIG
        self.config = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}

    @property
    def registrado(self) -> bool:
        return bool(self.config.get("token") and self.config.get("servidor"))

    def _url(self, ruta: str) -> str:
        return self.config["servidor"].rstrip("/") + ruta

    def registrar(self, servidor: str, dispositivo: str, establecimiento: str, clave: str) -> None:
        servidor = servidor.strip().rstrip("/")
        if not servidor.startswith(("http://", "https://")):
            servidor = "http://" + servidor
        estado, r = self.enviar("POST", servidor + "/api/v1/dispositivos/registro",
                                {"dispositivo": dispositivo, "establecimiento": establecimiento,
                                 "clave_establecimiento": clave}, None)
        if estado != 200 or "token" not in r:
            raise ErrorSync(r.get("detail", f"El servidor rechazó el registro ({estado})."))
        self.config = {"servidor": servidor, "token": r["token"], "dispositivo": dispositivo,
                       "establecimiento": establecimiento}
        (self.carpeta / CONFIG).write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")

    def olvidar(self) -> None:
        """Quita el registro (para usar otro servidor). Los casos y la lista de enviados se conservan."""
        (self.carpeta / CONFIG).unlink(missing_ok=True)
        self.config = {}

    def enviados(self) -> set[str]:
        ruta = self.carpeta / ENVIADOS
        return set(ruta.read_text(encoding="utf-8").split()) if ruta.exists() else set()

    def pendientes(self, casos: list[dict]) -> list[dict]:
        e = self.enviados()
        return [c for c in casos if c.get("uuid") and c["uuid"] not in e]

    def subir(self, casos: list[dict]) -> int:
        """Sube los casos pendientes (sin fotos) y devuelve cuántos confirmó el servidor."""
        if not self.registrado:
            raise ErrorSync("Este equipo no está registrado en el servidor.")
        pend = self.pendientes(casos)
        total = 0
        for i in range(0, len(pend), LOTE):
            lote = [{k: c[k] for k in CAMPOS if c.get(k) is not None} for c in pend[i:i + LOTE]]
            estado, r = self.enviar("POST", self._url("/api/v1/casos"), {"casos": lote}, self.config["token"])
            if estado != 200:
                raise ErrorSync(r.get("detail", f"El servidor rechazó los casos ({estado})."))
            recibidos = r.get("recibidos", [])
            with open(self.carpeta / ENVIADOS, "a", encoding="utf-8") as fh:
                fh.writelines(u + "\n" for u in recibidos)
            total += len(recibidos)
        return total
