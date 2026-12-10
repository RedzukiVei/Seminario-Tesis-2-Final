"""Almacenamiento local CIFRADO de casos (componente C6 del Cap. IV; RNF de seguridad y privacidad).

Cada caso se guarda como una línea cifrada con Fernet (AES-128-CBC + HMAC-SHA256). La clave se deriva del PIN del
establecimiento con scrypt y una sal aleatoria guardada junto al registro; sin el PIN los casos no se pueden leer.
No se guardan fotos, solo el resultado y los datos mínimos del niño.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

ARCHIVO = "casos.enc"
SAL = "sal.bin"
VERIFICADOR = b"anemia-caylloma"


def _clave(pin: str, sal: bytes) -> bytes:
    kdf = Scrypt(salt=sal, length=32, n=2 ** 14, r=8, p=1)
    return base64.urlsafe_b64encode(kdf.derive(pin.encode("utf-8")))


class RegistroCifrado:
    def __init__(self, carpeta: str | Path, pin: str):
        if len(pin) < 4:
            raise ValueError("El PIN debe tener al menos 4 caracteres.")
        self.carpeta = Path(carpeta); self.carpeta.mkdir(parents=True, exist_ok=True)
        ruta_sal = self.carpeta / SAL
        nuevo = not ruta_sal.exists()
        if nuevo:
            ruta_sal.write_bytes(os.urandom(16))
        self.f = Fernet(_clave(pin, ruta_sal.read_bytes()))
        ruta_ver = self.carpeta / "verificador.enc"
        if nuevo or not ruta_ver.exists():
            ruta_ver.write_bytes(self.f.encrypt(VERIFICADOR))
        else:
            try:
                if self.f.decrypt(ruta_ver.read_bytes()) != VERIFICADOR:
                    raise InvalidToken
            except InvalidToken as e:
                raise PermissionError("PIN incorrecto.") from e

    def guardar(self, caso: dict) -> None:
        token = self.f.encrypt(json.dumps(caso, ensure_ascii=False).encode("utf-8"))
        with open(self.carpeta / ARCHIVO, "ab") as fh:
            fh.write(token + b"\n")

    def leer(self) -> list[dict]:
        ruta = self.carpeta / ARCHIVO
        if not ruta.exists():
            return []
        return [json.loads(self.f.decrypt(linea.strip()).decode("utf-8"))
                for linea in ruta.read_bytes().splitlines() if linea.strip()]
