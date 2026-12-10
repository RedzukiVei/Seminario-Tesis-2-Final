"""Lectura, inventario y agrupación del dataset de conjuntiva (carpeta plana de PNG).

El dataset de Ghana (Appiahene et al.) llega como recortes de conjuntiva con fondo
negro/transparente, ya aumentados: cada foto original aparece varias veces
(«Anemic-001», «Anemic-001 (2)», «Anemic-001FV», «Anemic-001RA», «... - Copy»).
Por eso aquí NUNCA se divide por archivo: se agrupa por niño/foto de origen y,
además, se fusionan grupos con imágenes idénticas o casi idénticas.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import cv2
import numpy as np

EXTENSIONES = {".png", ".jpg", ".jpeg", ".bmp"}
_RE_NUM = re.compile(r"(\d+)")
_RE_SUFIJO = re.compile(r"^\D*?\d+([A-Za-z]{1,3})(?=$|[\s(.\-_])")
_RE_COPIA = re.compile(r"\((\d+)\)")


# ---------------------------------------------------------------- lectura
def leer_rgba(ruta: str | Path) -> np.ndarray:
    """Lee una imagen como BGRA uint8 (funciona con rutas con tildes/espacios en Windows)."""
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    return decodificar_rgba(datos, str(ruta))


def decodificar_rgba(datos: np.ndarray, nombre: str = "imagen") -> np.ndarray:
    """Decodifica bytes de imagen a BGRA uint8.

    Las fotos sin canal alfa (JPG de celular) se leen con IMREAD_COLOR, que APLICA la orientación EXIF:
    con IMREAD_UNCHANGED una foto tomada en vertical llegaría acostada (las máscaras de Eyes-defy-anemia
    se hicieron sobre la foto ya rotada).
    """
    img = cv2.imdecode(datos, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {nombre}")
    if img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8:
        img = cv2.imdecode(datos, cv2.IMREAD_COLOR)          # aplica EXIF
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    if img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img, alpha=255.0 / np.iinfo(img.dtype).max)
    return img


def normalizar_fondo(bgra: np.ndarray, umbral_blanco: int = 235) -> np.ndarray:
    """Eyes-defy-anemia trae 186 máscaras con fondo transparente y 30 (Italia 1–31) con fondo BLANCO sin alfa.
    Si no hay alfa y las esquinas son blancas, se vuelve transparente el blanco conectado al borde
    (relleno por inundación desde las esquinas: los reflejos blancos dentro de la conjuntiva se conservan)."""
    if (bgra[..., 3] < 128).mean() >= 0.01:          # transparencia real (no solo bordes suavizados)
        return bgra
    bgra = bgra.copy(); bgra[..., 3] = 255            # p. ej. Italy-15: alfa < 255 solo en 0.05 % de píxeles
    h, w = bgra.shape[:2]
    esquinas = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]
    if not all(bgra[y, x, :3].min() >= umbral_blanco for y, x in esquinas):
        return bgra
    blanco = (bgra[..., :3].min(axis=2) >= umbral_blanco).astype(np.uint8)
    relleno = np.zeros((h + 2, w + 2), np.uint8)
    marca = blanco.copy()
    for y, x in esquinas:
        if marca[y, x] == 1:
            cv2.floodFill(marca, relleno, (x, y), 2)
    out = bgra.copy()
    out[marca == 2, 3] = 0
    return out


def bgr_y_mascara(bgra: np.ndarray, umbral_negro: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (BGR, máscara uint8 0/255) de la conjuntiva.

    Si hay canal alfa informativo se usa; si no, se consideran fondo los píxeles casi negros.
    """
    bgr = bgra[..., :3].copy()
    alfa = bgra[..., 3]
    if alfa.min() < 255:                       # alfa realmente usado
        mascara = (alfa > 0)
    else:
        mascara = bgr.max(axis=2) > umbral_negro
    mascara = mascara.astype(np.uint8) * 255
    bgr[mascara == 0] = 0
    return bgr, mascara


# ---------------------------------------------------------------- nombres
def parsear_nombre(nombre: str) -> dict:
    """Extrae clase, número de niño/foto, sufijo de variante y número de copia del nombre."""
    base = Path(nombre).name
    bajo = base.lower()
    if bajo.startswith(("non", "no-", "no_", "no ", "healthy", "normal")):
        clase = "no_anemico"
    elif bajo.startswith("anemi"):
        clase = "anemico"
    else:
        clase = "desconocido"
    prefijo = re.match(r"^[A-Za-z\-_ ]+", base)
    # Serie = prefijo normalizado («anemic-conj-n», «non-anemic-con»...). CP-AnemiC mezcla varias
    # series con numeración propia: «Anemic-001» y «Anemic-Conj-001» NO son el mismo niño.
    serie = re.sub(r"[\s_\-]+", "-", prefijo.group(0).lower()).strip("-") if prefijo else ""
    resto = base[prefijo.end():] if prefijo else base
    m = _RE_NUM.search(resto)
    digitos = m.group(1) if m else None
    # Los ids van rellenados a 3 cifras; «0012» o «00141» son variantes del niño 001.
    variante_num = bool(digitos and len(digitos) > 3 and digitos.startswith("00"))
    if variante_num:
        digitos = digitos[:3]
    num = (digitos.lstrip("0") or "0") if digitos else None
    suf = _RE_SUFIJO.match(re.sub(r"^[A-Za-z\-_ ]+(?=\d)", "", base, count=1) or "")
    sufijo = suf.group(1).upper() if suf and suf.group(1).lower() not in {"png", "jpg"} else ""
    copia = _RE_COPIA.search(base)
    return {
        "clase": clase,
        "serie": serie,
        "num": num,
        "sufijo": sufijo,
        "n_copia": int(copia.group(1)) if copia else 0,
        "es_copy": "copy" in bajo,
        "nombre_irregular": clase == "desconocido" or num is None,
        "es_original": not sufijo and not copia and "copy" not in bajo and not variante_num,
    }


# ---------------------------------------------------------------- huellas
def huella_md5(ruta: str | Path) -> str:
    return hashlib.md5(Path(ruta).read_bytes()).hexdigest()


def huella_pixeles(bgr: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(bgr).tobytes()).hexdigest()


NBITS = 256  # dHash de 16x16 = 256 bits (más discriminante que 8x8 para recortes de forma parecida)


def huella_pixeles_canonica(bgr: np.ndarray) -> str:
    """md5 de píxeles mínimo entre la imagen y sus reflejos/giro de 180° (une una foto y su versión volteada)."""
    vs = [bgr, cv2.flip(bgr, 0), cv2.flip(bgr, 1), cv2.flip(bgr, -1)]
    return min(huella_pixeles(v) for v in vs)


def dhash(gris: np.ndarray, lado: int = 16) -> int:
    pequena = cv2.resize(gris, (lado + 1, lado), interpolation=cv2.INTER_AREA)
    bits = (pequena[:, 1:] > pequena[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def dhash_canonico(bgr: np.ndarray) -> int:
    """dHash mínimo entre la imagen y sus reflejos/giro de 180°: iguala una foto y su versión volteada."""
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    variantes = [gris, cv2.flip(gris, 0), cv2.flip(gris, 1), cv2.flip(gris, -1)]
    return min(dhash(v) for v in variantes)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ---------------------------------------------------------------- agrupación
class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def agrupar(claves_nino: list[str], pix: list[str], dh: list[int], umbral_hamming: int = 8) -> list[int]:
    """Etiqueta de grupo final: mismo niño/foto de origen, mismos píxeles o dHash casi igual.

    Devuelve una lista de enteros (un grupo por posición).
    """
    n = len(claves_nino)
    uf = UnionFind(n)
    for dic in (_primero_por(claves_nino), _primero_por(pix)):
        for i, j in dic:
            uf.union(i, j)
    # near-duplicados por dHash. Principio del palomar: si dos hashes de 256 bits difieren en
    # <= umbral bits, al menos uno de (umbral+1) trozos coincide exactamente; comparamos solo dentro de cada cubeta.
    k = umbral_hamming + 1 if umbral_hamming >= 0 else 0   # umbral < 0: sin búsqueda de casi-duplicados
    cortes = [round(i * NBITS / k) for i in range(k + 1)] if k else []
    for t in range(k):
        lo, hi = cortes[t], cortes[t + 1]
        mascara = ((1 << (hi - lo)) - 1) << lo
        cubetas: dict[int, list[int]] = {}
        for i, h in enumerate(dh):
            cubetas.setdefault(h & mascara, []).append(i)
        for idxs in cubetas.values():
            if len(idxs) > 1:
                for x in range(len(idxs)):
                    for y in range(x + 1, len(idxs)):
                        if hamming(dh[idxs[x]], dh[idxs[y]]) <= umbral_hamming:
                            uf.union(idxs[x], idxs[y])
    return [uf.find(i) for i in range(n)]


def _primero_por(claves: list[str]):
    visto: dict[str, int] = {}
    for i, c in enumerate(claves):
        if c is None:
            continue
        if c in visto:
            yield visto[c], i
        else:
            visto[c] = i


def listar_imagenes(carpeta: str | Path) -> list[Path]:
    return sorted(p for p in Path(carpeta).rglob("*") if p.suffix.lower() in EXTENSIONES and p.is_file())
