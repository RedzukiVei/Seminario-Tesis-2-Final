"""Segmentación automática de la conjuntiva palpebral (RF03): LinkNet con codificador MobileNetV2.

Permite que el sistema reciba una FOTO COMPLETA del ojo (como la tomaría el agente de salud) y no solo un
recorte hecho a mano. Flujo: foto -> máscara (LinkNet) -> componente conexa principal -> recorte BGRA con la
conjuntiva sobre fondo transparente -> mismo pipeline de calidad, color y XAI que ya existía.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

TAM = 320   # la conjuntiva es una franja delgada: a 256 px los errores de borde pesan mucho en el IoU


# ------------------------------------------------------------------ modelo
def construir_linknet(tam: int = TAM, pesos: str | None = "imagenet"):
    """LinkNet (Chaurasia y Culurciello, 2017) con codificador MobileNetV2 preentrenado.

    Decodificador: por cada nivel, conv 1×1 (C/4) -> convolución transpuesta ×2 (C/4) -> conv 1×1 (C del nivel
    siguiente) y SUMA con la conexión del codificador (en LinkNet se suma, en U-Net se concatena).
    """
    import tensorflow as tf
    L = tf.keras.layers
    base = tf.keras.applications.MobileNetV2((tam, tam, 3), include_top=False, weights=pesos)
    nombres = ["block_1_expand_relu", "block_3_expand_relu", "block_6_expand_relu", "block_13_expand_relu", "out_relu"]
    codif = tf.keras.Model(base.input, [base.get_layer(n).output for n in nombres], name="codificador")
    x_in = tf.keras.Input((tam, tam, 3))
    saltos = codif(L.Rescaling(1 / 127.5, offset=-1.0)(x_in))
    x = saltos[-1]
    for salto in reversed(saltos[:-1]):
        c = x.shape[-1]
        x = L.Conv2D(max(c // 4, 16), 1, padding="same", use_bias=False)(x)
        x = L.ReLU()(L.BatchNormalization()(x))
        x = L.Conv2DTranspose(max(c // 4, 16), 3, strides=2, padding="same", use_bias=False)(x)
        x = L.ReLU()(L.BatchNormalization()(x))
        x = L.Conv2D(salto.shape[-1], 1, padding="same", use_bias=False)(x)
        x = L.ReLU()(L.BatchNormalization()(x))
        x = L.Add()([x, salto])
    x = L.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)      # a resolución completa
    x = L.Conv2D(32, 3, padding="same", activation="relu")(x)
    out = L.Conv2D(1, 1, activation="sigmoid", name="mascara")(x)
    return tf.keras.Model(x_in, out, name="linknet_mobilenetv2"), codif


def perdida_bce_dice(y, p):
    import tensorflow as tf
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y, p))
    inter = tf.reduce_sum(y * p, axis=[1, 2, 3])
    dice = 1 - (2 * inter + 1) / (tf.reduce_sum(y, axis=[1, 2, 3]) + tf.reduce_sum(p, axis=[1, 2, 3]) + 1)
    return bce + tf.reduce_mean(dice)


# ------------------------------------------------------------------ pre y posprocesamiento
def a_entrada(bgr: np.ndarray, tam: int = TAM) -> np.ndarray:
    """BGR (cualquier tamaño) -> RGB float32 tam×tam (se deforma la proporción; la máscara se devuelve al tamaño)."""
    return cv2.cvtColor(cv2.resize(bgr, (tam, tam), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)


def posprocesar(prob: np.ndarray, forma: tuple[int, int], umbral: float = 0.5, lado_max: int = 1024) -> np.ndarray:
    """Probabilidad tam×tam -> máscara uint8 0/255 del tamaño original.

    La probabilidad se amplía con interpolación bilineal ANTES de umbralizar (bordes suaves, no escalonados);
    luego se conserva la componente conexa más grande y se rellenan los huecos (reflejos dentro de la conjuntiva).
    Se trabaja a lo sumo a «lado_max» píxeles y se escala al final (fotos de 12 MP).
    """
    esc = min(1.0, lado_max / max(forma))
    trabajo = (max(1, int(round(forma[0] * esc))), max(1, int(round(forma[1] * esc))))
    p = cv2.resize(prob.astype(np.float32), (trabajo[1], trabajo[0]), interpolation=cv2.INTER_LINEAR)
    m = (p >= umbral).astype(np.uint8)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros(forma, np.uint8)
    mayor = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (etiquetas == mayor).astype(np.uint8)
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = cv2.drawContours(np.zeros_like(m), contornos, -1, 1, thickness=cv2.FILLED)
    if trabajo != tuple(forma):
        m = cv2.resize(m, (forma[1], forma[0]), interpolation=cv2.INTER_NEAREST)
    return m * 255


def recorte_bgra(bgr: np.ndarray, mascara: np.ndarray, margen: int = 2) -> np.ndarray | None:
    """Recorte de la conjuntiva con fondo transparente (formato que espera el resto del sistema)."""
    ys, xs = np.nonzero(mascara)
    if not len(ys):
        return None
    y0, y1 = max(ys.min() - margen, 0), min(ys.max() + 1 + margen, bgr.shape[0])
    x0, x1 = max(xs.min() - margen, 0), min(xs.max() + 1 + margen, bgr.shape[1])
    out = np.dstack([bgr, mascara])[y0:y1, x0:x1].copy()
    out[out[..., 3] == 0, :3] = 0
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def parece_recorte(bgra: np.ndarray) -> bool:
    """True si la imagen ya es un recorte de conjuntiva (fondo transparente o negro en al menos 15 %)."""
    if bgra[..., 3].min() < 255:
        return True
    return float((bgra[..., :3].max(axis=2) <= 8).mean()) >= 0.15


# ------------------------------------------------------------------ inferencia (TFLite)
class Segmentador:
    """Carga modelos/segmentacion.tflite y devuelve (máscara, recorte BGRA, confianza)."""

    def __init__(self, ruta_tflite: str | Path, ruta_meta: str | Path | None = None):
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        self.it = Interpreter(model_path=str(ruta_tflite))
        self.it.allocate_tensors()
        self.ent = self.it.get_input_details()[0]
        self.sal = self.it.get_output_details()[0]
        self.tam = int(self.ent["shape"][1])
        self.meta = json.loads(Path(ruta_meta).read_text(encoding="utf-8")) if ruta_meta else {}
        self.umbral = float(self.meta.get("umbral", 0.5))

    def probabilidad(self, bgr: np.ndarray) -> np.ndarray:
        self.it.set_tensor(self.ent["index"], a_entrada(bgr, self.tam)[None].astype(self.ent["dtype"]))
        self.it.invoke()
        return self.it.get_tensor(self.sal["index"])[0, ..., 0]

    def __call__(self, bgr: np.ndarray):
        prob = self.probabilidad(bgr)
        mascara = posprocesar(prob, bgr.shape[:2], self.umbral)
        sel = cv2.resize(mascara, (self.tam, self.tam), interpolation=cv2.INTER_NEAREST) > 0
        confianza = float(prob[sel].mean()) if sel.any() else 0.0      # probabilidad media dentro de la máscara
        return mascara, recorte_bgra(bgr, mascara), confianza
