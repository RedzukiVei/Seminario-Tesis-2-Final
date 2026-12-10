"""Modelo colorimétrico desplegable en TFLite: la extracción de las 6 características va DENTRO del grafo.

Entrada: imagen RGB float 0-255 (tam×tam) con fondo negro fuera de la conjuntiva, preparada con
preparar(..., interpolacion=cv2.INTER_NEAREST) para no mezclar el borde con el fondo.
Las características reproducen extraer_caracteristicas(): medias de L*, a*, b* (CIELab, como OpenCV con
corrección sRGB), rojo, verde y su diferencia, solo sobre los píxeles de la conjuntiva.
"""
from __future__ import annotations

import tensorflow as tf

UMBRAL_NEGRO = 8.0
_M = tf.constant([[0.412453, 0.357580, 0.180423],
                  [0.212671, 0.715160, 0.072169],
                  [0.019334, 0.119193, 0.950227]], tf.float32)   # sRGB lineal -> XYZ (D65), igual que OpenCV
_BLANCO = tf.constant([0.950456, 1.0, 1.088754], tf.float32)


def _f(t):
    return tf.where(t > 0.008856, tf.pow(tf.maximum(t, 1e-8), 1.0 / 3.0), 7.787 * t + 16.0 / 116.0)


PASO = 2   # se usa 1 de cada PASO píxeles por eje: las medias casi no cambian y el cómputo baja PASO² veces


def caracteristicas_tf(x, paso: int = PASO):
    """x: (n, h, w, 3) RGB 0-255 -> (n, 6) [L, a, b, R, G, R-G] con L en 0-100 y a, b centrados en 0."""
    x = tf.cast(x, tf.float32)[:, ::paso, ::paso, :]
    mascara = tf.cast(tf.reduce_max(x, axis=-1) > UMBRAL_NEGRO, tf.float32)      # (n, h, w)
    n_pix = tf.maximum(tf.reduce_sum(mascara, axis=[1, 2]), 1.0)               # (n,)
    rgb = x / 255.0
    lineal = tf.where(rgb <= 0.04045, rgb / 12.92, tf.pow((rgb + 0.055) / 1.055, 2.4))
    xyz = tf.einsum("nhwc,kc->nhwk", lineal, _M) / _BLANCO
    fx, fy, fz = _f(xyz[..., 0]), _f(xyz[..., 1]), _f(xyz[..., 2])
    y = xyz[..., 1]
    L = tf.where(y > 0.008856, 116.0 * fy - 16.0, 903.3 * y)
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    media = lambda c: tf.reduce_sum(c * mascara, axis=[1, 2]) / n_pix
    R, G = media(x[..., 0]), media(x[..., 1])
    return tf.stack([media(L), media(a), media(b), R, G, R - G], axis=1)


class CaracteristicasColor(tf.keras.layers.Layer):
    def call(self, x):
        return caracteristicas_tf(x)


def construir(tam: int = 224, normalizador=None, l2: float = 1e-3, semilla: int = 0):
    """Modelo completo imagen -> probabilidad de anemia, y la cabeza (6 características -> probabilidad)."""
    ini = tf.keras.initializers.GlorotUniform(seed=semilla)
    reg = tf.keras.regularizers.l2(l2)
    norm = normalizador or tf.keras.layers.Normalization()
    capas = [tf.keras.layers.Dense(64, "relu", kernel_initializer=ini, kernel_regularizer=reg),
             tf.keras.layers.Dense(32, "relu", kernel_initializer=ini, kernel_regularizer=reg),
             tf.keras.layers.Dense(1, "sigmoid", kernel_initializer=ini)]
    c_in = tf.keras.Input((6,))
    z = norm(c_in)
    for c in capas:
        z = c(z)
    cabeza = tf.keras.Model(c_in, z)
    x_in = tf.keras.Input((tam, tam, 3))
    modelo = tf.keras.Model(x_in, cabeza(CaracteristicasColor()(x_in)))
    return modelo, cabeza, norm
