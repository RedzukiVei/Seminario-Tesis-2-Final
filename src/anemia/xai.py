"""Explicabilidad (RF05 / OE2): Grad-CAM y LIME para el clasificador CNN.

Además de generar el mapa, se mide qué fracción de la relevancia cae DENTRO de la
máscara de la conjuntiva («fracción en conjuntiva»). Es la prueba de sanidad del
Capítulo V aplicada a la explicación: si la relevancia se concentra en el fondo o en
el borde del recorte, el modelo no está mirando la palidez.
"""
from __future__ import annotations

import cv2
import numpy as np


# ------------------------------------------------------------------ Grad-CAM
def _ultima_conv(modelo):
    """Busca la última capa con salida 4D (dentro del backbone si está anidado)."""
    import tensorflow as tf
    for capa in reversed(modelo.layers):
        if isinstance(capa, tf.keras.Model):
            sub = _ultima_conv(capa)
            if sub is not None:
                return capa, sub
        try:
            forma = capa.output.shape
        except (AttributeError, ValueError):
            continue
        if len(forma) == 4:
            return None, capa
    return None


def gradcam(modelo, x: np.ndarray) -> np.ndarray:
    """Mapa Grad-CAM (alto, ancho) en [0, 1] para una imagen x (alto, ancho, 3) float32 0-255.

    Supone la estructura de construir() en 03_entrenar_cnn.py:
    entrada -> aumentación -> preprocess -> backbone -> GAP -> dropout -> densa sigmoide.
    """
    import tensorflow as tf
    backbone = next(c for c in modelo.layers if isinstance(c, tf.keras.Model) and "mobilenet" in c.name.lower())
    conv = backbone.get_layer("out_relu")
    extractor = tf.keras.Model(backbone.inputs, [conv.output, backbone.output])
    cabeza = [c for c in modelo.layers[modelo.layers.index(backbone) + 1:]]
    xin = tf.convert_to_tensor(x[None].astype(np.float32))
    xin = tf.keras.applications.mobilenet_v2.preprocess_input(xin)
    with tf.GradientTape() as tape:
        mapas, salida = extractor(xin, training=False)
        tape.watch(mapas)
        z = mapas
        z = tf.reduce_mean(z, axis=(1, 2))                       # GAP (equivale a la cabeza)
        for c in cabeza:
            if isinstance(c, tf.keras.layers.GlobalAveragePooling2D):
                continue
            z = c(z, training=False)
        logit = tf.math.log(z + 1e-7) - tf.math.log(1 - z + 1e-7)
    grads = tape.gradient(logit, mapas)[0]
    pesos = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(mapas[0] * pesos, axis=-1)).numpy()
    if cam.max() > 0:
        cam /= cam.max()
    return cv2.resize(cam, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------ LIME
def lime_mapa(predecir, x: np.ndarray, mascara: np.ndarray | None = None, muestras: int = 600,
              semilla: int = 0) -> np.ndarray:
    """Mapa LIME (alto, ancho) con el peso de cada superpíxel hacia «anémico» (puede ser negativo).

    predecir: función (n, alto, ancho, 3) float -> probabilidad de anemia (n,).
    """
    from lime import lime_image
    from skimage.segmentation import slic

    def clf(lote):
        p = np.asarray(predecir(np.asarray(lote, np.float32))).reshape(-1)
        return np.stack([1 - p, p], axis=1)

    def segmentar(img):
        seg = slic(img.astype(np.uint8), n_segments=60, compactness=10, start_label=0,
                   mask=(mascara > 0) if mascara is not None else None)
        return seg + 1 if mascara is not None else seg   # fondo = 0 como su propio segmento

    exp = lime_image.LimeImageExplainer(random_state=semilla).explain_instance(
        x.astype(np.double), clf, labels=(1,), hide_color=0, num_samples=muestras,
        segmentation_fn=segmentar)
    pesos = dict(exp.local_exp[1])
    mapa = np.vectorize(lambda s: pesos.get(s, 0.0))(exp.segments).astype(np.float32)
    if mascara is not None:
        mapa[mascara == 0] = 0.0      # el fondo no se explica (apagarlo no cambia nada; evita pintarlo al normalizar)
    return mapa


# ------------------------------------------------------------------ utilidades
def fraccion_en_conjuntiva(mapa: np.ndarray, mascara: np.ndarray) -> float:
    """Fracción de la relevancia positiva que cae dentro de la máscara de conjuntiva."""
    pos = np.clip(mapa, 0, None)
    tot = pos.sum()
    return float(pos[mascara > 0].sum() / tot) if tot > 0 else float("nan")


def superponer(rgb: np.ndarray, mapa: np.ndarray, alfa: float = 0.45) -> np.ndarray:
    """Superpone un mapa [0,1] (o con signo, se usa la parte positiva) sobre la imagen RGB uint8."""
    m = np.clip(mapa, 0, None)
    if m.max() > 0:
        m = m / m.max()
    color = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return np.clip((1 - alfa) * rgb.astype(np.float32) + alfa * color, 0, 255).astype(np.uint8)
