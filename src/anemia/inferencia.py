"""Preparación de la entrada, control de calidad (RF12) e inferencia con TFLite (on-device).

Lo comparten el entrenamiento (03_entrenar_cnn.py) y la demo (app/demo.py), para que la
imagen se prepare exactamente igual al entrenar y al usar el modelo.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .datos import bgr_y_mascara
from .preprocesamiento import aplicar_clahe


def preparar(bgra: np.ndarray, tam: int = 224, entrada: str = "color", preproc: str = "clahe",
             interpolacion: int = cv2.INTER_AREA):
    """Devuelve (rgb float32 tam×tam×3 en 0-255, máscara uint8 tam×tam).

    entrada: «color» (recorte completo), «silueta» (control: solo la forma) o «parches»
             (mosaico de parches tomados DENTRO de la conjuntiva: conserva color y textura vascular
             y elimina la forma del recorte, que en CP-AnemiC resultó ser una variable de confusión).
    preproc: «ninguno» o «clahe» (CLAHE sobre L* de CIELab, solo dentro de la conjuntiva).
    interpolacion: INTER_AREA para la CNN (como al entrenar); INTER_NEAREST para el modelo colorimétrico,
             porque no mezcla el borde de la conjuntiva con el fondo negro (cambiaría el color medio).
    """
    bgr, m = bgr_y_mascara(bgra)
    if entrada == "silueta":
        bgr = cv2.merge([m, m, m])
    elif preproc == "clahe":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lab[..., 0] = aplicar_clahe(lab[..., 0])
        bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        bgr[m == 0] = 0
    if entrada == "parches":
        rgb = cv2.cvtColor(mosaico_parches(bgr, m, tam), cv2.COLOR_BGR2RGB)
        return rgb.astype(np.float32), np.full((tam, tam), 255, np.uint8)
    if entrada in ("agt", "lab_agt"):
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        vasos = mapa_vasos(lab[..., 0] if preproc == "clahe" else aplicar_clahe(lab[..., 0]), m)
        if entrada == "agt":                 # solo la estructura vascular (CLAHE + AGT del OE1)
            bgr = cv2.merge([vasos, vasos, vasos])
        else:                                # canales R,G,B = L* (CLAHE), a* (enrojecimiento), vasos (AGT)
            a_ = lab[..., 1].copy(); a_[m == 0] = 0
            l_ = lab[..., 0].copy(); l_[m == 0] = 0
            bgr = cv2.merge([vasos, a_, l_])
    h, w = bgr.shape[:2]
    lado = max(h, w)                                            # cuadrado sin deformar
    lienzo = np.zeros((lado, lado, 3), np.uint8)
    mlienzo = np.zeros((lado, lado), np.uint8)
    y0, x0 = (lado - h) // 2, (lado - w) // 2
    lienzo[y0:y0 + h, x0:x0 + w] = bgr
    mlienzo[y0:y0 + h, x0:x0 + w] = m
    rgb = cv2.cvtColor(cv2.resize(lienzo, (tam, tam), interpolation=interpolacion), cv2.COLOR_BGR2RGB)
    mk = cv2.resize(mlienzo, (tam, tam), interpolation=cv2.INTER_NEAREST)
    return rgb.astype(np.float32), mk


def mapa_vasos(l_realzada: np.ndarray, m: np.ndarray, tam_bloque: int = 11, constante: float = 2.0) -> np.ndarray:
    """Mapa de vasos (255 = vaso) con AGT sobre L* realzado, solo dentro de la conjuntiva.

    Los vasos son más oscuros que su entorno, por eso se invierte el umbral de AGT. Se erosiona la máscara
    2 px para que el borde contra el fondo negro no aparezca como «vaso».
    """
    from .preprocesamiento import umbral_gaussiano_adaptativo
    vasos = 255 - umbral_gaussiano_adaptativo(l_realzada, tam_bloque, constante)
    interior = cv2.erode((m > 0).astype(np.uint8), np.ones((5, 5), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
    vasos[interior == 0] = 0
    return vasos


def mosaico_parches(bgr: np.ndarray, m: np.ndarray, tam: int = 224, celdas: int = 7,
                    semilla: int = 0) -> np.ndarray:
    """Mosaico celdas×celdas de parches cuadrados íntegramente dentro de la máscara (BGR uint8 tam×tam).

    El lado del parche se adapta al grosor de la conjuntiva (el mayor de 16, 12, 8, 6, 4 px que quepa).
    El muestreo es determinista (misma imagen → mismo mosaico).
    """
    rng = np.random.default_rng(semilla)
    celda = tam // celdas
    for p in (16, 12, 8, 6, 4):
        # borde constante 0: fuera de la imagen NO es conjuntiva (por defecto erode lo trata como tal)
        interior = cv2.erode((m > 0).astype(np.uint8), np.ones((p, p), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
        ys, xs = np.nonzero(interior)
        if len(ys) >= 1:
            break
    else:                                    # máscara degenerada: se usa el color medio
        media = bgr[m > 0].mean(0) if (m > 0).any() else np.zeros(3)
        return np.full((tam, tam, 3), media, np.uint8)
    lienzo = np.zeros((tam, tam, 3), np.uint8)
    idx = rng.choice(len(ys), celdas * celdas, replace=len(ys) < celdas * celdas)
    for k, i in enumerate(idx):
        y0, x0 = ys[i] - p // 2, xs[i] - p // 2          # erode centra el kernel: el parche cabe entero
        y0 = int(np.clip(y0, 0, bgr.shape[0] - p)); x0 = int(np.clip(x0, 0, bgr.shape[1] - p))
        parche = cv2.resize(bgr[y0:y0 + p, x0:x0 + p], (celda, celda), interpolation=cv2.INTER_LINEAR)
        r, c = divmod(k, celdas)
        lienzo[r * celda:(r + 1) * celda, c * celda:(c + 1) * celda] = parche
    if celdas * celda < tam:                                 # borde sobrante: se rellena estirando
        lienzo = cv2.resize(lienzo[:celdas * celda, :celdas * celda], (tam, tam), interpolation=cv2.INTER_NEAREST)
    return lienzo


@dataclass
class Calidad:
    aceptable: bool
    motivos: list
    brillo: float
    nitidez: float
    fraccion_conjuntiva: float


LADO_NITIDEZ = 256


def nitidez_interior(gris: np.ndarray, m: np.ndarray, lado: int = LADO_NITIDEZ) -> float:
    """Varianza del Laplaciano a resolución FIJA (lado mayor = 256 px) y solo en el INTERIOR de la conjuntiva.

    A resolución nativa una foto de 12 MP da valores mucho menores que un recorte de 144 px, y el borde contra el
    fondo negro inflaba la medida (v1.1: rechazaba fotos nítidas de Eyes-defy-anemia).
    """
    esc = lado / max(gris.shape)
    tam = (max(1, int(round(gris.shape[1] * esc))), max(1, int(round(gris.shape[0] * esc))))
    g = cv2.resize(gris, tam, interpolation=cv2.INTER_AREA if esc < 1 else cv2.INTER_LINEAR)
    mm = cv2.resize((m > 0).astype(np.uint8), tam, interpolation=cv2.INTER_NEAREST)
    interior = cv2.erode(mm, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if interior.sum() < 20:
        interior = mm > 0
    lap = cv2.Laplacian(g, cv2.CV_64F)
    return float(lap[interior].var()) if interior.any() else 0.0


def evaluar_calidad(bgra: np.ndarray, brillo_min: float = 25, brillo_max: float = 235,
                    nitidez_min: float = 6.0, fraccion_min: float = 0.10, verificar_nitidez: bool = True) -> Calidad:
    """Control de calidad simple de la captura (RF12). Los umbrales son propuestas a calibrar en campo.

    Nitidez (varianza del Laplaciano a 256 px, interior de la conjuntiva), calibrada con Eyes-defy-anemia:
    fotos nítidas p1 = 10.3, p50 = 70; desenfoque gaussiano σ = 3 px: p95 = 4.7  ->  umbral 6.0.
    Los recortes de CP-AnemiC son de baja resolución ya ampliada (p50 = 6.1): para recortes entregados ya
    procesados no se verifica la nitidez (verificar_nitidez=False); sí para fotos del ojo completo.
    Brillo: CP-AnemiC p1 = 55. Fracción de conjuntiva en el recorte: CP-AnemiC p1 = 0.13; fotos segmentadas 0.14–0.31.
    """
    bgr, m = bgr_y_mascara(bgra)
    sel = m > 0
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    brillo = float(gris[sel].mean()) if sel.any() else 0.0
    nitidez = nitidez_interior(gris, m)
    frac = float(sel.mean())
    motivos = []
    if brillo < brillo_min:
        motivos.append("motivo_oscura")
    if brillo > brillo_max:
        motivos.append("motivo_clara")
    if verificar_nitidez and nitidez < nitidez_min:
        motivos.append("motivo_borrosa")
    if frac < fraccion_min:
        motivos.append("motivo_pequena")
    return Calidad(not motivos, motivos, brillo, nitidez, frac)


class PredictorTFLite:
    """Carga el .tflite y el umbral; predice la probabilidad de anemia."""

    def __init__(self, ruta_tflite: str | Path, ruta_meta: str | Path | None = None):
        try:
            from tflite_runtime.interpreter import Interpreter        # en el dispositivo
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        self.it = Interpreter(model_path=str(ruta_tflite))
        self.it.allocate_tensors()
        self._n = 1
        self.ent = self.it.get_input_details()[0]
        self.sal = self.it.get_output_details()[0]
        self.tam = int(self.ent["shape"][1])
        meta = json.loads(Path(ruta_meta).read_text(encoding="utf-8")) if ruta_meta else {}
        self.umbral = float(meta.get("umbral_final", 0.5))
        self.preproc = meta.get("preproc", "clahe")
        self.meta = meta

    def __call__(self, lote: np.ndarray, max_lote: int = 32) -> np.ndarray:
        """Predice por lotes (LIME evalúa cientos de variantes: de a una era ~6 s, por lotes < 1 s)."""
        lote = np.asarray(lote, np.float32)
        out = []
        for i in range(0, len(lote), max_lote):
            x = lote[i:i + max_lote].astype(self.ent["dtype"])
            if self._n != len(x):
                self.it.resize_tensor_input(self.ent["index"], [len(x), *self.ent["shape"][1:]])
                self.it.allocate_tensors()
                self._n = len(x)
            self.it.set_tensor(self.ent["index"], x)
            self.it.invoke()
            out.append(self.it.get_tensor(self.sal["index"]).reshape(-1))
        return np.concatenate(out).astype(float) if out else np.array([])


class PredictorColor:
    """Modelo colorimétrico (Random Forest sobre las 6 características de color de la conjuntiva).

    Acepta lotes de imágenes RGB float (fondo negro = fuera de la conjuntiva), igual que PredictorTFLite,
    para poder explicarlo con LIME: al «apagar» superpíxeles cambia el color medio de la región restante.
    """

    def __init__(self, ruta_joblib: str | Path):
        import joblib
        d = joblib.load(ruta_joblib)
        self.modelo, self.columnas, self.umbral = d["modelo"], d["columnas"], float(d["umbral"])
        self.auc_cv = d.get("auc_cv")

    def caracteristicas(self, rgb: np.ndarray) -> np.ndarray | None:
        from .preprocesamiento import extraer_caracteristicas
        bgr = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        m = (bgr.max(axis=2) > 8).astype(np.uint8) * 255
        if not m.any():
            return None
        c = extraer_caracteristicas(bgr, m)
        return np.array([c[k] for k in self.columnas], float)

    def __call__(self, lote: np.ndarray) -> np.ndarray:
        feats = [self.caracteristicas(x) for x in np.asarray(lote)]
        validos = [f for f in feats if f is not None]
        p = self.modelo.predict_proba(np.array(validos))[:, 1] if validos else []
        it = iter(p)
        return np.array([next(it) if f is not None else 0.5 for f in feats])
