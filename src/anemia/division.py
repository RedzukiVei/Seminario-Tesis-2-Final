"""División del dataset por niño (evita fuga de datos entre entrenamiento y prueba).

Si un mismo niño tiene varias fotos y estas quedan en conjuntos distintos, el
modelo "ve" al niño durante el entrenamiento y las métricas salen infladas.
"""
from __future__ import annotations

import math
import random


def dividir_por_nino(registros: list[dict], proporciones: tuple[float, float, float] = (0.7, 0.15, 0.15),
                     semilla: int = 42) -> dict[str, list[dict]]:
    """Reparte los registros en 'entrenamiento', 'validacion' y 'prueba' sin separar a ningún niño.

    Cada registro debe tener la clave 'id_nino'.
    """
    if not math.isclose(sum(proporciones), 1.0, abs_tol=1e-6) or min(proporciones) <= 0:
        raise ValueError("Las proporciones deben ser positivas y sumar 1")
    ids = sorted({r["id_nino"] for r in registros})
    if len(ids) < 3:
        raise ValueError("Se necesitan al menos 3 niños distintos para dividir el dataset")
    random.Random(semilla).shuffle(ids)
    n_ent = min(max(1, round(len(ids) * proporciones[0])), len(ids) - 2)
    n_val = min(max(1, round(len(ids) * proporciones[1])), len(ids) - n_ent - 1)
    grupos = {"entrenamiento": set(ids[:n_ent]),
              "validacion": set(ids[n_ent:n_ent + n_val]),
              "prueba": set(ids[n_ent + n_val:])}
    return {k: [r for r in registros if r["id_nino"] in v] for k, v in grupos.items()}
