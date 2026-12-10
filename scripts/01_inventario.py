"""Paso 1 – Inventario y auditoría del dataset (duplicados, grupos, conflictos de etiqueta).

Uso (desde la carpeta 'codigo_tesis'):
    python scripts/01_inventario.py --datos ".." --salida resultados
Genera resultados/inventario.csv y resultados/auditoria_dataset.md
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from anemia import datos as D  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True, help="carpeta con las imágenes")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--hamming", type=int, default=8, help="distancia dHash (de 256 bits) para casi-duplicados; -1 = desactivar")
    a = ap.parse_args()
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)

    rutas = [r for r in D.listar_imagenes(a.datos) if "codigo_tesis" not in r.parts]
    print(f"{len(rutas)} imágenes encontradas")
    filas, dh, pix, nino = [], [], [], []
    for k, r in enumerate(rutas, 1):
        try:
            bgra = D.leer_rgba(r)
        except FileNotFoundError:
            print("  ilegible:", r.name); continue
        bgr, m = D.bgr_y_mascara(bgra)
        info = D.parsear_nombre(r.name)
        h, w = bgr.shape[:2]
        sel = m > 0
        fila = {
            "archivo": r.name, "ruta": str(r), **info,
            "ancho": w, "alto": h, "area_mascara": int(sel.sum()),
            "fraccion_mascara": float(sel.mean()),
            "alfa_usado": bool(bgra[..., 3].min() < 255),
            "md5_archivo": D.huella_md5(r), "md5_pixeles": D.huella_pixeles_canonica(bgr),
        }
        filas.append(fila)
        dh.append(D.dhash_canonico(bgr)); pix.append(fila["md5_pixeles"])
        nino.append(f"{info['clase']}|{info['serie']}|{info['num']}" if not info["nombre_irregular"] else None)
        if k % 500 == 0: print(f"  {k}/{len(rutas)}")
    df = pd.DataFrame(filas)
    df["dhash"] = dh
    df["grupo_final"] = D.agrupar(nino, pix, dh, a.hamming)
    g = df.groupby("grupo_final")["clase"].nunique()
    df["grupo_conflicto"] = df["grupo_final"].map(g > 1)
    df.to_csv(out / "inventario.csv", index=False, encoding="utf-8")

    # ------------------------------------------------------------ informe
    n = len(df); gr = df.groupby("grupo_final")
    por_clase_arch = df["clase"].value_counts().to_dict()
    por_clase_grupo = gr["clase"].agg(lambda s: s.mode().iat[0]).value_counts().to_dict()
    tam = gr.size()
    L = []
    L.append("# Auditoría del dataset\n")
    L.append(f"- Archivos de imagen: **{n}** ({por_clase_arch})")
    L.append(f"- Archivos con nombre irregular (clase o número no reconocidos): {int(df['nombre_irregular'].sum())}")
    L.append(f"- Casi-duplicados: umbral dHash = {a.hamming} bits de {D.NBITS} (−1 = desactivado)")
    L.append(f"- Contenido de archivo único (md5 de archivo): {df['md5_archivo'].nunique()}")
    L.append(f"- Píxeles únicos (md5 de píxeles, invariante a reflejos): {df['md5_pixeles'].nunique()}")
    L.append(f"- Números de niño/foto distintos (clase+número): {df.loc[~df['nombre_irregular'],['clase','serie','num']].drop_duplicates().shape[0]}")
    L.append(f"- **Grupos finales (unidad real de división): {len(tam)}** → {por_clase_grupo}")
    L.append(f"- Archivos por grupo: mediana {int(tam.median())}, máx. {int(tam.max())}; grupos de 1 archivo: {int((tam==1).sum())}")
    L.append(f"- Archivos «originales» (sin sufijo, sin (n), sin Copy): {int(df['es_original'].sum())}")
    L.append(f"- Series de nombres: {dict(Counter(df['serie']))}")
    L.append(f"- Sufijos de variante encontrados: {dict(Counter(df['sufijo']))}")
    conf = df[df["grupo_conflicto"]]
    L.append(f"- **Grupos con etiqueta contradictoria** (misma imagen/niño en ambas clases): {conf['grupo_final'].nunique()} grupos, {len(conf)} archivos")
    L.append(f"- Tamaño de imagen: ancho {df['ancho'].min()}–{df['ancho'].max()} (mediana {int(df['ancho'].median())}), alto {df['alto'].min()}–{df['alto'].max()}")
    for c in ("anemico", "no_anemico"):
        s = df[df["clase"] == c]
        if len(s):
            L.append(f"- {c}: ancho mediano {int(s['ancho'].median())}, alto mediano {int(s['alto'].median())}, fracción de máscara mediana {s['fraccion_mascara'].median():.2f}")
    pct = 100 * conf["grupo_final"].nunique() / max(len(tam), 1)
    if pct > 5:
        L.append(f"- **ADVERTENCIA:** {pct:.0f}% de los grupos son contradictorios; probablemente el umbral de casi-duplicados es demasiado alto (pruebe --hamming 4 o --hamming -1).")
    L.append("\n**Lectura:** la cantidad que importa para entrenar y evaluar es la de *grupos finales*, no la de archivos. "
             "Si ancho/alto o fracción de máscara difieren mucho entre clases, el modelo podría aprender el recorte y no la palidez "
             "(ver 02_baseline.py, control «solo forma»).")
    (out / "auditoria_dataset.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
