"""Reporte PDF del tamizaje para el referente clínico (ACT-003 del Cap. IV), en español o quechua."""
from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fpdf import FPDF


def _png_temporal(rgb: np.ndarray, d: Path, nombre: str) -> str:
    ruta = d / nombre
    cv2.imencode(".png", cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR))[1].tofile(str(ruta))
    return str(ruta)


def _txt(s: str) -> str:
    """fpdf con fuentes base usa latin-1: se reemplazan los pocos caracteres fuera de ese juego."""
    return (s.replace("≥", ">=").replace("–", "-").replace("—", "-").replace("’", "'").replace("…", "...")
             .encode("latin-1", "replace").decode("latin-1"))


def generar_pdf(T: dict, caso: dict, imagen_rgb: np.ndarray | None = None, mapa_rgb: np.ndarray | None = None) -> bytes:
    pdf = FPDF(format="A4"); pdf.set_auto_page_break(True, 15); pdf.add_page()
    pdf.set_font("Helvetica", "B", 15); pdf.multi_cell(0, 8, _txt(T["titulo"]), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9); pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(0, 5, _txt(T["subtitulo"] + " - " + datetime.now().strftime("%Y-%m-%d %H:%M")), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0); pdf.ln(2)
    filas = [(T["codigo"], caso.get("codigo") or "-"), (T["edad"], str(caso.get("edad_meses", "-"))),
             (T["probabilidad"], f"{caso['probabilidad']:.2f}"), (T["umbral"], f"{caso['umbral']:.2f}"),
             (T["modelo_usado"], caso.get("modelo", "-")), (T["dispositivo"], caso.get("dispositivo") or T["sin_calibrar"])]
    pdf.set_font("Helvetica", "", 10)
    ancho_etiqueta = 85   # mm; una etiqueta más larga (p. ej. el umbral) pasa a la línea siguiente sin pisar el valor
    for k, v in filas:
        x, y = pdf.l_margin, pdf.get_y()
        pdf.set_font("Helvetica", "B", 10)
        pdf.multi_cell(ancho_etiqueta - 2, 6, _txt(k), align="L", new_x="LMARGIN", new_y="NEXT")
        fin_etiqueta = pdf.get_y()
        pdf.set_xy(x + ancho_etiqueta, y); pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, _txt(str(v)), align="L", new_x="LMARGIN", new_y="NEXT")
        pdf.set_y(max(fin_etiqueta, pdf.get_y()))
    pdf.ln(2)
    alto = caso["riesgo_alto"]
    pdf.set_fill_color(*((248, 215, 218) if alto else (212, 237, 218)))
    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(0, 9, _txt(T["riesgo_alto"] if alto else T["riesgo_bajo"]), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    if imagen_rgb is not None:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            y = pdf.get_y()
            pdf.image(_png_temporal(imagen_rgb, d, "img.png"), x=15, y=y, w=80)
            if mapa_rgb is not None:
                pdf.image(_png_temporal(mapa_rgb, d, "lime.png"), x=110, y=y, w=80)
            pdf.set_y(y + 82)
        pdf.set_font("Helvetica", "I", 9); pdf.multi_cell(0, 5, _txt(T["explicacion_txt"]), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2); pdf.set_font("Helvetica", "B", 11); pdf.multi_cell(0, 7, _txt(T["recomendaciones"]), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10); pdf.multi_cell(0, 6, _txt(T["rec_alto"] if alto else T["rec_bajo"]), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4); pdf.set_font("Helvetica", "", 8); pdf.set_text_color(120, 0, 0)
    pdf.multi_cell(0, 4.5, _txt(T["aviso"]), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
