"""Demo de extremo a extremo (CP-09), sin conexión, en español y quechua.

consentimiento -> foto del ojo (o recorte) -> segmentación automática -> calidad -> clasificación (con calibración
del dispositivo si existe) -> explicación LIME -> recomendaciones -> registro local cifrado del caso -> envío opcional
de los casos sin fotos al servidor de sincronización (RF13), igual que la app móvil.

    streamlit run app/demo.py
Imágenes de ejemplo (opcional): variable de entorno ANEMIA_EJEMPLOS con una carpeta de fotos/recortes.
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from anemia import VERSION_MODELOS, __version__, xai  # noqa: E402
from anemia.datos import decodificar_rgba, listar_imagenes  # noqa: E402
from anemia.registro import RegistroCifrado  # noqa: E402
from anemia.reporte import generar_pdf  # noqa: E402
from anemia.sincronizacion import ErrorSync, Sincronizador  # noqa: E402
from anemia.sistema import Sistema  # noqa: E402

TEXTOS = json.loads((RAIZ / "app" / "i18n.json").read_text(encoding="utf-8"))
CASOS = Path(os.environ.get("ANEMIA_CASOS", RAIZ / "casos_locales"))
EJEMPLOS = Path(os.environ.get("ANEMIA_EJEMPLOS", RAIZ.parent.parent / "datos_externos" / "ejemplos"))


@st.cache_resource
def cargar_sistema() -> Sistema:
    return Sistema(RAIZ / "modelos", RAIZ / "calibraciones")


def para_mostrar(bgr: np.ndarray, lado: int = 1200) -> np.ndarray:
    """RGB reducido para la pantalla (una foto de 12 MP no se envía completa al navegador)."""
    esc = min(1.0, lado / max(bgr.shape[:2]))
    if esc < 1:
        bgr = cv2.resize(bgr, (int(bgr.shape[1] * esc), int(bgr.shape[0] * esc)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def leer_subida(archivo) -> np.ndarray:
    return decodificar_rgba(np.frombuffer(archivo.getvalue(), np.uint8), archivo.name)


def barra_lateral(T, s: Sistema):
    st.sidebar.caption(f"{T['version_sistema']}: v{__version__} · modelos v{VERSION_MODELOS}")
    st.sidebar.markdown(f"**{T['modelo_principal']}:** {T['color_rf']} `{s.color.meta.get('version', '?')}`")
    st.sidebar.caption(f"{T['segmentacion']}: " + (f"LinkNet `{s.segmentador.meta.get('version', '?')}` "
                       f"(IoU {s.segmentador.meta.get('iou_cv', float('nan')):.2f})" if s.segmentador else T["no_disponible"]))
    calibs = s.calibraciones()
    opciones = [T["sin_calibrar"]] + list(calibs)
    elegido = st.sidebar.selectbox(T["dispositivo"], opciones)
    calib = calibs.get(elegido)
    if calib is None:
        st.sidebar.warning(T["aviso_sin_calibrar"])
    else:
        st.sidebar.success(f"{T['calibrado_con']} {calib['n_fotos']} {T['fotos']} ({calib['fecha'][:10]})")
    with st.sidebar.expander(T["calibrar_titulo"]):
        st.caption(T["calibrar_ayuda"])
        nombre = st.text_input(T["calibrar_nombre"], key="nombre_disp")
        fotos = st.file_uploader(T["calibrar_fotos"], type=["png", "jpg", "jpeg"], accept_multiple_files=True,
                                 key="fotos_calib")
        if st.button(T["calibrar_boton"], disabled=not (nombre and fotos)) and nombre and fotos:
            try:
                with st.spinner("…"):
                    cal, resumen = s.crear_calibracion([leer_subida(f) for f in fotos], nombre)
                ruta = s.guardar_calibracion(cal)
                st.success(f"{T['calibracion_ok']} ({resumen['usadas']} {T['fotos']}) → {ruta.name}")
                if cal.get("advertencia"):
                    st.warning(T["calibracion_pocas"])
                st.rerun()
            except ValueError as e:
                st.error(f"{T['calibracion_error']}: {e}")
    return calib


def panel_registro(T):
    """PIN del establecimiento: abre el registro cifrado de casos (sin PIN no se guarda nada)."""
    pin = st.sidebar.text_input(T["pin"], type="password", help=T["pin_ayuda"])
    if not pin:
        st.sidebar.info(T["sin_pin"])
        return None
    try:
        registro = RegistroCifrado(CASOS, pin)
    except (ValueError, PermissionError) as e:
        st.sidebar.error(str(e))
        return None
    with st.sidebar.expander(T["ver_casos"]):
        casos = registro.leer()
        st.caption(f"{len(casos)} {T['casos']}")
        if casos:
            import pandas as pd
            df = pd.DataFrame(casos)
            st.dataframe(df[[c for c in ("fecha", "codigo", "edad_meses", "riesgo_alto", "probabilidad", "dispositivo")
                             if c in df]], hide_index=True)
            st.download_button(T["exportar_csv"], df.to_csv(index=False).encode("utf-8"), "casos.csv", "text/csv")
    return registro


def panel_sincronizacion(T, registro):
    """RF13: registra el equipo en el servidor y envía los casos sin fotos (mismo servidor que la app móvil)."""
    sync = Sincronizador(CASOS)
    with st.sidebar.expander(T["sync_titulo"]):
        st.caption(T["sync_ayuda"])
        if sync.registrado:
            st.caption(f"{T['registrado_en']} {sync.config['servidor']} ({sync.config.get('establecimiento', '')})")
            if st.button(T["cambiar_servidor"]):
                sync.olvidar()
                st.rerun()
        else:
            servidor = st.text_input(T["servidor"], key="sync_servidor")
            disp = st.text_input(T["dispositivo"], value="PC-demo", key="sync_disp")
            est = st.text_input(T["establecimiento"], key="sync_est")
            clave = st.text_input(T["clave_establecimiento"], type="password", key="sync_clave")
            if st.button(T["registrar"], disabled=not (servidor and disp and est and clave)):
                try:
                    sync.registrar(servidor, disp, est, clave)
                    st.rerun()
                except ErrorSync as e:
                    st.error(f"{T['sync_error']}: {e}")
            return
        if registro is None:
            st.info(T["sync_sin_pin"])
            return
        pend = sync.pendientes(registro.leer())
        st.caption(f"{len(pend)} {T['casos_pendientes']}")
        if st.button(T["sincronizar"], disabled=not pend):
            try:
                st.success(f"{T['sincronizado_ok']}: {sync.subir(registro.leer())}")
            except ErrorSync as e:
                st.error(f"{T['sync_error']}: {e}")


def main() -> None:
    st.set_page_config(page_title="Anemia – Caylloma", page_icon="👁️", layout="centered")
    idioma = st.sidebar.radio("Idioma / Simi", ["es", "qu"],
                              format_func=lambda c: {"es": "Español", "qu": "Runasimi (quechua)"}[c])
    T = TEXTOS[idioma]
    if idioma == "qu":
        st.sidebar.caption("⚠️ " + TEXTOS["_nota"])
    st.title(T["titulo"])
    st.caption(T["subtitulo"])
    st.warning(T["aviso"])

    s = cargar_sistema()
    if s.color is None:
        st.error(T["sin_modelo"])
        return
    calib = barra_lateral(T, s)
    registro = panel_registro(T)
    panel_sincronizacion(T, registro)

    with st.expander(T["datos_nino"], expanded=True):
        c1, c2 = st.columns(2)
        codigo = c1.text_input(T["codigo"])
        edad = c2.number_input(T["edad"], 6, 59, 24)
        consentimiento = st.checkbox(T["consentimiento"])

    archivo = st.file_uploader(T["subir"], type=["png", "jpg", "jpeg"])
    ejemplos = listar_imagenes(EJEMPLOS) if EJEMPLOS.exists() else []
    ejemplo = st.selectbox(T["ejemplo"], ["—"] + [p.name for p in ejemplos]) if ejemplos else "—"
    if archivo is not None:
        bgra = leer_subida(archivo)
    elif ejemplo != "—":
        bgra = decodificar_rgba(np.fromfile(str(EJEMPLOS / ejemplo), np.uint8), ejemplo)
    else:
        return

    if not st.button(T["analizar"], type="primary", disabled=not consentimiento):
        if not consentimiento:
            st.info(T["falta_consentimiento"])
        st.image(para_mostrar(bgra[..., :3]), use_container_width=True)
        return
    r = s.analizar(bgra, calib)
    if r.modo_entrada == "foto" and r.mascara is not None:
        vista = bgra[..., :3].copy()
        cont, _ = cv2.findContours((r.mascara > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vista, cont, -1, (0, 255, 0), max(2, vista.shape[1] // 300))
        st.image(para_mostrar(vista), use_container_width=True,
                 caption=f"{T['conjuntiva_detectada']} ({T['confianza_seg']}: {r.confianza_seg:.2f})")
    if not r.ok:
        motivo = T.get(r.motivo, r.motivo)
        if r.motivo == "calidad_mala":
            motivo += " (" + ", ".join(T[m] for m in r.calidad.motivos) + ")"
        st.error(motivo)
        return

    st.subheader(T["resultado"])
    (st.error if r.riesgo_alto else st.success)(T["riesgo_alto"] if r.riesgo_alto else T["riesgo_bajo"])
    c1, c2, c3 = st.columns(3)
    c1.metric(T["probabilidad"], f"{r.probabilidad:.2f}")
    c2.metric(T["umbral"], f"{r.umbral:.2f}")
    c3.metric(T["tiempo"], f"{sum(r.tiempos_ms.values()):.0f} ms")
    st.caption(f"{T['modelo_usado']}: {r.modelo}")

    st.subheader(T["explicacion"])
    with st.spinner("LIME…"):
        mapa = xai.lime_mapa(s.predictor_lime(calib), r.x, r.mascara_x, muestras=300)
    a, b = st.columns(2)
    a.image(r.x.astype(np.uint8), use_container_width=True)
    b.image(xai.superponer(r.x.astype(np.uint8), mapa), use_container_width=True)
    st.caption(T["explicacion_txt"])

    st.subheader(T["recomendaciones"])
    st.info(T["rec_alto"] if r.riesgo_alto else T["rec_bajo"])

    caso = {"uuid": str(uuid.uuid4()), "fecha": datetime.now().isoformat(timespec="seconds"), "codigo": codigo,
            "edad_meses": int(edad), "consentimiento": True, "version_modelos": VERSION_MODELOS,
            "calibrado": calib is not None,
            "probabilidad": r.probabilidad, "umbral": r.umbral, "riesgo_alto": bool(r.riesgo_alto), "modelo": r.modelo,
            "modo_entrada": r.modo_entrada, "confianza_segmentacion": r.confianza_seg, "idioma": idioma,
            "dispositivo": calib["dispositivo"] if calib else None}
    pdf = generar_pdf(T, caso, r.x, xai.superponer(r.x.astype(np.uint8), mapa))
    st.download_button(T["descargar_pdf"], pdf, file_name=f"tamizaje_{codigo or 'caso'}_{caso['fecha'][:10]}.pdf",
                       mime="application/pdf")
    if registro is not None:
        registro.guardar(caso)
        st.caption(T["guardado"])
    else:
        st.caption(T["no_guardado"])


if __name__ == "__main__":
    main()
