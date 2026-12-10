# Tamizaje de anemia infantil por imagen de la conjuntiva

Prototipo de investigación para el tamizaje temprano de anemia en niños de 6 a 59 meses a partir de una foto de la
conjuntiva palpebral, pensado para establecimientos de salud rurales (Caylloma, Arequipa). Funciona **sin conexión**,
en **español y quechua**, y explica dónde miró el modelo.

> **Aviso:** es una herramienta de tamizaje de un proyecto de investigación. No reemplaza el análisis de hemoglobina:
> todo resultado positivo debe confirmarse en el establecimiento de salud.

## Qué incluye

| Carpeta | Contenido |
|---|---|
| `src/anemia/` | Núcleo en Python: preprocesamiento (CIELab, CLAHE, AGT), segmentación de la conjuntiva, control de calidad, clasificación, calibración por dispositivo, explicabilidad (LIME / Grad-CAM), registro cifrado, reporte PDF y sincronización |
| `app/` | Demo de escritorio con Streamlit (español / quechua) |
| `movil/` | App Android en Flutter con los mismos modelos TFLite ([instrucciones](movil/README.md)) |
| `servidor/` | Servidor de sincronización (FastAPI + SQLite) con panel web para el referente clínico |
| `modelos/` | Modelos entrenados listos para usar (TFLite y joblib) |
| `scripts/` | Entrenamiento, evaluación, validación externa y preparación de la app móvil |
| `tests/` | Pruebas automáticas (pytest) |

Flujo: consentimiento → foto del ojo (o recorte) → segmentación automática (LinkNet) → control de calidad →
clasificación por color (calibrada al teléfono si existe) → explicación LIME → recomendaciones → registro local
cifrado → envío opcional al servidor de los casos **sin fotos**.

## Instalación (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt        # o requirements-lock.txt para versiones exactas
python -m pytest
```

Si la consola muestra mal las tildes: `$env:PYTHONIOENCODING="utf-8"`.

## Uso

**Demo de escritorio:** doble clic en `iniciar_demo.bat`, o

```powershell
streamlit run app\demo.py
```

- Acepta la foto completa del ojo (párpado inferior bajado; la conjuntiva se segmenta sola) o un recorte.
- **Dispositivo (cámara)** y **Calibrar un dispositivo nuevo**: con ≥ 20 fotos de conjuntiva tomadas con esa cámara
  (no hace falta la hemoglobina) se ajusta el modelo a la cámara.
- **PIN del establecimiento**: los casos se guardan cifrados en `casos_locales\`; sin el PIN no se pueden leer.
- Cada análisis genera un **reporte PDF**.
- Imágenes de ejemplo opcionales: variable de entorno `ANEMIA_EJEMPLOS` con una carpeta de fotos.

**Servidor de sincronización (opcional):**

```powershell
python servidor\servidor_sync.py --puerto 8000
```

Al primer arranque crea `servidor\almacen\` con la clave de establecimiento (para registrar equipos) y la clave de
administrador (para el panel `http://IP:8000/panel`). Desde la demo o la app se registra el equipo y se envían los
casos pendientes; el servidor no recibe fotografías y no duplica casos reenviados.

**Línea de comandos:**

```powershell
python scripts\10_analizar.py foto.jpg [--dispositivo "Telefono posta X"]
python scripts\10_analizar.py --calibrar "Telefono posta X" carpeta_con_20_fotos\
```

## Datos y reentrenamiento

Este repositorio **no incluye imágenes**. Los scripts `00`–`09` reproducen el entrenamiento y la evaluación si se
dispone de los conjuntos de datos:

- **CP-AnemiC** (niños de 6–59 meses, Ghana): datos de desarrollo. Fue retirado de Mendeley Data a pedido del autor.
- **Eyes-defy-anemia** (adultos, Italia e India), para segmentación y validación externa:
  [Kaggle](https://www.kaggle.com/datasets/harshwardhanfartale/eyes-defy-anemia) ·
  [IEEE DataPort](https://ieee-dataport.org/documents/eyes-defy-anemia) (DOI 10.21227/t5s2-4j73).

```powershell
python scripts\01_inventario.py --datos <carpeta CP-AnemiC> --salida resultados
python scripts\02_baseline.py --inventario resultados\inventario.csv --salida resultados
python scripts\06_modelo_color_tflite.py --version v1.1.0
python scripts\07_validacion_externa.py --eyes-defy "<carpeta Eyes-defy-anemia>"
python scripts\08_entrenar_segmentacion.py --eyes-defy "<carpeta Eyes-defy-anemia>" --version v1.3.0
python scripts\09_modelo_calibrable.py --eyes-defy "<carpeta Eyes-defy-anemia>"
```

Las salidas se escriben en `resultados\` (no versionada).

## Reglas que impone el código

- Nunca se divide por archivo: se agrupa por niño o foto de origen y se fusionan duplicados y casi duplicados.
- Los grupos con etiqueta contradictoria se excluyen y se informan.
- El umbral (sensibilidad ≥ 85 %) se elige solo con validación, nunca con la prueba.
- Un resultado solo cuenta si supera a los controles de forma/silueta y de azar.

## Estado

Versión del sistema **1.4.4**, modelos **1.3.0**. Los textos en quechua son un borrador pendiente de validación por
hablantes nativos.
