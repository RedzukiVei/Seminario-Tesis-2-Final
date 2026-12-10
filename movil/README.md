# App móvil – Tamizaje de anemia infantil (Flutter + TFLite)

App Android que funciona **sin conexión** (RF09, RNF03) y usa los mismos modelos TFLite que la demo:
segmentación LinkNet, control de calidad (RF12), modelo de color (o logística calibrada al teléfono),
explicación LIME (OE2), interfaz en español y quechua (OE3) y registro cifrado de casos (RNF07).
Con red, sincroniza con el servidor (`servidor/servidor_sync.py`): casos (RF13) y versiones de modelos (UC-07, RF10).

## Compilar

```powershell
python scripts/12_preparar_movil.py          # copia modelos, textos y foto de ejemplo a movil/assets
cd movil
flutter test                                  # equivalencia con Python y sincronización de punta a punta
flutter build apk --release --split-per-abi   # build/app/outputs/flutter-apk/*.apk
```

En Windows la ruta de este repositorio supera el límite de 260 caracteres y la compilación falla al escribir
recursos: copie `movil/` a una ruta corta (por ejemplo `robocopy movil C:\dev\movil /MIR /XD build .dart_tool`)
y compile allí. Use el APK `arm64-v8a` en celulares actuales.

`flutter test` necesita los datos de referencia de `python scripts/11_referencias_movil.py` (si faltan, esas pruebas se omiten).

## Instalar en el teléfono (Android 9 o superior)

1. Copie `app-release.apk` al teléfono (cable, Drive o WhatsApp).
2. Ábralo y permita «instalar apps de origen desconocido» para esa aplicación cuando Android lo pida.
3. Abra **Tamizaje anemia**.

## Sincronizar con el servidor (opcional; la app funciona sin él)

1. En la PC: `python servidor/servidor_sync.py`. Muestra la dirección (`http://IP:8000`), la clave de
   establecimiento y la clave del panel web. PC y teléfono deben estar en la **misma red Wi-Fi**; si Windows
   pregunta, permita el acceso de Python en redes privadas.
2. En la app: **Administración** → crear una clave de administrador → escribir la dirección, el nombre del teléfono,
   el establecimiento y la clave de establecimiento → **Registrar teléfono**.
3. Los casos guardados se envían solos cuando hay conexión, o con **Enviar casos pendientes**. Se ven en
   `http://IP:8000/panel` (usuario: cualquiera; clave: la de administrador).
4. **UC-07**: para publicar modelos nuevos, copie los archivos a `modelos/` y ejecute
   `python servidor/servidor_sync.py --publicar 1.4.0 --notas "…"`. En la app: **Buscar y aplicar actualización**.
   La app verifica el SHA-256 de cada archivo y que los modelos carguen; si algo falla, conserva la versión actual.

## Medir el tiempo en el teléfono (CP-18, RNF01)

**Administración → Medir rendimiento**: analiza 10 veces la foto de ejemplo (1600 px) y muestra la media y el p95
de cada etapa, el total y el tiempo de la explicación LIME. **Copiar informe** para pegarlo en la tesis.

## Diferencias con la demo de escritorio

- La foto se reduce a 1600 px al tomarla (el análisis trabaja a ≤ 1024 px, igual que en Python).
- LIME usa celdas de una grilla de 16 px dentro de la conjuntiva en lugar de superpíxeles SLIC, y 200 muestras
  en lugar de 600, para que sea rápido en el teléfono.
- El cifrado es AES-256-GCM con clave PBKDF2-SHA256 del PIN (en la demo, Fernet con scrypt).
- Los textos nuevos de la app (`assets/i18n_movil.json`) están solo en español hasta que se validen en quechua.
