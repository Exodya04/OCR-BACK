# CLAUDE.md — doc-extractor

Servicio que recibe la foto (o el PDF) de un documento de identidad (INE, pasaporte, acta de
nacimiento mexicana), descarta fotos borrosas o con reflejos, clasifica el documento, extrae sus
datos a JSON y los valida con reglas deterministas (CURP, MRZ ICAO 9303, fechas, vigencia).

Dos motores con la misma salida (`service.ProcessResult`), elegidos con `EXTRACTOR_BACKEND`:

| Motor | Qué usa | Costo | Notas |
|---|---|---|---|
| `ocr` (por defecto) | PaddleOCR local + reglas + MRZ | Gratis, sin red tras la 1.ª descarga de modelos | ~2 s/imagen en CPU con oneDNN |
| `claude` | API de Anthropic (structured outputs + pydantic) | Pago por uso; requiere credencial | Más tolerante a diseños y fotos difíciles |

## Flujo

**Común:** si llega un PDF, `pdf_input` convierte su 1.ª página en imagen (pypdfium2). Luego
`blur_check.check_blur` (varianza del Laplaciano a 1000 px): si es borrosa, se rechaza sin gastar nada más.

**OCR (`service._process_ocr`):**
1. `preprocess.crop_document` — contorno del documento + corrección de perspectiva (si no lo encuentra, usa la foto completa). Un PDF no se recorta.
2. `preprocess.check_quality` — reflejo (`MAX_GLARE_RATIO`) y lado corto mínimo (`MIN_DOC_SHORT_SIDE`). La resolución
   rechaza de inmediato. El reflejo se decide después de leer, porque el detector cuenta píxeles casi blancos y eso
   también lo da el papel (actas, escaneos del pasaporte abierto con la página de arriba en blanco): nunca rechaza
   un acta, y en INE/pasaporte solo rechaza si los datos de control no se verificaron (`service._control_verified`:
   MRZ con sus dígitos en pasaporte, CURP con su dígito en INE).
3. `ocr_engine.PaddleOcrEngine.read` → `ocr_layout.OcrPage` (texto + confianza + caja por renglón). Páginas verticales y PDF se leen a 2400 px;
   si la imagen era chica y esa lectura no verifica sus datos de control, se relee a 1600 y se queda la mejor
   (ampliada ~3x, PaddleOCR llegó a voltear la MRZ de un pasaporte escaneado).
4. `ocr_parsers.parse_page` — `mrz.find_mrz` (TD3 pasaporte, TD1 reverso INE) + clasificación por palabras clave
   + extracción por etiquetas y posición. Corrige confusiones O/0, I/1, S/5… por posición y con dígitos verificadores.
   El acta se lee por regiones: persona registrada arriba de "Datos de filiación" y un bloque por progenitor
   (apilados o en dos columnas), para no mezclar las CURP de los padres con la del registrado.
5. `validators.validate_<tipo>` + avisos `ocr_baja_confianza` para campos leídos con confianza < `OCR_MIN_CONFIDENCE`.
   Antes, en `_finish` (los dos motores): con menos de `MIN_DATA_FIELDS` (3) datos leídos se rechaza con
   "Datos insuficientes…", aunque se haya reconocido el tipo (`side` e `illegible_fields` no cuentan). Antes, una
   credencial lejana en una foto de webcam salía como "Datos leídos" sin ningún dato.

**Validación por documento:**
- Pasaporte: vigencia y orden de fechas; CURP (si la trae) contra nacimiento, sexo y el número personal de la MRZ;
  hoja de datos contra la MRZ (número, fechas, sexo, nombres con guiones/acentos/transliteración ICAO, nacionalidad).
  Una MRZ ausente o que no cuadra con sus dígitos de control es aviso `mrz_ausente`/`mrz_no_verificable`, no error:
  ilegible no es lo mismo que inconsistente, y no se compara nada contra una lectura dañada.
- Acta: fechas (registro después del nacimiento, nada en el futuro), CURP del registrado contra fecha, sexo e
  iniciales del nombre (reglas RENAPO en `validators.curp_name_letters`), CURP de los progenitores.

**Claude (`service._process_claude`):** `image_utils.prepare_image` → clasificación → extracción con el esquema
de `registry.DOCUMENT_SPECS` → validadores.

## Comandos

| Comando | Qué hace |
|---|---|
| `python -m pytest` | Tests (sin red: OCR y Claude simulados). |
| `uvicorn api:app --app-dir src --reload` | API local en `http://127.0.0.1:8000` (docs en `/docs`). |
| `python scripts/run_local.py <imagen>` | Procesa una imagen e imprime el JSON, sin levantar la API. |
| `python scripts/bench_ocr.py <imagen>` | Tiempo por imagen en modo OCR con los modelos ya cargados. |
| `python scripts/make_synthetic_ine.py samples/ine_sintetica.jpg` | Genera una INE ficticia para pruebas. |
| `python scripts/make_synthetic_docs.py samples` | Genera un acta (PNG y PDF) y un pasaporte mexicano ficticios. |

## PWA (`web/`)

Vue 3 + Vite + TypeScript + vite-plugin-pwa. Contexto de producto en `PRODUCT.md` (cliente final escanea su propia identificación).

| Comando (dentro de `web/`) | Qué hace |
|---|---|
| `npm install` | Dependencias (no usar pnpm desde el repo MIDE: su package.json tiene conflictos de merge). |
| `npm run dev` | `http://localhost:5173`, con proxy de `/v1` y `/health` a `API_PROXY_TARGET` (por defecto `http://127.0.0.1:8000`). |
| `npm run dev:movil` | Igual, pero en la red local con HTTPS autofirmado: la cámara solo funciona en HTTPS o localhost. |
| `npm run build` | Compila a `web/dist`; FastAPI la sirve en `/` si la carpeta existe (mismo origen, sin CORS). |

- Pantallas: `StartView` → `CameraView` (getUserMedia) → `ProcessingView` → `ResultView`. Estado en `App.vue`.
- Cámara: caja centrada (máx. 880 px de ancho) con la proporción real del video, entre el aviso y los controles; no
  ocupa toda la página. El área que se escanea es la imagen completa (las esquinas marcan sus bordes), que es
  justo lo que se envía. Hubo una guía interior más chica: en computadora obligaba a pegar la credencial a la
  webcam (foco fijo) y se descartó a petición del usuario (dic-2026).
- Semáforo en vivo (`frameQuality.ts` + `useFrameQuality.ts`): ~6 veces por segundo mide el cuadro completo (nitidez =
  varianza del Laplaciano a 800 px máx. sin ampliar, movimiento, reflejo, luz) y colorea esquinas, aviso y botón.
  No dispara sola: sin guía no sabe si hay un documento enfrente (una escena nítida vacía saldría en verde); el
  servidor rechaza las fotos sin datos. Umbrales calibrados con `samples/` desenfocadas (dic-2026) sobre el documento
  recortado; con fondo, movimiento y acta faltan revisarse con la cámara real: `?calidad` muestra las medidas.
- "Elegir foto o PDF" acepta PDF (actas): se envía tal cual y las vistas muestran una hoja genérica en lugar de la foto.
- Campos por tipo de documento en `src/fields.ts` (`INE_FIELDS`, `PASSPORT_FIELDS`, `BIRTH_CERTIFICATE_FIELDS`).
- Privacidad: foto y datos solo en memoria; el service worker precachea solo la app y nunca `/v1`.
- Si la PWA vive en otro dominio que la API: `VITE_API_BASE_URL` al compilar y `CORS_ORIGINS` en el backend.
- Iconos: `python web/scripts/make_icons.py` (usa el Pillow del venv).

## Dependencias delicadas

- **OpenCV:** solo `opencv-contrib-python` (lo exige PaddleX). Si aparece también `opencv-python`, `cv2` queda roto:
  `pip uninstall opencv-python` y `pip install --force-reinstall --no-deps opencv-contrib-python==4.10.0.84`.
- **paddlepaddle fijo en 3.2.2:** con 3.3.x, oneDNN falla en Windows (`ConvertPirAttribute2RuntimeAttribute not support`).
  Sin oneDNN (`OCR_ENABLE_MKLDNN=false`) funciona pero ~5x más lento. No subir la versión sin medir con `bench_ocr.py`.
- Los modelos de PaddleOCR se guardan en `~/.paddlex/official_models` (se descargan la primera vez).

## Agregar un tipo de documento

1. Valor nuevo en `schemas/base.py::DocumentType`.
2. `schemas/<doc>.py`: modelo que hereda de `ExtractionBase` + `SYSTEM_PROMPT` con etiquetas XML (modo Claude).
3. `validate_<doc>` en `validators.py` + tests.
4. Entrada en `registry.DOCUMENT_SPECS`.
5. Modo OCR: palabras clave en `ocr_parsers.classify` y una función `parse_<doc>` que devuelva el mismo modelo.

## Reglas

- Esquemas: todos los campos obligatorios y `T | None` (null en vez de inventar). `extra="forbid"`.
  Los formatos (CURP, MRZ, fechas) viven en `validators.py`, no en el esquema.
- Nunca hardcodear credenciales, rutas locales ni modelos: todo sale de `config.Settings.from_env()` (`.env`).
- Los tests no llaman a la API ni cargan PaddleOCR (usan motores falsos).
- Imágenes reales solo en `samples/` (ignorado por git): son datos personales. Para pruebas compartidas, usar sintéticas.
- Pendiente de verificar con credenciales reales: si la MRZ del reverso de la INE usa H/M o el M/F de ICAO
  (`TODO` en `ocr_parsers.parse_ine`), y los diseños de INE modelo C/D (las reglas se probaron con el acomodo E/F/G/H).
- El acta solo se ha probado con documentos sintéticos. Falta medir con reales: el acomodo exacto de
  etiquetas del formato único del acta (las actas antiguas o estatales se leen parcialmente). El pasaporte ya se
  probó con 9 fotos reales (`samples/pasaportes/`, ignorado): el sexo impreso es M/F (masculino/femenino) como en la MRZ.
- Modo Claude: `claude-opus-5-5`, `effort` configurable; no enviar `temperature`, `budget_tokens` ni `thinking: disabled`.
- Código, comentarios y mensajes en español.
