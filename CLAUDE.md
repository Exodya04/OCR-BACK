# CLAUDE.md — doc-extractor

Servicio que recibe la foto (o el PDF) de un documento de identidad (INE, pasaporte, actas de
nacimiento y de defunción mexicanas, licencia para conducir de la CDMX, carátula bancaria), descarta fotos borrosas o con reflejos, clasifica el documento, extrae sus
datos a JSON y los valida con reglas deterministas (CURP, MRZ ICAO 9303, fechas, vigencia).

Dos motores con la misma salida (`service.ProcessResult`), elegidos con `EXTRACTOR_BACKEND`:

| Motor | Qué usa | Costo | Notas |
|---|---|---|---|
| `ocr` (por defecto) | PaddleOCR local + reglas + MRZ | Gratis, sin red tras la 1.ª descarga de modelos | ~2 s/imagen en CPU con oneDNN |
| `claude` | API de Anthropic (structured outputs + pydantic) | Pago por uso; requiere credencial | Más tolerante a diseños y fotos difíciles |

## Flujo

**Común:** si llega un PDF, `pdf_input` convierte su 1.ª página en imagen (pypdfium2). Luego
`blur_check.check_blur` (varianza del Laplaciano a 1000 px): si es borrosa, se rechaza sin gastar nada más.

**OCR (`service._process_ocr` → `_process_image`):**
1. `preprocess.crop_document` — contorno del documento + corrección de perspectiva (si no lo encuentra, usa la foto completa). Un PDF no se recorta.
2. `preprocess.check_quality` — reflejo (`MAX_GLARE_RATIO`) y lado corto mínimo (`MIN_DOC_SHORT_SIDE`). La resolución
   rechaza de inmediato. El reflejo se decide después de leer, porque el detector cuenta píxeles casi blancos y eso
   también lo da el papel (actas, escaneos del pasaporte abierto con la página de arriba en blanco): nunca rechaza
   un acta, y en INE/pasaporte solo rechaza si los datos de control no se verificaron (`service._control_verified`:
   MRZ con sus dígitos en pasaporte, CURP con su dígito en INE).
3. `ocr_engine.PaddleOcrEngine.read` → `ocr_layout.OcrPage` (texto + confianza + caja por renglón). PaddleOCR
   endereza la foto (`use_doc_orientation_classify`) y da las cajas sobre la imagen ya girada: `OcrPage.angle` y
   `OcrPage.image` guardan ese giro y esa imagen (BGR), para que QR, firma y recortes usen las mismas coordenadas.
   Así una licencia tomada en horizontal se lee igual que en vertical. Ese giro solo es de 90°: la inclinación
   fina se mide con el polígono de cada renglón (`OcrLine.angle`, `OcrPage.skew` = mediana de los renglones
   largos) y, desde `SKEW_CORRECT_MIN` (1.5°), `service._process_image` gira la imagen completa
   (`preprocess.rotate_image`) y la vuelve a leer; `quality.skew_corrected` dice cuánto. Sin eso los parsers, que
   ubican valores por posición, toman el renglón vecino (medido: a 10° salían resultados "ok" con datos
   cruzados). Si tras enderezar sigue más inclinado que `SKEW_MAX_OK` (3°), el aviso `texto_inclinado` impide
   el "ok". Cada recorte de varias credenciales se mide y endereza por separado. Páginas verticales y PDF se leen a 2400 px;
   si la imagen era chica y esa lectura no verifica sus datos de control, se relee a 1600 y se queda la mejor
   (ampliada ~3x, PaddleOCR llegó a voltear la MRZ de un pasaporte escaneado). La licencia no usa esa relectura:
   se lee otra vez, enderezada, con `preprocess.suppress_background_pattern` (canal de brillo: los colores pastel
   quedan casi blancos y el texto sigue oscuro) y las dos lecturas se combinan campo por campo
   (`service._merge_license`): la mejor manda y la otra llena huecos. Si falta el tipo, `_license_type_letter` lee
   reducida la zona a la derecha de la CURP, donde va la letra grande que el OCR no detecta a 2400 px.
   **Varias credenciales en una foto (`cards.py`):** tras la primera lectura, `card_regions` busca los títulos
   "INSTITUTO NACIONAL ELECTORAL" y "LICENCIA PARA CONDUCIR" y estima de cada uno la credencial completa (proporción
   del título y tamaño ID-1). Con 2 o más, `crop_cards` las recorta de la foto original girada y cada recorte pasa
   por todo el flujo (`_process_many`, resolución mínima al 60 %); la respuesta trae `documents` (un resultado por
   credencial) y arriba un resumen (`summarize_many`: ok si todas, rechazado si ninguna, si no con_observaciones).
   Con una sola licencia que `crop_document` no recortó, se procesa su recorte (folio, QR y tipo dependen de la
   posición dentro del plástico); la INE sola no se recorta así porque perdía datos. El recorte hereda el tipo del
   título (`parse_page(hint=...)`) por si en el recorte no se lee. Se probó segmentar por color y por bordes: con
   plástico claro sobre madera y reflejos no salía el contorno.
4. `ocr_parsers.parse_page` — `mrz.find_mrz` (TD3 pasaporte, TD1 reverso INE) + clasificación por palabras clave
   + extracción por etiquetas y posición. Corrige confusiones O/0, I/1, S/5… por posición y con dígitos verificadores.
   El acta se lee por regiones: persona registrada arriba de "Datos de filiación" y un bloque por progenitor
   (apilados o en dos columnas), para no mezclar las CURP de los padres con la del registrado.
   Las dos actas comparten el encabezado del Registro Civil: decide el título ("ACTA DE DEFUNCION") y, si no se
   leyó, los textos propios de cada una (`_DEATH_KEYS` contra `_BIRTH_ONLY_KEYS`; "defunción" en las anotaciones
   de un acta de nacimiento no la cambia de tipo). `parse_death_certificate` lee por secciones: la persona
   fallecida hasta el siguiente encabezado (`_DEATH_SECTIONS`), luego cónyuge y declarante con su parentesco.
   La causa de muerte no se extrae a propósito (dato de salud sensible, el trámite no la necesita).
   La carátula bancaria (`parse_bank_statement`) se clasifica con `_BANK_KEYS`, el nombre del banco y, sobre todo,
   una CLABE cuyo dígito de control cuadra (`find_clabe`, que corrige O/0, I/1… solo en tramos con ≥ 14 dígitos).
   Cada banco acomoda distinto, así que no hay posiciones: el RFC del titular es el que está junto a "R.F.C." y
   lejos de la razón social del banco (`_BANK_OWN`, el banco imprime su propio RFC); el titular sale de una
   etiqueta o, sin ella, del renglón de nombre arriba del domicilio (`_unlabeled_holder`). El número de tarjeta,
   saldos y movimientos no se extraen.
   La licencia (`parse_driver_license`) se clasifica solo si trae el título "LICENCIA PARA CONDUCIR" y se lee por
   anclas: folio arriba a la derecha, nombre en los renglones justo arriba de la CURP, "PERMANENTE", "TIPO" con su
   letra, etiquetas de expedición y antigüedad. QR (`detect_qr`, solo lo localiza, no lo decodifica) y firma
   (`detect_signature`, tinta fuera de las cajas de texto) se buscan en la imagen, abajo a la derecha e izquierda.
5. `validators.validate_<tipo>` + avisos `ocr_baja_confianza` para campos leídos con confianza < `OCR_MIN_CONFIDENCE`.
   Antes, en `_finish` (los dos motores): con menos de `MIN_DATA_FIELDS` (3) datos leídos se rechaza con
   "Datos insuficientes…", aunque se haya reconocido el tipo (`side`, `illegible_fields` y, de la licencia, `documento`, `entidad`,
   `tiene_qr` y `tiene_firma` no cuentan). Antes, una
   credencial lejana en una foto de webcam salía como "Datos leídos" sin ningún dato.

**Validación por documento:**
- Pasaporte: vigencia y orden de fechas; CURP (si la trae) contra nacimiento, sexo y el número personal de la MRZ;
  hoja de datos contra la MRZ (número, fechas, sexo, nombres con guiones/acentos/transliteración ICAO, nacionalidad).
  Una MRZ ausente o que no cuadra con sus dígitos de control es aviso `mrz_ausente`/`mrz_no_verificable`, no error:
  ilegible no es lo mismo que inconsistente, y no se compara nada contra una lectura dañada.
- Acta: fechas (registro después del nacimiento, nada en el futuro), CURP del registrado contra fecha, sexo e
  iniciales del nombre (reglas RENAPO en `validators.curp_name_letters`), CURP de los progenitores.
- Acta de defunción: defunción y registro no futuros, registro después de la defunción, defunción después del
  nacimiento; CURP contra sexo, iniciales y fecha (si el acta la trae); edad impresa contra la de las fechas
  (nacimiento o, si no viene, la de la CURP), ±1 año, como aviso.
- Carátula bancaria: CLABE y RFC visibles (error si faltan); CLABE de 18 dígitos con su dígito de control (pesos
  3-7-1); banco del código CLABE (`validators.BANK_CODES`, catálogo parcial) contra el impreso y número de cuenta
  dentro de la CLABE (avisos); RFC con formato y fecha válidos, dígito verificador del SAT, genérico, de persona
  moral o con iniciales que no corresponden al titular (avisos; el titular se prueba en orden "nombre apellidos" y
  "apellidos nombre"); tarjeta de crédito = error `cuenta_no_debito`, tipo no identificado = aviso.
- Licencia: CURP, expedición (no futura ni antes del nacimiento de la CURP), folio y tipo (avisos), vigencia
  "PERMANENTE" o fecha no vencida; avisos si no es de la CDMX o si no se encontró el QR. La firma no da aviso:
  el frente real del diseño 2026 no la trae (lleva el escudo); `tiene_firma` queda solo como dato.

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
| `python scripts/make_synthetic_docs.py samples` | Genera actas de nacimiento y de defunción y una carátula bancaria (PNG y PDF) y un pasaporte mexicano ficticios. |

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
- Botón "Instalar como app" (`useInstallPrompt.ts`, importado en `main.ts` para no perder el aviso): guarda el
  `beforeinstallprompt` de Edge/Chrome/Android y lo lanza desde la pantalla de inicio; en iPhone/iPad muestra cómo
  instalar desde Compartir. Solo aparece en la versión compilada (`localhost:8000` o HTTPS): `npm run dev` no
  genera service worker y el navegador no avisa.
- "Elegir foto o PDF" acepta PDF (actas): se envía tal cual y las vistas muestran una hoja genérica en lugar de la foto.
- Campos por tipo de documento en `src/fields.ts` (`INE_FIELDS`, `PASSPORT_FIELDS`, `BIRTH_CERTIFICATE_FIELDS`,
  `DRIVER_LICENSE_FIELDS`).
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
- Las actas (nacimiento y defunción) y la carátula bancaria solo se han probado con documentos sintéticos. Falta medir con reales: el acomodo exacto de
  etiquetas del formato único del acta (las actas antiguas o estatales se leen parcialmente). El pasaporte ya se
  probó con 9 fotos reales (`samples/pasaportes/`, ignorado): el sexo impreso es M/F (masculino/femenino) como en la MRZ.
- Licencia de la CDMX (diseño 2026) probada con 1 licencia real en 4 fotos (vertical, horizontal en los dos
  sentidos y junto a 3 INE; `samples/varias/`, ignorado, dic-2026): fechas dd/mm/aa con año de 2 dígitos
  (`ocr_parsers._license_date`), etiqueta "CURP" en su renglón, folio letra + 8 dígitos arriba de "Licencia No.",
  "TIPO DE SANGRE" no es la etiqueta del tipo, QR abajo a la derecha (OpenCV lo encuentra a media resolución).
  Licencias de otros estados se clasifican igual pero salen con el aviso `entidad_no_soportada`.
- Varias credenciales: todas deben tener el mismo giro de 90° (se endereza la foto completa; la inclinación fina
  sí se corrige por recorte, aunque el recorte inicial es un rectángulo recto), el reverso de la INE (sin
  título) no se separa, y un pasaporte o acta junto a credenciales no se separa.
- Modo Claude: `claude-opus-5-5`, `effort` configurable; no enviar `temperature`, `budget_tokens` ni `thinking: disabled`.
- Código, comentarios y mensajes en español.
