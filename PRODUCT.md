# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Backend: Python 3.12 + FastAPI (`src/`). Frontend: PWA en Vue 3 + Vite + TypeScript (`web/`), pedido explícitamente por el usuario.

## Users

Cliente final: la propia persona escanea su identificación (INE o pasaporte) desde su celular, normalmente en un trámite o registro, y revisa que los datos leídos sean correctos.

## Product Purpose

Convertir la foto de una identificación oficial en datos estructurados y validados (CURP, MRZ, vigencia), rechazando a tiempo fotos borrosas, con reflejo o de baja resolución para que la persona repita la toma. El éxito es una captura aceptada al primer o segundo intento y datos que la persona reconoce como correctos.

## Positioning

Procesamiento local con OCR open source (PaddleOCR) y validación determinista: los datos de la identificación no se envían a servicios de terceros en el modo por defecto. Un modo alterno con Claude existe para casos difíciles.

## Operating Context

- Uso en celular, con cámara trasera, a menudo en interiores con luz irregular y flash.
- Frente y reverso de la INE se procesan por separado; el pasaporte usa la página de datos.
- La API expone `POST /v1/documents/extract` y `POST /v1/blur-check`; la respuesta trae `status` (ok | con_observaciones | rechazado), `message`, `blur`, `quality`, `classification`, `data` e `issues`.
- Publicación en un servidor público con HTTPS (necesario además para usar la cámara del navegador).

## Capabilities and Constraints

- Por ahora la persona solo revisa los datos: no edita ni exporta.
- Los datos son personales (LFPDPPP): la PWA no debe guardarlos en almacenamiento local, caché del service worker ni historial.
- Idioma: español (México).
- Indefinido: marca, nombre comercial y aviso de privacidad del operador que publique el servicio.

## Evidence on Hand

No hay logotipo, marca, testimonios ni textos legales. No inventarlos.

## Product Principles

1. Guiar la toma antes que corregir después: la mejor extracción empieza con una buena foto.
2. Decir con claridad por qué se rechazó una foto y cómo repetirla.
3. Mostrar los datos tal como se leyeron, señalando lo dudoso, sin aparentar más certeza de la que hay.
4. Los datos personales no se quedan en el dispositivo.

## Accessibility & Inclusion

Público general en celular: objetivos táctiles amplios, texto legible a 16 px o más, contraste WCAG AA y operación con una mano.
