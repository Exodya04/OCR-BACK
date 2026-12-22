"""Licencia Permanente para Conducir de la Ciudad de México (diseño 2026), anverso.

Formato vertical: encabezado con "LICENCIA PARA CONDUCIR" y el folio arriba a la derecha; foto al
centro con nombre y CURP debajo; expedición, antigüedad y "Vigencia: PERMANENTE" a la izquierda y
el tipo ("TIPO A") a la derecha; firma abajo a la izquierda y código QR abajo a la derecha.

`documento`, `entidad`, `tiene_qr` y `tiene_firma` describen el plástico, no a la persona: el
servicio no los cuenta como "datos leídos" (ver `service._META_FIELDS`).
"""

from __future__ import annotations

from pydantic import Field

from .base import ExtractionBase

DOCUMENT_NAME = "LICENCIA PARA CONDUCIR"
CDMX = "CIUDAD DE MEXICO"


class DriverLicenseData(ExtractionBase):
    documento: str | None = Field(description=f"Título impreso del documento; normalmente '{DOCUMENT_NAME}'.")
    entidad: str | None = Field(
        description=f"Entidad que expide, en mayúsculas y sin acentos (p. ej. '{CDMX}')."
    )
    numero_licencia: str | None = Field(
        description="Número de licencia o folio (arriba a la derecha), en mayúsculas sin espacios ni guiones."
    )
    tipo: str | None = Field(description="Tipo de licencia, solo la letra (p. ej. 'A').")
    vigencia: str | None = Field(description="'PERMANENTE' o, si trae fecha de vencimiento, en formato YYYY-MM-DD.")
    nombre_completo: str | None = Field(
        description="Nombre completo tal como aparece: apellido paterno, apellido materno y nombre(s)."
    )
    curp: str | None = Field(description="CURP del titular, 18 caracteres en mayúsculas.")
    fecha_expedicion: str | None = Field(description="Formato YYYY-MM-DD.")
    # TODO: verificar tipo — confirmar con licencias reales si la antigüedad se imprime como fecha
    # (se normaliza a YYYY-MM-DD) o como años ("5 AÑOS").
    antiguedad: str | None = Field(description="Antigüedad como conductor tal como aparece; si es fecha, YYYY-MM-DD.")
    tiene_qr: bool | None = Field(description="true si se ve el código QR (abajo a la derecha).")
    tiene_firma: bool | None = Field(description="true si se ve la firma del titular (abajo a la izquierda).")


SYSTEM_PROMPT = f"""\
<role>
Eres un sistema de extracción de datos de licencias para conducir mexicanas, en particular la
Licencia Permanente para Conducir de la Ciudad de México (diseño 2026).
</role>

<instructions>
- Transcribe los datos exactamente como aparecen impresos; no corrijas ortografía ni completes datos.
- Normaliza solo el formato: fechas a YYYY-MM-DD; CURP y número de licencia en mayúsculas sin espacios
  ni guiones; tipo solo con su letra; entidad en mayúsculas sin acentos.
- documento: el título impreso ("{DOCUMENT_NAME}"). vigencia: "PERMANENTE" si así lo dice.
- nombre_completo: apellido paterno, apellido materno y nombre(s), en ese orden, separados por espacio.
- tiene_qr / tiene_firma: true si se ven en la imagen, false si el espacio está vacío, null si esa
  zona no aparece en la foto.
- El fondo tiene grecas decorativas: no las transcribas ni las confundas con texto.
- Si un campo no aparece, devuelve null. Si aparece pero no se lee con seguridad, devuelve null y
  agrega su nombre a illegible_fields.
- Nunca deduzcas un valor a partir de otro (por ejemplo, no calcules la CURP).
</instructions>

<output>
Responde únicamente con el objeto JSON del esquema indicado.
</output>
"""
