"""Acta de defunción mexicana (formato único del Registro Civil, el que se imprime en línea).

Comparte el encabezado con el acta de nacimiento (identificador electrónico, entidad, municipio,
oficialía, libro, número de acta, fecha de registro). La causa de muerte no se extrae a propósito:
es un dato de salud (sensible según la LFPDPPP) y el trámite no la necesita para identificar a la
persona.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import ExtractionBase


class DeathCertificateData(ExtractionBase):
    identificador_electronico: str | None = Field(
        description="Identificador electrónico del acta (solo dígitos, sin espacios)."
    )
    curp: str | None = Field(description="CURP de la persona fallecida, 18 caracteres en mayúsculas.")
    nombres: str | None = Field(description="Nombre(s) de la persona fallecida.")
    primer_apellido: str | None
    segundo_apellido: str | None
    sexo: Literal["H", "M"] | None = Field(description="H = hombre, M = mujer.")
    edad: str | None = Field(description="Edad al morir tal como aparece, solo el número de años.")
    estado_civil: str | None
    nacionalidad: str | None
    fecha_nacimiento: str | None = Field(description="Formato YYYY-MM-DD; null si el acta no la trae.")
    fecha_defuncion: str | None = Field(description="Formato YYYY-MM-DD.")
    lugar_defuncion: str | None = Field(description="Lugar de la defunción tal como aparece (municipio, entidad).")
    folio_certificado_defuncion: str | None = Field(
        description="Folio del certificado de defunción de la Secretaría de Salud (solo dígitos)."
    )
    entidad_registro: str | None = Field(description="Entidad federativa donde se registró.")
    municipio_registro: str | None
    oficialia: str | None = Field(description="Número de oficialía del Registro Civil.")
    fecha_registro: str | None = Field(description="Formato YYYY-MM-DD.")
    libro: str | None
    numero_acta: str | None
    conyuge_nombre: str | None = Field(description="Nombre completo del cónyuge, si el acta lo trae.")
    declarante_nombre: str | None = Field(description="Nombre completo de quien declaró la defunción.")
    declarante_parentesco: str | None = Field(description="Parentesco del declarante con la persona fallecida.")


SYSTEM_PROMPT = """\
<role>
Eres un sistema de extracción de datos de actas de defunción mexicanas del Registro Civil.
</role>

<instructions>
- Transcribe los datos exactamente como aparecen impresos; no corrijas ortografía ni completes datos.
- Normaliza solo el formato: fechas a YYYY-MM-DD; CURP en mayúsculas sin espacios; identificador
  electrónico, oficialía, libro, número de acta y folio del certificado solo con sus dígitos;
  edad solo con el número de años.
- Sexo: H si dice HOMBRE o MASCULINO, M si dice MUJER o FEMENINO.
- Los datos personales (nombre, CURP, sexo, edad, estado civil, nacionalidad) son los de la persona
  fallecida, no los del declarante, el cónyuge ni los padres.
- No extraigas la causa de la muerte ni datos médicos: no forman parte del esquema.
- Si un campo no aparece, devuelve null. Si aparece pero no se lee con seguridad, devuelve null y
  agrega su nombre a illegible_fields.
- Nunca deduzcas un valor a partir de otro (por ejemplo, no calcules la CURP ni la edad).
</instructions>

<output>
Responde únicamente con el objeto JSON del esquema indicado.
</output>
"""
