"""Acta de nacimiento mexicana (formato único del Registro Civil, el que se imprime en línea).

Las actas antiguas (manuscritas o de formatos estatales) no siguen este acomodo: el modo OCR
las extrae parcialmente y marca como ilegible lo que no encuentra.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import ExtractionBase


class BirthCertificateData(ExtractionBase):
    identificador_electronico: str | None = Field(
        description="Identificador electrónico del acta (solo dígitos, sin espacios)."
    )
    curp: str | None = Field(description="CURP de la persona registrada, 18 caracteres en mayúsculas.")
    nombres: str | None = Field(description="Nombre(s) de la persona registrada.")
    primer_apellido: str | None
    segundo_apellido: str | None
    sexo: Literal["H", "M"] | None = Field(description="H = hombre, M = mujer.")
    fecha_nacimiento: str | None = Field(description="Formato YYYY-MM-DD.")
    lugar_nacimiento: str | None = Field(description="Lugar de nacimiento tal como aparece (municipio, entidad).")
    entidad_registro: str | None = Field(description="Entidad federativa donde se registró.")
    municipio_registro: str | None
    oficialia: str | None = Field(description="Número de oficialía del Registro Civil.")
    fecha_registro: str | None = Field(description="Formato YYYY-MM-DD.")
    libro: str | None
    numero_acta: str | None
    progenitor_1_nombre: str | None = Field(description="Nombre completo del primer progenitor (padre o progenitor 1).")
    progenitor_1_curp: str | None
    progenitor_1_nacionalidad: str | None
    progenitor_2_nombre: str | None = Field(description="Nombre completo del segundo progenitor (madre o progenitor 2).")
    progenitor_2_curp: str | None
    progenitor_2_nacionalidad: str | None


SYSTEM_PROMPT = """\
<role>
Eres un sistema de extracción de datos de actas de nacimiento mexicanas del Registro Civil.
</role>

<instructions>
- Transcribe los datos exactamente como aparecen impresos; no corrijas ortografía ni completes datos.
- Normaliza solo el formato: fechas a YYYY-MM-DD; CURP en mayúsculas sin espacios; identificador
  electrónico, oficialía, libro y número de acta solo con sus dígitos.
- Sexo: H si dice HOMBRE, M si dice MUJER.
- Progenitor 1 es el que aparece primero en los datos de filiación (en actas antiguas, el padre);
  progenitor 2, el segundo (la madre). Su nombre va completo: nombre(s) y apellidos.
- Si un campo no aparece, devuelve null. Si aparece pero no se lee con seguridad, devuelve null y
  agrega su nombre a illegible_fields.
- Nunca deduzcas un valor a partir de otro (por ejemplo, no calcules la CURP).
</instructions>

<output>
Responde únicamente con el objeto JSON del esquema indicado.
</output>
"""
