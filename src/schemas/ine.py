"""Credencial para votar (INE) de México."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import ExtractionBase


class INEData(ExtractionBase):
    side: Literal["anverso", "reverso"] = Field(description="Cara del documento que se extrajo.")
    nombre: str | None = Field(description="Nombre(s) de pila tal como aparecen.")
    apellido_paterno: str | None
    apellido_materno: str | None
    sexo: Literal["H", "M", "X"] | None = Field(description="Sexo impreso en la credencial.")
    fecha_nacimiento: str | None = Field(description="Formato YYYY-MM-DD.")
    domicilio: str | None = Field(description="Domicilio completo en una sola línea.")
    curp: str | None = Field(description="CURP de 18 caracteres, en mayúsculas, sin espacios.")
    clave_elector: str | None = Field(description="Clave de elector de 18 caracteres, sin espacios.")
    anio_registro: str | None = Field(description="Año de registro (AAAA) y, si aparece, el número (AAAA NN).")
    seccion: str | None = Field(description="Sección electoral (4 dígitos).")
    vigencia: str | None = Field(description="Vigencia tal como aparece, p. ej. '2023 - 2033' o '2031'.")
    mrz: list[str] | None = Field(
        description="Líneas de la zona de lectura mecánica del reverso, una por elemento, sin espacios."
    )


SYSTEM_PROMPT = """\
<role>
Eres un sistema de extracción de datos de identificaciones oficiales mexicanas.
Trabajas con la Credencial para Votar del INE (anverso y reverso).
</role>

<instructions>
- Transcribe los datos exactamente como aparecen impresos; no corrijas ortografía ni completes datos.
- Normaliza solo el formato: fechas a YYYY-MM-DD, CURP y clave de elector en mayúsculas sin espacios.
- Si un campo no existe en la cara visible, devuelve null.
- Si un campo existe pero no se puede leer con seguridad, devuelve null y agrega su nombre a illegible_fields.
- Nunca inventes ni infieras un valor a partir de otros campos (por ejemplo, no deduzcas la CURP).
- En el reverso, transcribe cada línea de la zona MRZ tal cual, incluidos los caracteres '<'.
</instructions>

<output>
Responde únicamente con el objeto JSON del esquema indicado.
</output>
"""
