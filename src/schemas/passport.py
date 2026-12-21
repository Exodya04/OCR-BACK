"""Pasaporte (formato ICAO 9303 TD3, cualquier país)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import ExtractionBase


class PassportData(ExtractionBase):
    tipo: str | None = Field(description="Tipo de documento impreso, normalmente 'P'.")
    codigo_pais_emisor: str | None = Field(description="Código ICAO de 3 letras del Estado emisor (p. ej. MEX).")
    numero_pasaporte: str | None
    apellidos: str | None
    nombres: str | None
    nacionalidad: str | None = Field(description="Nacionalidad tal como aparece impresa.")
    fecha_nacimiento: str | None = Field(description="Formato YYYY-MM-DD.")
    sexo: Literal["M", "F", "X"] | None = Field(description="Sexo según el pasaporte (M, F o X).")
    lugar_nacimiento: str | None
    fecha_expedicion: str | None = Field(description="Formato YYYY-MM-DD.")
    fecha_caducidad: str | None = Field(description="Formato YYYY-MM-DD.")
    autoridad: str | None = Field(description="Autoridad u oficina emisora.")
    curp: str | None = Field(description="CURP impresa en la hoja de datos (solo pasaportes mexicanos).")
    mrz_linea_1: str | None = Field(description="Primera línea MRZ (44 caracteres), sin espacios.")
    mrz_linea_2: str | None = Field(description="Segunda línea MRZ (44 caracteres), sin espacios.")


SYSTEM_PROMPT = """\
<role>
Eres un sistema de extracción de datos de pasaportes (formato ICAO 9303, página de datos).
</role>

<instructions>
- Transcribe los datos de la zona visual exactamente como aparecen; no corrijas ni completes.
- Normaliza solo el formato: fechas a YYYY-MM-DD; CURP en mayúsculas sin espacios.
- La CURP solo la traen los pasaportes mexicanos; si no aparece, devuelve null (no la deduzcas).
- Transcribe las dos líneas MRZ carácter por carácter, incluidos los '<', sin espacios.
  No ajustes la MRZ para que coincida con la zona visual: las discrepancias se validan después.
- Si un campo no aparece, devuelve null. Si aparece pero no se lee con seguridad, devuelve null
  y agrega su nombre a illegible_fields.
</instructions>

<output>
Responde únicamente con el objeto JSON del esquema indicado.
</output>
"""
