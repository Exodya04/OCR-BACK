"""Piezas comunes a todos los esquemas de documento."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentType(str, Enum):
    """Tipos soportados. Para un documento nuevo: agrega el valor aquí y regístralo en schemas/__init__.py."""

    INE = "ine"
    PASAPORTE = "pasaporte"
    ACTA_NACIMIENTO = "acta_nacimiento"
    ACTA_DEFUNCION = "acta_defuncion"
    CARATULA_BANCARIA = "caratula_bancaria"
    LICENCIA_CONDUCIR = "licencia_conducir"
    DESCONOCIDO = "desconocido"


class StrictModel(BaseModel):
    """Base de las salidas del modelo.

    `extra="forbid"` genera `additionalProperties: false`, requisito de los structured outputs.
    Convención: todos los campos son obligatorios pero aceptan `null`; el modelo pone `null`
    cuando el dato no aparece o es ilegible, en vez de inventarlo.
    """

    model_config = ConfigDict(extra="forbid")


class DocumentClassification(StrictModel):
    document_type: DocumentType = Field(description="Tipo de documento identificado en la imagen.")
    side: Literal["anverso", "reverso", "no_aplica"] = Field(
        description="Cara visible del documento; 'no_aplica' si no se distingue o no aplica."
    )
    is_legible: bool = Field(description="true si el texto principal se puede leer con seguridad.")
    reason: str = Field(description="Explicación breve (una oración) de la clasificación.")


class ExtractionBase(StrictModel):
    illegible_fields: list[str] = Field(
        description="Nombres de los campos que existen en el documento pero no se pudieron leer."
    )
