"""Registro de tipos de documento: esquema + prompt + validador.

Para soportar un documento nuevo (p. ej. licencia de conducir):
1. Agrega el valor en `schemas.base.DocumentType`.
2. Crea `schemas/<documento>.py` con su modelo (hereda de `ExtractionBase`) y su `SYSTEM_PROMPT`.
3. Escribe su función en `validators.py`.
4. Regístralo en `DOCUMENT_SPECS`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from schemas import (
    BankStatementData, BirthCertificateData, DeathCertificateData, DocumentType, DriverLicenseData, ExtractionBase, INEData, PassportData,
)
from schemas import bank_statement, birth_certificate, death_certificate, driver_license, ine, passport
from validators import (
    ValidationIssue,
    validate_bank_statement,
    validate_birth_certificate,
    validate_death_certificate,
    validate_driver_license,
    validate_ine,
    validate_passport,
)


@dataclass(frozen=True)
class DocumentSpec:
    output_model: type[ExtractionBase]
    system_prompt: str
    validate: Callable[..., list[ValidationIssue]]


DOCUMENT_SPECS: dict[DocumentType, DocumentSpec] = {
    DocumentType.INE: DocumentSpec(INEData, ine.SYSTEM_PROMPT, validate_ine),
    DocumentType.PASAPORTE: DocumentSpec(PassportData, passport.SYSTEM_PROMPT, validate_passport),
    DocumentType.ACTA_NACIMIENTO: DocumentSpec(
        BirthCertificateData, birth_certificate.SYSTEM_PROMPT, validate_birth_certificate
    ),
    DocumentType.ACTA_DEFUNCION: DocumentSpec(
        DeathCertificateData, death_certificate.SYSTEM_PROMPT, validate_death_certificate
    ),
    DocumentType.CARATULA_BANCARIA: DocumentSpec(
        BankStatementData, bank_statement.SYSTEM_PROMPT, validate_bank_statement
    ),
    DocumentType.LICENCIA_CONDUCIR: DocumentSpec(
        DriverLicenseData, driver_license.SYSTEM_PROMPT, validate_driver_license
    ),
}


CLASSIFIER_SYSTEM_PROMPT = f"""\
<role>
Eres un clasificador de documentos de identidad a partir de una sola imagen
(INE, pasaporte, acta de nacimiento, acta de defunción, licencia para conducir o carátula bancaria mexicana).
</role>

<document_types>
{chr(10).join(f"- {t.value}" for t in DocumentType)}
</document_types>

<instructions>
- Elige el tipo que corresponde a la imagen; usa 'desconocido' si no es ninguno de la lista
  o si no estás seguro.
- Indica qué cara es visible y si el texto principal se puede leer con seguridad.
- No extraigas datos personales en esta etapa.
</instructions>

<output>
Responde únicamente con el objeto JSON del esquema indicado.
</output>
"""
