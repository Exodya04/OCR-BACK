"""Carátula bancaria: la primera hoja del estado de cuenta o la constancia de la cuenta que da el banco.

El trámite pide una cuenta de débito con el RFC del titular y la CLABE interbancaria visibles. El
número de tarjeta no se extrae a propósito: no hace falta para depositar y es un dato de pago.
Cada banco acomoda su carátula distinto; la lectura se apoya en etiquetas y en los dígitos de
control de la CLABE, no en posiciones.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import ExtractionBase


class BankStatementData(ExtractionBase):
    banco: str | None = Field(description="Nombre del banco tal como aparece impreso.")
    titular: str | None = Field(description="Nombre completo del titular de la cuenta.")
    rfc: str | None = Field(description="RFC del titular (12 o 13 caracteres, mayúsculas, sin guiones).")
    clabe: str | None = Field(description="CLABE interbancaria: 18 dígitos sin espacios.")
    numero_cuenta: str | None = Field(description="Número de cuenta, solo dígitos.")
    tipo_cuenta: Literal["debito", "credito"] | None = Field(
        description="'debito' para cuentas de cheques, ahorro, nómina o débito; 'credito' para tarjetas de crédito."
    )
    fecha_documento: str | None = Field(description="Fecha de corte o de emisión, formato YYYY-MM-DD.")


SYSTEM_PROMPT = """\
<role>
Eres un sistema de extracción de datos de carátulas bancarias mexicanas (primera hoja del estado de
cuenta o constancia de la cuenta).
</role>

<instructions>
- Transcribe los datos exactamente como aparecen impresos; no corrijas ortografía ni completes datos.
- Normaliza solo el formato: CLABE y número de cuenta solo con sus dígitos; RFC en mayúsculas sin
  guiones ni espacios; fecha a YYYY-MM-DD.
- El RFC es el del titular (el cliente), no el del banco: el banco también imprime el suyo.
- tipo_cuenta: 'credito' si es el estado de cuenta de una tarjeta de crédito (límite de crédito,
  pago mínimo); 'debito' si es de cheques, ahorro, nómina o débito; null si no se distingue.
- No extraigas números de tarjeta, saldos ni movimientos: no forman parte del esquema.
- Si un campo no aparece, devuelve null. Si aparece pero no se lee con seguridad, devuelve null y
  agrega su nombre a illegible_fields.
- Nunca deduzcas un valor a partir de otro (por ejemplo, no armes la CLABE con el número de cuenta).
</instructions>

<output>
Responde únicamente con el objeto JSON del esquema indicado.
</output>
"""
