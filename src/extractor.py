"""Cliente de Claude para clasificar y extraer documentos a JSON validado con pydantic.

- Usa `AsyncAnthropic` y `messages.create` con structured outputs (`output_config.format`):
  la API garantiza JSON que respeta el esquema; pydantic lo vuelve a validar del lado local.
- La credencial se toma del entorno (`ANTHROPIC_API_KEY` o el perfil de `ant auth login`);
  nunca se escribe en el código.
- Es genérico: recibe el `system_prompt` (con etiquetas XML) y la clase pydantic de salida,
  así que un documento nuevo no requiere tocar este archivo.
"""

from __future__ import annotations

import logging
from typing import Any, TypeVar

from anthropic import AsyncAnthropic
from pydantic import BaseModel, ValidationError

from config import Settings
from image_utils import MediaType

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_INSTRUCTION = "Analiza la imagen adjunta y devuelve el JSON solicitado."


class ExtractionError(Exception):
    """Error base del extractor."""


class ExtractionRefusedError(ExtractionError):
    """El modelo declinó la petición (stop_reason == 'refusal')."""


class ExtractionTruncatedError(ExtractionError):
    """La respuesta se cortó por max_tokens; el JSON está incompleto."""


class ExtractionValidationError(ExtractionError):
    """La respuesta no pasó la validación de pydantic."""


def build_output_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema de la clase pydantic para `output_config.format`."""
    return model.model_json_schema()


class DocumentExtractor:
    def __init__(self, settings: Settings | None = None, client: AsyncAnthropic | None = None) -> None:
        self.settings = settings or Settings.from_env()
        # api_key=None deja que el SDK resuelva la credencial del entorno.
        self.client = client or AsyncAnthropic(api_key=self.settings.api_key)

    async def extract(
        self,
        *,
        image_b64: str,
        media_type: MediaType,
        system_prompt: str,
        output_model: type[T],
        instruction: str = DEFAULT_INSTRUCTION,
    ) -> T:
        """Envía la imagen + system prompt y devuelve una instancia validada de `output_model`."""
        request: dict[str, Any] = {
            "model": self.settings.model,
            "max_tokens": self.settings.max_tokens,
            "system": system_prompt,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": media_type, "data": image_b64},
                        },
                        {"type": "text", "text": instruction},
                    ],
                }
            ],
            "output_config": {
                "effort": self.settings.effort,
                "format": {"type": "json_schema", "schema": build_output_schema(output_model)},
            },
        }

        if self.settings.refusal_fallback:
            # Si el modelo principal declina, la API reintenta en otro modelo dentro de la misma llamada.
            response = await self.client.beta.messages.create(
                **request, betas=[REFUSAL_FALLBACK_BETA], fallbacks="default"
            )
        else:
            response = await self.client.messages.create(**request)

        logger.debug(
            "Claude respondió: model=%s stop_reason=%s usage=%s",
            response.model, response.stop_reason, response.usage,
        )

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise ExtractionRefusedError(f"El modelo declinó la petición (categoría: {category}).")
        if response.stop_reason == "max_tokens":
            raise ExtractionTruncatedError("La respuesta se cortó por max_tokens; sube ANTHROPIC_MAX_TOKENS.")

        text = next((block.text for block in response.content if block.type == "text"), None)
        if text is None:
            raise ExtractionValidationError("La respuesta no trae un bloque de texto con JSON.")

        try:
            return output_model.model_validate_json(text)
        except ValidationError as exc:
            raise ExtractionValidationError(f"JSON fuera de esquema: {exc}") from exc


__all__ = [
    "DocumentExtractor",
    "ExtractionError",
    "ExtractionRefusedError",
    "ExtractionTruncatedError",
    "ExtractionValidationError",
]
