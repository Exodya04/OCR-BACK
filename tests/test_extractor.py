"""Pruebas del extractor con un cliente falso: no llaman a la API ni gastan tokens."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from config import Settings
from extractor import (
    DocumentExtractor,
    ExtractionRefusedError,
    ExtractionTruncatedError,
    ExtractionValidationError,
)
from schemas import DocumentClassification, DocumentType

SETTINGS = Settings(
    api_key=None, model="claude-opus-5-5", effort="medium", max_tokens=16000, refusal_fallback=False,
    blur_threshold=100.0, blur_normalize_max_side=1000, image_max_side=2000, max_upload_bytes=1024,
)


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _client(text: str | None, stop_reason: str = "end_turn"):
    content = [SimpleNamespace(type="thinking", thinking="")]
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    response = SimpleNamespace(
        content=content, stop_reason=stop_reason, model="claude-opus-5-5", usage=None,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
    )
    messages, beta_messages = FakeMessages(response), FakeMessages(response)
    return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=beta_messages))


async def _extract(client, settings=SETTINGS):
    extractor = DocumentExtractor(settings=settings, client=client)
    return await extractor.extract(
        image_b64="AAAA", media_type="image/jpeg",
        system_prompt="<role>test</role>", output_model=DocumentClassification,
    )


VALID_JSON = '{"document_type": "ine", "side": "anverso", "is_legible": true, "reason": "Logo INE visible."}'


async def test_parses_valid_json_and_builds_request():
    client = _client(VALID_JSON)
    result = await _extract(client)

    assert result.document_type is DocumentType.INE
    request = client.messages.calls[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["system"] == "<role>test</role>"
    assert request["messages"][0]["content"][0]["source"]["media_type"] == "image/jpeg"
    schema = request["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False


async def test_uses_beta_fallback_when_enabled():
    client = _client(VALID_JSON)
    await _extract(client, replace(SETTINGS, refusal_fallback=True))
    call = client.beta.messages.calls[0]
    assert call["fallbacks"] == "default"
    assert client.messages.calls == []


async def test_refusal_raises():
    with pytest.raises(ExtractionRefusedError):
        await _extract(_client(None, stop_reason="refusal"))


async def test_truncated_raises():
    with pytest.raises(ExtractionTruncatedError):
        await _extract(_client('{"document_type": "in', stop_reason="max_tokens"))


async def test_schema_violation_raises():
    with pytest.raises(ExtractionValidationError):
        await _extract(_client('{"document_type": "licencia", "side": "x", "is_legible": true, "reason": ""}'))
