"""Chat LLM abstraction and OpenAI implementation."""

from collections.abc import Sequence
from typing import Protocol, cast

from openai import AsyncOpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from app.core.exceptions import ExternalServiceError
from app.schemas.chat import ChatMessage


class ChatLLM(Protocol):
    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> str: ...


class OpenAIChatLLM:
    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self._client = client
        self._model = model

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> str:
        payload = cast(
            list[ChatCompletionMessageParam], [m.model_dump() for m in messages]
        )
        try:
            if json_mode:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=payload,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
            else:
                response = await self._client.chat.completions.create(
                    model=self._model, messages=payload, temperature=temperature
                )
        except OpenAIError as exc:
            raise ExternalServiceError("Language model request failed.") from exc
        return response.choices[0].message.content or ""
