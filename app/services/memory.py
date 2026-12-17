"""Redis backed chat memory and in progress booking drafts."""

import json
from collections.abc import Sequence

from redis.asyncio import Redis

from app.schemas.chat import ChatMessage


class ChatMemory:
    def __init__(self, redis: Redis, ttl_seconds: int, max_messages: int = 100) -> None:
        self._redis = redis
        self._ttl = ttl_seconds
        self._max_messages = max_messages

    @staticmethod
    def _history_key(session_id: str) -> str:
        return f"chat:{session_id}:history"

    @staticmethod
    def _draft_key(session_id: str) -> str:
        return f"chat:{session_id}:booking_draft"

    async def get_history(self, session_id: str, limit: int) -> list[ChatMessage]:
        if limit <= 0:
            return []
        items = await self._redis.lrange(self._history_key(session_id), -limit, -1)
        return [ChatMessage.model_validate_json(item) for item in items]

    async def append(self, session_id: str, messages: Sequence[ChatMessage]) -> None:
        key = self._history_key(session_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, *(message.model_dump_json() for message in messages))
            pipe.ltrim(key, -self._max_messages, -1)
            pipe.expire(key, self._ttl)
            await pipe.execute()

    async def get_booking_draft(self, session_id: str) -> dict[str, str]:
        raw = await self._redis.get(self._draft_key(session_id))
        if not raw:
            return {}
        return {str(k): str(v) for k, v in json.loads(raw).items()}

    async def save_booking_draft(self, session_id: str, draft: dict[str, str]) -> None:
        await self._redis.set(self._draft_key(session_id), json.dumps(draft), ex=self._ttl)

    async def clear_booking_draft(self, session_id: str) -> None:
        await self._redis.delete(self._draft_key(session_id))
