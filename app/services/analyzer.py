"""LLM turn analysis: intent detection, query rewriting and booking slot extraction."""

import datetime as dt
import json
import logging
from collections.abc import Sequence

from pydantic import BaseModel, ValidationError

from app.schemas.chat import ChatMessage, Intent
from app.services.llm import ChatLLM

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You analyse one turn of a chat between a user and an assistant that \
answers questions about uploaded documents and can book interviews.
Today's date is {today}.
Return ONLY a JSON object with these keys:
- "intent": "booking" if the user wants to schedule an interview, or is supplying details \
for a booking already in progress; otherwise "question".
- "standalone_question": the latest user message rewritten so it can be understood without \
the conversation (resolve pronouns and references). Keep it unchanged if it is already \
standalone. Use null when the intent is "booking".
- "name", "email", "date", "time": booking details stated by the user in the latest message, \
otherwise null. Write date as YYYY-MM-DD, resolving relative dates such as "next Friday" \
from today's date, and time as 24 hour HH:MM.
Booking details already collected: {draft}
Never invent values."""


class TurnAnalysis(BaseModel):
    intent: Intent = Intent.QUESTION
    standalone_question: str | None = None
    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None

    def slots(self) -> dict[str, str]:
        candidates = {
            "name": self.name,
            "email": self.email,
            "date": self.date,
            "time": self.time,
        }
        return {key: value.strip() for key, value in candidates.items() if value and value.strip()}


class TurnAnalyzer:
    def __init__(self, llm: ChatLLM) -> None:
        self._llm = llm

    async def analyze(
        self, message: str, history: Sequence[ChatMessage], draft: dict[str, str]
    ) -> TurnAnalysis:
        transcript = "\n".join(f"{m.role}: {m.content}" for m in history) or "(none)"
        system = _SYSTEM_PROMPT.format(
            today=dt.date.today().isoformat(), draft=json.dumps(draft)
        )
        messages = [
            ChatMessage(role="system", content=system),
            ChatMessage(
                role="user",
                content=f"Conversation so far:\n{transcript}\n\nLatest user message:\n{message}",
            ),
        ]
        raw = await self._llm.complete(messages, json_mode=True, temperature=0.0)
        try:
            return TurnAnalysis.model_validate_json(raw)
        except (ValidationError, ValueError):
            logger.warning("Turn analysis was not valid JSON; treating as a question.")
            return TurnAnalysis(standalone_question=message)
