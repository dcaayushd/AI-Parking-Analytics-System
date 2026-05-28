from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class ConversationTurn:
    role: str
    content: str
    created_at: datetime


class ConversationMemory:
    def __init__(self, max_turns: int = 12) -> None:
        self.max_turns = max_turns
        self._turns: list[ConversationTurn] = []

    def add(self, role: str, content: str) -> None:
        self._turns.append(
            ConversationTurn(
                role=role,
                content=content,
                created_at=datetime.now(timezone.utc),
            )
        )
        self._turns = self._turns[-self.max_turns :]

    def turns(self) -> list[ConversationTurn]:
        return list(self._turns)

    def clear(self) -> None:
        self._turns.clear()
