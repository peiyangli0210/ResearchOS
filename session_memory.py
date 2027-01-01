from threading import Lock
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class SessionKey(FrozenModel):
    user_id: str = Field(pattern=r"\S")
    session_id: str = Field(pattern=r"\S")


class Message(FrozenModel):
    role: Literal["user", "assistant"]
    content: str = Field(pattern=r"\S")


class ConversationState(FrozenModel):
    key: SessionKey
    version: int = Field(default=0, ge=0)
    messages: tuple[Message, ...] = ()
    aspect: str | None = Field(default=None, pattern=r"\S")


class MemoryConflict(RuntimeError):
    """The session changed after the caller read it."""


class MemoryStore(Protocol):
    def load(self, key: SessionKey) -> ConversationState: ...

    def save(self, state: ConversationState) -> ConversationState:
        """Check the supplied version and return the next snapshot."""
        ...


class InMemoryMemoryStore:
    def __init__(self) -> None:
        self._states: dict[SessionKey, ConversationState] = {}
        self._lock = Lock()

    def load(self, key: SessionKey) -> ConversationState:
        with self._lock:
            current = self._states.get(key)
            return current if current is not None else ConversationState(key=key)

    def save(self, state: ConversationState) -> ConversationState:
        # Check and replace under the same lock.
        with self._lock:
            current = self._states.get(state.key)
            version = current.version if current is not None else 0
            if state.version != version:
                raise MemoryConflict(f"Expected v{state.version}, found v{version}")
            saved = state.model_copy(update={"version": version + 1})
            self._states[state.key] = saved
            return saved


class SessionMemory:
    def __init__(self, store: MemoryStore | None = None) -> None:
        self._store: MemoryStore = (
            store if store is not None else InMemoryMemoryStore()
        )

    def load(self, key: SessionKey) -> ConversationState:
        return self._store.load(key)

    def record_turn(
        self, base: ConversationState, question: str, answer: str,
        *, aspect: str | None,
    ) -> ConversationState:
        # Build both messages before writing anything.
        pair = (
            Message(role="user", content=question),
            Message(role="assistant", content=answer),
        )
        return self._store.save(ConversationState(
            key=base.key, version=base.version, messages=base.messages + pair,
            aspect=aspect.strip() if aspect is not None else None,
        ))

    def remember(self, key: SessionKey, aspect: str) -> None:
        # Keep the original focus-only API without losing history.
        base = self.load(key)
        self._store.save(ConversationState(
            key=key, version=base.version, messages=base.messages,
            aspect=aspect.strip(),
        ))

    def follow_up(self, key: SessionKey, subject: str) -> str | None:
        aspect = self.load(key).aspect
        if aspect is None or not subject.strip():
            return None
        return f"{subject.strip()} {aspect}"