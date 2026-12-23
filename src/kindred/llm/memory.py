"""Conversation memory with pinned, durable preferences.

Design note (a defect fixed from campaign-copilot): ``pin`` and ``compress`` are
called from the *running system* — the agent pins every stated preference and
compresses when history grows — not only from tests. A memory whose durable path
is exercised only by tests gives false confidence; here the agent's real turn
loop drives both.

Pinned facts survive compression; transient chit-chat does not. That is the
whole point: "I hate horror" must outlast the twenty turns after it.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Turn:
    role: str  # "user" | "agent"
    text: str


@dataclass
class ConversationMemory:
    max_turns: int = 12
    turns: list[Turn] = field(default_factory=list)
    pinned: dict[str, str] = field(default_factory=dict)

    def add_turn(self, role: str, text: str) -> None:
        self.turns.append(Turn(role=role, text=text))
        if len(self.turns) > self.max_turns:
            self.compress()

    def pin(self, key: str, value: str) -> None:
        """Record a durable preference that must survive compression."""
        self.pinned[key] = value

    def unpin(self, key: str) -> None:
        self.pinned.pop(key, None)

    def compress(self) -> None:
        """Drop the oldest transient turns, keeping the most recent window.

        Pinned facts are untouched — they are the durable state, so compression
        never loses a stated preference.
        """
        keep = self.max_turns // 2
        if len(self.turns) > keep:
            self.turns = self.turns[-keep:]

    def preferences(self) -> tuple[str, ...]:
        """Pinned facts in a stable order. The agent puts these in the prompt."""
        return tuple(sorted(self.pinned))

    def render(self) -> str:
        """Render pinned facts + recent turns as text, for logs and debugging."""
        pins = "; ".join(f"{k}={v}" for k, v in sorted(self.pinned.items()))
        recent = " | ".join(f"{t.role}: {t.text}" for t in self.turns[-4:])
        return f"pinned[{pins}] recent[{recent}]"
