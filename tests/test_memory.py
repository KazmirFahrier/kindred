"""ConversationMemory: pinned facts survive compression."""

from __future__ import annotations

from kindred.llm.memory import ConversationMemory


def test_pinned_facts_survive_compression() -> None:
    mem = ConversationMemory(max_turns=4)
    mem.pin("dislike:horror", "true")
    for i in range(20):
        mem.add_turn("user", f"chatter {i}")
    # Transient turns were compressed away...
    assert len(mem.turns) <= 4
    # ...but the pinned preference is intact.
    assert mem.pinned["dislike:horror"] == "true"


def test_unpin_removes_fact() -> None:
    mem = ConversationMemory()
    mem.pin("boost:noir", "true")
    mem.unpin("boost:noir")
    assert "boost:noir" not in mem.pinned


def test_render_includes_pins() -> None:
    mem = ConversationMemory()
    mem.pin("boost:jazz", "true")
    mem.add_turn("user", "hello")
    rendered = mem.render()
    assert "boost:jazz" in rendered
    assert "hello" in rendered
    assert mem.preferences() == ("boost:jazz",)
