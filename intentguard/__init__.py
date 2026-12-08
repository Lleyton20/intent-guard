"""IntentGuard: intent classification with out-of-scope detection, as a
guardrail that decides whether a chat agent should act, ask, or decline."""

from intentguard.guard import Decision, IntentGuard

__all__ = ["Decision", "IntentGuard"]
