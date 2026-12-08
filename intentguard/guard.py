"""IntentGuard: the piece an agent would call before acting on a message.

    guard = IntentGuard.load("artifacts")
    decision = guard.route("book me a table for two tonight")
    if decision.action == "handle":
        run_intent(decision.intent)
    elif decision.action == "clarify":
        ask_user_to_confirm(decision.top_intents)
    else:
        hand_off_to_human()
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from intentguard.calibration import softmax
from intentguard.models import MODEL_TYPES
from intentguard.policy import HANDLE, GuardPolicy


@dataclass
class Decision:
    action: str  # "handle" | "clarify" | "decline"
    intent: str | None  # set only when action == "handle"
    confidence: float
    top_intents: list[tuple[str, float]] = field(default_factory=list)


class IntentGuard:
    def __init__(self, model, temperature: float, policy: GuardPolicy):
        self.model = model
        self.temperature = temperature
        self.policy = policy

    def route_many(self, messages: list[str], top_k: int = 3) -> list[Decision]:
        probs = softmax(self.model.logits(messages), self.temperature)
        decisions = []
        for row in probs:
            order = np.argsort(row)[::-1][:top_k]
            top = [(self.model.labels[i], float(row[i])) for i in order]
            confidence = top[0][1]
            action = self.policy.decide(confidence)
            decisions.append(Decision(action, top[0][0] if action == HANDLE else None, confidence, top))
        return decisions

    def route(self, message: str, top_k: int = 3) -> Decision:
        return self.route_many([message], top_k)[0]

    # --- persistence ------------------------------------------------------
    def save(self, directory: Path | str) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        model_file = f"{self.model.name}.{'pt' if self.model.name.startswith('pytorch') else 'joblib'}"
        self.model.save(directory / model_file)
        (directory / "guard.json").write_text(
            json.dumps(
                {
                    "model_type": self.model.name,
                    "model_file": model_file,
                    "temperature": self.temperature,
                    "policy": self.policy.to_dict(),
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, directory: Path | str = "artifacts") -> "IntentGuard":
        directory = Path(directory)
        config = json.loads((directory / "guard.json").read_text())
        model = MODEL_TYPES[config["model_type"]].load(directory / config["model_file"])
        return cls(model, config["temperature"], GuardPolicy(**config["policy"]))
