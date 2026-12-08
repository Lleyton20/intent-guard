"""The guardrail policy: what to do with a message given the model's confidence.

Three actions instead of two:
    handle   confident enough to act on the predicted intent
    clarify  probably in scope, but not sure enough to act - ask the user
    decline  probably out of scope - say so and hand off, don't guess

Thresholds are chosen on the validation set from two product requirements,
not tuned on the test set:
    1. Decline at most `max_false_decline` of genuine (in-scope) requests.
       Refusing a real customer is the most expensive mistake.
    2. Among messages the agent handles on its own, be right at least
       `min_handled_accuracy` of the time (an out-of-scope message that gets
       handled counts as wrong). Everything between the two thresholds is
       routed to "clarify".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

HANDLE, CLARIFY, DECLINE = "handle", "clarify", "decline"


@dataclass
class GuardPolicy:
    decline_below: float
    clarify_below: float

    def decide(self, confidence: float) -> str:
        if confidence < self.decline_below:
            return DECLINE
        if confidence < self.clarify_below:
            return CLARIFY
        return HANDLE

    def decide_many(self, confidence: np.ndarray) -> np.ndarray:
        return np.where(
            confidence < self.decline_below,
            DECLINE,
            np.where(confidence < self.clarify_below, CLARIFY, HANDLE),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def choose_policy(
    confidence: np.ndarray,
    correct: np.ndarray,
    is_oos: np.ndarray,
    max_false_decline: float = 0.02,
    min_handled_accuracy: float = 0.98,
) -> GuardPolicy:
    """Pick thresholds on validation data.

    confidence  calibrated top-intent probability per message
    correct     True if the top intent is the right one (always False for oos)
    is_oos      True for out-of-scope messages
    """
    in_scope_conf = confidence[~is_oos]
    # Requirement 1: the decline threshold is the confidence below which only
    # `max_false_decline` of in-scope messages fall.
    decline_below = float(np.quantile(in_scope_conf, max_false_decline))

    # Requirement 2: the lowest handle threshold whose handled set is accurate
    # enough. Candidates are the observed confidences, scanned upward.
    clarify_below = 1.0
    for t in np.unique(confidence[confidence >= decline_below]):
        handled = confidence >= t
        if handled.any() and correct[handled].mean() >= min_handled_accuracy:
            clarify_below = float(t)
            break
    return GuardPolicy(decline_below=decline_below, clarify_below=max(clarify_below, decline_below))


def evaluate_policy(policy: GuardPolicy, confidence: np.ndarray, correct: np.ndarray, is_oos: np.ndarray) -> dict:
    """How the guardrail behaves on a labeled split."""
    actions = policy.decide_many(confidence)
    handled = actions == HANDLE
    in_scope = ~is_oos
    return {
        "handled_rate": float(handled.mean()),
        "handled_accuracy": float(correct[handled].mean()) if handled.any() else float("nan"),
        "in_scope_handled_correctly": float((handled & correct)[in_scope].mean()),
        "in_scope_clarified": float((actions == CLARIFY)[in_scope].mean()),
        "in_scope_declined": float((actions == DECLINE)[in_scope].mean()),
        "oos_declined": float((actions == DECLINE)[is_oos].mean()),
        "oos_clarified": float((actions == CLARIFY)[is_oos].mean()),
        "oos_wrongly_handled": float(handled[is_oos].mean()),
    }
