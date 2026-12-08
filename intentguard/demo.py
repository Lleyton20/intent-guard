"""Try the trained guardrail on your own messages.

    python -m intentguard.demo "book me a table for two tonight" "what's the meaning of the dow jones"
    python -m intentguard.demo            # interactive
"""

from __future__ import annotations

import argparse

from intentguard.guard import Decision, IntentGuard

ACTION_TEXT = {
    "handle": "HANDLE   -> run intent '{intent}'",
    "clarify": "CLARIFY  -> ask the user: did you mean {options}?",
    "decline": "DECLINE  -> out of scope, hand off instead of guessing",
}


def describe(message: str, decision: Decision) -> str:
    options = " / ".join(name for name, _ in decision.top_intents[:2])
    line = ACTION_TEXT[decision.action].format(intent=decision.intent, options=options)
    top = ", ".join(f"{name} {p:.0%}" for name, p in decision.top_intents)
    return f'"{message}"\n  {line}\n  confidence {decision.confidence:.0%} | top intents: {top}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", nargs="*")
    parser.add_argument("--artifacts", default="artifacts")
    args = parser.parse_args()

    guard = IntentGuard.load(args.artifacts)
    if args.messages:
        for message in args.messages:
            print(describe(message, guard.route(message)))
        return
    print("Type a message (Ctrl-C to quit).")
    while True:
        try:
            message = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if message:
            print(describe(message, guard.route(message)))


if __name__ == "__main__":
    main()
