import json

import pytest

from intentguard.data import load_clinc150

# A tiny CLINC150-shaped dataset: three clearly separated intents plus a few
# out-of-scope messages. Small enough for every test to train in seconds.
INTENTS = {
    "book_ride": ["book me a ride to the airport", "i need a ride downtown", "get me a car to work",
                  "call a driver to take me home", "ride to the mall please", "book a car for me now"],
    "order_food": ["order me a pizza", "i want to order dinner", "get me some burgers delivered",
                   "order chicken and rice for lunch", "food delivery to my house", "order a pizza for two"],
    "check_balance": ["what is my account balance", "how much money do i have", "show my wallet balance",
                      "balance in my account please", "check my balance", "how much is left in my wallet"],
}
OOS = ["what is the capital of peru", "tell me about black holes", "who won the game last night"]


@pytest.fixture
def mini_data(tmp_path):
    rows = [[text, intent] for intent, texts in INTENTS.items() for text in texts]
    raw = {
        "train": rows,
        "val": rows[::2],
        "test": rows[1::2],
        "oos_train": [],
        "oos_val": [[t, "oos"] for t in OOS[:2]],
        "oos_test": [[t, "oos"] for t in OOS],
    }
    path = tmp_path / "mini.json"
    path.write_text(json.dumps(raw))
    return load_clinc150(path, auto_download=False)
