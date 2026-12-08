import numpy as np
import pytest

from intentguard.guard import IntentGuard
from intentguard.models import NgramMLP, TfidfLogReg
from intentguard.policy import GuardPolicy
from intentguard.text import Vocabulary, ngram_features


def test_ngram_features_include_words_bigrams_and_characters():
    feats = ngram_features("Book ride")
    assert "w:book" in feats and "b:book_ride" in feats and "c:<bo" in feats


def test_vocabulary_drops_rare_features():
    vocab = Vocabulary.build(["book a ride", "book a car"], min_count=2)
    assert "w:book" in vocab.feature_to_id and "w:ride" not in vocab.feature_to_id
    assert vocab.encode("zzz qqq") == []


@pytest.mark.parametrize("model_cls", [TfidfLogReg, NgramMLP])
def test_models_learn_the_mini_dataset(mini_data, model_cls):
    kwargs = {"epochs": 60, "patience": 60, "lr": 1e-2} if model_cls is NgramMLP else {}
    model = model_cls().fit(mini_data.train.texts, mini_data.train.labels, **kwargs)
    logits = model.logits(mini_data.train.texts)
    assert logits.shape == (len(mini_data.train), 3)
    preds = [model.labels[i] for i in logits.argmax(1)]
    assert np.mean([p == y for p, y in zip(preds, mini_data.train.labels)]) == 1.0


def test_guard_routes_and_round_trips_through_disk(mini_data, tmp_path):
    model = NgramMLP().fit(mini_data.train.texts, mini_data.train.labels, epochs=60, patience=60, lr=1e-2)
    guard = IntentGuard(model, temperature=1.0, policy=GuardPolicy(decline_below=0.0, clarify_below=0.5))

    decision = guard.route("book me a ride to the airport")
    assert decision.action == "handle" and decision.intent == "book_ride"
    assert decision.top_intents[0][0] == "book_ride" and 0.5 <= decision.confidence <= 1.0

    strict = IntentGuard(model, 1.0, GuardPolicy(decline_below=1.01, clarify_below=1.01))
    assert strict.route("book me a ride").action == "decline"
    assert strict.route("book me a ride").intent is None  # never acts when declining

    guard.save(tmp_path)
    reloaded = IntentGuard.load(tmp_path)
    assert reloaded.route("order me a pizza").top_intents[0][0] == "order_food"
    assert np.allclose(reloaded.model.logits(["order me a pizza"]), model.logits(["order me a pizza"]))
