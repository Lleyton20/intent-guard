import numpy as np

from intentguard.policy import CLARIFY, DECLINE, HANDLE, GuardPolicy, choose_policy, evaluate_policy


def test_decide_uses_both_thresholds():
    policy = GuardPolicy(decline_below=0.3, clarify_below=0.8)
    assert policy.decide(0.1) == DECLINE
    assert policy.decide(0.5) == CLARIFY
    assert policy.decide(0.95) == HANDLE
    assert list(policy.decide_many(np.array([0.1, 0.5, 0.95]))) == [DECLINE, CLARIFY, HANDLE]


def test_choose_policy_respects_the_false_decline_budget():
    rng = np.random.default_rng(1)
    in_conf = rng.uniform(0.4, 1.0, 1000)
    oos_conf = rng.uniform(0.0, 0.6, 100)
    confidence = np.concatenate([in_conf, oos_conf])
    is_oos = np.array([False] * 1000 + [True] * 100)
    correct = np.concatenate([in_conf > 0.5, np.zeros(100, dtype=bool)])

    policy = choose_policy(confidence, correct, is_oos, max_false_decline=0.02, min_handled_accuracy=0.98)
    assert (in_conf < policy.decline_below).mean() <= 0.02 + 1e-9
    handled = confidence >= policy.clarify_below
    assert correct[handled].mean() >= 0.98
    assert policy.decline_below <= policy.clarify_below


def test_evaluate_policy_counts_out_of_scope_handling():
    policy = GuardPolicy(decline_below=0.3, clarify_below=0.8)
    confidence = np.array([0.9, 0.9, 0.5, 0.1, 0.9])
    correct = np.array([True, False, True, False, False])
    is_oos = np.array([False, False, False, True, True])
    result = evaluate_policy(policy, confidence, correct, is_oos)
    assert result["handled_rate"] == 3 / 5
    assert result["oos_declined"] == 0.5
    assert result["oos_wrongly_handled"] == 0.5
    assert result["in_scope_clarified"] == 1 / 3
