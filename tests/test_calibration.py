import numpy as np

from intentguard.calibration import expected_calibration_error, fit_temperature, negative_log_likelihood, softmax


def test_softmax_rows_sum_to_one_and_temperature_flattens():
    logits = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 5.0]])
    probs = softmax(logits)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert softmax(logits, 4.0).max() < probs.max()  # higher T = less confident
    assert (softmax(logits, 4.0).argmax(1) == probs.argmax(1)).all()  # never changes the prediction


def test_ece_is_zero_when_confidence_matches_accuracy():
    confidence = np.full(1000, 0.7)
    correct = np.array([True] * 700 + [False] * 300)
    assert expected_calibration_error(confidence, correct) < 1e-9


def test_temperature_scaling_fixes_an_overconfident_model():
    rng = np.random.default_rng(0)
    n, k = 6000, 5
    true_logits = rng.normal(scale=2.0, size=(n, k))
    # Draw each label from softmax(true_logits), so those logits are perfectly
    # calibrated by construction.
    true_probs = softmax(true_logits)
    targets = np.array([rng.choice(k, p=p) for p in true_probs])
    overconfident = true_logits * 4  # same ranking, inflated scores

    t = fit_temperature(overconfident, targets)
    assert 3.4 < t < 4.6  # recovers the inflation factor
    assert negative_log_likelihood(overconfident, targets, t) < negative_log_likelihood(overconfident, targets, 1.0)

    correct = overconfident.argmax(1) == targets
    before = expected_calibration_error(softmax(overconfident).max(1), correct)
    after = expected_calibration_error(softmax(overconfident, t).max(1), correct)
    assert after < before / 2
