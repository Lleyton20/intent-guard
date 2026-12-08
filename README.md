# IntentGuard

[![Tests](https://github.com/Lleyton20/intent-guard/actions/workflows/tests.yml/badge.svg)](https://github.com/Lleyton20/intent-guard/actions/workflows/tests.yml)

**A safety layer for chat agents: before an agent acts on a message, IntentGuard
decides whether to _handle_ it, _ask a clarifying question_, or _decline_ because
the request is out of scope.**

AI agents that take actions (book a ride, move money, place an order) fail
badly when they confidently act on a request they don't actually support. I ran
into this building the WhatsApp booking agent for [LOKO](https://lokoglobal.org):
users ask for all kinds of things the agent was never built to do. IntentGuard
is a small, fast, measurable gate that sits in front of an agent and knows when
it doesn't know.

```
$ python -m intentguard.demo "i need an uber to the airport" "how much is the dow up today"

"i need an uber to the airport"
  HANDLE   -> run intent 'uber'
  confidence 100% | top intents: uber 100%, distance 0%, lost_luggage 0%
"how much is the dow up today"
  DECLINE  -> out of scope, hand off instead of guessing
  confidence 17% | top intents: date 17%, bill_balance 17%, income 13%
```

## How it works

1. **Classify.** A model scores the message against 150 known intents
   (banking, travel, dining, small talk, ...). Two models are trained and compared:
   * **TF-IDF + logistic regression** (scikit-learn): word and character n-grams.
   * **N-gram MLP** (PyTorch): an `EmbeddingBag` that averages learned vectors for
     every word, word pair and character n-gram, followed by a small neural
     network. Trained from scratch with early stopping.
2. **Calibrate.** Raw model confidence is not trustworthy, so each model gets
   **temperature scaling**: one learned number that rescales its scores so that
   "80% confident" really means right about 80% of the time.
3. **Decide.** Two thresholds turn calibrated confidence into an action:

   | Confidence | Action | What the agent does |
   |---|---|---|
   | high | `handle` | runs the predicted intent |
   | medium | `clarify` | asks the user to confirm ("did you mean …?") |
   | low | `decline` | says it can't help and hands off, without guessing |

The thresholds come from two product requirements, set on the validation data:
**wrongly decline at most 2% of genuine requests**, and **be right at least 98%
of the time on messages the agent handles alone** (on validation).

The models **never see an out-of-scope example during training**. That mirrors
reality: you can list what your agent supports, but you can't list everything a
user might say.

## Results

CLINC150 test set: 4,500 in-scope messages across 150 intents plus 1,000
out-of-scope messages. Everything tunable was chosen on the validation set; the
test set was used once. PyTorch results are the mean ± standard deviation over
3 random seeds.

| | TF-IDF + LogReg (scikit-learn) | N-gram MLP (PyTorch) |
|---|---|---|
| Intent accuracy, 150 classes | 92.5% | **92.7% ± 0.3** |
| Out-of-scope detection, AUROC | **0.943** | 0.940 ± 0.002 |
| Calibration error (ECE), before → after scaling | 0.049 → 0.017 | 0.037 → 0.015 |
| Learned temperature | 0.73 (was under-confident) | 1.66 (was over-confident) |
| Latency per message, CPU, median | 0.95 ms | **0.15 ms** |

**What the guardrail does on the test set** (TF-IDF model, the default):

| | Without a guard | With IntentGuard |
|---|---|---|
| Out-of-scope messages the agent acts on | 100% | **9.3%** |
| … declined outright | 0% | 53.6% |
| … turned into a clarifying question | 0% | 37.1% |
| Genuine requests wrongly declined | 0% | **2.0%** |
| Genuine requests handled correctly with no follow-up | 92.5% (but acts on everything) | 82.8% |
| Accuracy of messages the agent handles alone | 75.7% | **95.7%** |

The PyTorch model behaves almost identically under the guard (8.9% of
out-of-scope messages acted on, 2.1% of genuine requests declined, averaged
over seeds) while running about 6× faster per message.

![Accuracy vs coverage](results/risk_coverage.png)

*Each curve shows how accurate the agent is on the messages it handles, as it
handles more of them. The dots are the chosen policy: about 70% of traffic is
handled automatically at about 96% accuracy; the rest is clarified or declined.*

![Calibration](results/reliability.png)

*Before temperature scaling (blue) the scikit-learn model is under-confident and
the PyTorch model is over-confident. After scaling (orange) both track the
diagonal much more closely, which is what makes a confidence threshold meaningful.*

### Reading the numbers honestly

* **The 98% target became 95.7% on test**, because the two splits are mixed
  differently: validation is only 3% out-of-scope, test is 18%. More
  out-of-scope traffic means more of it slips past the "handle" threshold. In a
  real deployment the thresholds should be re-tuned on traffic that looks like
  production.
* **Neither model is a clear winner.** PyTorch is slightly more accurate on
  intents and much faster; scikit-learn is slightly better at spotting
  out-of-scope messages. The default guard uses scikit-learn because it scored
  higher on the validation set (average of intent accuracy and out-of-scope
  AUROC). Either is a one-line switch.
* **About 9% of out-of-scope messages still get handled.** For high-stakes
  intents like money transfers, an agent should add a confirmation step
  regardless of confidence.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m intentguard.train   # downloads CLINC150, trains both models, writes results/ and artifacts/
python -m intentguard.demo "book me a table for two tonight"
python -m pytest -v
```

A full training run takes about 10 minutes on a laptop CPU (no GPU needed).

Using it from code:

```python
from intentguard import IntentGuard

guard = IntentGuard.load("artifacts")
decision = guard.route("transfer $50 to my savings")
decision.action        # "handle" | "clarify" | "decline"
decision.intent        # "transfer" (only set when action == "handle")
decision.top_intents   # [("transfer", 0.99), ...] for building a clarifying question
```

## Project structure

```
intentguard/
  data.py          CLINC150 download + split handling
  text.py          word / bigram / character n-gram features and vocabulary
  models.py        TF-IDF + logistic regression (scikit-learn), n-gram MLP (PyTorch)
  calibration.py   softmax, temperature scaling, expected calibration error
  policy.py        handle / clarify / decline thresholds and how they're chosen
  guard.py         IntentGuard: model + temperature + policy, save/load
  train.py         full training, evaluation, plots -> results/
  demo.py          try it on your own messages
tests/             pytest suite (runs in GitHub Actions on every push)
results/           metrics.json and the plots above, from the run reported here
MODEL_CARD.md      intended use, limitations, and responsible-AI notes
```

## Design decisions

* **Three actions, not two.** A yes/no gate forces a bad trade-off: strict
  thresholds refuse real customers, loose ones act on nonsense. A middle
  "clarify" band lets the agent stay safe without stonewalling people.
* **Thresholds from requirements, not from the test set.** The decline
  threshold is the 2nd percentile of in-scope validation confidence, so it
  directly encodes "refuse at most 2% of real requests."
* **Calibrate before thresholding.** Temperature scaling never changes which
  intent is predicted, only how confident the model claims to be, so it improves
  the guard without touching accuracy.
* **Hyperparameters chosen on validation.** Logistic regression `C` was searched
  over 1, 10, 30 and 100 (30 won). For the MLP, a larger network (256-d
  embeddings, 512 hidden units, dropout 0.5) beat the smaller one on validation.
  Keeping every rare n-gram added another 0.4 points of validation accuracy but
  tripled training time, so it was left out.

## Future work

* Swap the from-scratch MLP for a pretrained sentence encoder or a fine-tuned
  small transformer; published results on CLINC150 suggest a few more points of
  intent accuracy.
* Learn from the 100 out-of-scope training examples CLINC150 provides, and
  compare against the train-on-in-scope-only setup used here.
* Per-intent thresholds, so risky intents (`transfer`, `pay_bill`) need more
  confidence than harmless ones (`tell_joke`).

## Data

[CLINC150](https://github.com/clinc/oos-eval) by Larson et al., *An Evaluation
Dataset for Intent Classification and Out-of-Scope Prediction*, EMNLP 2019.
Licensed CC BY 3.0. The dataset is downloaded at run time and is not included
in this repository.

## License

MIT, see [LICENSE](LICENSE).
