"""The two intent classifiers.

Both expose the same small interface, so the guardrail doesn't care which one
it wraps:
    fit(...)            train on in-scope examples
    logits(texts)       raw class scores, shape (n_texts, n_intents)
    save(path) / load(path)

TfidfLogReg - scikit-learn baseline: TF-IDF word + character n-grams feeding a
              multinomial logistic regression. Strong, fast, easy to explain.
NgramMLP    - PyTorch model in the spirit of fastText: an EmbeddingBag averages
              learned vectors for every n-gram in the message, then a small
              MLP classifies the result. Trained from scratch, with early
              stopping on validation accuracy.
"""

from __future__ import annotations

import copy
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from torch import nn

from intentguard.text import Vocabulary


class TfidfLogReg:
    name = "tfidf_logreg"

    def __init__(self, C: float = 10.0, max_iter: int = 3000):
        self.features = FeatureUnion(
            [
                ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
            ]
        )
        self.classifier = LogisticRegression(C=C, max_iter=max_iter)
        self.labels: list[str] = []

    def fit(self, texts: list[str], labels: list[str], **_) -> "TfidfLogReg":
        X = self.features.fit_transform(texts)
        self.classifier.fit(X, labels)
        self.labels = list(self.classifier.classes_)
        return self

    def logits(self, texts: list[str]) -> np.ndarray:
        return self.classifier.decision_function(self.features.transform(texts))

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "TfidfLogReg":
        return joblib.load(path)


class _NgramNet(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, dim, mode="mean")
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embedding(ids, offsets))


class NgramMLP:
    name = "pytorch_ngram_mlp"

    def __init__(self, dim: int = 256, hidden: int = 512, dropout: float = 0.5, min_count: int = 2):
        self.config = {"dim": dim, "hidden": hidden, "dropout": dropout, "min_count": min_count}
        self.vocab: Vocabulary | None = None
        self.labels: list[str] = []
        self.net: _NgramNet | None = None
        self.history: list[dict] = []

    # --- batching -----------------------------------------------------------
    def _batch(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """EmbeddingBag takes one flat id tensor plus offsets marking where
        each message's ids start, instead of a padded matrix."""
        assert self.vocab is not None
        encoded = [self.vocab.encode(t) for t in texts]
        offsets = torch.tensor([0] + [len(e) for e in encoded[:-1]]).cumsum(0)
        ids = torch.tensor([i for e in encoded for i in e], dtype=torch.long)
        return ids, offsets

    # --- training -----------------------------------------------------------
    def fit(
        self,
        texts: list[str],
        labels: list[str],
        val_texts: list[str] | None = None,
        val_labels: list[str] | None = None,
        epochs: int = 40,
        batch_size: int = 64,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        patience: int = 5,
        seed: int = 0,
    ) -> "NgramMLP":
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        self.vocab = Vocabulary.build(texts, min_count=self.config["min_count"])
        self.labels = sorted(set(labels))
        label_to_id = {label: i for i, label in enumerate(self.labels)}
        y = torch.tensor([label_to_id[label] for label in labels])

        self.net = _NgramNet(len(self.vocab), len(self.labels), self.config["dim"], self.config["hidden"], self.config["dropout"])
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.CrossEntropyLoss()

        # Only in-scope validation examples can measure intent accuracy.
        val_pairs = [(t, label_to_id[l]) for t, l in zip(val_texts or [], val_labels or []) if l in label_to_id]

        best_acc, best_state, epochs_without_gain = -1.0, None, 0
        for epoch in range(1, epochs + 1):
            self.net.train()
            order = rng.permutation(len(texts))
            total_loss = 0.0
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                ids, offsets = self._batch([texts[i] for i in idx])
                loss = loss_fn(self.net(ids, offsets), y[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(idx)

            record = {"epoch": epoch, "train_loss": total_loss / len(texts)}
            if val_pairs:
                preds = self.logits([t for t, _ in val_pairs]).argmax(axis=1)
                acc = float(np.mean(preds == np.array([c for _, c in val_pairs])))
                record["val_accuracy"] = acc
                if acc > best_acc:
                    best_acc, best_state, epochs_without_gain = acc, copy.deepcopy(self.net.state_dict()), 0
                else:
                    epochs_without_gain += 1
            self.history.append(record)
            if val_pairs and epochs_without_gain >= patience:
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    # --- inference ----------------------------------------------------------
    @torch.no_grad()
    def logits(self, texts: list[str]) -> np.ndarray:
        assert self.net is not None
        self.net.eval()
        out = []
        for start in range(0, len(texts), 1024):
            ids, offsets = self._batch(texts[start:start + 1024])
            out.append(self.net(ids, offsets).numpy())
        return np.concatenate(out)

    # --- persistence --------------------------------------------------------
    def save(self, path: Path) -> None:
        assert self.net is not None and self.vocab is not None
        torch.save(
            {
                "config": self.config,
                "labels": self.labels,
                "vocab": self.vocab.feature_to_id,
                "state_dict": self.net.state_dict(),
                "history": self.history,
            },
            path,
        )

    @staticmethod
    def load(path: Path) -> "NgramMLP":
        saved = torch.load(path, weights_only=False)
        model = NgramMLP(**saved["config"])
        model.vocab = Vocabulary(saved["vocab"])
        model.labels = saved["labels"]
        model.history = saved["history"]
        cfg = saved["config"]
        model.net = _NgramNet(len(model.vocab), len(model.labels), cfg["dim"], cfg["hidden"], cfg["dropout"])
        model.net.load_state_dict(saved["state_dict"])
        model.net.eval()
        return model


MODEL_TYPES = {TfidfLogReg.name: TfidfLogReg, NgramMLP.name: NgramMLP}
