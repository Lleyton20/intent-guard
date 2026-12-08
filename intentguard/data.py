"""Loading the CLINC150 intent dataset.

CLINC150 (Larson et al., 2019) has 150 in-scope intents across 10 domains
(banking, travel, cooking, ...) plus "out-of-scope" (oos) queries that match
none of them. It is licensed CC BY 3.0, so this project downloads it from the
authors' repository instead of shipping a copy.

Split usage in this project:
  * train  - in-scope only. Models never see an oos example during training,
             which mirrors a real agent: you can list what it supports, but you
             can't list everything a user might say.
  * val    - in-scope + oos. Used to calibrate confidence and pick thresholds.
  * test   - in-scope + oos. Touched once, for the final numbers.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATA_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
DEFAULT_PATH = Path("data/data_full.json")
OOS_LABEL = "oos"


@dataclass
class Split:
    texts: list[str]
    labels: list[str]

    def __len__(self) -> int:
        return len(self.texts)

    @property
    def is_oos(self) -> list[bool]:
        return [label == OOS_LABEL for label in self.labels]


@dataclass
class Dataset:
    train: Split
    val: Split
    test: Split
    intents: list[str]  # the 150 in-scope labels, sorted


def download(path: Path = DEFAULT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, path)
    return path


def _split(rows: list[list[str]]) -> Split:
    return Split(texts=[text for text, _ in rows], labels=[label for _, label in rows])


def load_clinc150(path: Path | str = DEFAULT_PATH, auto_download: bool = True) -> Dataset:
    path = Path(path)
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(f"{path} not found; run `python -m intentguard.data` to download it")
        download(path)

    raw = json.loads(path.read_text())
    train = _split(raw["train"])
    val = _split(raw["val"] + raw["oos_val"])
    test = _split(raw["test"] + raw["oos_test"])
    intents = sorted(set(train.labels))
    if OOS_LABEL in intents:
        raise ValueError("training split should contain in-scope examples only")
    return Dataset(train=train, val=val, test=test, intents=intents)


if __name__ == "__main__":
    print(f"Downloaded to {download()}")
