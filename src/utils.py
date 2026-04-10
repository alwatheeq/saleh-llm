import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    return normalize_text(text).split()


def load_intents(path: Path) -> Tuple[List[str], List[str], Dict[str, List[str]]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    texts: List[str] = []
    labels: List[str] = []
    responses: Dict[str, List[str]] = {}

    for intent in payload["intents"]:
        tag = intent["tag"]
        responses[tag] = intent["responses"]
        for pattern in intent["patterns"]:
            texts.append(pattern)
            labels.append(tag)
    return texts, labels, responses


def stratified_split_indices(labels: List[str], test_ratio: float = 0.25, seed: int = 42):
    grouped: Dict[str, List[int]] = {}
    for i, label in enumerate(labels):
        grouped.setdefault(label, []).append(i)

    rng = random.Random(seed)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for _, idxs in grouped.items():
        rng.shuffle(idxs)
        cls_test_size = max(1, int(len(idxs) * test_ratio))
        test_idx.extend(idxs[:cls_test_size])
        train_idx.extend(idxs[cls_test_size:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def build_vocab(texts: List[str], min_freq: int = 1) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for text in texts:
        for token in tokenize(text):
            counts[token] = counts.get(token, 0) + 1

    vocab = {"<pad>": 0, "<unk>": 1}
    for token, count in sorted(counts.items()):
        if count >= min_freq:
            vocab[token] = len(vocab)
    return vocab


def encode_text(text: str, vocab: Dict[str, int], max_len: int) -> List[int]:
    tokens = tokenize(text)
    ids = [vocab.get(tok, vocab["<unk>"]) for tok in tokens][:max_len]
    if len(ids) < max_len:
        ids.extend([vocab["<pad>"]] * (max_len - len(ids)))
    return ids
