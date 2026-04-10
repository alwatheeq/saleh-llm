import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from src.model import IntentClassifier
    from src.utils import build_vocab, encode_text, load_intents, stratified_split_indices
except ModuleNotFoundError:
    from model import IntentClassifier
    from utils import build_vocab, encode_text, load_intents, stratified_split_indices


@dataclass
class Config:
    data_path: str = "data/intents.json"
    output_model_path: str = "results/model.pt"
    output_meta_path: str = "results/model_meta.json"
    output_metrics_path: str = "results/metrics.json"
    embedding_dim: int = 32
    max_len: int = 12
    batch_size: int = 8
    epochs: int = 120
    lr: float = 0.01
    seed: int = 42
    confidence_threshold: float = 0.45


def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def to_tensor(encoded_rows: List[List[int]]) -> torch.Tensor:
    return torch.tensor(encoded_rows, dtype=torch.long)


def run_training(config: Config):
    set_seed(config.seed)

    data_path = Path(config.data_path)
    texts, label_tags, responses = load_intents(data_path)
    unique_tags = sorted(set(label_tags))
    label_to_idx: Dict[str, int] = {tag: i for i, tag in enumerate(unique_tags)}
    idx_to_label: Dict[int, str] = {i: tag for tag, i in label_to_idx.items()}

    vocab = build_vocab(texts, min_freq=1)
    encoded = [encode_text(text, vocab, max_len=config.max_len) for text in texts]
    labels = [label_to_idx[tag] for tag in label_tags]

    train_idx, test_idx = stratified_split_indices(label_tags, test_ratio=0.25, seed=config.seed)
    x_train = to_tensor([encoded[i] for i in train_idx])
    y_train = torch.tensor([labels[i] for i in train_idx], dtype=torch.long)
    x_test = to_tensor([encoded[i] for i in test_idx])
    y_test = torch.tensor([labels[i] for i in test_idx], dtype=torch.long)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=config.batch_size, shuffle=True)

    model = IntentClassifier(
        vocab_size=len(vocab),
        embedding_dim=config.embedding_dim,
        num_classes=len(unique_tags),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_acc = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_acc += accuracy(logits.detach(), batch_y)

        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss / max(1, len(train_loader)),
                "train_acc": epoch_acc / max(1, len(train_loader)),
            }
        )

    model.eval()
    with torch.no_grad():
        test_logits = model(x_test)
        test_acc = accuracy(test_logits, y_test)
        test_preds = test_logits.argmax(dim=1)

    per_class = {}
    for idx, tag in idx_to_label.items():
        cls_mask = y_test == idx
        if cls_mask.any():
            cls_acc = (test_preds[cls_mask] == y_test[cls_mask]).float().mean().item()
            per_class[tag] = cls_acc

    Path("results").mkdir(exist_ok=True)
    torch.save(model.state_dict(), config.output_model_path)

    model_meta = {
        "config": asdict(config),
        "vocab": vocab,
        "label_to_idx": label_to_idx,
        "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
        "responses": responses,
    }
    with Path(config.output_meta_path).open("w", encoding="utf-8") as f:
        json.dump(model_meta, f, indent=2)

    metrics = {
        "dataset_size": len(texts),
        "train_size": len(train_idx),
        "test_size": len(test_idx),
        "num_classes": len(unique_tags),
        "final_train_loss": history[-1]["train_loss"],
        "final_train_acc": history[-1]["train_acc"],
        "test_acc": test_acc,
        "per_class_test_acc": per_class,
    }
    with Path(config.output_metrics_path).open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    run_training(Config())
