import json
import random
from pathlib import Path

import torch

try:
    from src.model import IntentClassifier
    from src.utils import encode_text
except ModuleNotFoundError:
    from model import IntentClassifier
    from utils import encode_text


def load_artifacts(meta_path: Path, model_path: Path):
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    vocab = meta["vocab"]
    label_to_idx = meta["label_to_idx"]
    idx_to_label = {int(k): v for k, v in meta["idx_to_label"].items()}
    responses = meta["responses"]
    config = meta["config"]

    model = IntentClassifier(
        vocab_size=len(vocab),
        embedding_dim=config["embedding_dim"],
        num_classes=len(label_to_idx),
    )
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model, vocab, idx_to_label, responses, config


def predict_intent(text: str, model, vocab, idx_to_label, max_len: int):
    x = torch.tensor([encode_text(text, vocab, max_len=max_len)], dtype=torch.long)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
    return idx_to_label[int(idx.item())], float(conf.item())


def main():
    meta_path = Path("results/model_meta.json")
    model_path = Path("results/model.pt")

    if not meta_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python src/train.py` first."
        )

    model, vocab, idx_to_label, responses, config = load_artifacts(meta_path, model_path)
    threshold = config.get("confidence_threshold", 0.45)
    max_len = config["max_len"]

    print("AI Course Assistant is ready. Type 'quit' to exit.")
    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in {"quit", "exit"}:
            print("Bot: Goodbye!")
            break

        tag, conf = predict_intent(user_text, model, vocab, idx_to_label, max_len=max_len)
        if conf < threshold:
            print("Bot: I am not fully sure. Can you rephrase your question?")
            continue

        print(f"Bot ({tag}, confidence={conf:.2f}): {random.choice(responses[tag])}")


if __name__ == "__main__":
    main()
