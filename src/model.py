import torch
from torch import nn


class IntentClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, num_classes: int):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0,
        )
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids shape: (batch_size, seq_len)
        embedded = self.embedding(token_ids)
        pooled = embedded.mean(dim=1)
        return self.fc(pooled)
