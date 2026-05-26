"""Définitions des modèles utilisés dans le projet."""
from __future__ import annotations

import torch
import torch.nn as nn


class SentimentMLP(nn.Module):
    """Réseau neuronal simple pour One-Hot / TF-IDF.

    Architecture :
        Linear(num_features → hidden) → ReLU → Linear(hidden → num_classes) → LogSoftmax
    """

    def __init__(self, num_features: int, num_classes: int = 3, hidden: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(num_features, hidden)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(hidden, num_classes)
        self.log_softmax = nn.LogSoftmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return self.log_softmax(x)


# Constantes utiles
CAMEMBERT_MODEL = 'camembert-base'
SENTIMENT_LABELS = ['negative', 'neutral', 'positive']
LABEL2ID = {l: i for i, l in enumerate(SENTIMENT_LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
