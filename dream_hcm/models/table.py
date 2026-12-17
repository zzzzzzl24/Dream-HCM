"""MLP table encoder; architecture retained from the original clinical branch."""
from torch import nn


class TableBranch(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, hidden_layers=1, dropout=0.1):
        super().__init__()
        self.feature_dim = hidden_dim
        layers = [nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        features = self.encoder(x)
        return self.head(features).squeeze(-1), features
