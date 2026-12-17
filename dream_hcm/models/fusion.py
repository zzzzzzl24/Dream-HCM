import torch
from torch import nn

class Router(nn.Module):
    def __init__(self, feature_dim, temperature=1.0):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        width = max(16, (feature_dim * 3) // 8)
        self.net = nn.Sequential(nn.Linear(feature_dim * 3, width),
                                 nn.ReLU(), nn.Linear(width, 3))
        self.temperature = temperature

    def forward(self, features, available):
        if not available.any(dim=1).all():
            raise ValueError("Each case needs at least one available modality")
        logits = self.net(features.flatten(1)) / self.temperature
        return torch.softmax(logits.masked_fill(~available, torch.finfo(logits.dtype).min), dim=1)


class FrozenFusion(nn.Module):
    def __init__(self, table, text, image, fusion_dim=128, temperature=1.0):
        super().__init__()
        self.table, self.text, self.image = table, text, image
        for branch in (table, text, image):
            branch.requires_grad_(False)
            branch.eval()
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, fusion_dim), nn.LayerNorm(fusion_dim), nn.ReLU())
            for dim in (table.feature_dim, text.feature_dim, image.feature_dim)
        ])
        self.router = Router(fusion_dim, temperature)
        self.head = nn.Sequential(nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, fusion_dim),
                                  nn.ReLU(), nn.Linear(fusion_dim, 1))

    def train(self, mode=True):
        super().train(mode)
        for branch in (self.table, self.text, self.image):
            branch.eval()
        return self

    def forward(self, batch):
        with torch.no_grad():
            _, tab = self.table(batch["table"])
            _, txt = self.text(batch["input_ids"], batch["attention_mask"])
            _, img = self.image(batch["image"])
        raw = [tab, txt, img]
        projected = torch.stack([projection(value) for projection, value in
                                 zip(self.projections, raw)], dim=1)
        has_text = batch["has_text"].bool()
        available = torch.stack([torch.ones_like(has_text), has_text,
                                 torch.ones_like(has_text)], dim=1)
        projected = projected * available.unsqueeze(-1)
        weights = self.router(projected, available)
        fused = (projected * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(fused).squeeze(-1), weights
