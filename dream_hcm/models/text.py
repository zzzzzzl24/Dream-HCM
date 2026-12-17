import torch
from torch import nn

class FindingsTextBranch(nn.Module):
    def __init__(self, pretrained, dropout=0.1):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(pretrained, local_files_only=True)
        self.feature_dim = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.feature_dim, 1)

    def forward(self, input_ids, attention_mask):
        if input_ids.ndim != 3 or attention_mask.shape != input_ids.shape:
            raise ValueError("Expected [batch, chunks, tokens] input IDs and attention masks")
        batch_size, chunks, length = input_ids.shape
        flat_ids = input_ids.reshape(-1, length)
        flat_mask = attention_mask.reshape(-1, length)
        active = flat_mask.any(dim=1)
        if not active.reshape(batch_size, chunks).any(dim=1).all():
            raise ValueError("Each case needs at least one nonempty Findings chunk")
        indices = active.nonzero(as_tuple=True)[0]
        hidden = self.encoder(input_ids=flat_ids[active],
                              attention_mask=flat_mask[active]).last_hidden_state
        mask = flat_mask[active].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        all_features = pooled.new_zeros((batch_size * chunks, self.feature_dim))
        all_features = all_features.index_copy(0, indices, pooled)
        features = all_features.reshape(batch_size, chunks, self.feature_dim).sum(dim=1)
        features = features / active.reshape(batch_size, chunks).sum(dim=1, keepdim=True)
        return self.head(self.dropout(features)).squeeze(-1), features
