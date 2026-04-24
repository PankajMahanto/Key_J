"""Transformer Encoder for contextual token embeddings.

JOURNAL IMPROVEMENT: Multi-layer weighted feature extraction.
Instead of using only the last transformer layer, we learn a weighted
combination of the last N layers — capturing both syntactic (lower)
and semantic (upper) information for keyphrase identification.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class TransformerEncoder(nn.Module):
    """Pretrained transformer encoder with multi-layer feature extraction."""

    def __init__(self, pretrained_model="bert-base-uncased",
                 hidden_dim=768, freeze_layers=8, dropout=0.1,
                 num_feature_layers=4):
        super().__init__()
        self.config = AutoConfig.from_pretrained(pretrained_model)
        self.encoder = AutoModel.from_pretrained(pretrained_model)
        self.hidden_dim = hidden_dim
        self.num_feature_layers = num_feature_layers
        self.dropout = nn.Dropout(dropout)

        if freeze_layers > 0:
            for param in self.encoder.embeddings.parameters():
                param.requires_grad = False
            for i in range(min(freeze_layers, len(self.encoder.encoder.layer))):
                for param in self.encoder.encoder.layer[i].parameters():
                    param.requires_grad = False

        encoder_hidden = self.config.hidden_size

        # Learnable layer weights for multi-layer aggregation
        self.layer_weights = nn.Parameter(
            torch.ones(num_feature_layers) / num_feature_layers
        )
        self.layer_norm = nn.LayerNorm(encoder_hidden)

        self.projection = None
        if encoder_hidden != hidden_dim:
            self.projection = nn.Linear(encoder_hidden, hidden_dim)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=True,
        )

        hidden_states = outputs.hidden_states

        # Weighted combination of last N layers
        weights = torch.softmax(self.layer_weights, dim=0)
        selected = hidden_states[-self.num_feature_layers:]
        stacked = torch.stack(selected, dim=0)  # (N, batch, seq, hidden)
        token_embeddings = (stacked * weights.view(-1, 1, 1, 1)).sum(dim=0)
        token_embeddings = self.layer_norm(token_embeddings)

        cls_embedding = token_embeddings[:, 0, :]

        if self.projection is not None:
            token_embeddings = self.projection(token_embeddings)
            cls_embedding = self.projection(cls_embedding)

        token_embeddings = self.dropout(token_embeddings)
        cls_embedding = self.dropout(cls_embedding)

        return token_embeddings, cls_embedding

    def get_output_dim(self):
        return self.hidden_dim
