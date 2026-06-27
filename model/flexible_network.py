import torch
import torch.nn as nn


class EEGFeatureEncoder(nn.Module):
    def __init__(self, channels=21, freq_bins=25, embedding_dim=128):
        super().__init__()
        self.channels = channels
        self.freq_bins = freq_bins
        self.encoder = nn.Sequential(
            nn.LayerNorm((channels, freq_bins)),
            nn.Flatten(start_dim=2),
            nn.Linear(channels * freq_bins, embedding_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, eeg):
        if eeg.ndim != 4:
            raise ValueError("eeg must have shape [batch, time, channels, freq_bins]")
        if eeg.shape[-2:] != (self.channels, self.freq_bins):
            raise ValueError(
                "eeg shape mismatch: expected last dims "
                f"{(self.channels, self.freq_bins)}, got {tuple(eeg.shape[-2:])}"
            )
        return self.encoder(eeg)


class VectorFeatureEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim=128):
        super().__init__()
        self.input_dim = input_dim
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, values):
        if values.ndim != 3:
            raise ValueError("vector modality must have shape [batch, time, features]")
        if values.shape[-1] != self.input_dim:
            raise ValueError(
                f"feature shape mismatch: expected {self.input_dim}, got {values.shape[-1]}"
            )
        return self.encoder(values)


class ExtensibleHMSTENet(nn.Module):
    """HMS-TENet-inspired EEG+EOG model with future optional modality slots."""

    def __init__(
        self,
        eeg_channels=21,
        eeg_freq_bins=25,
        eog_features=36,
        sequence_length=8,
        embedding_dim=128,
        temporal_layers=1,
        attention_heads=4,
        dropout=0.1,
    ):
        super().__init__()
        if embedding_dim % attention_heads != 0:
            raise ValueError("embedding_dim must be divisible by attention_heads")

        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.encoders = nn.ModuleDict(
            {
                "eeg": EEGFeatureEncoder(eeg_channels, eeg_freq_bins, embedding_dim),
                "eog": VectorFeatureEncoder(eog_features, embedding_dim),
            }
        )
        self.fusion_scorers = nn.ModuleDict(
            {
                "eeg": nn.Linear(embedding_dim, 1),
                "eog": nn.Linear(embedding_dim, 1),
            }
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, sequence_length, embedding_dim))

        if temporal_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=attention_heads,
                dim_feedforward=embedding_dim * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=temporal_layers)
        else:
            self.temporal_encoder = nn.Identity()

        self.classifier = nn.Linear(embedding_dim, 3)
        self.ordinal_head = nn.Linear(embedding_dim, 2)
        self.perclos_head = nn.Sequential(nn.Linear(embedding_dim, 1), nn.Sigmoid())

    def forward(self, modalities, modality_mask=None):
        embeddings = {}
        for name, encoder in self.encoders.items():
            if name in modalities:
                embeddings[name] = encoder(modalities[name])

        if "eeg" not in embeddings:
            raise ValueError("eeg modality is required")
        if not embeddings:
            raise ValueError("at least one supported modality is required")

        fused, fusion_weights = self._fuse_embeddings(embeddings, modality_mask)
        if fused.shape[1] > self.sequence_length:
            raise ValueError(
                f"sequence length {fused.shape[1]} exceeds configured maximum {self.sequence_length}"
            )

        fused = fused + self.position_embedding[:, : fused.shape[1], :]
        temporal = self.temporal_encoder(fused)
        pooled = temporal[:, -1]

        return {
            "class_logits": self.classifier(pooled),
            "ordinal_logits": self.ordinal_head(pooled),
            "perclos": self.perclos_head(pooled),
            "fusion_weights": fusion_weights,
        }

    def _fuse_embeddings(self, embeddings, modality_mask):
        names = list(embeddings.keys())
        score_list = []
        for name in names:
            score = self.fusion_scorers[name](embeddings[name]).squeeze(-1)
            mask = self._mask_for(name, score, modality_mask)
            score = score.masked_fill(mask <= 0, -1e9)
            score_list.append(score)

        scores = torch.stack(score_list, dim=-1)
        weights = torch.softmax(scores, dim=-1)

        fused = torch.zeros_like(embeddings[names[0]])
        fusion_weights = {}
        for index, name in enumerate(names):
            weight = weights[..., index]
            fusion_weights[name] = weight
            fused = fused + embeddings[name] * weight.unsqueeze(-1)
        return fused, fusion_weights

    @staticmethod
    def _mask_for(name, reference, modality_mask):
        if modality_mask is None or name not in modality_mask:
            return torch.ones_like(reference)
        mask = modality_mask[name].to(device=reference.device, dtype=reference.dtype)
        if mask.ndim == 1:
            mask = mask.unsqueeze(1).expand_as(reference)
        elif mask.ndim == 2:
            mask = mask.expand_as(reference)
        elif mask.ndim == 0:
            mask = mask.reshape(1, 1).expand_as(reference)
        else:
            raise ValueError("modality masks must be scalar, [batch], or [batch, time]")
        return mask
