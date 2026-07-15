import torch
import torch.nn as nn


EEG_ENCODER_CHOICES = ("mlp", "cnn", "channel_frequency", "graph")
TEMPORAL_MODEL_CHOICES = ("transformer", "delta_gate")
FUSION_MODE_CHOICES = ("weighted_sum", "concat")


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


class ConvolutionalEEGEncoder(nn.Module):
    """Small CNN encoder for testing local channel-frequency feature mixing."""

    def __init__(self, channels=21, freq_bins=25, embedding_dim=128, dropout=0.1):
        super().__init__()
        self.channels = channels
        self.freq_bins = freq_bins
        self.embedding_dim = embedding_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(16, embedding_dim),
        )

    def forward(self, eeg):
        if eeg.ndim != 4:
            raise ValueError("eeg must have shape [batch, time, channels, freq_bins]")
        if eeg.shape[-2:] != (self.channels, self.freq_bins):
            raise ValueError(
                "eeg shape mismatch: expected last dims "
                f"{(self.channels, self.freq_bins)}, got {tuple(eeg.shape[-2:])}"
            )

        batch_size, sequence_length, channels, freq_bins = eeg.shape
        windows = eeg.reshape(batch_size * sequence_length, 1, channels, freq_bins)
        embeddings = self.encoder(windows)
        return embeddings.reshape(batch_size, sequence_length, self.embedding_dim)


class ChannelFrequencyEEGEncoder(nn.Module):
    """Lightweight EEG encoder with explicit frequency-axis and channel-axis attention."""

    def __init__(
        self,
        channels=21,
        freq_bins=25,
        embedding_dim=128,
        attention_heads=4,
        dropout=0.1,
    ):
        super().__init__()
        if embedding_dim % attention_heads != 0:
            raise ValueError("embedding_dim must be divisible by attention_heads")

        self.channels = channels
        self.freq_bins = freq_bins
        self.embedding_dim = embedding_dim
        self.value_projection = nn.Linear(1, embedding_dim)
        self.frequency_embedding = nn.Parameter(torch.zeros(1, 1, 1, freq_bins, embedding_dim))
        self.channel_embedding = nn.Parameter(torch.zeros(1, 1, channels, embedding_dim))

        frequency_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=attention_heads,
            dim_feedforward=embedding_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        channel_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=attention_heads,
            dim_feedforward=embedding_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.frequency_attention = nn.TransformerEncoder(frequency_layer, num_layers=1)
        self.channel_attention = nn.TransformerEncoder(channel_layer, num_layers=1)
        self.output_projection = nn.Sequential(
            nn.LayerNorm(embedding_dim),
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

        batch_size, sequence_length, channels, freq_bins = eeg.shape
        frequency_tokens = self.value_projection(eeg.unsqueeze(-1))
        frequency_tokens = frequency_tokens + self.frequency_embedding
        frequency_tokens = frequency_tokens.reshape(
            batch_size * sequence_length * channels,
            freq_bins,
            self.embedding_dim,
        )
        frequency_tokens = self.frequency_attention(frequency_tokens)
        channel_tokens = frequency_tokens.mean(dim=1)
        channel_tokens = channel_tokens.reshape(
            batch_size,
            sequence_length,
            channels,
            self.embedding_dim,
        )

        channel_tokens = channel_tokens + self.channel_embedding
        channel_tokens = channel_tokens.reshape(
            batch_size * sequence_length,
            channels,
            self.embedding_dim,
        )
        channel_tokens = self.channel_attention(channel_tokens)
        window_embeddings = channel_tokens.mean(dim=1)
        window_embeddings = window_embeddings.reshape(
            batch_size,
            sequence_length,
            self.embedding_dim,
        )
        return self.output_projection(window_embeddings)


class GraphEEGEncoder(nn.Module):
    """EEG encoder with learnable channel graph mixing and attentive readout."""

    def __init__(
        self,
        channels=21,
        freq_bins=25,
        embedding_dim=128,
        dropout=0.1,
    ):
        super().__init__()
        self.channels = channels
        self.freq_bins = freq_bins
        self.embedding_dim = embedding_dim
        self.frequency_projection = nn.Sequential(
            nn.LayerNorm(freq_bins),
            nn.Linear(freq_bins, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.channel_adjacency_logits = nn.Parameter(torch.eye(channels) * 4.0)
        self.graph_update = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.readout_scorer = nn.Linear(embedding_dim, 1)
        self.output_projection = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def normalized_adjacency(self):
        return torch.softmax(self.channel_adjacency_logits, dim=-1)

    def forward(self, eeg):
        if eeg.ndim != 4:
            raise ValueError("eeg must have shape [batch, time, channels, freq_bins]")
        if eeg.shape[-2:] != (self.channels, self.freq_bins):
            raise ValueError(
                "eeg shape mismatch: expected last dims "
                f"{(self.channels, self.freq_bins)}, got {tuple(eeg.shape[-2:])}"
            )

        channel_tokens = self.frequency_projection(eeg)
        adjacency = self.normalized_adjacency().to(
            device=channel_tokens.device,
            dtype=channel_tokens.dtype,
        )
        graph_tokens = torch.einsum("ij,btjd->btid", adjacency, channel_tokens)
        graph_tokens = channel_tokens + self.graph_update(graph_tokens)

        readout_scores = self.readout_scorer(graph_tokens).squeeze(-1)
        readout_weights = torch.softmax(readout_scores, dim=-1)
        window_embeddings = torch.sum(graph_tokens * readout_weights.unsqueeze(-1), dim=2)
        return self.output_projection(window_embeddings)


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


class TemporalDeltaGateBlock(nn.Module):
    def __init__(self, embedding_dim=128, dropout=0.1):
        super().__init__()
        self.delta_projection = nn.Sequential(
            nn.LayerNorm(embedding_dim * 3),
            nn.Linear(embedding_dim * 3, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_projection = nn.Linear(embedding_dim * 3, embedding_dim)
        self.depthwise_conv = nn.Conv1d(
            embedding_dim,
            embedding_dim,
            kernel_size=3,
            padding=1,
            groups=embedding_dim,
        )
        self.pointwise_conv = nn.Conv1d(embedding_dim, embedding_dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, embeddings):
        deltas = embeddings[:, 1:, :] - embeddings[:, :-1, :]
        deltas = torch.cat([torch.zeros_like(embeddings[:, :1, :]), deltas], dim=1)
        delta_features = torch.cat(
            [embeddings, torch.relu(deltas), torch.relu(-deltas)],
            dim=-1,
        )

        candidate = self.delta_projection(delta_features)
        gate = torch.sigmoid(self.gate_projection(delta_features))
        gated = embeddings + gate * candidate

        temporal = self.depthwise_conv(gated.transpose(1, 2))
        temporal = self.pointwise_conv(temporal).transpose(1, 2)
        return self.norm(gated + self.dropout(temporal))


class TemporalDeltaGateEncoder(nn.Module):
    """Temporal encoder that exposes first-order fatigue trajectory changes."""

    def __init__(self, embedding_dim=128, num_layers=1, dropout=0.1):
        super().__init__()
        if num_layers < 0:
            raise ValueError("num_layers must be greater than or equal to 0")
        self.embedding_dim = embedding_dim
        self.blocks = nn.ModuleList(
            [TemporalDeltaGateBlock(embedding_dim, dropout=dropout) for _ in range(num_layers)]
        )

    def forward(self, embeddings):
        if embeddings.ndim != 3:
            raise ValueError("temporal embeddings must have shape [batch, time, embedding_dim]")
        if embeddings.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"embedding shape mismatch: expected {self.embedding_dim}, got {embeddings.shape[-1]}"
            )
        output = embeddings
        for block in self.blocks:
            output = block(output)
        return output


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
        eeg_encoder="mlp",
        temporal_model="transformer",
        fusion_mode="weighted_sum",
        num_classes=3,
    ):
        super().__init__()
        if embedding_dim % attention_heads != 0:
            raise ValueError("embedding_dim must be divisible by attention_heads")
        if temporal_layers < 0:
            raise ValueError("temporal_layers must be greater than or equal to 0")
        if eeg_encoder not in EEG_ENCODER_CHOICES:
            raise ValueError(f"eeg_encoder must be one of: {EEG_ENCODER_CHOICES}")
        if temporal_model not in TEMPORAL_MODEL_CHOICES:
            raise ValueError(f"temporal_model must be one of: {TEMPORAL_MODEL_CHOICES}")
        if fusion_mode not in FUSION_MODE_CHOICES:
            raise ValueError(f"fusion_mode must be one of: {FUSION_MODE_CHOICES}")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")

        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.temporal_layers = temporal_layers
        self.eeg_encoder_name = eeg_encoder
        self.temporal_model_name = temporal_model
        self.fusion_mode_name = fusion_mode
        self.num_classes = int(num_classes)
        if eeg_encoder == "cnn":
            eeg_module = ConvolutionalEEGEncoder(
                eeg_channels,
                eeg_freq_bins,
                embedding_dim,
                dropout=dropout,
            )
        elif eeg_encoder == "channel_frequency":
            eeg_module = ChannelFrequencyEEGEncoder(
                eeg_channels,
                eeg_freq_bins,
                embedding_dim,
                attention_heads=attention_heads,
                dropout=dropout,
            )
        elif eeg_encoder == "graph":
            eeg_module = GraphEEGEncoder(
                eeg_channels,
                eeg_freq_bins,
                embedding_dim,
                dropout=dropout,
            )
        else:
            eeg_module = EEGFeatureEncoder(eeg_channels, eeg_freq_bins, embedding_dim)

        self.encoders = nn.ModuleDict(
            {
                "eeg": eeg_module,
                "eog": VectorFeatureEncoder(eog_features, embedding_dim),
            }
        )
        self.fusion_scorers = nn.ModuleDict(
            {
                "eeg": nn.Linear(embedding_dim, 1),
                "eog": nn.Linear(embedding_dim, 1),
            }
        )
        if fusion_mode == "concat":
            self.concat_fusion = nn.Linear(embedding_dim * len(self.encoders), embedding_dim)
        self.position_embedding = nn.Parameter(torch.zeros(1, sequence_length, embedding_dim))

        if temporal_layers > 0 and temporal_model == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=attention_heads,
                dim_feedforward=embedding_dim * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=temporal_layers)
        elif temporal_layers > 0 and temporal_model == "delta_gate":
            self.temporal_encoder = TemporalDeltaGateEncoder(
                embedding_dim=embedding_dim,
                num_layers=temporal_layers,
                dropout=dropout,
            )
        else:
            self.temporal_encoder = nn.Identity()

        self.classifier = nn.Linear(embedding_dim, self.num_classes)
        self.ordinal_head = nn.Linear(embedding_dim, self.num_classes - 1)
        self.perclos_head = nn.Sequential(nn.Linear(embedding_dim, 1), nn.Sigmoid())

    def forward(self, modalities, modality_mask=None):
        embeddings = {}
        for name, encoder in self.encoders.items():
            if name in modalities:
                embeddings[name] = encoder(modalities[name])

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
        if self.fusion_mode_name == "concat":
            return self._concat_embeddings(embeddings, modality_mask)
        return self._weighted_sum_embeddings(embeddings, modality_mask)

    def _weighted_sum_embeddings(self, embeddings, modality_mask):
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

    def _concat_embeddings(self, embeddings, modality_mask):
        reference = next(iter(embeddings.values()))
        slots = []
        fusion_weights = {}
        for name in self.encoders:
            if name not in embeddings:
                slots.append(torch.zeros_like(reference))
                continue
            mask = self._mask_for(name, embeddings[name][..., 0], modality_mask)
            fusion_weights[name] = mask
            slots.append(embeddings[name] * mask.unsqueeze(-1))
        return self.concat_fusion(torch.cat(slots, dim=-1)), fusion_weights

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
