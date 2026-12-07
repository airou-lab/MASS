import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectrumDDRQN(nn.Module):
    def __init__(
        self,
        observationSize,
        spectrum_dim=26,
        num_snapshots=20,
        num_heads=3,
        action_dim=5,
        lstm_hidden=64,
        q_state_count=1,
        fullObservation=False
    ):
        super().__init__()
        self.action_dim = action_dim
        self.fullObservation = fullObservation

        # Spectrum embedding + optional observation center + time position
        extra_features = 1 if fullObservation else 2

        self.input_snapshot_dim = spectrum_dim + extra_features
        self.snapshot_dim = self.input_snapshot_dim

        # Make snapshot_dim divisible by num_heads
        if self.snapshot_dim % num_heads != 0:
            self.snapshot_dim = ((self.snapshot_dim + num_heads - 1) // num_heads) * num_heads
            
        self.encoded_dim = 2 * self.snapshot_dim

        # Intra-pulse encoder
        self.embedding = nn.Linear(observationSize, spectrum_dim)

        self.snapshot_projection = nn.Linear(
            self.input_snapshot_dim,
            self.snapshot_dim
        )

        # ✅ Learnable positional encoding for 20 snapshots
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_snapshots, self.snapshot_dim))
        
        # Intra-decision temporal attention (over 20 snapshots)
        self.snapshot_attn = nn.MultiheadAttention(
            embed_dim=self.snapshot_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.attn_norm = nn.LayerNorm(self.snapshot_dim)
        self.snapshot_score = nn.Sequential(
            nn.Linear(self.snapshot_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # Temporal memory across decisions
        self.lstm = nn.LSTM(
            input_size=self.encoded_dim + self.action_dim + 1, # Action and CPI Index added here
            hidden_size=lstm_hidden,
            batch_first=True
        )

        # Q-value head
        self.head = nn.Linear(
            lstm_hidden,
            q_state_count
        )
        # self.head = nn.Sequential(
        #     nn.Linear(lstm_hidden, 512),
        #     nn.ReLU(),
        #     nn.Linear(512, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, q_state_count)
        # )

        self._init_weights()

    def _init_weights(self):

        # Embedding
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.zeros_(self.embedding.bias)

        nn.init.xavier_uniform_(self.snapshot_projection.weight)
        nn.init.zeros_(self.snapshot_projection.bias)

        # Positional embedding
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

        # Attention
        for name, p in self.snapshot_attn.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

        # LSTM
        for name, p in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

                if "bias_hh" in name:
                    n = p.shape[0]
                    with torch.no_grad():
                        p[n//4:n//2] = 1.0

        nn.init.orthogonal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, pulse_seq_batch, prevAction, observationCenters=None, cpiIndices=None, hidden=None):
        """
        pulse_seq_batch: (B, T, samples_per_pulse, 1024)
        """

        B, T, S, F = pulse_seq_batch.shape

        # Flatten B*T to encode pulses
        pulse_seq_batch = pulse_seq_batch.view(B * T, S, F)
        
        if not self.fullObservation:
            observationCenters = observationCenters.view(B*T,S,1)

        encoded = self.encode_pulse(
            pulse_seq_batch,
            observationCenters
        )
        encoded = encoded.view(B, T, -1)               # (B, T, spectrum_dim)

        # ---- Then LSTM ----
        lstmInput = torch.cat([encoded, prevAction, cpiIndices], dim=-1)
        lstm_out, next_hidden = self.lstm(lstmInput, hidden)
        
        # Predict Q-values
        return self.head(lstm_out), next_hidden
    
    def encode_pulse(self, pulse_seq, observationCenters=None):
    
        # Embed each snapshot
        x = F.relu(self.embedding(pulse_seq))  # (B*T, 20, spectrum_dim)
        time_pos = torch.linspace(
            0.0, 1.0, x.size(1),
            device=x.device,
            dtype=x.dtype
        ).view(1, x.size(1), 1).expand(x.size(0), -1, -1)
        
        if not self.fullObservation:
            x = torch.cat([x, observationCenters, time_pos], dim=-1)
        else:
            x = torch.cat([x, time_pos], dim=-1)
        
        # Project raw snapshot features to attention dimension
        x = self.snapshot_projection(x)

        # Add positional encoding
        x = x + self.pos_embedding[:, :x.size(1), :]

        attn_out, _ = self.snapshot_attn(x, x, x)#, attn_mask = mask)

        x = self.attn_norm(x + attn_out)

        # Attention pooling over all snapshots
        scores = self.snapshot_score(x).squeeze(-1)      # (B, S)
        weights = torch.softmax(scores, dim=1)           # (B, S)

        attended = torch.sum(x * weights.unsqueeze(-1), dim=1)  # (B, snapshot_dim)

        # Sparse-event path: preserve strongest snapshot
        sparse = x.max(dim=1).values

        # Concatenate both summaries
        encoded = torch.cat([attended, sparse], dim=-1)

        return encoded