import torch
import torch.nn as nn
import numpy as np
import copy
from Agents.CognitiveAgent import CognitiveAgent
from Agents.Util.NormalWithRNG import NormalWithRNG

class RecurrentSpectrumPPO(nn.Module):
    def __init__(
        self,
        hyperparameters,
        fftSize=1024,
        seed=None,
        device="cpu",
        horizon=1024,
        bptt_chunk=20,
        observationSize=1024,
        spectrum_dim=26,
        lstm_hidden=64,
        action_dim=6,
        num_heads=3,
        num_snapshots=20,
        fullObservation=False,
        num_epochs=10,
        batch_size=16
    ):
        super().__init__()
        self.hyperparameters = hyperparameters
        self.fftSize = fftSize
        self.seed = seed
        self.device = device
        self.horizon = horizon
        self.bptt_chunk = bptt_chunk
        self.torchRng = torch.Generator(device=device)
        if self.seed is not None:
            self.torchRng.manual_seed(self.seed)
        self.fullObservation = fullObservation
        self.num_epochs = num_epochs
        self.batch_size = batch_size

        self.action_dim = action_dim
        self._build_inner_policy(
            observationSize=observationSize,
            spectrum_dim=spectrum_dim,
            lstm_hidden=lstm_hidden,
            num_heads=num_heads,
            num_snapshots=num_snapshots,
            fullObservation=fullObservation
        )

        self.to(self.device)

        self.optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hyperparameters["lr"],
            betas=(0.9, 0.999),
            eps=1e-8
        )

        self.action_count = 0
        self.log_every = 5000
        self.next_log_action = 5000
        self.hidden = None
        self.eval_mode = False
        self.episode_active = False
        self.states = []
        self.raw_actions = []
        self.values = []
        self.prevActions = []
        self.observationCenters = []
        self.cpiIndices = []
        self.rewards = []
        self.dones = []
        self.txDecisionFlags = []
        self.tx_log_probs = []
        self.obs_log_probs = []
        self.hiddens = []
        
        self._diag = {
            "tx_mu": [],
            "tx_std": [],
            "tx_action": [],
            "obs_mu": [],
            "obs_std": [],
            "obs_action": [],
            "value": [],
            "tx_log_prob": [],
            "obs_log_prob": [],
        }
        self._update_diag = {
            "advantage": [],
            "returns": [],
            "values": [],
            "value_pred": [],

            "tx_mu": [],
            "tx_std": [],
            "tx_entropy": [],
            "tx_kl": [],
            "tx_clip_frac": [],
            "tx_ratio": [],

            "obs_mu": [],
            "obs_std": [],
            "obs_entropy": [],
            "obs_kl": [],
            "obs_clip_frac": [],
            "obs_ratio": [],

            "tx_policy_loss": [],
            "obs_policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "total_loss": [],

            "grad_norm": [],
        }

    def _build_inner_policy(self, observationSize=300, spectrum_dim=26, lstm_hidden=64, 
                            num_heads=3, num_snapshots=20, fullObservation=False):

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

        # Actor head
        self.tx_mu = nn.Linear(lstm_hidden, 2)
        self.tx_log_std = nn.Linear(lstm_hidden, 2)

        if not self.fullObservation:
            self.obs_mu = nn.Linear(lstm_hidden, self.action_dim-2)
            self.obs_log_std = nn.Linear(lstm_hidden, self.action_dim-2)

        # Critic head
        self.value = nn.Linear(lstm_hidden, 1)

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

        # Actor
        nn.init.orthogonal_(self.tx_mu.weight, gain=0.01)
        nn.init.zeros_(self.tx_mu.bias)
        bias = torch.zeros(2)
        self.tx_mu.bias.data = bias

        nn.init.orthogonal_(self.tx_log_std.weight, gain=0.01)
        nn.init.constant_(self.tx_log_std.bias, -1.0)

        if not self.fullObservation:
            nn.init.orthogonal_(self.obs_mu.weight, gain=0.01)
            nn.init.zeros_(self.obs_mu.bias)
            bias = torch.zeros(self.action_dim-2)
            self.obs_mu.bias.data = bias
            nn.init.orthogonal_(self.obs_log_std.weight, gain=0.01)
            nn.init.constant_(self.obs_log_std.bias, -1.0)

        # Critic
        nn.init.orthogonal_(self.value.weight, gain=1.0)
        nn.init.zeros_(self.value.bias)

    def encode_pulse(self, pulse_seq, observationCenters=None):

        # Embed each snapshot
        x = nn.functional.relu(self.embedding(pulse_seq))  # (B*T, 20, spectrum_dim)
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
        lstm_out, hidden = self.lstm(lstmInput, hidden)

        tx_mu = self.tx_mu(lstm_out)
        tx_log_std = self.tx_log_std(lstm_out)

        value = self.value(lstm_out)
        
        if not self.fullObservation:
            obs_mu = self.obs_mu(lstm_out)
            obs_log_std = self.obs_log_std(lstm_out)

            return tx_mu, tx_log_std, obs_mu, obs_log_std, value, hidden
    
        return tx_mu, tx_log_std, value, hidden
    
    def selectAction(self, lastPulseStates, currentAction, currentObservationCenters=None, observationCenterPerSnapshot=None, cpiIndex=None, eval_mode=False, obs_only=False):
        eval_mode = (self.eval_mode or eval_mode)
        state_seq_np = np.stack(lastPulseStates)
        num_snapshots = len(state_seq_np)

        state_tensor = torch.as_tensor(
            state_seq_np,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0).unsqueeze(0)

        # Observation centers
        if not self.fullObservation:
            observationCentersTensor = torch.tensor(
                observationCenterPerSnapshot,
                dtype=torch.float32,
                device=self.device
            ).view(1, 1, num_snapshots, 1)
        else:
            observationCentersTensor = None

        # Previous action
        if currentAction is not None:
            prev_action = [
                currentAction[0] / self.fftSize,
                currentAction[1] / self.fftSize,
            ]
            if not self.fullObservation:
                prev_action.extend(
                    obs_center
                    for obs_center in currentObservationCenters
                )
        else:
            prev_action = [0.0] * self.action_dim

        prev_action_tensor = torch.tensor(
            prev_action,
            dtype=torch.float32,
            device=self.device
        ).view(1, 1, -1)

        # CPI index
        i_pulse_tensor = torch.tensor(
            1.0 if cpiIndex == 0 else 0.0,
            dtype=torch.float32,
            device=self.device
        ).view(1, 1, 1)

        # Rollout storage
        if not eval_mode:
            self.txDecisionFlags.append(not obs_only)

            if not self.fullObservation:
                self.observationCenters.append(observationCentersTensor)

            self.prevActions.append(prev_action_tensor)

            self.cpiIndices.append(i_pulse_tensor)

            self.hiddens.append(
                None if self.hidden is None else (
                    self.hidden[0].detach(),
                    self.hidden[1].detach()
                )
            )

        # Policy forward pass
        with torch.no_grad():
            policy_output = self.forward(
                state_tensor,
                prev_action_tensor,
                observationCentersTensor,
                i_pulse_tensor,
                self.hidden
            )
            if self.fullObservation:
                (tx_mu,
                 tx_log_std,
                 value,
                 new_hidden
                ) = policy_output
            else:
                (tx_mu,
                 tx_log_std,
                 obs_mu,
                 obs_log_std,
                 value,
                 new_hidden
                ) = policy_output

            self.hidden = (
                new_hidden[0].detach(),
                new_hidden[1].detach()
            )

            # Last temporal output
            tx_mu = tx_mu[:, -1]
            tx_log_std = torch.clamp(tx_log_std[:, -1], -3, 0)
            value = value[:, -1]

            # Observation action
            if not self.fullObservation:
                obs_mu = obs_mu[:, -1]
                obs_log_std = torch.clamp(obs_log_std[:, -1], -3, 0)
                obs_std = obs_log_std.exp()

                if eval_mode:
                    obs_raw_action = obs_mu
                else:
                    obs_dist = NormalWithRNG(obs_mu, obs_std)
                    obs_raw_action = obs_dist.sample(rng=self.torchRng)
                obs_action = torch.tanh(obs_raw_action)
                offsets = obs_action[0]

                newObservationCenters = [o.item() for o in offsets]
            else:
                obs_raw_action = None
                obs_action = None
                newObservationCenters = None

            # TX action
            if eval_mode:
                if not obs_only:
                    tx_raw_action = tx_mu
                else:
                    tx_raw_action = None
            else:
                if not obs_only:
                    tx_std = tx_log_std.exp()
                    tx_dist = NormalWithRNG(tx_mu, tx_std)
                    tx_raw_action = tx_dist.sample(rng=self.torchRng)
                else:
                    tx_raw_action = None

            # Diagnostics
            self._record_policy_diagnostics(
                tx_mu=tx_mu,
                tx_log_std=tx_log_std,
                tx_action=(
                    torch.tanh(tx_raw_action)
                    if tx_raw_action is not None
                    else None
                ),
                obs_mu=(obs_mu if not self.fullObservation else None),
                obs_log_std=(obs_log_std if not self.fullObservation else None),
                obs_action=obs_action,
                value=value,
            )
            # Convert TX action
            if not obs_only:
                tx_action = torch.tanh(tx_raw_action)
                center = tx_action[0, 0].item()
                bandwidth = (tx_action[0, 1].item() + 1) / 2

            # PPO rollout storage
            if not eval_mode:
                # Observation log probability
                if not self.fullObservation:
                    obs_log_prob = obs_dist.log_prob(obs_raw_action).sum(dim=-1)

                    obs_log_prob -= torch.log(
                        1.0 - obs_action.pow(2) + 1e-6
                    ).sum(dim=-1)

                    self.obs_log_probs.append(obs_log_prob.detach())
                else:
                    # No observation policy exists.
                    # Keep rollout alignment.
                    self.obs_log_probs.append(torch.zeros(1, dtype=torch.float32, device=self.device))

                # TX log probability
                if not obs_only:
                    tx_log_prob = tx_dist.log_prob(tx_raw_action).sum(dim=-1)
                    tx_action = torch.tanh(tx_raw_action)
                    tx_log_prob -= torch.log(1.0 - tx_action.pow(2) + 1e-6).sum(dim=-1)
                    self.tx_log_probs.append(tx_log_prob.detach())
                else:
                    # Maintain alignment with pulses.
                    self.tx_log_probs.append(torch.zeros(1, dtype=torch.float32, device=self.device))

                # Common rollout data
                self.states.append(state_tensor.squeeze(0))

                # Store action
                if not obs_only:
                    stored_action = tx_raw_action
                else:
                    # Dummy TX action so rollout shape stays fixed.
                    stored_action = torch.zeros((1, 2), dtype=torch.float32, device=self.device)

                # Local-observation mode additionally stores
                # the observation action.
                if not self.fullObservation:
                    stored_action = torch.cat([stored_action, obs_raw_action], dim=-1)

                self.raw_actions.append(stored_action.detach())
                self.values.append(value.detach())

            self.action_count += 1
            if self.action_count % self.log_every == 0:
                self._flush_policy_diagnostics()
            
            tx_action = None if obs_only else (center, bandwidth)
            newObservationCenters = None if self.fullObservation else newObservationCenters
            return tx_action, newObservationCenters

    def update(self, lastPulseStates, currentObservationCenters, observationCentersPerIteration, currentAction, fftSize, cpiIndex):
    
        if len(self.rewards) < self.horizon:
            return False

        device = self.device
        H = len(self.rewards)

        # Stack rollout
        states = torch.cat(self.states, dim=0).to(device)
        actions = torch.cat(self.raw_actions, dim=0).to(device)
        values = torch.cat(self.values, dim=0).squeeze(-1).to(device)
        prevActions = torch.cat(self.prevActions, dim=0).squeeze(1).to(device)

        # Observation centers only exist in local mode.
        if not self.fullObservation:
            observationCenters = torch.cat(
                self.observationCenters,
                dim=0
            ).to(device)
        else:
            observationCenters = None

        cpiIndices = torch.cat(
            self.cpiIndices,
            dim=0
        ).squeeze(1).to(device)
        rewards = torch.tensor(
            self.rewards,
            dtype=torch.float32,
            device=device
        )
        dones = torch.tensor(
            self.dones,
            dtype=torch.float32,
            device=device
        )

        # TX decision mask
        txDecisionFlags = torch.tensor(
            self.txDecisionFlags,
            dtype=torch.bool,
            device=device
        )

        # Old log probabilities
        old_tx_log_probs = torch.cat(
            self.tx_log_probs,
            dim=0
        ).to(device)
        old_obs_log_probs = torch.cat(
            self.obs_log_probs,
            dim=0
        ).to(device)

        # Bootstrap value
        with torch.no_grad():
            new_state_np = np.stack(lastPulseStates)

            next_state = torch.as_tensor(
                new_state_np,
                dtype=torch.float32,
                device=device
            ).unsqueeze(0).unsqueeze(0)

            if not self.fullObservation:
                observationCentersTensor = torch.tensor(
                    observationCentersPerIteration,
                    dtype=torch.float32,
                    device=self.device
                ).view(1, 1, len(new_state_np), 1)
            else:
                observationCentersTensor = None
    
            # Previous action
            if currentAction is not None:
                prev_action = [
                    currentAction[0] / fftSize,
                    currentAction[1] / fftSize,
                ]
                if not self.fullObservation:
                    prev_action.extend(obs_center for obs_center in currentObservationCenters)
            else:
                prev_action = [0.0] * self.action_dim
    
            prev_action_tensor = torch.tensor(
                prev_action,
                dtype=torch.float32,
                device=self.device
            ).view(1, 1, -1)
    
            # CPI index
            i_pulse_tensor = torch.tensor(
                1.0 if cpiIndex == 0 else 0.0,
                dtype=torch.float32,
                device=self.device
            ).view(1, 1, 1)

            policy_output = self.forward(
                next_state,
                prev_action_tensor,
                observationCentersTensor,
                i_pulse_tensor,
                self.hidden
            )

            if self.fullObservation:
                (_, _, next_value, _) = policy_output
            else:
                (_, _, _, _, next_value, _ ) = policy_output

            next_value = (next_value[:, -1].squeeze(-1))

        # GAE
        advantages = torch.zeros_like(values)
        gae = torch.zeros(1, device=device)
        for t in reversed(range(H)):
            delta = (
                rewards[t]
                + self.hyperparameters["gamma"]
                * next_value
                * (1.0 - dones[t])
                - values[t]
            )
            gae = (
                delta
                + self.hyperparameters["gamma"]
                * self.hyperparameters["lam"]
                * (1.0 - dones[t])
                * gae
            )
            advantages[t] = gae
            next_value = values[t]

        returns = advantages + values

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Update diagnostics: GAE / returns
        self._record_update_diag("advantage", advantages)
        self._record_update_diag("returns", returns)
        self._record_update_diag("values", values)

        # Split actions
        tx_actions = actions[:, :2]

        if not self.fullObservation:
            obs_actions = actions[:, 2:]

        # Convert rollout into BPTT sequences
        seq_len = self.bptt_chunk
        num_seq = H // seq_len

        if num_seq == 0:
            return False

        usable = num_seq * seq_len

        initial_hidden = self._chunk_initial_hidden(
            usable=usable,
            seq_len=seq_len,
            device=device
        )

        # Truncate
        states = states[:usable]
        actions = actions[:usable]

        tx_actions = tx_actions[:usable]

        if not self.fullObservation:
            obs_actions = obs_actions[:usable]

        old_tx_log_probs = old_tx_log_probs[:usable]
        old_obs_log_probs = old_obs_log_probs[:usable]

        values = values[:usable]
        advantages = advantages[:usable]
        returns = returns[:usable]

        prevActions = prevActions[:usable]

        if not self.fullObservation:
            observationCenters = observationCenters[:usable]

        cpiIndices = cpiIndices[:usable]

        txDecisionFlags = txDecisionFlags[:usable]

        # Reshape
        states = states.view(num_seq, seq_len, *states.shape[1:])
        actions = actions.view(num_seq, seq_len, -1)
        tx_actions = tx_actions.view(num_seq, seq_len, 2)

        if not self.fullObservation:
            obs_actions = obs_actions.view(
                num_seq,
                seq_len,
                self.action_dim-2
            )

        old_tx_log_probs = old_tx_log_probs.view(num_seq, seq_len)
        old_obs_log_probs = old_obs_log_probs.view(num_seq, seq_len)
        values = values.view(num_seq, seq_len)
        advantages = advantages.view(num_seq, seq_len)
        returns = returns.view(num_seq, seq_len)
        prevActions = prevActions.view(num_seq, seq_len, -1)

        if not self.fullObservation:
            observationCenters = observationCenters.view(
                num_seq,
                seq_len,
                observationCenters.shape[2],
                observationCenters.shape[3]
            )

        cpiIndices = cpiIndices.view(num_seq, seq_len, -1)
        txDecisionFlags = txDecisionFlags.view(num_seq, seq_len)

        # PPO optimization
        entropy_total = 0.0
        entropy_count = 0

        for _ in range(self.num_epochs):
            perm = torch.randperm(
                num_seq,
                generator=self.torchRng,
                device=device
            )

            for start in range(0, num_seq, self.batch_size):
                idx = perm[start:start + self.batch_size]
                state_batch = states[idx]
                tx_action_batch = tx_actions[idx]

                if not self.fullObservation:
                    obs_action_batch = obs_actions[idx]

                old_tx_log_batch = (old_tx_log_probs[idx])

                old_obs_log_batch = (old_obs_log_probs[idx])

                adv_batch = advantages[idx]
                return_batch = returns[idx]
                prev_batch = prevActions[idx]

                if not self.fullObservation:
                    observationCenters_batch = (observationCenters[idx])
                else:
                    observationCenters_batch = None

                cpiIndices_batch = cpiIndices[idx]
                tx_mask = txDecisionFlags[idx]

                # Initial hidden state for each sequence
                hidden_batch = (
                    initial_hidden[0][:, idx, :].contiguous(),
                    initial_hidden[1][:, idx, :].contiguous()
                )

                # Policy forward
                policy_output = self.forward(
                    state_batch,
                    prev_batch,
                    observationCenters_batch,
                    cpiIndices_batch,
                    hidden_batch
                )

                if self.fullObservation:
                    (tx_mu, tx_log_std, value_pred, _) = policy_output
                else:
                    (tx_mu, tx_log_std, obs_mu, obs_log_std, value_pred, _) = policy_output

                # TX distribution
                tx_log_std = torch.clamp(tx_log_std, -3, 0)

                tx_std = tx_log_std.exp()

                # TX policy diagnostics
                self._record_update_diag("tx_mu", tx_mu)
                self._record_update_diag("tx_std", tx_std)

                tx_dist = NormalWithRNG(tx_mu, tx_std)

                # TX PPO loss
                new_tx_log_prob = (
                    tx_dist.log_prob(
                        tx_action_batch
                    ).sum(dim=-1)
                )

                tx_tanh_action = torch.tanh(tx_action_batch)

                new_tx_log_prob -= torch.log(
                    1.0
                    - tx_tanh_action.pow(2)
                    + 1e-6
                ).sum(dim=-1)

                tx_ratio = torch.exp(
                    new_tx_log_prob
                    - old_tx_log_batch
                )

                # PPO diagnostics
                tx_approx_kl = (
                    old_tx_log_batch
                    - new_tx_log_prob
                )

                tx_clip_fraction = (
                    ((tx_ratio - 1.0).abs() > self.hyperparameters["clip_eps"]).float()
                )

                self._record_update_diag(
                    "tx_kl",
                    tx_approx_kl[tx_mask]
                    if tx_mask.any()
                    else tx_approx_kl
                )

                self._record_update_diag(
                    "tx_clip_frac",
                    tx_clip_fraction[tx_mask]
                    if tx_mask.any()
                    else tx_clip_fraction
                )

                self._record_update_diag(
                    "tx_ratio",
                    tx_ratio[tx_mask]
                    if tx_mask.any()
                    else tx_ratio
                )

                tx_surr1 = (tx_ratio * adv_batch)

                tx_surr2 = (
                    torch.clamp(
                        tx_ratio,
                        1.0 - self.hyperparameters["clip_eps"],
                        1.0 + self.hyperparameters["clip_eps"]
                    )
                    * adv_batch
                )

                tx_policy_loss_per_step = (-torch.min(tx_surr1, tx_surr2))

                if tx_mask.any():
                    tx_policy_loss = (tx_policy_loss_per_step[tx_mask].mean())
                else:
                    tx_policy_loss = (tx_policy_loss_per_step.sum() * 0.0)

                # Observation PPO loss
                if not self.fullObservation:
                    obs_log_std = torch.clamp(obs_log_std, -3, 0)

                    obs_std = obs_log_std.exp()

                    # Observation policy diagnostics
                    self._record_update_diag("obs_mu", obs_mu)
                    self._record_update_diag("obs_std", obs_std)

                    obs_dist = NormalWithRNG(obs_mu, obs_std)
                    new_obs_log_prob = (obs_dist.log_prob(obs_action_batch).sum(dim=-1))
                    obs_tanh_action = torch.tanh(obs_action_batch)
                    new_obs_log_prob -= torch.log(
                        1.0 - obs_tanh_action.pow(2) + 1e-6
                    ).sum(dim=-1)

                    obs_ratio = torch.exp(new_obs_log_prob - old_obs_log_batch)
                    obs_approx_kl = (old_obs_log_batch - new_obs_log_prob)
                    obs_clip_fraction = (((obs_ratio - 1.0).abs() > self.hyperparameters["clip_eps"]).float())

                    self._record_update_diag("obs_kl", obs_approx_kl)
                    self._record_update_diag("obs_clip_frac", obs_clip_fraction)
                    self._record_update_diag("obs_ratio", obs_ratio)
                    obs_surr1 = (obs_ratio * adv_batch)

                    obs_surr2 = (
                        torch.clamp(
                            obs_ratio,
                            1.0 - self.hyperparameters["clip_eps"],
                            1.0 + self.hyperparameters["clip_eps"]
                        ) * adv_batch
                    )

                    obs_policy_loss = (
                        -torch.min(
                            obs_surr1,
                            obs_surr2
                        ).mean()
                    )

                    obs_entropy = (
                        obs_dist
                        .entropy()
                        .sum(dim=-1)
                        .mean()
                    )
                else:
                    # No observation policy exists in
                    # full-observation mode.
                    obs_policy_loss = (tx_policy_loss * 0.0)
                    obs_entropy = (tx_policy_loss * 0.0)

                # Critic
                value_loss = (0.5 * nn.functional.mse_loss(value_pred.squeeze(-1), return_batch))
                self._record_update_diag("value_pred", value_pred.squeeze(-1))
                self._record_update_diag("value_loss", value_loss)

                # Entropy regularization
                tx_entropy_per_step = tx_dist.entropy().sum(dim=-1)

                if tx_mask.any():
                    tx_entropy = tx_entropy_per_step[tx_mask].mean()
                else:
                    tx_entropy = tx_entropy_per_step.sum() * 0.0

                # Observation entropy: observation policy acts at every stored step.
                if not self.fullObservation:
                    obs_entropy_per_step = obs_dist.entropy().sum(dim=-1)
                    obs_entropy = obs_entropy_per_step.mean()
                else:
                    obs_entropy_per_step = None
                    obs_entropy = tx_entropy * 0.0

                # Combined entropy is for diagnostics only.
                total_entropy = tx_entropy + obs_entropy

                self._record_update_diag(
                    "tx_entropy",
                    tx_entropy_per_step[tx_mask]
                    if tx_mask.any()
                    else tx_entropy_per_step
                )

                if not self.fullObservation:
                    self._record_update_diag(
                        "obs_entropy",
                        obs_entropy_per_step
                    )

                self._record_update_diag("entropy", total_entropy)

                entropy_total += total_entropy.item()
                entropy_count += 1

                # Total PPO loss
                loss = (
                    tx_policy_loss
                    + obs_policy_loss
                    + value_loss
                    - self.hyperparameters["entropy_coef_tx"] * tx_entropy
                    - self.hyperparameters.get('entropy_coef_obs', 0.0) * obs_entropy
                )

                # Backpropagation
                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), 0.5)
                self._record_update_diag("grad_norm", grad_norm)

                self.optimizer.step()

                # Loss diagnostics
                self._record_update_diag("tx_policy_loss", tx_policy_loss)
                self._record_update_diag("obs_policy_loss", obs_policy_loss)
                self._record_update_diag("total_loss", loss)

        # Clear rollout
        self.states.clear()
        self.raw_actions.clear()
        self.tx_log_probs.clear()
        self.obs_log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()
        self.hiddens.clear()
        self.prevActions.clear()
        self.observationCenters.clear()
        self.cpiIndices.clear()
        self.txDecisionFlags.clear()

        # Periodic diagnostics
        if self.action_count % (self.horizon*5) == 0:
            self._flush_update_diagnostics()
        
        return True

    
    def _chunk_initial_hidden(self, usable, seq_len, device):
        num_seq = usable // seq_len

        hidden_size = self.lstm.hidden_size
        num_layers = self.lstm.num_layers

        h0 = []
        c0 = []

        for sequence_index in range(num_seq):
            rollout_index = sequence_index * seq_len
            stored_hidden = self.hiddens[rollout_index]

            if stored_hidden is None:
                h = torch.zeros(num_layers, 1, hidden_size, device=device)
                c = torch.zeros(num_layers, 1, hidden_size, device=device)
            else:
                h, c = stored_hidden
                h = h.detach().to(device)
                c = c.detach().to(device)

            h0.append(h)
            c0.append(c)

        return (
            torch.cat(h0, dim=1),
            torch.cat(c0, dim=1)
        )
    
    def record_reward(self, reward, done=False):
        self.rewards.append(float(reward))
        self.dones.append(float(done))

    def reset_recurrent_state(self):
        self.hidden = None

    def clear_rollout(self):
        self.states.clear()
        self.raw_actions.clear()
        self.values.clear()
        self.prevActions.clear()
        self.observationCenters.clear()
        self.cpiIndices.clear()
        self.rewards.clear()
        self.dones.clear()
        self.txDecisionFlags.clear()
        self.tx_log_probs.clear()
        self.obs_log_probs.clear()
        self.hiddens.clear()

    def reset(self):
        self.reset_recurrent_state()
        self.clear_rollout()

    def setEvalMode(self):
        self.eval_mode = True
        self.eval()
        self.reset()

    def setTrainMode(self):
        self.eval_mode = False
        self.train()
        self.reset()

    def beginEpisode(self):
        if self.episode_active:
            raise RuntimeError("Cannot begin a new Meta-PPO episode before ending the previous one.")
        self.reset_recurrent_state()
        self.clear_rollout()
        self.episode_active = True

    def endEpisode(self):
        if not self.episode_active:
            return
        self.clear_rollout()
        self.reset_recurrent_state()
        self.episode_active = False

    def set_hyperparameters(self, hyperparameters):
        """
        Update PPO hyperparameters without resetting:
        - Policy weights
        - Adam momentum
        - Adam variance estimates
        - Recurrent state
        - Rollout state
        """

        self.hyperparameters.update(copy.deepcopy(hyperparameters))

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.hyperparameters["lr"]

    def _record_policy_diagnostics(
            self,
            tx_mu=None,
            tx_log_std=None,
            tx_action=None,
            obs_mu=None,
            obs_log_std=None,
            obs_action=None,
            value=None,
            tx_log_prob=None,
            obs_log_prob=None,
        ):
            """
            Accumulate lightweight policy diagnostics.
    
            Everything is detached and moved to CPU so diagnostics do not
            retain computation graphs or consume GPU memory.
            """
    
            def record(name, x):
                if x is None:
                    return
    
                if torch.is_tensor(x):
                    x = x.detach().float().cpu()
                    self._diag[name].append(x.reshape(-1))
    
            record("tx_mu", tx_mu)
            record("tx_std", tx_log_std.exp() if tx_log_std is not None else None)
            record("tx_action", tx_action)
    
            record("obs_mu", obs_mu)
            record("obs_std", obs_log_std.exp() if obs_log_std is not None else None)
            record("obs_action", obs_action)
    
            record("value", value)
            record("tx_log_prob", tx_log_prob)
            record("obs_log_prob", obs_log_prob)
    
    def _flush_policy_diagnostics(self):
        """
        Print accumulated policy statistics and reset the diagnostic buffer.
        """

        def stats(name):
            values = self._diag[name]

            if not values:
                return None

            x = torch.cat(values)

            return {
                "mean": x.mean().item(),
                "std": x.std(unbiased=False).item(),
                "min": x.min().item(),
                "max": x.max().item(),
            }

        print("\n" + "=" * 80)
        print(f"Meta-PPO diagnostics @ {self.action_count:,} actions")
        print("=" * 80)

        # TX policy
        tx_mu = stats("tx_mu")
        tx_std = stats("tx_std")
        tx_action = stats("tx_action")

        if tx_mu:
            print(
                "TX mu       "
                f"mean={tx_mu['mean']:+.4f} "
                f"std={tx_mu['std']:.4f} "
                f"range=[{tx_mu['min']:+.4f}, {tx_mu['max']:+.4f}]"
            )

        if tx_std:
            print(
                "TX std      "
                f"mean={tx_std['mean']:.4f} "
                f"std={tx_std['std']:.4f} "
                f"range=[{tx_std['min']:.4f}, {tx_std['max']:.4f}]"
            )

        if tx_action:
            saturation = None

            values = torch.cat(self._diag["tx_action"])
            saturation = (
                (values.abs() > 0.95).float().mean().item()
            )

            print(
                "TX action   "
                f"mean={tx_action['mean']:+.4f} "
                f"std={tx_action['std']:.4f} "
                f"range=[{tx_action['min']:+.4f}, {tx_action['max']:+.4f}] "
                f"sat>0.95={100*saturation:.2f}%"
            )

        # Observation policy
        if not self.fullObservation:
            obs_mu = stats("obs_mu")
            obs_std = stats("obs_std")
            obs_action = stats("obs_action")

            if obs_mu:
                print(
                    "OBS mu      "
                    f"mean={obs_mu['mean']:+.4f} "
                    f"std={obs_mu['std']:.4f} "
                    f"range=[{obs_mu['min']:+.4f}, {obs_mu['max']:+.4f}]"
                )

            if obs_std:
                print(
                    "OBS std     "
                    f"mean={obs_std['mean']:.4f} "
                    f"std={obs_std['std']:.4f} "
                    f"range=[{obs_std['min']:.4f}, {obs_std['max']:.4f}]"
                )

            if obs_action:
                values = torch.cat(self._diag["obs_action"])
                saturation = (
                    (values.abs() > 0.95).float().mean().item()
                )
                print(
                    "OBS action  "
                    f"mean={obs_action['mean']:+.4f} "
                    f"std={obs_action['std']:.4f} "
                    f"range=[{obs_action['min']:+.4f}, {obs_action['max']:+.4f}] "
                    f"sat>0.95={100*saturation:.2f}%"
                )

        # Critic
        value = stats("value")
        if value:
            print(
                "Value       "
                f"mean={value['mean']:+.4f} "
                f"std={value['std']:.4f} "
                f"range=[{value['min']:+.4f}, {value['max']:+.4f}]"
            )

        # Log probabilities
        tx_lp = stats("tx_log_prob")
        if tx_lp:
            print(
                "TX log_prob "
                f"mean={tx_lp['mean']:+.4f} "
                f"std={tx_lp['std']:.4f}"
            )

        obs_lp = stats("obs_log_prob")

        if obs_lp:
            print(
                "OBS log_prob"
                f" mean={obs_lp['mean']:+.4f} "
                f"std={obs_lp['std']:.4f}"
            )

        # Optimizer state
        lr = self.optimizer.param_groups[0]["lr"]

        print(
            f"LR={lr:.3e} | "
            f"TX entropy coef={self.hyperparameters['entropy_coef_tx']:.6f} | "
            f"OBS entropy coef={self.hyperparameters.get('entropy_coef_obs', 0.0):.6f}"
        )
        print("=" * 80 + "\n")

        # Reset
        for key in self._diag:
            self._diag[key].clear()
    
    def _record_update_diag(self, name, value):
        if value is None:
            return

        if torch.is_tensor(value):
            value = value.detach().float().cpu()

        self._update_diag[name].append(value)


    def _update_diag_stats(self, name):
        values = self._update_diag[name]

        if not values:
            return None

        tensors = []

        for value in values:
            if torch.is_tensor(value):
                tensors.append(value.reshape(-1))
            else:
                tensors.append(torch.tensor([value], dtype=torch.float32))

        x = torch.cat(tensors)

        return {
            "mean": x.mean().item(),
            "std": x.std(unbiased=False).item(),
            "min": x.min().item(),
            "max": x.max().item(),
        }
    
    
    def _flush_update_diagnostics(self):
        print("\n" + "=" * 90)
        print(f"Meta-PPO diagnostics @ {self.action_count:,} actions")
        print("=" * 90)

        def line(label, name, fmt=".5f"):
            s = self._update_diag_stats(name)
            if s is not None:
                print(
                    f"{label:<20} "
                    f"mean={s['mean']:{fmt}} "
                    f"std={s['std']:{fmt}} "
                    f"range=[{s['min']:{fmt}}, {s['max']:{fmt}}]"
                )

        # GAE / returns
        print("\n[GAE / VALUE]")

        line("Advantages", "advantage")
        line("Returns", "returns")
        line("Old values", "values")
        line("Pred values", "value_pred")

        # TX policy
        print("\n[TX POLICY]")

        line("mu", "tx_mu")
        line("std", "tx_std")
        line("entropy", "tx_entropy")
        line("KL", "tx_kl")
        line("clip fraction", "tx_clip_frac")
        line("ratio", "tx_ratio")

        # Observation policy
        if not self.fullObservation:
            print("\n[OBSERVATION POLICY]")

            line("mu", "obs_mu")
            line("std", "obs_std")
            line("entropy", "obs_entropy")
            line("KL", "obs_kl")
            line("clip fraction", "obs_clip_frac")
            line("ratio", "obs_ratio")

        # Losses
        print("\n[LOSSES]")

        line("TX policy loss", "tx_policy_loss")
        line("OBS policy loss", "obs_policy_loss")
        line("Value loss", "value_loss")
        line("Entropy", "entropy")
        line("Total loss", "total_loss")
        line("Grad norm", "grad_norm")

        # Optimizer state
        lr = self.optimizer.param_groups[0]["lr"]

        print("\n[OPTIMIZER]")
        print(f"Learning rate       {lr:.6e}")
        print(
            f"TX entropy coef     "
            f"{self.hyperparameters['entropy_coef_tx']:.6f}"
        )
        print(
            f"OBS entropy coef    "
            f"{self.hyperparameters.get('entropy_coef_obs', 0.0):.6f}"
        )
        print(f"Clip epsilon        {self.hyperparameters['clip_eps']:.4f}")
        print("=" * 90 + "\n")

        for key in self._update_diag:
            self._update_diag[key].clear()

        while self.next_log_action <= self.action_count:
            self.next_log_action += self.log_every 

class HyperparameterPPO(nn.Module):
    def __init__(
        self,
        base_hyperparameters,
        hyperparameter_names,
        state_dim=8,
        hidden_dim=64,
        lr=1e-4,
        gamma=0.99,
        lam=0.95,
        clip_eps=0.2,
        entropy_coef=0.01,
        num_epochs=8,
        batch_size=8,
        initial_std=0.2,
        device="cpu",
        seed=None
    ):
        super().__init__()

        self.device = device
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.num_epochs = num_epochs
        self.batch_size = batch_size

        self.hyperparameter_names = list(hyperparameter_names)
        self.action_dim = len(self.hyperparameter_names)

        if self.action_dim == 0:
            raise ValueError("At least one hyperparameter must be optimized.")

        missing = [
            name for name in self.hyperparameter_names
            if name not in base_hyperparameters
        ]
        if missing:
            raise ValueError(f"Missing base hyperparameters: {missing}")

        self.rng = torch.Generator(device=device)
        if seed is not None:
            self.rng.manual_seed(seed)

        # Actor
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, self.action_dim)
        )

        self.log_std = nn.Parameter(
            torch.full((self.action_dim,), np.log(initial_std))
        )

        # Critic
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)

        # Initialize actor output to produce base hyperparameters.
        base_action = self._hyperparameters_to_action(base_hyperparameters)

        base_mu = np.arctanh(np.clip(base_action, -0.99, 0.99))

        with torch.no_grad():
            self.actor[-1].weight.zero_()
            self.actor[-1].bias.copy_(
                torch.as_tensor(
                    base_mu,
                    dtype=self.actor[-1].bias.dtype
                )
            )

        self.optimizer = torch.optim.Adam(
            self.parameters(),
            lr=lr,
            eps=1e-5
        )

        self.rollout = []

        self.to(device)

    def _hyperparameters_to_action(self, hyperparameters):
        """
        Convert base hyperparameters into normalized actions in [-1, 1].
        Must be the inverse of action_to_hyperparameters().
        """
        actions = []

        for name in self.hyperparameter_names:
            low, high = HYPERPARAMETER_RANGES[name]
            value = float(hyperparameters[name])

            if name in ("lr", "entropy_coef_tx", "entropy_coef_obs"):
                if value <= 0:
                    raise ValueError(f"{name} must be positive, got {value}")

                normalized = ((np.log10(value) - np.log10(low)) / (np.log10(high) - np.log10(low)))
            else:
                normalized = (value - low) / (high - low)

            if not 0.0 <= normalized <= 1.0:
                raise ValueError(
                    f"Base {name}={value} is outside "
                    f"its range [{low}, {high}]."
                )

            actions.append(2.0 * normalized - 1.0)

        return np.asarray(actions, dtype=np.float32)

    def distribution(self, states):
        mu = self.actor(states)
        std = self.log_std.clamp(-3, 1).exp().expand_as(mu)

        return torch.distributions.Normal(mu, std)

    def select_action(self, state):
        state = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).view(1, -1)

        with torch.no_grad():
            dist = self.distribution(state)

            mu = self.actor(state)
            std = self.log_std.clamp(-3, 1).exp().expand_as(mu)

            noise = torch.randn(
                mu.shape,
                generator=self.rng,
                device=self.device
            )

            raw_action = mu + std * noise
            action = torch.tanh(raw_action)

            log_prob = (
                dist.log_prob(raw_action).sum(dim=-1)
                - torch.log(
                    1.0 - action.pow(2) + 1e-6
                ).sum(dim=-1)
            )

            value = self.critic(state).squeeze(-1)

        return (
            action.squeeze(0).cpu().numpy(),
            raw_action.squeeze(0).detach(),
            log_prob.squeeze(0).detach(),
            value.squeeze(0).detach()
        )

    def store_transition(
        self,
        state,
        raw_action,
        log_prob,
        value,
        reward,
        done,
        next_state
    ):
        self.rollout.append({
            "state": torch.as_tensor(
                state, dtype=torch.float32
            ).detach().cpu(),

            "raw_action": raw_action.detach().cpu(),
            "log_prob": log_prob.detach().cpu(),
            "value": value.detach().cpu(),

            "reward": float(reward),
            "done": float(done),

            "next_state": torch.as_tensor(
                next_state, dtype=torch.float32
            ).detach().cpu()
        })

    def update(self):
        if len(self.rollout) < self.batch_size:
            return

        states = torch.stack([x["state"] for x in self.rollout]).to(self.device)

        raw_actions = torch.stack([x["raw_action"] for x in self.rollout]).to(self.device)

        old_log_probs = torch.stack([x["log_prob"] for x in self.rollout]).to(self.device)

        values = torch.stack([x["value"] for x in self.rollout]).to(self.device)

        rewards = torch.tensor(
            [x["reward"] for x in self.rollout],
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.tensor(
            [x["done"] for x in self.rollout],
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.stack([x["next_state"] for x in self.rollout]).to(self.device)

        with torch.no_grad():
            next_values = self.critic(next_states).squeeze(-1)

            advantages = torch.zeros_like(rewards)
            gae = torch.zeros((), device=self.device)

            for t in reversed(range(len(rewards))):
                delta = (
                    rewards[t]
                    + self.gamma * next_values[t] * (1 - dones[t])
                    - values[t]
                )

                gae = (
                    delta
                    + self.gamma * self.lam
                    * (1 - dones[t]) * gae
                )

                advantages[t] = gae

            returns = advantages + values

            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n = len(rewards)

        for _ in range(self.num_epochs):
            permutation = torch.randperm(
                n,
                device=self.device,
                generator=self.rng
            )

            for start in range(0, n, self.batch_size):
                idx = permutation[start:start + self.batch_size]

                state_batch = states[idx]
                action_batch = raw_actions[idx]

                adv_batch = advantages[idx]
                return_batch = returns[idx]
                old_log_batch = old_log_probs[idx]

                dist = self.distribution(state_batch)

                tanh_action = torch.tanh(action_batch)

                new_log_prob = (
                    dist.log_prob(action_batch).sum(dim=-1)
                    - torch.log(
                        1.0 - tanh_action.pow(2) + 1e-6
                    ).sum(dim=-1)
                )

                ratio = torch.exp(new_log_prob - old_log_batch)

                surrogate1 = ratio * adv_batch

                surrogate2 = torch.clamp(
                    ratio,
                    1 - self.clip_eps,
                    1 + self.clip_eps
                ) * adv_batch

                policy_loss = -torch.min(surrogate1, surrogate2).mean()

                value_pred = self.critic(state_batch).squeeze(-1)

                value_loss = 0.5 * nn.functional.mse_loss(
                    value_pred,
                    return_batch
                )

                entropy = dist.entropy().sum(dim=-1).mean()

                loss = (
                    policy_loss
                    + value_loss
                    - self.entropy_coef * entropy
                )

                self.optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.parameters(), 0.5)

                self.optimizer.step()

        self.rollout.clear()

HYPERPARAMETER_RANGES = {
    "lr": (1e-5, 1e-3),
    "gamma": (0.95, 0.999),
    "lam": (0.90, 0.99),
    "clip_eps": (0.05, 0.40),
    "entropy_coef_tx": (1e-5, 0.05),
    "entropy_coef_obs": (1e-5, 0.05),
}


def action_to_hyperparameters(action, hyperparameter_names):
    action = np.clip(np.asarray(action), -1.0, 1.0)

    if len(action) != len(hyperparameter_names):
        raise ValueError(f"Expected {len(hyperparameter_names)} actions, got {len(action)}.")

    result = {}

    for i, name in enumerate(hyperparameter_names):
        low, high = HYPERPARAMETER_RANGES[name]
        normalized = (action[i] + 1.0) / 2.0

        if name in ("lr", "entropy_coef_tx", "entropy_coef_obs"):
            value = 10 ** (
                np.log10(low)
                + normalized * (np.log10(high) - np.log10(low))
            )
        else:
            value = low + normalized * (high - low)

        result[name] = float(value)

    return result
    
class MetaPPOAgent(CognitiveAgent):
    def __init__(
        self,
        base_hyperparameters=None,
        seed=None,
        device="cpu",
        fftSize=1024,
        bptt_chunk=16,
        observationSize=300,
        cpiLen=256,
        iterationsPerPulse=20,
        observationCenterCount=3,
        startIndex=0,
        binSize=10.24,
        horizon=1024,
        startingFrequency=2400,
        pulsesPerAction=1,
        fullObservation=False,
        num_epochs=10,
        batch_size=64,
        meta_interval_updates = 2,
        meta_interval_actions=2048,
        meta_batch_size=32
    ):

        super().__init__(
            fftSize=fftSize,
            cpiLen=cpiLen,
            iterationsPerPulse=iterationsPerPulse,
            observationCenterCount=observationCenterCount,
            startIndex=startIndex,
            binSize=binSize,
            startingFrequency=startingFrequency,
            pulsesPerAction=pulsesPerAction,
            fullObservation=fullObservation
        )

        self.device = device
        self.observationSize = observationSize
        self.seed = seed

        self.meta_interval_actions = meta_interval_actions

        self.hyperparameter_names = [
            "lr",
            "gamma",
            "lam",
            "clip_eps",
            "entropy_coef_tx",
        ]

        if not self.fullObservation:
            self.hyperparameter_names.append("entropy_coef_obs")

        self.meta_state_dim = (
            (7 if fullObservation else 8)
            + len(self.hyperparameter_names)
        )
        self.meta_action_dim = len(self.hyperparameter_names)

        if base_hyperparameters is None:
            base_hyperparameters = {
                "lr": 1.25e-4,
                "gamma": 0.9617,
                "lam": 0.9166,
                "clip_eps": 0.28,
                "entropy_coef_tx": 0.02978,
                "entropy_coef_obs": 0.001
            }

        self.current_hyperparameters = copy.deepcopy(base_hyperparameters)

        action_dim = (
            2 if fullObservation
            else 2 + observationCenterCount
        )

        # Inner spectrum-sharing PPO.
        self.policy = RecurrentSpectrumPPO(
            hyperparameters=self.current_hyperparameters,
            fftSize=fftSize,
            seed=seed,
            device=device,
            horizon=horizon,
            bptt_chunk=bptt_chunk,
            observationSize=observationSize,
            spectrum_dim=26,
            lstm_hidden=64,
            action_dim=action_dim,
            num_heads=3,
            num_snapshots=iterationsPerPulse,
            fullObservation=fullObservation,
            num_epochs=num_epochs,
            batch_size=batch_size
        )

        self.base_hyperparameters = copy.deepcopy(base_hyperparameters)
        self.current_hyperparameters = copy.deepcopy(base_hyperparameters)

        self.policy.set_hyperparameters(self.base_hyperparameters)

        self.previous_validation_reward = None
        self._validation_reward_start = None
        self._validation_active = False
        self._validation_pending = False

        # Outer hyperparameter PPO.
        self.meta_policy = HyperparameterPPO(
            base_hyperparameters=base_hyperparameters,
            hyperparameter_names=self.hyperparameter_names,
            state_dim=self.meta_state_dim,
            hidden_dim=64,
            lr=3e-4,
            gamma=0.99,
            lam=0.95,
            clip_eps=0.2,
            entropy_coef=0.01,
            num_epochs=10,
            batch_size=meta_batch_size,
            initial_std=0.2,
            device=device,
            seed=None if seed is None else seed + 1
        )

        self.meta_policy_frozen = False

        self.eval_mode = False
        self.meta_step = 0

        # Meta-controller transition state.
        self.pending_meta_state = None
        self.pending_meta_action = None
        self.pending_meta_raw_action = None
        self.pending_meta_log_prob = None
        self.pending_meta_value = None

        # Recent training statistics.
        self.reward_history = []

        self.previous_validation_reward = None
        self.current_validation_reward = None

        self.max_reward_history = 100
        self.total_training_actions = 0

        self.meta_diagnostics = []

        self.latest_meta_reward = 0.0

        self._validation_pending = False
        self._validation_active = False
        self.inner_updates_since_meta = 0
        self.meta_interval_updates = meta_interval_updates

        self.hyperparameter_ranges = {
            name: HYPERPARAMETER_RANGES[name]
            for name in self.hyperparameter_names
        }

    def _get_diag_mean(self, name):
        values = self.policy._update_diag.get(name, [])

        if not values:
            return 0.0

        tensors = [
            torch.as_tensor(v, dtype=torch.float32).reshape(-1)
            for v in values
        ]

        return float(torch.cat(tensors).mean().item())

    # Inner PPO interfaces
    def selectAction(self, eval_mode=False, obs_only=False):
        observation_centers = (
            None if self.fullObservation
            else self.getObservationCenters(
                len(self.lastPulseStates)
            )
        )

        txAction, self.currentObservationCenters = (
            self.policy.selectAction(
                lastPulseStates=self.lastPulseStates,
                currentAction=self.currentAction,
                currentObservationCenters=self.currentObservationCenters,
                observationCenterPerSnapshot=observation_centers,
                cpiIndex=self.cpiIndex,
                eval_mode=(self.eval_mode or eval_mode),
                obs_only=obs_only
            )
        )

        if txAction is not None:
            center_val, bw_val = txAction

            self.currentAction = (
                self.continuous_action_to_interval(
                    center=center_val,
                    bandwidth=bw_val,
                    bandwidthMax=self.observationSize
                )
            )

    def record_reward(self, reward, done=False):
        self.policy.record_reward(reward, done=done)
        if not self.eval_mode:
            self.reward_history.append(float(reward))

            if len(self.reward_history) > self.max_reward_history:
                self.reward_history.pop(0)

    def update(self):
        observation_centers = (
            None if self.fullObservation
            else self.getObservationCenters(len(self.lastPulseStates))
        )

        updated = self.policy.update(
            self.lastPulseStates,
            self.currentObservationCenters,
            observation_centers,
            self.currentAction,
            self.fftSize,
            self.cpiIndex
        )

        if updated:
            self.inner_updates_since_meta += 1

            if self.inner_updates_since_meta >= self.meta_interval_updates:
                self._validation_pending = True

    def has_pending_validation(self):
        return self._validation_pending and not self._validation_active

    def beginValidation(self):
        if not self._validation_pending:
            raise RuntimeError("Validation was not requested.")

        self._validation_pending = False
        self._validation_active = True
        self._validation_reward_start = len(self.allRewards)

        self.setEvalMode()

    def finishValidationIndividual(self):
        """MetaPPO has no population of individuals; validation is complete."""
        return True

    def endValidation(self):
        if not self._validation_active:
            raise RuntimeError("No validation is active.")

        validation_rewards = np.asarray(
            self.allRewards[self._validation_reward_start:],
            dtype=np.float32
        )

        if len(validation_rewards) == 0:
            raise RuntimeError(
                "No validation rewards collected. Check that the environment "
                "calls CognitiveAgent.storeReward() during validation."
            )

        validation_reward = float(validation_rewards.mean())

        self._validation_active = False
        self.inner_updates_since_meta = 0

        self.setTrainMode()

        next_state = self.get_meta_state()

        if self.previous_validation_reward is None:
            # First block used base_hyperparameters.
            # Establish the baseline; there is no meta transition yet.
            self.previous_validation_reward = validation_reward

            print(
                f"[META-PPO] Initial validation baseline: "
                f"{validation_reward:.6f}"
            )
        else:
            # Complete the transition for the hyperparameters used
            # during the training block that just finished.
            self.finish_meta_step(
                validation_reward=validation_reward,
                next_state=next_state
            )

        # Select hyperparameters for the NEXT training block.
        self.select_hyperparameters()

        return validation_reward

    def _calculate_validation_metrics(self):
        validation_rewards = np.asarray(
            self.allRewards[self._validation_reward_start:],
            dtype=np.float32
        )

        if len(validation_rewards) == 0:
            raise RuntimeError("No validation rewards were recorded.")

        # Mean reward per completed action.
        mean_reward = float(validation_rewards.mean())
        reward_std = float(validation_rewards.std())


        return {
            "mean_reward": mean_reward,
            "reward_std": reward_std,
            "validation_steps": len(validation_rewards),
        }

    # Meta-observation construction
    def get_meta_state(self):
        recent_rewards = self.reward_history[-self.max_reward_history:]

        if recent_rewards:
            reward_mean = float(np.mean(recent_rewards))
            reward_std = float(np.std(recent_rewards))

            reward_trend = (
                float(np.mean(recent_rewards[-10:]))
                - float(np.mean(recent_rewards[-20:-10]))
                if len(recent_rewards) >= 20 else 0.0
            )
        else:
            reward_mean = 0.0
            reward_std = 0.0
            reward_trend = 0.0

        state = [
            reward_mean,
            reward_trend,
            reward_std,
            self._get_diag_mean("tx_entropy"),
        ]

        current_config = self.meta_policy._hyperparameters_to_action(
            self.current_hyperparameters
        )

        state.extend(current_config.tolist())

        if not self.fullObservation:
            state.append(self._get_diag_mean("obs_entropy"))

        state.extend([
            self._get_diag_mean("value_loss"),
            self._get_diag_mean("tx_kl"),
            self._get_diag_mean("grad_norm"),
        ])

        return np.asarray(state, dtype=np.float32)

    # Outer PPO action
    def select_hyperparameters(self):
        state = self.get_meta_state()

        action, raw_action, log_prob, value = self.meta_policy.select_action(state)

        hyperparameters = action_to_hyperparameters(
            action,
            self.hyperparameter_names
        )

        self.policy.set_hyperparameters(hyperparameters)
        self.current_hyperparameters = copy.deepcopy(hyperparameters)

        self.pending_meta_state = state.copy()
        self.pending_meta_action = action.copy()
        self.pending_meta_raw_action = raw_action.detach().clone()
        self.pending_meta_log_prob = log_prob.detach().clone()
        self.pending_meta_value = value.detach().clone()

        return hyperparameters

    # Outer PPO reward and transition
    def finish_meta_step(
        self,
        validation_reward,
        next_state=None,
        done=False
    ):
        if self.pending_meta_state is None:
            raise RuntimeError("No pending meta-action exists.")

        validation_reward = float(validation_reward)

        if self.previous_validation_reward is None:
            raise RuntimeError("Cannot train the meta-policy without a previous validation baseline.")

        improvement = (validation_reward - self.previous_validation_reward)

        meta_reward = float(np.tanh(improvement))

        if next_state is None:
            next_state = self.get_meta_state()

        
        if not self.meta_policy_frozen:
            self.meta_policy.store_transition(
                state=self.pending_meta_state,
                raw_action=self.pending_meta_raw_action,
                log_prob=self.pending_meta_log_prob,
                value=self.pending_meta_value,
                reward=meta_reward,
                done=done,
                next_state=next_state
            )


        self.previous_validation_reward = validation_reward
        self.current_validation_reward = validation_reward
        self.latest_meta_reward = meta_reward

        print(
            f"[META-PPO] Validation reward: {validation_reward:.6f} | "
            f"Improvement: {improvement:+.6f} | "
            f"Meta reward: {meta_reward:+.6f}"
        )

        self.pending_meta_state = None
        self.pending_meta_action = None
        self.pending_meta_raw_action = None
        self.pending_meta_log_prob = None
        self.pending_meta_value = None

        if (
            not self.meta_policy_frozen
            and len(self.meta_policy.rollout) >= self.meta_policy.batch_size
        ):
            self.meta_policy.update()

        return meta_reward

    # Training control
    def storeAndUpdate(self, done=False):

        if self.eval_mode:
            return

        if not (
            len(self.allRewards) > 0
            and len(self.actionRewards) == 0
            and len(self.pulseRewards) == 0
        ):
            return

        if len(self.policy.rewards) >= len(self.policy.states):
            return

        self.record_reward(
            reward=self.allRewards[-1],
            done=done
        )

        self.update()

        self.total_training_actions += 1

    def beginEpisode(self):

        if self.eval_mode:
            self.policy.setEvalMode()
        else:
            self.policy.setTrainMode()

        super().beginEpisode()
        self.policy.beginEpisode()

    def endEpisode(self):

        self.policy.endEpisode()
        super().endEpisode()

    def setEvalMode(self):

        self.eval_mode = True
        self.policy.setEvalMode()

    def setTrainMode(self):

        self.eval_mode = False
        self.policy.setTrainMode()

    # Checkpointing
    def save(self, path, save_outer_policy_only=False):
        if save_outer_policy_only:
            self.save_outer_policy(path, include_optimizer=False)
            return

        checkpoint = {
            "policy_checkpoint": self.policy.get_checkpoint(),

            "meta_policy_state_dict": self.meta_policy.state_dict(),
            "meta_optimizer_state_dict": self.meta_policy.optimizer.state_dict(),

            "meta_rollout": copy.deepcopy(
                self.meta_policy.rollout
            ),

            "current_hyperparameters": copy.deepcopy(
                self.current_hyperparameters
            ),

            "meta_step": self.meta_step,
            "total_training_actions": self.total_training_actions,

            "reward_history": self.reward_history,

            "previous_validation_reward": self.previous_validation_reward,
            "current_validation_reward": self.current_validation_reward,

            "torch_rng_state": self.meta_policy.rng.get_state(),

            "pending_meta_state": self.pending_meta_state,
            "pending_meta_action": self.pending_meta_action,
            "pending_meta_raw_action": self.pending_meta_raw_action,
            "pending_meta_log_prob": self.pending_meta_log_prob,
            "pending_meta_value": self.pending_meta_value,
        }

        torch.save(checkpoint, path)

    def load(self, path, map_location=None, load_outer_policy_only=False):
        if load_outer_policy_only:
            self.load_outer_policy(path, map_location=map_location, load_optimizer=False, freeze=True)
            return
        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=False
        )

        self.policy.load_checkpoint(
            checkpoint["policy_checkpoint"],
            map_location=map_location
        )

        self.meta_policy.load_state_dict(
            checkpoint["meta_policy_state_dict"]
        )

        self.meta_policy.optimizer.load_state_dict(
            checkpoint["meta_optimizer_state_dict"]
        )

        self.meta_policy.rollout = checkpoint.get(
            "meta_rollout", []
        )

        self.current_hyperparameters = checkpoint[
            "current_hyperparameters"
        ]

        self.meta_step = checkpoint["meta_step"]
        self.total_training_actions = checkpoint[
            "total_training_actions"
        ]

        self.reward_history = checkpoint["reward_history"]

        self.previous_validation_reward = checkpoint[
            "previous_validation_reward"
        ]

        self.current_validation_reward = checkpoint[
            "current_validation_reward"
        ]

        self.meta_policy.rng.set_state(checkpoint["torch_rng_state"])

        self.pending_meta_state = checkpoint.get("pending_meta_state")
        self.pending_meta_action = checkpoint.get("pending_meta_action")
        self.pending_meta_raw_action = checkpoint.get("pending_meta_raw_action")
        self.pending_meta_log_prob = checkpoint.get("pending_meta_log_prob")
        self.pending_meta_value = checkpoint.get("pending_meta_value")

    
    # Outer Meta-PPO checkpointing (excludes inner PPO entirely)
    def save_outer_policy(self, path, include_optimizer=False):
        """
        Save only the outer hyperparameter policy.

        The inner RecurrentSpectrumPPO policy, its weights, optimizer,
        recurrent state, and rollout are deliberately excluded.

        Args:
            path: Destination checkpoint path.
            include_optimizer: If True, also save the outer optimizer,
                               RNG state, and pending meta rollout.
                               Use this when resuming outer-policy training.
        """

        checkpoint = {
            "checkpoint_type": "meta_ppo_outer_policy",
            "checkpoint_version": 1,

            # Outer actor, critic, and action standard deviations.
            "meta_policy_state_dict": self.meta_policy.state_dict(),

            # Architecture and action-space compatibility.
            "hyperparameter_names": list(self.hyperparameter_names),
            "meta_state_dim": self.meta_state_dim,
            "meta_action_dim": self.meta_action_dim,
            "full_observation": self.fullObservation,

            "hyperparameter_ranges": copy.deepcopy(
                self.hyperparameter_ranges
            ),

            # Useful for recording the training configuration.
            "base_hyperparameters": copy.deepcopy(
                self.base_hyperparameters
            ),

            "meta_training_config": {
                "gamma": self.meta_policy.gamma,
                "lam": self.meta_policy.lam,
                "clip_eps": self.meta_policy.clip_eps,
                "entropy_coef": self.meta_policy.entropy_coef,
                "num_epochs": self.meta_policy.num_epochs,
                "batch_size": self.meta_policy.batch_size,
            },

            "include_optimizer": bool(include_optimizer),
        }

        if include_optimizer:
            checkpoint.update({
                "meta_optimizer_state_dict":
                    self.meta_policy.optimizer.state_dict(),

                "meta_rng_state":
                    self.meta_policy.rng.get_state(),

                "meta_rollout": copy.deepcopy(
                    self.meta_policy.rollout
                ),

                "meta_step": self.meta_step,
            })

        torch.save(checkpoint, path)

        print(
            f"[META-PPO] Saved outer policy to: {path} "
            f"(optimizer included: {include_optimizer})"
        )

    def load_outer_policy(
        self,
        path,
        map_location=None,
        load_optimizer=False,
        freeze=True
    ):
        """
        Load only the outer hyperparameter policy.

        The existing inner RecurrentSpectrumPPO policy is NOT loaded,
        replaced, or modified.

        Args:
            path: Source checkpoint path.
            map_location: Device used to load checkpoint tensors.
            load_optimizer: Restore outer optimizer, RNG, and rollout
                            if they were included in the checkpoint.
            freeze: Prevent further outer PPO optimization after loading.
                    The outer policy can still select hyperparameters.
        """

        if map_location is None:
            map_location = self.device

        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=False
        )

        if checkpoint.get("checkpoint_type") != "meta_ppo_outer_policy":
            raise ValueError(
                "Invalid checkpoint. Expected an outer Meta-PPO checkpoint."
            )

        # Verify that the receiving agent has a compatible architecture.
        if checkpoint["hyperparameter_names"] != self.hyperparameter_names:
            raise ValueError(
                "Hyperparameter mismatch between checkpoint and current agent. "
                f"Checkpoint: {checkpoint['hyperparameter_names']}, "
                f"Current: {self.hyperparameter_names}"
            )

        if checkpoint["meta_state_dim"] != self.meta_state_dim:
            raise ValueError(
                "Meta-state dimension mismatch. "
                f"Checkpoint: {checkpoint['meta_state_dim']}, "
                f"Current: {self.meta_state_dim}"
            )

        if checkpoint["meta_action_dim"] != self.meta_action_dim:
            raise ValueError(
                "Meta-action dimension mismatch. "
                f"Checkpoint: {checkpoint['meta_action_dim']}, "
                f"Current: {self.meta_action_dim}"
            )

        if checkpoint["full_observation"] != self.fullObservation:
            raise ValueError(
                "Observation mode does not match the saved outer policy."
            )

        if checkpoint["hyperparameter_ranges"] != self.hyperparameter_ranges:
            raise ValueError(
                "Hyperparameter ranges do not match the saved outer policy."
            )

        # Load ONLY the outer policy weights.
        self.meta_policy.load_state_dict(
            checkpoint["meta_policy_state_dict"]
        )

        if load_optimizer:
            if not checkpoint.get("include_optimizer", False):
                raise ValueError(
                    "This checkpoint does not contain outer optimizer state."
                )

            self.meta_policy.optimizer.load_state_dict(
                checkpoint["meta_optimizer_state_dict"]
            )

            self.meta_policy.rng.set_state(
                checkpoint["meta_rng_state"]
            )

            self.meta_policy.rollout = copy.deepcopy(
                checkpoint.get("meta_rollout", [])
            )

            self.meta_step = checkpoint.get("meta_step", 0)

        else:
            # Start with a clean outer rollout when using pretrained weights.
            self.meta_policy.rollout.clear()

        # The inner PPO remains freshly initialized.
        # Restore its starting hyperparameters rather than any
        # configuration that may have been used during pretraining.
        self.current_hyperparameters = copy.deepcopy(
            self.base_hyperparameters
        )

        self.policy.set_hyperparameters(
            self.base_hyperparameters
        )

        # Reset meta-controller transition state.
        self.pending_meta_state = None
        self.pending_meta_action = None
        self.pending_meta_raw_action = None
        self.pending_meta_log_prob = None
        self.pending_meta_value = None

        self.previous_validation_reward = None
        self.current_validation_reward = None
        self.latest_meta_reward = 0.0

        self.meta_policy_frozen = bool(freeze)

        print(
            f"[META-PPO] Loaded outer policy from: {path}\n"
            f"    Inner policy: freshly initialized\n"
            f"    Outer policy frozen: {self.meta_policy_frozen}\n"
            f"    Optimizer restored: {load_optimizer}"
        )
