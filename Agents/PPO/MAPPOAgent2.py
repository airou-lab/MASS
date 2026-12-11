
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from Agents.Util.NormalWithRNG import NormalWithRNG
from Agents.CognitiveAgent import CognitiveAgent


# RECURRENT MAPPO ACTOR
class RecurrentSpectrumMAPPO(nn.Module):

    def __init__(
        self,
        device="cpu",
        observationSize=1024,
        spectrum_dim=26,
        lstm_hidden=64,
        action_dim=6,
        num_heads=3,
        num_snapshots=20,
        fullObservation=False
    ):
        super().__init__()

        self.action_dim = action_dim
        self.fullObservation = fullObservation
        self.device = device
        self.lstm_hidden = lstm_hidden

        extra_features = 1 if fullObservation else 2

        self.input_snapshot_dim = spectrum_dim + extra_features
        self.snapshot_dim = self.input_snapshot_dim

        if self.snapshot_dim % num_heads != 0:
            self.snapshot_dim = (
                (self.snapshot_dim + num_heads - 1)
                // num_heads
            ) * num_heads

        self.encoded_dim = 2 * self.snapshot_dim

        # Spectrum embedding
        self.embedding = nn.Linear(
            observationSize,
            spectrum_dim
        )

        self.snapshot_projection = nn.Linear(
            self.input_snapshot_dim,
            self.snapshot_dim
        )

        # Positional encoding
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, num_snapshots, self.snapshot_dim)
        )

        # Intra-pulse attention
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

        # Temporal memory
        self.lstm = nn.LSTM(
            input_size=self.encoded_dim + self.action_dim + 1,
            hidden_size=lstm_hidden,
            batch_first=True
        )

        # Actor heads
        self.tx_mu = nn.Linear(lstm_hidden, 2)
        self.tx_log_std = nn.Linear(lstm_hidden, 2)

        if not fullObservation:
            self.obs_mu = nn.Linear(
                lstm_hidden,
                action_dim - 2
            )

            self.obs_log_std = nn.Linear(
                lstm_hidden,
                action_dim - 2
            )

        self.to(device)
        self._init_weights()

    def _init_weights(self):

        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.zeros_(self.embedding.bias)

        nn.init.xavier_uniform_(self.snapshot_projection.weight)
        nn.init.zeros_(self.snapshot_projection.bias)

        nn.init.normal_(
            self.pos_embedding,
            mean=0.0,
            std=0.02
        )

        for name, p in self.snapshot_attn.named_parameters():

            if "weight" in name:
                nn.init.xavier_uniform_(p)

            elif "bias" in name:
                nn.init.zeros_(p)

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
                        p[n // 4:n // 2] = 1.0

        # TX actor
        nn.init.orthogonal_(self.tx_mu.weight, gain=0.01)
        nn.init.zeros_(self.tx_mu.bias)

        nn.init.orthogonal_(self.tx_log_std.weight, gain=0.01)
        nn.init.constant_(self.tx_log_std.bias, -1.0)

        # Observation actor
        if not self.fullObservation:

            nn.init.orthogonal_(self.obs_mu.weight, gain=0.01)
            nn.init.zeros_(self.obs_mu.bias)

            nn.init.orthogonal_(
                self.obs_log_std.weight,
                gain=0.01
            )

            nn.init.constant_(self.obs_log_std.bias, -1.0)

    def encode_pulse(self, pulse_seq, observationCenters=None):

        x = F.relu(self.embedding(pulse_seq))

        time_pos = torch.linspace(
            0.0,
            1.0,
            x.size(1),
            device=x.device,
            dtype=x.dtype
        ).view(1, x.size(1), 1).expand(x.size(0), -1, -1)

        if not self.fullObservation:
            x = torch.cat(
                [x, observationCenters, time_pos],
                dim=-1
            )
        else:
            x = torch.cat([x, time_pos], dim=-1)

        x = self.snapshot_projection(x)

        x = x + self.pos_embedding[:, :x.size(1), :]

        attn_out, _ = self.snapshot_attn(x, x, x)

        x = self.attn_norm(x + attn_out)

        scores = self.snapshot_score(x).squeeze(-1)

        weights = torch.softmax(scores, dim=1)

        attended = torch.sum(
            x * weights.unsqueeze(-1),
            dim=1
        )

        sparse = x.max(dim=1).values

        return torch.cat([attended, sparse], dim=-1)

    def forward(
        self,
        pulse_seq_batch,
        prevAction,
        observationCenters=None,
        cpiIndices=None,
        hidden=None
    ):
        """
        pulse_seq_batch:
            (B, T, S, observationSize)

        Returns:
            Actor distributions
            recurrent_features: (B, T, lstm_hidden)
            hidden
        """

        B, T, S, F_dim = pulse_seq_batch.shape

        pulse_seq_batch = pulse_seq_batch.reshape(
            B * T,
            S,
            F_dim
        )

        if not self.fullObservation:
            observationCenters = observationCenters.reshape(
                B * T,
                S,
                1
            )

        encoded = self.encode_pulse(
            pulse_seq_batch,
            observationCenters
        )

        encoded = encoded.reshape(B, T, -1)

        lstm_input = torch.cat(
            [encoded, prevAction, cpiIndices],
            dim=-1
        )

        recurrent_features, hidden = self.lstm(
            lstm_input,
            hidden
        )

        tx_mu = self.tx_mu(recurrent_features)

        tx_log_std = self.tx_log_std(recurrent_features)

        if not self.fullObservation:

            obs_mu = self.obs_mu(recurrent_features)

            obs_log_std = self.obs_log_std(recurrent_features)

            return (
                tx_mu,
                tx_log_std,
                obs_mu,
                obs_log_std,
                recurrent_features,
                hidden
            )

        return (
            tx_mu,
            tx_log_std,
            recurrent_features,
            hidden
        )


# CENTRALIZED CRITIC
class CentralizedMAPPOCritic(nn.Module):

    def __init__(
        self,
        num_agents=3,
        hidden_dim=64,
        critic_hidden=256
    ):
        super().__init__()

        self.num_agents = num_agents
        self.hidden_dim = hidden_dim

        self.value = nn.Sequential(
            nn.Linear(
                num_agents * hidden_dim,
                critic_hidden
            ),
            nn.Tanh(),

            nn.Linear(
                critic_hidden,
                critic_hidden
            ),
            nn.Tanh(),

            nn.Linear(
                critic_hidden,
                num_agents
            )
        )

        for layer in self.value:

            if isinstance(layer, nn.Linear):

                gain = 1.0 if layer is self.value[-1] else np.sqrt(2)

                nn.init.orthogonal_(
                    layer.weight,
                    gain=gain
                )

                nn.init.zeros_(layer.bias)

    def forward(self, joint_features):
        """
        joint_features:
            (B, T, N, H)

        Returns:
            (B, T, N)
        """

        B, T, N, H = joint_features.shape

        if N != self.num_agents:
            raise ValueError(
                f"Expected {self.num_agents} agents, received {N}"
            )

        x = joint_features.reshape(
            B,
            T,
            N * H
        )

        return self.value(x)

# SHARED MAPPO COORDINATOR
class MAPPOCoordinator:
    def __init__(
        self,
        num_agents=3,
        device="cpu",
        hidden_dim=64,
        critic_hidden=256,
        lr=3.0e-4,
        horizon=1024,
        gamma=0.9617,
        lam=0.9166,
        num_epochs=10,
        batch_size=16,
        bptt_chunk=32,
        clip_eps=0.28,
        value_coef=0.5,
        max_grad_norm=0.5,
        seed=None
    ):

        self.device = torch.device(device)

        self.num_agents = num_agents

        self.horizon = horizon
        self.gamma = gamma
        self.lam = lam

        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.bptt_chunk = bptt_chunk

        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        self.agents = []

        self.critic = CentralizedMAPPOCritic(
            num_agents=num_agents,
            hidden_dim=hidden_dim,
            critic_hidden=critic_hidden
        ).to(device)

        self.optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=lr
        )

        self.rng = torch.Generator(device=device)

        if seed is not None:
            self.rng.manual_seed(seed)

        self.update_count = 0

    def register(self, agent):

        if len(self.agents) >= self.num_agents:
            raise RuntimeError("Too many agents registered.")

        if agent in self.agents:
            raise RuntimeError("Agent already registered.")

        self.agents.append(agent)

    def _check_agents(self):

        if len(self.agents) != self.num_agents:
            raise RuntimeError(
                f"Expected {self.num_agents} registered agents, "
                f"found {len(self.agents)}."
            )

    def update_if_ready(self):

        self._check_agents()

        if any(agent.eval_mode for agent in self.agents):
            return

        # Wait until every agent has stored the same number
        # of transitions.
        lengths = [
            len(agent.rewards)
            for agent in self.agents
        ]

        if len(set(lengths)) != 1:
            return

        H = lengths[0]

        if H < self.horizon:
            return

        # Verify all rollout buffers are aligned.
        for i, agent in enumerate(self.agents):

            buffers = {
                "states": len(agent.states),
                "features": len(agent.features),
                "actions": len(agent.raw_actions),
                "TX log probs": len(agent.tx_log_probs),
                "OBS log probs": len(agent.obs_log_probs),
                "hidden states": len(agent.hiddens),
                "previous actions": len(agent.prevActions),
                "CPI indices": len(agent.cpiIndices),
                "TX flags": len(agent.txDecisionFlags),
            }

            if not self.full_buffer_check(agent, H):
                raise RuntimeError(
                    f"Agent {i} rollout buffer mismatch: {buffers}"
                )

        self.update()


    def full_buffer_check(self, agent, H):

        required = [
            agent.states,
            agent.features,
            agent.raw_actions,
            agent.tx_log_probs,
            agent.obs_log_probs,
            agent.hiddens,
            agent.prevActions,
            agent.cpiIndices,
            agent.txDecisionFlags,
            agent.rewards,
            agent.dones,
        ]

        return all(len(buffer) == H for buffer in required)

    @torch.no_grad()
    def _bootstrap_features(self):

        features = []

        for agent in self.agents:

            feature = agent._get_bootstrap_feature()

            features.append(feature)

        return torch.stack(features, dim=1)

    def update(self):

        self._check_agents()

        device = self.device

        H = len(self.agents[0].rewards)

        if H == 0:
            return

        # ----------------------------------------------------
        # Joint rollout
        # ----------------------------------------------------

        joint_features = torch.stack(
            [
                torch.cat(agent.features, dim=0)
                for agent in self.agents
            ],
            dim=1
        ).to(device)

        # (H, N, hidden_dim)

        rewards = torch.stack(
            [
                torch.tensor(
                    agent.rewards,
                    dtype=torch.float32,
                    device=device
                )
                for agent in self.agents
            ],
            dim=1
        )

        dones = torch.stack(
            [
                torch.tensor(
                    agent.dones,
                    dtype=torch.float32,
                    device=device
                )
                for agent in self.agents
            ],
            dim=1
        )

        # ----------------------------------------------------
        # Bootstrap
        # ----------------------------------------------------

        next_features = self._bootstrap_features()

        # Expected: (N, hidden_dim)
        if next_features.ndim == 3:
            # Handle either (N, T, H) or (T, N, H)
            if next_features.shape[0] == self.num_agents:
                next_features = next_features[:, -1, :]
            elif next_features.shape[1] == self.num_agents:
                next_features = next_features[-1, :, :]

        if next_features.ndim != 2:
            raise RuntimeError(
                f"Expected bootstrap features (N, H), "
                f"received {tuple(next_features.shape)}"
            )

        # Correct a transposed (H, N) result.
        if next_features.shape[0] != self.num_agents:
            if next_features.shape[1] == self.num_agents:
                next_features = next_features.T
            else:
                raise RuntimeError(
                    f"Expected {self.num_agents} bootstrap agents, "
                    f"received shape {tuple(next_features.shape)}"
                )

        with torch.no_grad():
            next_value = self.critic(
                next_features.unsqueeze(0).unsqueeze(0)
            )[0, 0]

            old_values = self.critic(
                joint_features.unsqueeze(0)
            )[0]

        # ----------------------------------------------------
        # GAE: independent advantages per agent
        # ----------------------------------------------------

        advantages = torch.zeros_like(rewards)

        gae = torch.zeros(
            self.num_agents,
            dtype=torch.float32,
            device=device
        )

        for t in reversed(range(H)):

            delta = (
                rewards[t]
                + self.gamma
                * next_value
                * (1.0 - dones[t])
                - old_values[t]
            )

            gae = (
                delta
                + self.gamma
                * self.lam
                * (1.0 - dones[t])
                * gae
            )

            advantages[t] = gae

            next_value = old_values[t]

        returns = advantages + old_values

        # Normalize separately for each agent
        advantages = (
            advantages - advantages.mean(dim=0, keepdim=True)
        ) / (
            advantages.std(
                dim=0,
                unbiased=False,
                keepdim=True
            ) + 1e-8
        )

        # ----------------------------------------------------
        # Centralized critic optimization
        # ----------------------------------------------------

        critic_loss_total = 0.0

        for _ in range(self.num_epochs):

            permutation = torch.randperm(
                H,
                generator=self.rng,
                device=device
            )

            for start in range(0, H, self.batch_size):

                idx = permutation[start:start + self.batch_size]

                features_batch = joint_features[idx].detach()

                returns_batch = returns[idx]

                value_pred = self.critic(
                    features_batch.unsqueeze(0)
                )[0]

                critic_loss = (
                    self.value_coef
                    * 0.5
                    * F.mse_loss(
                        value_pred,
                        returns_batch
                    )
                )

                self.optimizer.zero_grad()

                critic_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    self.max_grad_norm
                )

                self.optimizer.step()

                critic_loss_total += critic_loss.item()

        # ----------------------------------------------------
        # Independent actor optimization
        # ----------------------------------------------------

        for i, agent in enumerate(self.agents):

            agent._update_actor(
                advantages[:, i],
                returns[:, i]
            )

        self.update_count += 1

        if self.update_count % 10 == 0:

            print(
                f"[MAPPO] Update {self.update_count} | "
                f"Critic loss="
                f"{critic_loss_total / max(1, self.num_epochs):.6f} | "
                f"Mean value={old_values.mean().item():.4f} | "
                f"Mean return={returns.mean().item():.4f}"
            )

        # ----------------------------------------------------
        # Clear joint rollout
        # ----------------------------------------------------

        for agent in self.agents:
            agent._clear_rollout()

    def discard_rollouts(self):

        for agent in self.agents:
            agent._clear_rollout()

    def save(self, path):

        torch.save(
            {
                "critic_state_dict": self.critic.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "update_count": self.update_count,
                "rng_state": self.rng.get_state()
            },
            path
        )

    def load(self, path, map_location="cpu"):

        checkpoint = torch.load(
            path,
            map_location=map_location
        )

        self.critic.load_state_dict(
            checkpoint["critic_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.update_count = checkpoint.get(
            "update_count",
            0
        )

        if "rng_state" in checkpoint:
            self.rng.set_state(checkpoint["rng_state"])

# MAPPO AGENT
class MAPPOAgent(CognitiveAgent):

    def __init__(
        self,
        currentAction=None,
        fftSize=1024,
        observationSize=307,
        cpiLen=256,
        iterationsPerPulse=20,
        observationCenterCount=4,
        policy=None,
        coordinator=None,
        device="cpu",
        gamma=0.9617,
        lam=0.9166,
        clip_eps=0.28,
        lr=1.25e-4,
        lr_decay=True,
        lr_decay_steps=2000,
        lr_min=1e-5,
        batch_size=16,
        bptt_chunk=32,
        num_epochs=10,
        entropy_coef=0.02978,
        entropy_decay=0.995,
        entropy_min=0.002,
        horizon=1024,
        seed=None,
        startIndex=0,
        binSize=10.24,
        startingFrequency=2400,
        pulsesPerAction=1,
        fullObservation=False
    ):

        super().__init__(
            currentAction=currentAction,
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

        if coordinator is None:
            raise ValueError(
                "MAPPOAgent requires a shared MAPPOCoordinator."
            )

        self.coordinator = coordinator
        self.device = torch.device(device)

        self.torchRng = torch.Generator(device=device)

        if seed is not None:
            self.torchRng.manual_seed(seed)

        action_dim = (
            2 if fullObservation
            else 2 + observationCenterCount
        )

        if policy is None:

            if seed is None:

                self.actor = RecurrentSpectrumMAPPO(
                    device=device,
                    observationSize=observationSize,
                    action_dim=action_dim,
                    num_snapshots=(
                        iterationsPerPulse * pulsesPerAction
                    ),
                    fullObservation=fullObservation
                )

            else:

                state = torch.random.get_rng_state()

                torch.manual_seed(seed)

                self.actor = RecurrentSpectrumMAPPO(
                    device=device,
                    observationSize=observationSize,
                    action_dim=action_dim,
                    num_snapshots=(
                        iterationsPerPulse * pulsesPerAction
                    ),
                    fullObservation=fullObservation
                )

                torch.random.set_rng_state(state)

        else:
            self.actor = policy.to(device)

        self.observationSize = observationSize

        self.fullObservation = fullObservation

        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps

        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.bptt_chunk = bptt_chunk

        self.entropy_coef = entropy_coef
        self.entropy_decay = entropy_decay
        self.entropy_min = entropy_min

        self.horizon = horizon

        self.base_lr = lr
        self.lr_min = lr_min
        self.lr_decay = lr_decay

        # Independent actor optimizer
        self.optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=lr
        )

        if lr_decay:

            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=lr_decay_steps,
                eta_min=lr_min
            )

        else:
            self.scheduler = None

        # ----------------------------------------------------
        # Rollout storage
        # ----------------------------------------------------

        self.states = []
        self.features = []

        self.raw_actions = []

        self.tx_log_probs = []
        self.obs_log_probs = []

        self.rewards = []
        self.dones = []

        self.hiddens = []
        self.hidden = None

        self.prevActions = []
        self.observationCenters = []
        self.cpiIndices = []

        self.txDecisionFlags = []

        self.action_count = 0
        self.episode_count = 0

        self.eval_mode = False
        self.episode_active = False

        self.next_log_action = 5000
        self.log_every = 5000

        self._diag = {
            "tx_mu": [],
            "tx_std": [],
            "tx_action": [],
            "obs_mu": [],
            "obs_std": [],
            "obs_action": [],
            "value": [],
            "tx_log_prob": [],
            "obs_log_prob": []
        }

        # Register with shared coordinator
        self.coordinator.register(self)

    # ACTION SELECTION
    def resetHidden(self):
        self.hidden = None

    def _get_previous_action(self):

        if self.currentAction is not None:

            prev_action = [
                self.currentAction[0] / self.fftSize,
                self.currentAction[1] / self.fftSize
            ]

            if not self.fullObservation:

                prev_action.extend(
                    self.currentObservationCenters
                )

        else:

            action_dim = (
                2 if self.fullObservation
                else 2 + self.observationCenterCount
            )

            prev_action = [0.0] * action_dim

        return torch.tensor(
            prev_action,
            dtype=torch.float32,
            device=self.device
        ).view(1, 1, -1)

    def _get_observation_centers_tensor(self, num_snapshots):

        if self.fullObservation:
            return None

        return torch.tensor(
            self.getObservationCenters(num_snapshots),
            dtype=torch.float32,
            device=self.device
        ).view(1, 1, num_snapshots, 1)

    def _get_cpi_tensor(self):

        return torch.tensor(
            1.0 if self.cpiIndex == 0 else 0.0,
            dtype=torch.float32,
            device=self.device
        ).view(1, 1, 1)

    @torch.no_grad()
    def selectAction(self, eval_mode=False, obs_only=False):

        state_seq_np = np.stack(self.lastPulseStates)

        num_snapshots = len(state_seq_np)

        state_tensor = torch.as_tensor(
            state_seq_np,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0).unsqueeze(0)

        observationCentersTensor = (
            self._get_observation_centers_tensor(num_snapshots)
        )

        prev_action_tensor = self._get_previous_action()

        i_pulse_tensor = self._get_cpi_tensor()

        # Save pre-action hidden state for BPTT
        if not eval_mode:

            self.hiddens.append(
                None if self.hidden is None else (
                    self.hidden[0].detach().clone(),
                    self.hidden[1].detach().clone()
                )
            )

            self.prevActions.append(
                prev_action_tensor.detach()
            )

            self.cpiIndices.append(
                i_pulse_tensor.detach()
            )

            if not self.fullObservation:

                self.observationCenters.append(
                    observationCentersTensor.detach()
                )

            self.txDecisionFlags.append(not obs_only)

        # Actor forward
        output = self.actor(
            state_tensor,
            prev_action_tensor,
            observationCentersTensor,
            i_pulse_tensor,
            self.hidden
        )

        if self.fullObservation:

            (
                tx_mu,
                tx_log_std,
                recurrent_features,
                new_hidden
            ) = output

        else:

            (
                tx_mu,
                tx_log_std,
                obs_mu,
                obs_log_std,
                recurrent_features,
                new_hidden
            ) = output

        self.hidden = (
            new_hidden[0].detach(),
            new_hidden[1].detach()
        )

        # Last recurrent output
        tx_mu = tx_mu[:, -1]

        tx_log_std = torch.clamp(
            tx_log_std[:, -1],
            -3,
            0
        )

        feature = recurrent_features[:, -1].detach()

        # ----------------------------------------------------
        # Observation action
        # ----------------------------------------------------

        if not self.fullObservation:

            obs_mu = obs_mu[:, -1]

            obs_log_std = torch.clamp(
                obs_log_std[:, -1],
                -3,
                0
            )

            obs_std = obs_log_std.exp()

            if eval_mode:

                obs_raw_action = obs_mu

                obs_dist = None

            else:

                obs_dist = NormalWithRNG(
                    obs_mu,
                    obs_std
                )

                obs_raw_action = obs_dist.sample(
                    rng=self.torchRng
                )

            obs_action = torch.tanh(obs_raw_action)

            offsets = obs_action[0]

            self.currentObservationCenters = [
                o.item()
                for o in offsets
            ]

        else:

            obs_raw_action = None
            obs_action = None
            obs_dist = None

        # ----------------------------------------------------
        # TX action
        # ----------------------------------------------------

        tx_dist = None

        if eval_mode:

            tx_raw_action = (
                None if obs_only else tx_mu
            )

        else:

            if not obs_only:

                tx_std = tx_log_std.exp()

                tx_dist = NormalWithRNG(
                    tx_mu,
                    tx_std
                )

                tx_raw_action = tx_dist.sample(
                    rng=self.torchRng
                )

            else:

                tx_raw_action = None

        # ----------------------------------------------------
        # Convert action
        # ----------------------------------------------------

        if not obs_only:

            tx_action = torch.tanh(tx_raw_action)

            center = tx_action[0, 0].item()

            bandwidth = (
                tx_action[0, 1].item() + 1
            ) / 2

            start, stop = self.continuous_action_to_interval(
                center=center,
                bandwidth=bandwidth,
                bandwidthMax=1024
            )

            self.currentAction = (start, stop)

        # ----------------------------------------------------
        # Rollout storage
        # ----------------------------------------------------

        if not eval_mode:

            self.states.append(
                state_tensor.squeeze(0).detach()
            )

            self.features.append(feature)

            # Observation log probability
            if not self.fullObservation:

                obs_log_prob = obs_dist.log_prob(
                    obs_raw_action
                ).sum(dim=-1)

                obs_log_prob -= torch.log(
                    1.0 - obs_action.pow(2) + 1e-6
                ).sum(dim=-1)

                self.obs_log_probs.append(
                    obs_log_prob.detach()
                )

            else:

                self.obs_log_probs.append(
                    torch.zeros(
                        1,
                        device=self.device
                    )
                )

            # TX log probability
            if not obs_only:

                tx_log_prob = tx_dist.log_prob(
                    tx_raw_action
                ).sum(dim=-1)

                tx_log_prob -= torch.log(
                    1.0
                    - torch.tanh(tx_raw_action).pow(2)
                    + 1e-6
                ).sum(dim=-1)

                self.tx_log_probs.append(
                    tx_log_prob.detach()
                )

                stored_action = tx_raw_action

            else:

                self.tx_log_probs.append(
                    torch.zeros(
                        1,
                        device=self.device
                    )
                )

                stored_action = torch.zeros(
                    (1, 2),
                    dtype=torch.float32,
                    device=self.device
                )

            if not self.fullObservation:

                stored_action = torch.cat(
                    [stored_action, obs_raw_action],
                    dim=-1
                )

            self.raw_actions.append(
                stored_action.detach()
            )

        self.action_count += 1

        return self.currentAction

    # BOOTSTRAP
    @torch.no_grad()
    def _get_bootstrap_feature(self):

        state_seq_np = np.stack(self.lastPulseStates)

        num_snapshots = len(state_seq_np)

        state_tensor = torch.as_tensor(
            state_seq_np,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0).unsqueeze(0)

        observation_centers = (
            self._get_observation_centers_tensor(num_snapshots)
        )

        prev_action = self._get_previous_action()

        cpi_indices = self._get_cpi_tensor()

        output = self.actor(
            state_tensor,
            prev_action,
            observation_centers,
            cpi_indices,
            self.hidden
        )

        if self.fullObservation:
            feature = output[2]
        else:
            feature = output[4]

        return feature[:, -1].squeeze(0)

    # REWARD STORAGE
    def store_reward(self, reward, done=False):

        self.rewards.append(float(reward))

        self.dones.append(bool(done))

        if done:
            self.resetHidden()

    def storeAndUpdate(self, done=False):

        if self.eval_mode:
            return

        if not (
            len(self.allRewards) > 0
            and len(self.actionRewards) == 0
            and len(self.pulseRewards) == 0
        ):
            return

        if len(self.rewards) >= len(self.states):
            return

        self.store_reward(
            reward=self.allRewards[-1],
            done=done
        )

        # The shared coordinator handles joint updates.
        self.coordinator.update_if_ready()

    # ACTOR PPO UPDATE
    def _chunk_initial_hidden(
        self,
        usable,
        seq_len,
        device
    ):

        num_seq = usable // seq_len

        hidden_size = self.actor.lstm.hidden_size

        num_layers = self.actor.lstm.num_layers

        h0 = []
        c0 = []

        for sequence_index in range(num_seq):

            rollout_index = sequence_index * seq_len

            stored_hidden = self.hiddens[rollout_index]

            if stored_hidden is None:

                h = torch.zeros(
                    num_layers,
                    1,
                    hidden_size,
                    device=device
                )

                c = torch.zeros(
                    num_layers,
                    1,
                    hidden_size,
                    device=device
                )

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

    def _update_actor(self, advantages, returns):

        device = self.device

        H = len(self.rewards)

        seq_len = self.bptt_chunk

        num_seq = H // seq_len

        if num_seq == 0:
            return

        usable = num_seq * seq_len

        # ----------------------------------------------------
        # Stack data
        # ----------------------------------------------------

        states = torch.cat(
            self.states,
            dim=0
        ).to(device)

        actions = torch.cat(
            self.raw_actions,
            dim=0
        ).to(device)

        prev_actions = torch.cat(
            self.prevActions,
            dim=0
        ).squeeze(1).to(device)

        cpi_indices = torch.cat(
            self.cpiIndices,
            dim=0
        ).squeeze(1).to(device)

        old_tx_log_probs = torch.cat(
            self.tx_log_probs,
            dim=0
        ).to(device)

        old_obs_log_probs = torch.cat(
            self.obs_log_probs,
            dim=0
        ).to(device)

        tx_flags = torch.tensor(
            self.txDecisionFlags,
            dtype=torch.bool,
            device=device
        )

        if not self.fullObservation:

            observation_centers = torch.cat(
                self.observationCenters,
                dim=0
            ).to(device)

        else:

            observation_centers = None

        # ----------------------------------------------------
        # Truncate
        # ----------------------------------------------------

        states = states[:usable]

        actions = actions[:usable]

        prev_actions = prev_actions[:usable]

        cpi_indices = cpi_indices[:usable]

        old_tx_log_probs = old_tx_log_probs[:usable]

        old_obs_log_probs = old_obs_log_probs[:usable]

        advantages = advantages[:usable]

        returns = returns[:usable]

        tx_flags = tx_flags[:usable]

        if not self.fullObservation:

            observation_centers = observation_centers[:usable]

        # ----------------------------------------------------
        # Reshape into recurrent sequences
        # ----------------------------------------------------

        states = states.reshape(
            num_seq,
            seq_len,
            *states.shape[1:]
        )

        actions = actions.reshape(
            num_seq,
            seq_len,
            -1
        )

        prev_actions = prev_actions.reshape(
            num_seq,
            seq_len,
            -1
        )

        cpi_indices = cpi_indices.reshape(
            num_seq,
            seq_len,
            -1
        )

        old_tx_log_probs = old_tx_log_probs.reshape(
            num_seq,
            seq_len
        )

        old_obs_log_probs = old_obs_log_probs.reshape(
            num_seq,
            seq_len
        )

        advantages = advantages.reshape(
            num_seq,
            seq_len
        )

        tx_flags = tx_flags.reshape(
            num_seq,
            seq_len
        )

        if not self.fullObservation:

            observation_centers = observation_centers.reshape(
                num_seq,
                seq_len,
                *observation_centers.shape[1:]
            )

        initial_hidden = self._chunk_initial_hidden(
            usable,
            seq_len,
            device
        )

        tx_actions = actions[:, :, :2]

        if not self.fullObservation:

            obs_actions = actions[:, :, 2:]

        # ----------------------------------------------------
        # PPO optimization
        # ----------------------------------------------------

        for _ in range(self.num_epochs):

            permutation = torch.randperm(
                num_seq,
                device=device
            )

            for start in range(
                0,
                num_seq,
                self.batch_size
            ):

                idx = permutation[
                    start:start + self.batch_size
                ]

                state_batch = states[idx]

                prev_batch = prev_actions[idx]

                cpi_batch = cpi_indices[idx]

                tx_action_batch = tx_actions[idx]

                old_tx_batch = old_tx_log_probs[idx]

                old_obs_batch = old_obs_log_probs[idx]

                adv_batch = advantages[idx]

                tx_mask = tx_flags[idx]

                if not self.fullObservation:

                    obs_action_batch = obs_actions[idx]

                    obs_centers_batch = observation_centers[idx]

                else:

                    obs_centers_batch = None

                hidden_batch = (
                    initial_hidden[0][:, idx, :].contiguous(),
                    initial_hidden[1][:, idx, :].contiguous()
                )

                # Actor forward
                output = self.actor(
                    state_batch,
                    prev_batch,
                    obs_centers_batch,
                    cpi_batch,
                    hidden_batch
                )

                if self.fullObservation:

                    (
                        tx_mu,
                        tx_log_std,
                        _,
                        _
                    ) = output

                else:

                    (
                        tx_mu,
                        tx_log_std,
                        obs_mu,
                        obs_log_std,
                        _,
                        _
                    ) = output

                # ------------------------------------------------
                # TX policy
                # ------------------------------------------------

                tx_log_std = torch.clamp(
                    tx_log_std,
                    -3,
                    0
                )

                tx_dist = NormalWithRNG(
                    tx_mu,
                    tx_log_std.exp()
                )

                new_tx_log_prob = tx_dist.log_prob(
                    tx_action_batch
                ).sum(dim=-1)

                tx_tanh_action = torch.tanh(
                    tx_action_batch
                )

                new_tx_log_prob -= torch.log(
                    1.0 - tx_tanh_action.pow(2) + 1e-6
                ).sum(dim=-1)

                tx_ratio = torch.exp(
                    new_tx_log_prob - old_tx_batch
                )

                tx_surr1 = tx_ratio * adv_batch

                tx_surr2 = torch.clamp(
                    tx_ratio,
                    1.0 - self.clip_eps,
                    1.0 + self.clip_eps
                ) * adv_batch

                tx_loss_per_step = -torch.min(
                    tx_surr1,
                    tx_surr2
                )

                if tx_mask.any():

                    tx_loss = tx_loss_per_step[
                        tx_mask
                    ].mean()

                    tx_entropy = tx_dist.entropy().sum(
                        dim=-1
                    )[tx_mask].mean()

                else:

                    tx_loss = tx_loss_per_step.sum() * 0.0

                    tx_entropy = tx_loss * 0.0

                # ------------------------------------------------
                # Observation policy
                # ------------------------------------------------

                if not self.fullObservation:

                    obs_log_std = torch.clamp(
                        obs_log_std,
                        -3,
                        0
                    )

                    obs_dist = NormalWithRNG(
                        obs_mu,
                        obs_log_std.exp()
                    )

                    new_obs_log_prob = obs_dist.log_prob(
                        obs_action_batch
                    ).sum(dim=-1)

                    obs_tanh_action = torch.tanh(
                        obs_action_batch
                    )

                    new_obs_log_prob -= torch.log(
                        1.0 - obs_tanh_action.pow(2) + 1e-6
                    ).sum(dim=-1)

                    obs_ratio = torch.exp(
                        new_obs_log_prob - old_obs_batch
                    )

                    obs_surr1 = obs_ratio * adv_batch

                    obs_surr2 = torch.clamp(
                        obs_ratio,
                        1.0 - self.clip_eps,
                        1.0 + self.clip_eps
                    ) * adv_batch

                    obs_loss = -torch.min(
                        obs_surr1,
                        obs_surr2
                    ).mean()

                    obs_entropy = obs_dist.entropy().sum(
                        dim=-1
                    ).mean()

                else:

                    obs_loss = tx_loss * 0.0

                    obs_entropy = tx_loss * 0.0

                # ------------------------------------------------
                # Actor loss
                # ------------------------------------------------

                entropy = tx_entropy + obs_entropy

                loss = (
                    tx_loss
                    + obs_loss
                    - self.entropy_coef * entropy
                )

                self.optimizer.zero_grad()

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    0.5
                )

                self.optimizer.step()

        # ----------------------------------------------------
        # Schedulers
        # ----------------------------------------------------

        if self.scheduler is not None:
            self.scheduler.step()

        self.entropy_coef = max(
            self.entropy_coef * self.entropy_decay,
            self.entropy_min
        )

    # ROLLOUT MANAGEMENT
    def _clear_rollout(self):

        self.states.clear()
        self.features.clear()

        self.raw_actions.clear()

        self.tx_log_probs.clear()
        self.obs_log_probs.clear()

        self.rewards.clear()
        self.dones.clear()

        self.hiddens.clear()

        self.prevActions.clear()
        self.observationCenters.clear()
        self.cpiIndices.clear()

        self.txDecisionFlags.clear()

    def discardIncompleteRollout(self):

        self._clear_rollout()

        self.resetHidden()

    def setEvalMode(self):

        self.eval_mode = True

        self.actor.eval()

        self.discardIncompleteRollout()

        self.lastPulseStates.clear()

        self.currentAction = None

        self.currentObservationCenters = (
            [0.0] * self.observationCenterCount
            if not self.fullObservation
            else []
        )

        self.isTransmitting = False

    def setTrainMode(self):

        self.eval_mode = False

        self.actor.train()

        self.discardIncompleteRollout()

        self.lastPulseStates.clear()

        self.currentAction = None

        self.currentObservationCenters = (
            [0.0] * self.observationCenterCount
            if not self.fullObservation
            else []
        )

        self.isTransmitting = False

    def beginEpisode(self):

        super().beginEpisode()

        if self.episode_active:

            raise RuntimeError(
                "beginEpisode() called before the previous episode ended."
            )

        self.discardIncompleteRollout()

        self.lastPulseStates.clear()

        self.currentAction = None

        self.isTransmitting = False

        if not self.fullObservation:

            self.currentObservationCenters = (
                [0.0] * self.observationCenterCount
            )

        else:

            self.currentObservationCenters = []

        self.cpiIndex = 0

        self.episode_active = True

    def endEpisode(self):

        if not self.episode_active:
            return

        self.storeAndUpdate(done=True)

        # Mark the final transition terminal.
        if self.dones:
            self.dones[-1] = True

        # Do not allow an agent to discard a joint rollout
        # while another agent is still finishing its episode.
        if all(
            not agent.episode_active or agent is self
            for agent in self.coordinator.agents
        ):

            # All agents have finished (or this is the last
            # active agent). Discard incomplete joint rollouts.
            self.coordinator.discard_rollouts()

        self.isTransmitting = False

        self.currentAction = None

        self.lastPulseStates.clear()

        self.episode_active = False

        self.episode_count += 1

    # CHECKPOINTS
    def save(self, path):

        checkpoint = {

            "actor_state_dict": self.actor.state_dict(),

            "optimizer_state_dict": self.optimizer.state_dict(),

            "entropy_coef": self.entropy_coef,

            "torch_rng_state": self.torchRng.get_state(),

            "gamma": self.gamma,
            "lam": self.lam,
            "clip_eps": self.clip_eps,

            "fftSize": self.fftSize,
            "cpiLen": self.cpiLen,

            "batch_size": self.batch_size,
            "bptt_chunk": self.bptt_chunk,

            "coordinator_critic_state_dict":
                self.coordinator.critic.state_dict(),

            "coordinator_optimizer_state_dict":
                self.coordinator.optimizer.state_dict(),

            "coordinator_update_count":
                self.coordinator.update_count
        }

        if self.scheduler is not None:

            checkpoint["scheduler_state_dict"] = (
                self.scheduler.state_dict()
            )

        torch.save(checkpoint, path)

    def load(self, path, map_location="cpu"):

        checkpoint = torch.load(
            path,
            map_location=map_location
        )

        self.actor.load_state_dict(
            checkpoint["actor_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        if (
            self.scheduler is not None
            and "scheduler_state_dict" in checkpoint
        ):

            self.scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        self.entropy_coef = checkpoint.get(
            "entropy_coef",
            self.entropy_coef
        )

        self.gamma = checkpoint.get("gamma", self.gamma)

        self.lam = checkpoint.get("lam", self.lam)

        self.clip_eps = checkpoint.get(
            "clip_eps",
            self.clip_eps
        )

        self.batch_size = checkpoint.get(
            "batch_size",
            self.batch_size
        )

        self.bptt_chunk = checkpoint.get(
            "bptt_chunk",
            self.bptt_chunk
        )

        if "torch_rng_state" in checkpoint:

            self.torchRng.set_state(
                checkpoint["torch_rng_state"]
            )

        # Restore shared critic.
        if "coordinator_critic_state_dict" in checkpoint:

            self.coordinator.critic.load_state_dict(
                checkpoint["coordinator_critic_state_dict"]
            )

        if "coordinator_optimizer_state_dict" in checkpoint:

            self.coordinator.optimizer.load_state_dict(
                checkpoint["coordinator_optimizer_state_dict"]
            )

        self.coordinator.update_count = checkpoint.get(
            "coordinator_update_count",
            self.coordinator.update_count
        )

        saved_fft = checkpoint.get("fftSize")

        saved_cpi = checkpoint.get("cpiLen")

        if saved_fft is not None and saved_fft != self.fftSize:

            print(
                f"Warning: checkpoint fftSize={saved_fft} "
                f"but current fftSize={self.fftSize}"
            )

        if saved_cpi is not None and saved_cpi != self.cpiLen:

            print(
                f"Warning: checkpoint cpiLen={saved_cpi} "
                f"but current cpiLen={self.cpiLen}"
            )

        print(f"Loaded MAPPO checkpoint from: {path}")
