"""Centralized-training MAPPO agents for MASS.

Each MAPPOAgent is a normal CognitiveAgent wrapper. Actors are independent;
one MAPPOCoordinator is shared by the team and owns the centralized critic,
joint rollout buffer, reward accumulation, synchronization, and PPO updates.

For each team, create one coordinator and pass it to each agent:
    team = MAPPOCoordinator(num_agents=N, observationSize=OBS_SIZE, ...)
    agents = [MAPPOAgent(agent_index=i, num_agents=N, coordinator=team, ...)
              for i in range(N)]

Agents must share startIndex and iterationsPerAction. Local observations may
be full FFT vectors or fixed-width LIMIT_OBSERVATION windows. The centralized
critic receives all agents' local histories concatenated; no global occupancy
state is required.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from Agents.Util.NormalWithRNG import NormalWithRNG
from Agents.CognitiveAgent import CognitiveAgent


class RecurrentMAPPOActor(nn.Module):
    """Independent recurrent MAPPO actor for one radar."""

    def __init__(
        self,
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
        self.lstm_hidden = lstm_hidden

        self.encoder = RecurrentObservationEncoder(
            observationSize=observationSize,
            spectrum_dim=spectrum_dim,
            lstm_hidden=lstm_hidden,
            action_dim=action_dim,
            num_heads=num_heads,
            num_snapshots=num_snapshots,
            fullObservation=fullObservation
        )

        # Transmission action heads
        self.tx_mu = nn.Linear(lstm_hidden, 2)
        self.tx_log_std = nn.Linear(lstm_hidden, 2)

        # Observation-center action heads
        if not self.fullObservation:
            self.obs_mu = nn.Linear(lstm_hidden, action_dim - 2)
            self.obs_log_std = nn.Linear(lstm_hidden, action_dim - 2)

        self._init_heads()

    def _init_heads(self):

        nn.init.orthogonal_(self.tx_mu.weight, gain=0.01)
        nn.init.zeros_(self.tx_mu.bias)

        nn.init.orthogonal_(self.tx_log_std.weight, gain=0.01)
        nn.init.constant_(self.tx_log_std.bias, -1.5)

        if not self.fullObservation:
            nn.init.orthogonal_(self.obs_mu.weight, gain=0.01)
            nn.init.zeros_(self.obs_mu.bias)

            nn.init.orthogonal_(self.obs_log_std.weight, gain=0.01)
            nn.init.constant_(self.obs_log_std.bias, -1.5)

    def forward(
        self,
        pulse_seq_batch,
        prevAction,
        observationCenters=None,
        cpiIndices=None,
        hidden=None
    ):

        lstm_out, hidden = self.encoder(
            pulse_seq_batch,
            prevAction,
            observationCenters,
            cpiIndices,
            hidden
        )

        tx_mu = self.tx_mu(lstm_out)
        tx_log_std = self.tx_log_std(lstm_out).clamp(-3.0, 1.0)

        if not self.fullObservation:
            obs_mu = self.obs_mu(lstm_out)
            obs_log_std = self.obs_log_std(lstm_out).clamp(-3.0, 1.0)

            return (
                tx_mu,
                tx_log_std,
                obs_mu,
                obs_log_std,
                lstm_out,
                hidden
            )

        return tx_mu, tx_log_std, lstm_out, hidden

class RecurrentObservationEncoder(nn.Module):
    """Recurrent encoder for one radar's observation history."""

    def __init__(
        self,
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
        self.lstm_hidden = lstm_hidden

        extra_features = 1 if fullObservation else 2

        self.input_snapshot_dim = spectrum_dim + extra_features
        self.snapshot_dim = self.input_snapshot_dim

        if self.snapshot_dim % num_heads != 0:
            self.snapshot_dim = (
                (self.snapshot_dim + num_heads - 1) // num_heads
            ) * num_heads

        self.encoded_dim = 2 * self.snapshot_dim

        # Intra-pulse encoder
        self.embedding = nn.Linear(observationSize, spectrum_dim)

        self.snapshot_projection = nn.Linear(
            self.input_snapshot_dim,
            self.snapshot_dim
        )

        self.pos_embedding = nn.Parameter(torch.zeros(1, num_snapshots, self.snapshot_dim))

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
            input_size=self.encoded_dim + self.action_dim + 1,
            hidden_size=lstm_hidden,
            batch_first=True
        )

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
            x = torch.cat([x, observationCenters, time_pos], dim=-1)
        else:
            x = torch.cat([x, time_pos], dim=-1)

        x = self.snapshot_projection(x)
        x = x + self.pos_embedding[:, :x.size(1), :]

        attn_out, _ = self.snapshot_attn(x, x, x)
        x = self.attn_norm(x + attn_out)

        # Attention pooling
        scores = self.snapshot_score(x).squeeze(-1)
        weights = torch.softmax(scores, dim=1)

        attended = torch.sum(x * weights.unsqueeze(-1), dim=1)

        # Sparse-event pooling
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
        pulse_seq_batch:    (B,T,S,observationSize)
        prevAction:         (B,T,action_dim)
        observationCenters:(B,T,S,1), when partially observed
        cpiIndices:         (B,T,1)
        hidden:             LSTM hidden state

        Returns:
            encoded_history: (B,T,lstm_hidden)
            hidden:          updated LSTM hidden state
        """

        B, T, S, num_features = pulse_seq_batch.shape

        pulse_seq_batch = pulse_seq_batch.reshape(B * T, S, num_features)

        if not self.fullObservation:
            observationCenters = observationCenters.reshape(B * T, S, 1)

        encoded = self.encode_pulse(
            pulse_seq_batch,
            observationCenters
        )

        encoded = encoded.reshape(B, T, -1)

        lstmInput = torch.cat(
            [encoded, prevAction, cpiIndices],
            dim=-1
        )

        lstm_out, hidden = self.lstm(lstmInput, hidden)

        return lstm_out, hidden


class CentralizedMAPPOCritic(nn.Module):
    def __init__(
        self,
        num_agents,
        lstm_hidden=64
    ):
        super().__init__()

        joint_dim = num_agents * lstm_hidden

        hidden_dim = 128

        self.value = nn.Sequential(
            nn.Linear(joint_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),

            nn.Linear(hidden_dim // 2, num_agents),
        )

        # Small initial value predictions.
        # nn.init.orthogonal_(self.value.weight, gain=1.0)
        nn.init.constant_(self.value[-1].bias, 0.0)
        nn.init.zeros_(self.value[-1].weight)

    def forward(self, agent_features):
        # (B, T, N, H) -> (B, T, N*H)
        joint_features = agent_features.flatten(start_dim=-2)

        print(
            "Critic input:",
            joint_features.mean().item(),
            joint_features.std().item(),
            joint_features.min().item(),
            joint_features.max().item()
        )

        # (B, T, N)
        return self.value(joint_features)


class MAPPOCoordinator:
    """Shared team state, centralized critic, and joint rollout manager."""

    def __init__(
        self,
        num_agents,
        observationSize=307,
        spectrum_dim=26,
        lstm_hidden=64,
        action_dim=6,
        num_heads=3,
        num_snapshots=20,
        fullObservation=False,
        device="cpu",
        actor_lr=1e-4,
        critic_lr=3e-4,
        gamma=0.9514,
        lam=0.9514,
        clip=0.277,
        entropy_coef=0.04019,
        batch_size=64,
        bptt_chunk=20,
        rollout_length=256,
        epochs=4,
        hidden_dim=128,
        max_grad_norm=0.5,
        seed=None
    ):
        self.num_agents = int(num_agents)
        self.device = torch.device(device)
        self.seed = seed
        self.torchRng = torch.Generator(device=device)
        if seed is not None:
            self.torchRng.manual_seed(seed)

        self.fullObservation = bool(fullObservation)
        self.observationSize = int(observationSize)
        self.spectrum_dim = int(spectrum_dim)
        self.lstm_hidden = int(lstm_hidden)
        self.action_dim = int(action_dim)
        self.num_snapshots = int(num_snapshots)
        self.num_heads = int(num_heads)

        self.gamma = float(gamma)
        self.lam = float(lam)
        self.clip = float(clip)
        self.entropy_coef = float(entropy_coef)

        self.batch_size = int(batch_size)
        self.bptt_chunk = int(bptt_chunk)
        self.rollout_length = int(rollout_length)
        self.epochs = int(epochs)
        self.max_grad_norm = float(max_grad_norm)

        self.critic = CentralizedMAPPOCritic(
            num_agents=self.num_agents,
            lstm_hidden=self.lstm_hidden
        ).to(self.device)

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=critic_lr
        )

        self.agents = {}
        self.actor_lr = float(actor_lr)
        self.actor_optimizers = {}

        self.transitions = []
        self.pending_actions = {}

        self.previous_pending = None

        self.interval_rewards = np.zeros(
            self.num_agents,
            dtype=np.float32
        )

        self.training_updates = 0
        
        self.eval_mode = False
        # Tracks which agents have reached the current episode boundary.
        self.ending_agents = set()

    def register(self, agent):
        idx = int(agent.agent_index)

        if not 0 <= idx < self.num_agents:
            raise ValueError(
                f"Invalid agent index {idx}; expected 0 to {self.num_agents - 1}."
            )

        if idx in self.agents:
            raise ValueError(f"Agent {idx} is already registered.")

        if len(self.agents) > 0:
            reference = next(iter(self.agents.values()))

            if agent.observationSize != reference.observationSize:
                raise ValueError(
                    "All agents must use the same observation size."
                )

        self.agents[idx] = agent

        self.actor_optimizers[idx] = torch.optim.Adam(
            agent.policy.parameters(),
            lr=self.actor_lr
        )
    
    def joint_decision(self, agent):
        idx = int(agent.agent_index)

        if idx in self.pending_actions:
            raise RuntimeError(f"Agent {idx} submitted more than once for a joint decision.")

        # Copy the list so subsequent collection cannot mutate this interval.
        self.pending_actions[idx] = list(agent._pending)

        if len(self.pending_actions) < self.num_agents:
            return

        if len(self.pending_actions) != self.num_agents:
            raise RuntimeError("Invalid joint-decision synchronization state.")

        # Every agent must have contributed the same number of recurrent steps.
        lengths = [
            len(self.pending_actions[i])
            for i in range(self.num_agents)
        ]

        if len(set(lengths)) != 1:
            raise RuntimeError(
                "Agents have different numbers of pulse records in this "
                f"decision interval: {lengths}. The recurrent sequences "
                "cannot be aligned."
            )

        if self.previous_pending is not None:
            self.transitions.append({
                "actor_data": self.previous_pending,
                "rewards": torch.tensor(
                    self.interval_rewards.copy(),
                    dtype=torch.float32
                ),
                "done": torch.zeros(
                    self.num_agents,
                    dtype=torch.float32
                )
            })

            self.interval_rewards.fill(0.0)

            if len(self.transitions) >= self.rollout_length:
                self.update()

        # These records correspond to the interval whose reward will
        # accumulate until the next joint decision.
        self.previous_pending = {
            i: list(self.pending_actions[i])
            for i in range(self.num_agents)
        }

        self.pending_actions.clear()


    def add_reward(self, agent_index, reward):
        self.interval_rewards[agent_index] += float(reward)

    @torch.enable_grad()
    def update(self):
        if self.eval_mode or len(self.transitions) == 0:
            return

        if len(self.agents) != self.num_agents:
            raise RuntimeError(
                f"Expected {self.num_agents} registered agents, "
                f"found {len(self.agents)}."
            )

        # Build recurrent sequences from stored pulse records
        def build_agent_sequence(records, agent_index):
            """
            Convert one agent's pulse records into recurrent input tensors.

            Returns:
                obs:       (1,T,S,F)
                prev:      (1,T,A)
                centers:   (1,T,S,1), or None
                cpi:       (1,T,1)
                hidden:    initial actor hidden state, or None
            """
            if len(records) == 0:
                raise ValueError(f"Agent {agent_index} has an empty recurrent sequence.")

            obs = torch.cat(
                [r["obs"] for r in records],
                dim=0
            ).unsqueeze(0).to(self.device)

            prev = torch.cat(
                [r["prev_action"] for r in records],
                dim=1
            ).to(self.device)

            cpi = torch.cat(
                [r["cpi"] for r in records],
                dim=1
            ).to(self.device)

            if self.fullObservation:
                centers = None
            else:
                centers = torch.cat(
                    [r["observation_centers"] for r in records],
                    dim=1
                ).to(self.device)

            initial_hidden = records[0]["hidden"]

            if initial_hidden is not None:
                initial_hidden = tuple(
                    x.to(self.device)
                    for x in initial_hidden
                )

            return obs, prev, centers, cpi, initial_hidden

        @torch.no_grad()
        def build_bootstrap_features():
            """
            Construct centralized critic features from the agents'
            current lastPulseStates.
            Returns:
                features: (1, 1, N, H)
            """
            next_features = []

            for i in range(self.num_agents):
                agent = self.agents[i]

                # The environment has now stored the resulting state.
                state_seq = agent._get_observation_sequence().unsqueeze(0)
                num_snapshots = state_seq.shape[1]

                # Observation centers.
                if not self.fullObservation:
                    observation_centers = agent.getObservationCenters(num_snapshots)
                    observation_centers = torch.as_tensor(
                        observation_centers,
                        dtype=torch.float32,
                        device=self.device
                    ).view(1, 1, num_snapshots, 1)
                else:
                    observation_centers = None

                # Previous action: the action that produced this next state.
                if agent.currentAction is not None:
                    prev_action = [
                        agent.currentAction[0] / agent.fftSize,
                        agent.currentAction[1] / agent.fftSize,
                    ]
                    if not self.fullObservation:
                        prev_action.extend(float(x) for x in agent.currentObservationCenters)
                else:
                    action_dim = (2 if self.fullObservation else 2 + agent.observationCenterCount)
                    prev_action = [0.0] * action_dim

                prev_action_tensor = torch.as_tensor(
                    prev_action,
                    dtype=torch.float32,
                    device=self.device
                ).view(1, 1, -1)

                # CPI input for the next decision.
                cpi_tensor = torch.tensor(
                    1.0 if agent.cpiIndex == 0 else 0.0,
                    dtype=torch.float32,
                    device=self.device
                ).view(1, 1, 1)

                hidden = agent.hidden

                was_training = agent.policy.training
                agent.policy.eval()

                output = agent.policy(
                    state_seq.unsqueeze(1),
                    prev_action_tensor,
                    observation_centers,
                    cpi_tensor,
                    hidden
                )

                # Both actor variants return actor_feature as the
                # second-to-last output.
                actor_feature = output[-2]

                if was_training:
                    agent.policy.train()

                next_features.append(actor_feature.detach())

            # (1, 1, N, H)
            return torch.stack(next_features, dim=2)

        def build_joint_features(actor_data):
            """
            Assemble synchronized actor features for the centralized critic.

            Returns:
                features: (1,T,N,H)
            """
            agent_features = []

            for i in range(self.num_agents):
                records = actor_data[i]

                if len(records) == 0:
                    raise ValueError(f"Agent {i} has an empty feature sequence.")

                features = torch.cat(
                    [r["actor_feature"] for r in records],
                    dim=1
                ).to(self.device)

                agent_features.append(features)

            lengths = [features.shape[1] for features in agent_features]

            if len(set(lengths)) != 1:
                raise RuntimeError(f"Agent feature sequences are misaligned: {lengths}")

            return torch.stack(agent_features, dim=2)

        # Validate and prepare transitions
        num_transitions = len(self.transitions)

        for t, transition in enumerate(self.transitions):
            if "actor_data" not in transition:
                raise KeyError(f"Transition {t} is missing actor_data.")

            if len(transition["actor_data"]) != self.num_agents:
                raise ValueError(
                    f"Transition {t} does not contain data for "
                    "every agent."
                )

            lengths = [
                len(transition["actor_data"][i])
                for i in range(self.num_agents)
            ]

            if len(set(lengths)) != 1:
                raise ValueError(
                    f"Transition {t} has misaligned agent sequences: "
                    f"{lengths}."
                )

        rewards = torch.stack([
            torch.as_tensor(
                transition["rewards"],
                dtype=torch.float32
            )
            for transition in self.transitions
        ]).to(self.device)

        dones = torch.stack([
            torch.as_tensor(
                transition["done"],
                dtype=torch.float32
            )
            for transition in self.transitions
        ]).to(self.device)

        # Shape: (num_transitions, num_agents)
        if rewards.shape != (num_transitions, self.num_agents):
            raise ValueError(f"Unexpected reward shape: {tuple(rewards.shape)}.")

        # Calculate old critic values and bootstrap value
        self.critic.eval()

        old_values = []

        with torch.no_grad():
            for transition in self.transitions:
                features = build_joint_features(transition["actor_data"])
                values = self.critic(features)
                old_values.append(values[0, -1])

            old_values = torch.stack(old_values)

            # V(s_{t+1}) for each interval.
            next_values = torch.zeros_like(old_values)

            if num_transitions > 1:
                next_values[:-1] = old_values[1:]

            # Bootstrap only if the final transition is nonterminal.
            if not torch.all(dones[-1] == 1.0):
                bootstrap_features = build_bootstrap_features()
                bootstrap_values = self.critic(bootstrap_features)
                next_values[-1] = bootstrap_values[0, -1]

            # Generalized Advantage Estimation
            advantages = torch.zeros_like(rewards)
            gae = torch.zeros(
                self.num_agents,
                dtype=torch.float32,
                device=self.device
            )

            for t in reversed(range(num_transitions)):
                alive = 1.0 - dones[t]
                delta = (rewards[t] + self.gamma * next_values[t] * alive - old_values[t])
                gae = (delta + self.gamma * self.lam * alive * gae)
                advantages[t] = gae

            returns = advantages + old_values
            
            value_mean = old_values.mean(dim=0)
            value_std = old_values.std(dim=0)

            print("\n========== MAPPO TARGET DIAGNOSTICS ==========")

            for i in range(self.num_agents):
                r = returns[:, i]
                a = advantages[:, i]

                print(f"Agent {i + 1}:")
                print(
                    f"  Returns:    mean={r.mean().item():+.5f}, "
                    f"std={r.std(unbiased=False).item():.5f}, "
                    f"min={r.min().item():+.5f}, "
                    f"max={r.max().item():+.5f}"
                )
                print(
                    f"  Advantages: mean={a.mean().item():+.5f}, "
                    f"std={a.std(unbiased=False).item():.5f}, "
                    f"min={a.min().item():+.5f}, "
                    f"max={a.max().item():+.5f}"
                )

            print("==============================================\n")

            print("Critic value means:", value_mean)
            print("Critic value std:", value_std)

            # Normalize independently for each agent.
            adv_mean = advantages.mean(dim=0, keepdim=True)
            adv_std = advantages.std(
                dim=0,
                keepdim=True,
                unbiased=False
            )

            advantages = (advantages - adv_mean) / (adv_std + 1e-8)

        # PPO optimization
        self.critic.train()

        for agent in self.agents.values():
            agent.policy.train()

        for epoch in range(self.epochs):
                
            order = torch.randperm(
                num_transitions,
                generator=self.torchRng,
                device=self.device
            )
            for start in range(0, num_transitions, self.batch_size):

                critic_predictions = []
                critic_targets = []

                ids = order[start:start + self.batch_size].tolist()

                # Clear all gradients before accumulating this minibatch.
                self.critic_optimizer.zero_grad(set_to_none=True)

                for optimizer in self.actor_optimizers.values():
                    optimizer.zero_grad(set_to_none=True)

                total_actor_loss = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=self.device
                )

                total_entropy = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=self.device
                )

                total_value_loss = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=self.device
                )

                # Recurrent actor updates
                for i in range(self.num_agents):
                    actor = self.agents[i].policy

                    agent_actor_loss = torch.zeros(
                        (),
                        dtype=torch.float32,
                        device=self.device
                    )

                    agent_entropy = torch.zeros(
                        (),
                        dtype=torch.float32,
                        device=self.device
                    )

                    valid_tx_count = 0
                    valid_obs_count = 0

                    for t in ids:
                        records = self.transitions[t]["actor_data"][i]
                        (obs, prev, centers, cpi, initial_hidden) = build_agent_sequence(records, i)

                        output = actor(obs, prev, centers, cpi, initial_hidden)

                        if self.fullObservation:
                            tx_mu, tx_log_std, _, _ = output
                            obs_mu = obs_log_std = None
                        else:
                            (tx_mu, tx_log_std, obs_mu, obs_log_std, _, _) = output

                        # Each record is one recurrent timestep.
                        # Remove the batch dimension.
                        tx_mu = tx_mu[0]
                        tx_log_std = tx_log_std[0]

                        # Transmission action PPO loss
                        tx_indices = [
                            j for j, record in enumerate(records)
                            if record["tx_raw_action"] is not None
                        ]

                        if tx_indices:
                            indices = torch.as_tensor(
                                tx_indices,
                                dtype=torch.long,
                                device=self.device
                            )

                            raw_actions = torch.cat([
                                records[j]["tx_raw_action"]
                                for j in tx_indices
                            ], dim=0).to(self.device)

                            old_logp = torch.cat([
                                records[j]["tx_log_prob"]
                                for j in tx_indices
                            ], dim=0).to(self.device).reshape(-1)

                            tx_dist = NormalWithRNG(
                                tx_mu[indices],
                                tx_log_std[indices].exp()
                            )

                            squashed_actions = torch.tanh(raw_actions)

                            new_logp = (
                                tx_dist.log_prob(raw_actions)
                                - torch.log(
                                    1.0 - squashed_actions.square() + 1e-6
                                )
                            ).sum(dim=-1)

                            ratio = torch.exp(new_logp - old_logp)

                            adv = advantages[t, i].expand_as(ratio)

                            surrogate1 = ratio * adv

                            surrogate2 = (
                                torch.clamp(
                                    ratio,
                                    1.0 - self.clip,
                                    1.0 + self.clip
                                ) * adv
                            )

                            tx_loss = -torch.minimum(
                                surrogate1,
                                surrogate2
                            ).mean()

                            agent_actor_loss += tx_loss
                            agent_entropy += (tx_dist.entropy().sum(dim=-1).mean())

                            valid_tx_count += 1

                        # Observation-center action PPO loss
                        if not self.fullObservation:
                            obs_mu_t = obs_mu[0]
                            obs_log_std_t = obs_log_std[0]

                            obs_indices = [
                                j for j, record in enumerate(records)
                                if record["obs_raw_action"] is not None
                            ]

                            if obs_indices:
                                indices = torch.as_tensor(
                                    obs_indices,
                                    dtype=torch.long,
                                    device=self.device
                                )

                                raw_actions = torch.cat([
                                    records[j]["obs_raw_action"]
                                    for j in obs_indices
                                ], dim=0).to(self.device)

                                old_logp = torch.cat([
                                    records[j]["obs_log_prob"]
                                    for j in obs_indices
                                ], dim=0).to(self.device).reshape(-1)

                                obs_dist = NormalWithRNG(
                                    obs_mu_t[indices],
                                    obs_log_std_t[indices].exp()
                                )

                                squashed_actions = torch.tanh(raw_actions)

                                new_logp = (
                                    obs_dist.log_prob(raw_actions)
                                    - torch.log(
                                        1.0 - squashed_actions.square() + 1e-6
                                    )
                                ).sum(dim=-1)

                                ratio = torch.exp(new_logp - old_logp)

                                # The observation-center actions are
                                # associated with the same interval reward.
                                adv = advantages[t, i].expand_as(ratio)

                                surrogate1 = ratio * adv

                                surrogate2 = (
                                    torch.clamp(
                                        ratio,
                                        1.0 - self.clip,
                                        1.0 + self.clip
                                    ) * adv
                                )

                                obs_loss = -torch.minimum(
                                    surrogate1,
                                    surrogate2
                                ).mean()

                                agent_actor_loss += obs_loss
                                agent_entropy += (obs_dist.entropy().sum(dim=-1).mean())

                                valid_obs_count += 1

                    # Average over intervals containing the relevant actions.
                    num_valid = valid_tx_count + valid_obs_count

                    if num_valid > 0:
                        agent_actor_loss = (agent_actor_loss / num_valid)
                        agent_entropy = (agent_entropy / num_valid)
                        total_actor_loss += (agent_actor_loss / self.num_agents)
                        total_entropy += (agent_entropy / self.num_agents)

                # Centralized critic update
                for t in ids:
                    transition = self.transitions[t]

                    features = build_joint_features(transition["actor_data"])

                    predicted_values = self.critic(features)

                    # One value estimate per agent at the final
                    # timestep of the recurrent interval.
                    predicted = predicted_values[0, -1]

                    target = returns[t]

                    critic_predictions.append(predicted.detach())
                    critic_targets.append(target.detach())

                    total_value_loss += F.mse_loss(
                        predicted,
                        target
                    )

                total_value_loss /= len(ids)

                # Combined MAPPO loss
                loss = (
                    total_actor_loss
                    + 0.5 * total_value_loss
                    - self.entropy_coef * total_entropy
                )

                loss.backward()

                # Clip critic gradients.
                critic_grad_norm = nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    self.max_grad_norm
                )

                # Clip each independent actor's gradients.
                for i in range(self.num_agents):
                    nn.utils.clip_grad_norm_(
                        self.agents[i].policy.parameters(),
                        self.max_grad_norm
                    )

                with torch.no_grad():
                    param_norm = torch.sqrt(sum(
                        torch.sum(p ** 2)
                        for p in self.critic.parameters()
                    ))
                print(f"Critic parameter norm: {param_norm.item():.6f}")

                with torch.no_grad():
                    print(
                        "Critic weight norm:",
                        self.critic.value[-1].weight.norm().item()
                    )
                    print(
                        "Critic bias:",
                        self.critic.value[-1].bias.detach().cpu().numpy()
                    )
                    print(
                        "Critic weight max:",
                        self.critic.value[-1].weight.abs().max().item()
                    )

                # Apply updates.
                self.critic_optimizer.step()

                with torch.no_grad():
                    print(
                        "Critic weight norm:",
                        self.critic.value[-1].weight.norm().item()
                    )
                    print(
                        "Critic bias:",
                        self.critic.value[-1].bias.detach().cpu().numpy()
                    )
                    print(
                        "Critic weight max:",
                        self.critic.value[-1].weight.abs().max().item()
                    )
                
                with torch.no_grad():
                    param_norm = torch.sqrt(sum(
                        torch.sum(p ** 2)
                        for p in self.critic.parameters()
                    ))
                print(f"Critic parameter norm: {param_norm.item():.6f}")
                print(
                    f"Critic grad norm (pre-clip): {critic_grad_norm.item():.6f}, "
                    f"LR: {self.critic_optimizer.param_groups[0]['lr']:.2e}"
                )

                for optimizer in self.actor_optimizers.values():
                    optimizer.step()

                with torch.no_grad():
                    predictions = torch.stack(critic_predictions)
                    targets = torch.stack(critic_targets)

                    print("\n========== CRITIC FIT ==========")

                    for i in range(self.num_agents):
                        pred = predictions[:, i]
                        target = targets[:, i]

                        var_target = target.var(unbiased=False)
                        var_error = (target - pred).var(unbiased=False)

                        ev = 1.0 - var_error / (var_target + 1e-8)

                        mse = (pred - target).pow(2).mean()

                        print(
                            f"Agent {i + 1}: "
                            f"Prediction mean={pred.mean().item():+.5f}, "
                            f"Prediction std={pred.std(unbiased=False).item():.5f}, "
                            f"Target mean={target.mean().item():+.5f}, "
                            f"Target std={target.std(unbiased=False).item():.5f}, "
                            f"MSE={mse.item():.6f}, "
                            f"EV={ev.item():+.4f}"
                        )

                    print("================================\n")

        # Finish update
        self.transitions.clear()
        self.training_updates += 1

        self.critic.train()

        for agent in self.agents.values():
            agent.policy.train()
            agent.hidden = None

    def setEvalMode(self):
        self.eval_mode = True
        self.critic.eval()
        for agent in self.agents.values():
            agent.policy.eval()


    def setTrainMode(self):
        self.eval_mode = False
        self.critic.train()
        for agent in self.agents.values():
            agent.policy.train()


    def end_episode(self, agent_index):
        """
        Register one agent's episode completion.

        Commit the final joint transition with done=1 only after every
        agent has completed the episode.
        """

        agent_index = int(agent_index)

        if not 0 <= agent_index < self.num_agents:
            raise ValueError(f"Invalid agent index: {agent_index}")

        if agent_index in self.ending_agents:
            raise RuntimeError(
                f"Agent {agent_index} ended the same episode more than once."
            )

        self.ending_agents.add(agent_index)

        # Wait until every agent reaches the episode boundary.
        if len(self.ending_agents) < self.num_agents:
            return

        if len(self.ending_agents) != self.num_agents:
            raise RuntimeError("Invalid episode synchronization state.")

        # No agent should be halfway through submitting a joint decision.
        if self.pending_actions:
            raise RuntimeError(
                "Cannot finish MAPPO episode: a joint decision is incomplete. "
                f"Pending agents: {sorted(self.pending_actions.keys())}"
            )

        if not self.eval_mode:

            # Commit the final transition.
            if self.previous_pending is not None:
                self.transitions.append({
                    "actor_data": self.previous_pending,
                    "rewards": torch.tensor(
                        self.interval_rewards.copy(),
                        dtype=torch.float32
                    ),
                    "done": torch.ones(
                        self.num_agents,
                        dtype=torch.float32
                    )
                })

            elif np.any(self.interval_rewards != 0.0):
                raise RuntimeError(
                    "Episode ended with accumulated rewards but no pending "
                    "joint transition."
                )

            # Clear the completed episode's pending transition state.
            self.previous_pending = None
            self.interval_rewards.fill(0.0)

            # Flush any remaining transitions, even if the rollout is shorter
            # than rollout_length. The final transition has done=1.
            if self.transitions:
                self.update()

        else:
            # Evaluation should not modify the training rollout.
            self.previous_pending = None
            self.interval_rewards.fill(0.0)
            self.pending_actions.clear()

        # Release the episode synchronization barrier.
        self.ending_agents.clear()

    def save(self, path):
        torch.save({
            "num_agents": self.num_agents,
            "observation_size": self.observationSize,
            "critic": self.critic.state_dict(),
            "actors": {str(i): self.agents[i].policy.state_dict()
                       for i in range(self.num_agents)},
            "training_updates": self.training_updates
        }, path)

    def load(self, path, map_location=None):
        state = torch.load(path, map_location=map_location or self.device,
                           weights_only=False)
        if state["num_agents"] != self.num_agents or state["observation_size"] != self.observationSize:
            raise ValueError("MAPPO checkpoint dimensions do not match this team.")
        self.critic.load_state_dict(state["critic"])
        for i in range(self.num_agents):
            self.agents[i].policy.load_state_dict(state["actors"][str(i)])
        self.training_updates = int(state.get("training_updates", 0))

class MAPPOAgent(CognitiveAgent):
    def __init__(
        self,
        currentAction=None,
        fftSize=1024,
        observationSize=307,
        cpiLen=256,
        iterationsPerPulse=20,
        observationCenterCount=4,
        device="cpu",
        spectrum_dim=26,
        lstm_hidden=64,
        seed=None,
        startIndex=0,
        binSize=10.24,
        startingFrequency=2400,
        pulsesPerAction=1,
        fullObservation=False,
        coordinator=None,
        agent_index=0,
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
            fullObservation=fullObservation,
        )

        if coordinator is None:
            raise ValueError("MAPPOAgent requires a shared MAPPOCoordinator.")

        self.agent_index = int(agent_index)
        self.coordinator = coordinator
        self.trainer = coordinator

        self.device = torch.device(device)
        self.observationSize = int(observationSize)
        self.fftSize = int(fftSize)
        self.fullObservation = bool(fullObservation)

        self.policy = RecurrentMAPPOActor(
            observationSize=self.observationSize,
            spectrum_dim=spectrum_dim,
            lstm_hidden=lstm_hidden,
            action_dim=(
                2 if self.fullObservation
                else 2 + observationCenterCount
            ),
            num_heads=3,
            num_snapshots=iterationsPerPulse,
            fullObservation=self.fullObservation,
        ).to(self.device)

        # Actor-local recurrent state.
        self.hidden = None

        # A private generator for this actor.
        self.torchRng = torch.Generator(device=self.device)
        if seed is not None:
            self.torchRng.manual_seed(int(seed))

        # MAPPO rollout state. No PPO buffers.
        self._mappo_pending_pulses = []
        self._pending = None

        self.eval_mode = False
        self.action_count = 0

        # Keep any diagnostics configuration/initialization that your
        # current PPOAgent constructor was providing.
        # For example: self.log_every = ...

        self.coordinator.register(self)

        self.action_count = 0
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
            "obs_log_prob": [],
        }

    def setEvalMode(self):
        self.eval_mode = True
        self.policy.eval()
        self.hidden = None
        self.coordinator.setEvalMode()


    def setTrainMode(self):
        self.eval_mode = False
        self.policy.train()
        self.hidden = None
        self.coordinator.setTrainMode()


    def beginEpisode(self):
        # Preserve CognitiveAgent's environment/observation reset behavior.
        super().beginEpisode()

        self.hidden = None
        self._mappo_pending_pulses.clear()
        self._pending = None
        self.interval_reward = 0.0


    def endEpisode(self):
        # The coordinator must see every agent's episode boundary before it
        # commits the final joint transition.
        self.coordinator.end_episode(self.agent_index)

        self.hidden = None
        self._mappo_pending_pulses.clear()
        self._pending = None

    @torch.no_grad()
    def selectAction(self, eval_mode=False, obs_only=False):
        # Local observation
        state_seq = self._get_observation_sequence().unsqueeze(0)
        num_snapshots = state_seq.shape[1]

        if not self.fullObservation:
            observationCenters = self.getObservationCenters(num_snapshots)
            observationCenters = torch.as_tensor(
                observationCenters,
                dtype=torch.float32,
                device=self.device
            ).view(1, 1, num_snapshots, 1)
        else:
            observationCenters = None

        # Previous action
        if self.currentAction is not None:
            prev_action = [
                self.currentAction[0] / self.fftSize,
                self.currentAction[1] / self.fftSize,
            ]
            if not self.fullObservation:
                prev_action.extend(float(x) for x in self.currentObservationCenters)
        else:
            action_dim = (
                2 if self.fullObservation
                else 2 + self.observationCenterCount
            )
            prev_action = [0.0] * action_dim

        prev_action_tensor = torch.as_tensor(
            prev_action,
            dtype=torch.float32,
            device=self.device
        ).view(1, 1, -1)

        # CPI input
        i_pulse_tensor = torch.tensor(
            1.0 if self.cpiIndex == 0 else 0.0,
            dtype=torch.float32,
            device=self.device
        ).view(1, 1, 1)

        # Save hidden state BEFORE the forward pass.
        hidden_in = None if self.hidden is None else (
            self.hidden[0].detach().clone(),
            self.hidden[1].detach().clone()
        )

        # Policy forward pass
        self.policy.eval() if self.eval_mode else self.policy.train()

        
        policy_output = self.policy(
            state_seq.unsqueeze(1),
            prev_action_tensor,
            observationCenters,
            i_pulse_tensor,
            self.hidden
        )

        if self.fullObservation:
            tx_mu, tx_log_std, actor_feature, new_hidden = policy_output
            obs_mu = obs_log_std = None
        else:
            (
                tx_mu,
                tx_log_std,
                obs_mu,
                obs_log_std, 
                actor_feature,
                new_hidden
            ) = policy_output

        self.hidden = (
            new_hidden[0].detach(),
            new_hidden[1].detach()
        )

        # This actor has one decision timestep per call.
        tx_mu = tx_mu[:, -1]
        tx_log_std = tx_log_std[:, -1]

        # Observation-center policy
        obs_raw_action = None
        obs_action = None
        obs_log_prob = None

        if not self.fullObservation:
            obs_mu = obs_mu[:, -1]
            obs_log_std = obs_log_std[:, -1]
            obs_std = obs_log_std.exp()

            if self.eval_mode:
                obs_raw_action = obs_mu
            else:
                obs_raw_action = (
                    obs_mu
                    + obs_std * torch.randn(
                        obs_mu.shape,
                        dtype=obs_mu.dtype,
                        device=obs_mu.device,
                        generator=self.torchRng
                    )
                )

            obs_dist = NormalWithRNG(obs_mu, obs_std)
            obs_action = torch.tanh(obs_raw_action)

            if not self.eval_mode:
                obs_log_prob = (
                    obs_dist.log_prob(obs_raw_action)
                    - torch.log(
                        1.0 - obs_action.square() + 1e-6
                    )
                ).sum(dim=-1)

            self.currentObservationCenters = [x.item() for x in obs_action[0]]

        # Transmission policy
        tx_raw_action = None
        tx_action = None
        tx_log_prob = None

        if not obs_only:
            tx_std = tx_log_std.exp()
            tx_dist = NormalWithRNG(tx_mu, tx_std)

            if self.eval_mode:
                tx_raw_action = tx_mu
            else:
                tx_raw_action = (
                    tx_mu
                    + tx_std * torch.randn(
                        tx_mu.shape,
                        dtype=tx_mu.dtype,
                        device=tx_mu.device,
                        generator=self.torchRng
                    )
                )

            # Both center and bandwidth are normalized to [-1, 1].
            tx_action = torch.tanh(tx_raw_action)

            if not self.eval_mode:
                tx_log_prob = (
                    tx_dist.log_prob(tx_raw_action)
                    - torch.log(
                        1.0 - tx_action.square() + 1e-6
                    )
                ).sum(dim=-1)

            center = tx_action[0, 0].item()

            bandwidth = (tx_action[0, 1].item() + 1.0) / 2.0

            self.currentAction = self.continuous_action_to_interval(
                center=center,
                bandwidth=bandwidth,
                bandwidthMin=102,
                bandwidthMax=self.fftSize
            )

        # Diagnostics
        self._record_policy_diagnostics(
            tx_mu=tx_mu,
            tx_log_std=tx_log_std,
            tx_action=tx_action,
            obs_mu=obs_mu,
            obs_log_std=obs_log_std,
            obs_action=obs_action,
            value=None
        )

        # MAPPO rollout storage
        if not self.eval_mode:
            pulse_record = {
                "obs": state_seq.detach().cpu(),
                "prev_action": prev_action_tensor.detach().cpu(),
                "observation_centers": (
                    observationCenters.detach().cpu()
                    if observationCenters is not None else None
                ),
                "cpi": i_pulse_tensor.detach().cpu(),

                # Initial hidden state for recurrent training.
                "hidden": (
                    tuple(x.detach().cpu() for x in hidden_in)
                    if hidden_in is not None else None
                ),

                "actor_feature": actor_feature.detach().cpu(),

                # Transmission action and its old log probability.
                "tx_raw_action": (
                    tx_raw_action.detach().cpu()
                    if tx_raw_action is not None else None
                ),
                "tx_log_prob": (
                    tx_log_prob.detach().cpu()
                    if tx_log_prob is not None else None
                ),

                # Observation-center action and its old log probability.
                "obs_raw_action": (
                    obs_raw_action.detach().cpu()
                    if obs_raw_action is not None else None
                ),
                "obs_log_prob": (
                    obs_log_prob.detach().cpu()
                    if obs_log_prob is not None else None
                ),

                "obs_only": bool(obs_only)
            }
            self._mappo_pending_pulses.append(pulse_record)

        self.action_count += 1

        if self.action_count % self.log_every == 0:
            self._flush_policy_diagnostics()

        return self.currentAction

    def _get_observation_sequence(self):
        states = np.stack(self.lastPulseStates).astype(np.float32)

        return torch.as_tensor(
            states,
            dtype=torch.float32,
            device=self.device
        )

    def store_reward(self, reward, done=False):
        self.interval_reward += float(reward)
        self.coordinator.add_reward(self.agent_index, reward)

        if done:
            self.hidden = None

    def storeAndUpdate(self, done=False):
        if (self.eval_mode 
                or not (len(self.allRewards) > 0 
                    and len(self.actionRewards) == 0 
                    and len(self.pulseRewards) == 0)):
            return
        
        self.store_reward(reward=self.allRewards[-1], done=done)

        # Only a genuine transmission decision completes a joint decision.
        self._pending = list(self._mappo_pending_pulses)
        try:
            self.coordinator.joint_decision(self)
        finally:
            self._mappo_pending_pulses.clear()
            self._pending = None

    def update(self):
        if not self.eval_mode:
            self.coordinator.update()

    def save(self, path): 
        pass

    def load(self, path, map_location=None):
        pass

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
        print(f"PPO diagnostics @ {self.action_count:,} actions")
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
            saturation = ((values.abs() > 0.95).float().mean().item())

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

        # ------------------------------------------------
        # Log probabilities
        # ------------------------------------------------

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
        lr = self.coordinator.actor_optimizers[self.agent_index].param_groups[0]["lr"]

        print(
            f"LR={lr:.3e} "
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
                tensors.append(
                    torch.tensor([value], dtype=torch.float32)
                )

        x = torch.cat(tensors)

        return {
            "mean": x.mean().item(),
            "std": x.std(unbiased=False).item(),
            "min": x.min().item(),
            "max": x.max().item(),
        }


    def _flush_update_diagnostics(self):
        print("\n" + "=" * 90)
        print(
            f"PPO diagnostics @ {self.action_count:,} actions"
        )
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
        lr = self.coordinator.actor_optimizers[self.agent_index].param_groups[0]["lr"]

        print("\n[OPTIMIZER]")
        print(f"Learning rate       {lr:.6e}")
        print("=" * 90 + "\n")

        for key in self._update_diag:
            self._update_diag[key].clear()

        while self.next_log_action <= self.action_count:
            self.next_log_action += self.log_every