from Agents.DDRQN.SpectrumDDRQN import SpectrumDDRQN
from Agents.DDRQN.ReplayBuffer import ReplayBuffer
import torch
import torch.nn as nn
import numpy as np
from Agents.CognitiveAgent import CognitiveAgent

class DDRQNAgent(CognitiveAgent):
    def __init__(
            self, 
            actionList, 
            currentAction=None, 
            fftSize=1024, 
            observationSize=300, 
            seed=0, 
            cpiLen=256, 
            iterationsPerPulse=20, 
            observationCenterCount=3, 
            device="cpu",
            epsilon=1.0, 
            gamma=0.9, 
            lr=1e-4, 
            batch_size=32,
            startIndex=0,
            binSize=10.24, 
            startingFrequency=2400,
            pulsesPerAction=1, 
            fullObservation=False,
            spectrum_dim=26,
            num_heads=3,
            lstm_hidden=64
            ):
        super().__init__(currentAction=currentAction, fftSize=fftSize, cpiLen=cpiLen, 
                        iterationsPerPulse=iterationsPerPulse, observationCenterCount=observationCenterCount, 
                        startIndex=startIndex, binSize=binSize, startingFrequency=startingFrequency,
                        pulsesPerAction=pulsesPerAction, fullObservation=fullObservation)
        
        self.DQN_ACTIONS = actionList
        self.lr = lr
        self.device = device
        self.observationSize = observationSize

        self.policy = SpectrumDDRQN(
            observationSize=observationSize, 
            spectrum_dim=spectrum_dim,
            num_snapshots=iterationsPerPulse,
            num_heads=num_heads,
            action_dim=(2 if fullObservation else 2 + observationCenterCount), 
            lstm_hidden=lstm_hidden,
            q_state_count=len(actionList),
            fullObservation=fullObservation
        ).to(device)
        self.target = SpectrumDDRQN(
            observationSize=observationSize, 
            spectrum_dim=spectrum_dim,
            num_snapshots=iterationsPerPulse,
            num_heads=num_heads,
            action_dim=(2 if fullObservation else 2 + observationCenterCount), 
            lstm_hidden=lstm_hidden,
            q_state_count=len(actionList),
            fullObservation=fullObservation
        ).to(device)
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()
        for param in self.target.parameters():
            param.requires_grad = False

        self.buffer = ReplayBuffer()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

        self.epsilon = epsilon
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9995
        self.gamma = gamma
        self.batch_size=batch_size
        self.state_t = None
        self.observationCenters_t = None
        self.prev_action_t = None
        self.cpi_t = None
        self.action_idx = None
        self.rng = np.random.default_rng(seed)
        self.hidden = None
        self.eval_mode = False
        self.episode_active = False

        self.learning_starts = 1000
        self.train_frequency = 8
        self.action_counter = 0

    def selectAction(self, eval_mode, obs_only=False):

        state_np = np.stack(self.lastPulseStates).astype(np.uint8)
        num_snapshots = len(state_np)

        self.state_t = state_np.copy()

        state_tensor = torch.as_tensor(
            state_np,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0).unsqueeze(0)
        

        if self.fullObservation:
            self.observationCenters_t = None
            center_tensor = None
        else:
            observationCenters = self.getObservationCenters(num_snapshots)

            self.observationCenters_t = np.asarray(
                observationCenters,
                dtype=np.float32
            )
            center_tensor = torch.tensor(
                self.observationCenters_t,
                dtype=torch.float32,
                device=self.device
            ).view(1, num_snapshots, 1)


        # Previous action
        if self.currentAction is not None:
            prev_action = [
                self.currentAction[0] / self.fftSize,
                self.currentAction[1] / self.fftSize,
            ]
            if not self.fullObservation:
                prev_action.extend(
                    obs_center
                    for obs_center in self.currentObservationCenters
                )
        else:
            action_dim = (
                2
                if self.fullObservation
                else 2 + self.observationCenterCount
            )
            prev_action = [0.0] * action_dim
        self.prev_action_t = np.asarray(prev_action, dtype=np.float32)
        prev_action_tensor = torch.tensor(
            prev_action,
            dtype=torch.float32,
            device=self.device
        ).view(1, 1, -1)

        # CPI index
        cpi_np = np.asarray(
            [1.0 if self.cpiIndex == 0 else 0.0],
            dtype=np.float32
        )
        self.cpi_t = cpi_np.copy()
        cpi_tensor = torch.tensor(
            cpi_np,
            dtype=torch.float32,
            device=self.device
        ).view(1, 1, 1)

        if obs_only:
            if self.fullObservation:
                self.currentObservationCenters = None
                return

            # Observation-only decision: keep the current TX action fixed.
            if self.currentAction == None:
                return
            current_start, current_stop = self.currentAction

            # Find all joint actions that use the current TX action.
            valid_indices = [
                i
                for i, (start, stop, _) in enumerate(self.DQN_ACTIONS)
                if start == current_start and stop == current_stop
            ]

            if len(valid_indices) == 0:
                raise RuntimeError(
                    f"No DQN actions found for current TX action "
                    f"({current_start}, {current_stop})."
                )

            # Evaluate Q-values
            with torch.no_grad():
                q, next_hidden = self.policy(
                    pulse_seq_batch=state_tensor,
                    prevAction=prev_action_tensor,
                    observationCenters=center_tensor,
                    cpiIndices=cpi_tensor,
                    hidden=self.hidden
                )[0]

            # Restrict choices to actions with the current TX action.
            valid_q = q[valid_indices]

            # ε-greedy over observation choices only.
            if not eval_mode and self.rng.random() < self.epsilon:
                local_idx = self.rng.integers(len(valid_indices))
            else:
                local_idx = valid_q.argmax().item()

            self.action_idx = valid_indices[local_idx]
        else: # Normal TX + observation decision
            with torch.no_grad():
                q_values, next_hidden = self.policy(
                    pulse_seq_batch=state_tensor,
                    prevAction=prev_action_tensor,
                    observationCenters=center_tensor,
                    cpiIndices=cpi_tensor,
                    hidden=self.hidden
                )
                q = q_values[0, -1]

                self.action_idx = q.argmax().item()
                self.hidden = tuple(
                    h.detach() for h in next_hidden
                )
            if (not eval_mode and self.rng.random() < self.epsilon):
                self.action_idx = self.rng.integers(len(self.DQN_ACTIONS))     

        # Decode selected action
        if not self.fullObservation:
            start, stop, observationCenterBins = self.DQN_ACTIONS[self.action_idx]
            self.currentObservationCenters = [
                self.binToNormalized(center, self.observationSize)
                for center in observationCenterBins
            ]
        else:
            start, stop = self.DQN_ACTIONS[self.action_idx]
        # TX action
        if not obs_only:
            self.currentAction = (start, stop)

    def train_step(self):
        if self.eval_mode:
            return
        
        batch = self.buffer.sample(
            self.batch_size,
            device=self.device,
            rng=self.rng
        )

        if batch is None:
            return

        # Current-state sequences
        s = batch["s"]                         # (B, L, S, F)
        centers = batch["centers"]             # (B, L, S, 1)
        prev_action = batch["prev_action"]     # (B, L, A)
        cpi = batch["cpi"]                     # (B, L, 1)

        # Transition information
        actions = batch["a"]                   # (B, L)
        rewards = batch["r"]                   # (B, L)
        dones = batch["done"]                  # (B, L)

        # Next-state sequences
        s_next = batch["s_next"]
        centers_next = batch["centers_next"]
        prev_action_next = batch["prev_action_next"]
        cpi_next = batch["cpi_next"]

        # Combine current and next states
        combined_states = torch.cat([s, s_next], dim=0)
        combined_prev_actions = torch.cat([prev_action, prev_action_next], dim=0)
        combined_cpi = torch.cat([cpi, cpi_next], dim=0)

        if self.fullObservation:
            combined_centers = None
            centers_next = None
        else:
            combined_centers = torch.cat([centers, centers_next], dim=0)

        # Single online forward pass
        combined_q, _ = self.policy(
            pulse_seq_batch=combined_states,
            prevAction=combined_prev_actions,
            observationCenters=combined_centers,
            cpiIndices=combined_cpi,
            hidden=None
        )

        q_values, next_q_online = combined_q.chunk(2, dim=0)

        # Select Q(s_t, a_t)
        q = q_values.gather(
            dim=-1,
            index=actions.unsqueeze(-1)
        ).squeeze(-1)

        # Double DQN target
        with torch.no_grad():
            next_actions = next_q_online.argmax(dim=-1, keepdim=True)

            next_q_target, _ = self.target(
                pulse_seq_batch=s_next,
                prevAction=prev_action_next,
                observationCenters=centers_next,
                cpiIndices=cpi_next,
                hidden=None
            )

            next_q = next_q_target.gather(
                dim=-1,
                index=next_actions
            ).squeeze(-1)

            target = rewards + self.gamma * (1.0 - dones) * next_q

        # Optimize
        loss = nn.SmoothL1Loss()(q, target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy.parameters(),
            max_norm=1.0
        )

        self.optimizer.step()

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )
    
    def storeAndUpdate(self, done=False):
        if self.eval_mode:
            return
        if (
            self.state_t is not None
            and self.action_idx is not None
            and len(self.allRewards) > 0
            and len(self.actionRewards) == 0
            and len(self.pulseRewards) == 0
        ):

            state_next = np.stack(self.lastPulseStates).astype(np.uint8)
    
            if self.fullObservation:
                centers_next = None
            else:
                observationCenters = self.getObservationCenters(len(self.lastPulseStates))
                centers_next = np.asarray(
                    observationCenters,
                    dtype=np.float32
                )
    
            # Previous action
            if self.currentAction is not None:
                prev_action = [
                    self.currentAction[0] / self.fftSize,
                    self.currentAction[1] / self.fftSize,
                ]
                if not self.fullObservation:
                    prev_action.extend(
                        obs_center
                        for obs_center in self.currentObservationCenters
                    )
            else:
                action_dim = (
                    2
                    if self.fullObservation
                    else 2 + self.observationCenterCount
                )
                prev_action = [0.0] * action_dim
            prev_action_next = np.asarray(prev_action, dtype=np.float32)
    
            cpi_next = np.asarray(
                [1.0 if self.cpiIndex == 0 else 0.0],
                dtype=np.float32
            )

            self.buffer.push(
                self.state_t,
                self.observationCenters_t,
                self.prev_action_t,
                self.cpi_t,
                self.action_idx,
                self.allRewards[-1],
                state_next,
                centers_next,
                prev_action_next,
                cpi_next,
                done
            )

            self.action_counter += 1

            if (self.action_counter >= self.learning_starts and self.action_counter % self.train_frequency == 0):
                self.train_step()

            if done:
                self.resetHidden()

            # Clear the pending transition so it cannot be stored twice.
            self.state_t = None
            self.observationCenters_t = None
            self.prev_action_t = None
            self.cpi_t = None
            self.action_idx = None

        actionCount = len(self.allActions)

        if actionCount > 0 and actionCount % 1000 == 0:
            self.target.load_state_dict(self.policy.state_dict())

    def resetHidden(self):
        self.hidden = None


    def setEvalMode(self):
        self.eval_mode = True
        self.policy.eval()
        self.target.eval()
        self.resetHidden()

    def setTrainMode(self):
        self.eval_mode = False
        self.policy.train()
        self.resetHidden()

    def beginEpisode(self):
        """Start a new independent recording segment."""
        if self.episode_active:
            raise RuntimeError("Cannot begin a new episode before ending the previous one.")
        super().beginEpisode()
        self.resetHidden()
        self.state_t = None
        self.observationCenters_t = None
        self.prev_action_t = None
        self.cpi_t = None
        self.action_idx = None
        self.lastPulseStates.clear()
        self.currentAction = None
        self.isTransmitting = False
        if not self.fullObservation:
            self.currentObservationCenters = [0.0] * self.observationCenterCount
        else:
            self.currentObservationCenters = None
        self.episode_active = True

    def endEpisode(self):
        """Finish an independent recording segment."""
        if not self.episode_active:
            return
        self.resetHidden()
        if self.buffer.buffer:
            self.buffer.buffer[-1]["done"] = 1.0
        self.state_t = None
        self.observationCenters_t = None
        self.prev_action_t = None
        self.cpi_t = None
        self.action_idx = None
        self.lastPulseStates.clear()
        self.currentAction = None
        self.isTransmitting = False
        self.episode_active = False

    def save(self, path, save_outer_policy_only=False):
        if save_outer_policy_only:
            return

        checkpoint = {
            "policy_state_dict": self.policy.state_dict(),
            "target_state_dict": self.target.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),

            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "gamma": self.gamma,
            "batch_size": self.batch_size,

            "fftSize": self.fftSize,
            "cpiLen": self.cpiLen,
        }

        torch.save(checkpoint, path)


    def load(self, path, map_location=None, load_outer_policy_only=False):
        if load_outer_policy_only:
            return

        checkpoint = torch.load(
            path,
            map_location=map_location
        )

        self.policy.load_state_dict(
            checkpoint["policy_state_dict"]
        )

        self.target.load_state_dict(
            checkpoint["target_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.epsilon = checkpoint.get(
            "epsilon",
            self.epsilon
        )

        self.epsilon_min = checkpoint.get(
            "epsilon_min",
            self.epsilon_min
        )

        self.epsilon_decay = checkpoint.get(
            "epsilon_decay",
            self.epsilon_decay
        )

        self.gamma = checkpoint.get(
            "gamma",
            self.gamma
        )

        self.batch_size = checkpoint.get(
            "batch_size",
            self.batch_size
        )

        self.policy.to(self.device)
        self.target.to(self.device)

        self.resetHidden()