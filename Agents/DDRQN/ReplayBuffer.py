
from collections import deque
import random
import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, capacity=20000, sequence_length=8):
        self.buffer = deque(maxlen=capacity)
        self.sequence_length = sequence_length
        self.capacity = capacity

        self.episode_id = 0
        self.step_id = 0
        self.transition_id = 0

        # Recent transitions used to construct new sequences
        self.recent = deque(maxlen=sequence_length)

        # Cached valid sequences
        self.valid_sequences = []
        self.valid_head = 0

    def push(
        self,
        s, centers, prev_action, cpi,
        a, r,
        s_next, centers_next, prev_action_next, cpi_next,
        done
    ):
        # Identify transition that will be evicted
        evicted_id = None

        if len(self.buffer) == self.capacity:
            evicted_id = self.buffer[0]["transition_id"]

        record = {
            "s": np.asarray(s, dtype=np.float32),
            "centers": np.asarray(centers, dtype=np.float32),
            "prev_action": np.asarray(prev_action, dtype=np.float32),
            "cpi": np.asarray(cpi, dtype=np.float32),
            "a": int(a),
            "r": float(r),
            "s_next": np.asarray(s_next, dtype=np.float32),
            "centers_next": np.asarray(centers_next, dtype=np.float32),
            "prev_action_next": np.asarray(prev_action_next, dtype=np.float32),
            "cpi_next": np.asarray(cpi_next, dtype=np.float32),
            "done": float(done),
            "episode_id": self.episode_id,
            "step_id": self.step_id,
            "transition_id": self.transition_id
        }

        self.buffer.append(record)
        self.recent.append(record)

        # Remove cached sequences containing evicted transitions
        if evicted_id is not None:
            while (
                self.valid_head < len(self.valid_sequences)
                and self.valid_sequences[self.valid_head][0]["transition_id"]
                <= evicted_id
            ):
                self.valid_head += 1

        # Check only the newest possible sequence
        if len(self.recent) == self.sequence_length:
            seq = tuple(self.recent)

            episode = seq[0]["episode_id"]
            first_step = seq[0]["step_id"]

            valid = all(
                item["episode_id"] == episode
                and item["step_id"] == first_step + offset
                and (
                    offset == 0
                    or seq[offset - 1]["done"] == 0.0
                )
                for offset, item in enumerate(seq)
            )

            if valid:
                self.valid_sequences.append(seq)

        # Periodically reclaim obsolete references
        if (
            self.valid_head > 4096
            and self.valid_head > len(self.valid_sequences) // 2
        ):
            self.valid_sequences = self.valid_sequences[self.valid_head:]
            self.valid_head = 0

        self.transition_id += 1
        self.step_id += 1

        if done:
            self.episode_id += 1
            self.step_id = 0

    def sample(self, batch_size, device="cpu", rng=None):

        available = len(self.valid_sequences) - self.valid_head

        if available < batch_size:
            return None

        if rng is None:
            indices = random.sample(
                range(self.valid_head, len(self.valid_sequences)),
                batch_size
            )
        else:
            offsets = rng.choice(
                available,
                size=batch_size,
                replace=False
            )
            indices = self.valid_head + offsets

        sequences = [
            self.valid_sequences[i]
            for i in indices
        ]

        batch = {}

        float_keys = (
            "s", "centers", "prev_action", "cpi",
            "s_next", "centers_next",
            "prev_action_next", "cpi_next",
            "r", "done"
        )

        for key in float_keys:
            batch[key] = np.stack([
                np.stack([item[key] for item in seq])
                for seq in sequences
            ]).astype(np.float32, copy=False)

        batch["a"] = np.asarray([
            [item["a"] for item in seq]
            for seq in sequences
        ], dtype=np.int64)

        return {
            key: torch.as_tensor(value, device=device)
            for key, value in batch.items()
        }

    def __len__(self):
        return len(self.buffer)
