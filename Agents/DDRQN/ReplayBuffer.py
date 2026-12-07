
from collections import deque
import random
import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity=20000, sequence_length=8):
        self.buffer = deque(maxlen=capacity)
        self.sequence_length = sequence_length
        self.episode_id = 0
        self.step_id = 0

    def push(
        self,
        s, centers, prev_action, cpi,
        a, r,
        s_next, centers_next, prev_action_next, cpi_next,
        done
    ):
        self.buffer.append({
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
        })

        self.step_id += 1

        if done:
            self.episode_id += 1
            self.step_id = 0

    def _valid_starts(self):
        items = list(self.buffer)
        length = self.sequence_length
        valid = []

        for start in range(len(items) - length + 1):
            seq = items[start:start + length]
            episode = seq[0]["episode_id"]
            first_step = seq[0]["step_id"]

            contiguous = all(
                item["episode_id"] == episode
                and item["step_id"] == first_step + offset
                and (offset == 0 or seq[offset - 1]["done"] == 0.0)
                for offset, item in enumerate(seq)
            )

            if contiguous:
                valid.append(seq)

        return valid

    def sample(self, batch_size, device="cpu", rng=None):
        candidates = self._valid_starts()

        if len(candidates) < batch_size:
            return None

        if rng is None:
            sequences = random.sample(candidates, batch_size)
        else:
            indices = rng.choice(
                len(candidates), size=batch_size, replace=False
            )
            sequences = [candidates[i] for i in indices]

        batch = {
            key: np.asarray(
                [[item[key] for item in seq] for seq in sequences],
                dtype=np.float32
            )
            for key in (
                "s", "centers", "prev_action", "cpi",
                "s_next", "centers_next",
                "prev_action_next", "cpi_next",
                "r", "done"
            )
        }

        batch["a"] = np.asarray(
            [[item["a"] for item in seq] for seq in sequences],
            dtype=np.int64
        )

        return {
            key: torch.as_tensor(value, device=device)
            for key, value in batch.items()
        }

    def __len__(self):
        return len(self.buffer)
