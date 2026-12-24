import os
import torch
from collections import defaultdict


def save_agents(agents, ckpt_dir, save_outer_policy_only):
    os.makedirs(ckpt_dir, exist_ok=True)

    counters = defaultdict(int)

    for agent in agents:
        name = agent.get_name()
        idx = counters[name]

        path = os.path.join(ckpt_dir, f"{name}_{idx}.pt")

        agent.save(path, save_outer_policy_only)
        print(f"[SAVE] {path}")

        counters[name] += 1


def load_agents(agents, ckpt_dir, device="cpu", load_outer_policy_only=False):
    counters = defaultdict(int)

    for agent in agents:
        name = agent.get_name()
        idx = counters[name]

        path = os.path.join(ckpt_dir, f"{name}_{idx}.pt")

        if os.path.exists(path):
            agent.load(path, device, load_outer_policy_only)
            print(f"[LOAD] {path}")
        else:
            print(f"[MISS] {path}")

        counters[name] += 1