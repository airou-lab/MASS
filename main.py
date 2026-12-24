import argparse
import os
import config
import matplotlib



def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Agent Spectrum Sharing Simulation"
    )

    # GENERAL EXECUTION SETTINGS
    general = parser.add_argument_group("General execution")

    general.add_argument("--sim-mode", action=argparse.BooleanOptionalAction, default=None)
    general.add_argument("--multi-agent", action=argparse.BooleanOptionalAction, default=None)
    general.add_argument("--eval-mode", action=argparse.BooleanOptionalAction, default=None)
    general.add_argument("--random-start-indices", action=argparse.BooleanOptionalAction, default=None)

    general.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=None
    )
    general.add_argument("--output-dir", type=str)

    general.add_argument("--device", type=str)
    general.add_argument("--seed", type=int)

    general.add_argument("--checkpoint-dir", type=str)
    general.add_argument("--load-checkpoints", action=argparse.BooleanOptionalAction, default=None)
    general.add_argument("--auto-save-latest", action=argparse.BooleanOptionalAction, default=None)
    general.add_argument("--save-load-outer-policy-only", action=argparse.BooleanOptionalAction, default=None)

    general.add_argument("--output-file", type=str)
    general.add_argument("--data-choice", type=str, choices=["245", "u245", "264", "u264"])

    # SPECTRUM / SIGNAL PROCESSING
    signal = parser.add_argument_group("Signal processing")

    signal.add_argument("--fft-size", type=int)
    signal.add_argument("--channel-bandwidth", type=float)
    signal.add_argument("--pri", type=float)
    signal.add_argument("--cpi-len", type=int)

    signal.add_argument("--hocae-window-size", type=int, dest="hocae_window_size")
    signal.add_argument("--hocae-order-selection", type=int)
    signal.add_argument("--hocae-pfa", type=float)

    # AGENT COUNTS
    agents = parser.add_argument_group("Agent counts")

    agents.add_argument("--static-fat", type=int)
    agents.add_argument("--static-skinny", type=int)
    agents.add_argument("--static-pulsed", type=int)
    agents.add_argument("--static-rectangular", type=int)

    agents.add_argument("--random-start", type=int)
    agents.add_argument("--hasaa", type=int)
    agents.add_argument("--ppo", type=int)
    agents.add_argument("--ddrqn", type=int)
    agents.add_argument("--evo-ppo", type=int)
    agents.add_argument("--meta-ppo", type=int)
    agents.add_argument("--mappo", type=int)

    # PPO
    ppo = parser.add_argument_group("PPO")

    ppo.add_argument("--ppo-time-horizon", type=int)
    ppo.add_argument("--ppo-num-actors", type=int)
    ppo.add_argument("--ppo-gamma", type=float)
    ppo.add_argument("--ppo-gae-lambda", type=float)
    ppo.add_argument("--ppo-clip", type=float)
    ppo.add_argument("--ppo-epochs", type=int)
    ppo.add_argument("--ppo-lr", type=float)

    # MAPPO
    mappo = parser.add_argument_group("MAPPO")
    mappo.add_argument("--mappo-agent-count", type=int)

    # DDRQN
    ddrqn = parser.add_argument_group("DDRQN")

    ddrqn.add_argument("--ddrqn-memory-size", type=int)
    ddrqn.add_argument("--ddrqn-batch-size", type=int)
    ddrqn.add_argument("--ddrqn-gamma", type=float)
    ddrqn.add_argument("--ddrqn-lr", type=float)
    ddrqn.add_argument("--ddrqn-target-update", type=int)
    ddrqn.add_argument("--ddrqn-hidden-layers", type=int, nargs="+")

    # EVO_PPO
    evo_ppo = parser.add_argument_group("EVO_PPO")

    evo_ppo.add_argument("--evo-ppo-population-size", type=int)
    evo_ppo.add_argument("--evo-ppo-mutation-scale", type=float)
    evo_ppo.add_argument("--evo-ppo-elite-fraction", type=float)
    evo_ppo.add_argument("--evo-ppo-fresh-fraction", type=float)

    # REWARD
    reward = parser.add_argument_group("Reward")

    reward.add_argument("--reward-collision-ratio", type=float)
    reward.add_argument("--reward-beta", type=float)
    reward.add_argument("--reward-transmission-weight", type=float)
    reward.add_argument("--reward-collision-weight", type=float)
    reward.add_argument("--reward-bandwidth-distortion", type=float)
    reward.add_argument("--reward-center-distortion", type=float)
    reward.add_argument("--reward-deadspace-penalty-scale", type=float)

    # OBSERVATION
    observation = parser.add_argument_group("Observation")

    observation.add_argument("--limit-observation", action=argparse.BooleanOptionalAction, default=None)
    observation.add_argument("--observation-bin-size", type=int)
    observation.add_argument("--observation-center-count", type=int)

    # RUNTIME
    runtime = parser.add_argument_group("Runtime")

    runtime.add_argument("--iterations", type=int)
    runtime.add_argument("--spectrum-sample-size", type=int)
    runtime.add_argument("--pulses-per-action", type=int)
    runtime.add_argument("--eval-split", type=float)
    runtime.add_argument("--print-interval", type=int)
    runtime.add_argument("--timestep-us", type=float)

    # Execution mode
    runtime.add_argument(
        "--successive-halving",
        action="store_true",
        help="Run successive halving instead of normal execution."
    )

    return parser.parse_args()


def apply_overrides(args):
    """Apply command-line arguments to config, preserving defaults."""

    # Simple top-level settings
    top_level = [
        "SIM_MODE",
        "HEADLESS",
        "MULTI_AGENT",
        "EVAL_MODE",
        "RANDOM_START_INDICES",
        "DEVICE",
        "SEED",
        "CHECKPOINT_DIR",
        "LOAD_CHECKPOINTS",
        "AUTO_SAVE_LATEST",
        "OUTPUT_FILE",
        "DATA_CHOICE",
        "FFT_SIZE",
        "CHANNEL_BANDWIDTH",
        "PRI",
        "CPI_LEN",
        "HOCAE_WINDOW_SIZE",
        "HOCAE_ORDER_SELECTION",
        "HOCAE_PFA",
        "LIMIT_OBSERVATION",
        "OBSERVATION_BIN_SIZE",
        "OBSERVATION_CENTER_COUNT",
        "ITERATIONS",
        "SPECTRUM_SAMPLE_SIZE",
        "PULSES_PER_ACTION",
        "EVAL_SPLIT",
        "PRINT_INTERVAL",
        "TIMESTEP_US",
    ]

    for name in top_level:
        arg_name = name.lower()
        value = getattr(args, arg_name, None)

        if value is not None:
            setattr(config, name, value)

    # Agent counts
    agent_args = {
        "static_fat": ("static", "fat"),
        "static_skinny": ("static", "skinny"),
        "static_pulsed": ("static", "pulsed"),
        "static_rectangular": ("static", "rectangular"),
        "random_start": (None, "random_start"),
        "hasaa": (None, "hasaa"),
        "ppo": (None, "ppo"),
        "ddrqn": (None, "ddrqn"),
        "evo_ppo": (None, "evo_ppo"),
        "meta_ppo": (None, "meta_ppo"),
        "mappo": (None, "mappo"),
    }

    for arg, (group, key) in agent_args.items():
        value = getattr(args, arg, None)

        if value is not None:
            if group:
                config.AGENTS[group][key] = value
            else:
                config.AGENTS[key] = value

    # Algorithm configurations
    dictionary_overrides = {
        "PPO": {
            "time_horizon": args.ppo_time_horizon,
            "num_actors": args.ppo_num_actors,
            "gamma": args.ppo_gamma,
            "gae_lambda": args.ppo_gae_lambda,
            "clip": args.ppo_clip,
            "epochs": args.ppo_epochs,
            "lr": args.ppo_lr,
        },
        "MAPPO": {
            "agent_count": args.mappo_agent_count,
        },
        "DDRQN": {
            "memory_size": args.ddrqn_memory_size,
            "batch_size": args.ddrqn_batch_size,
            "gamma": args.ddrqn_gamma,
            "lr": args.ddrqn_lr,
            "target_update": args.ddrqn_target_update,
            "hidden_layers": args.ddrqn_hidden_layers,
        },
        "EVO_PPO": {
            "population_size": args.evo_ppo_population_size,
            "mutation_scale": args.evo_ppo_mutation_scale,
            "elite_fraction": args.evo_ppo_elite_fraction,
            "fresh_fraction": args.evo_ppo_fresh_fraction,
        },
        "REWARD": {
            "collision_ratio": args.reward_collision_ratio,
            "beta": args.reward_beta,
            "transmission_weight": args.reward_transmission_weight,
            "collision_weight": args.reward_collision_weight,
            "bandwidth_distortion": args.reward_bandwidth_distortion,
            "center_distortion": args.reward_center_distortion,
            "deadspace_penalty_scale": args.reward_deadspace_penalty_scale,
        },
    }

    for dictionary_name, overrides in dictionary_overrides.items():
        dictionary = getattr(config, dictionary_name)

        for key, value in overrides.items():
            if value is not None:
                dictionary[key] = value

    # Derived reward parameter
    # Recalculate only when collision weight was not explicitly provided.
    if args.reward_collision_weight is None:
        config.REWARD["collision_weight"] = (
            config.REWARD["transmission_weight"]
            / config.REWARD["collision_ratio"]
        )

    # Derived observation settings
    # Preserve explicitly supplied observation dimensions.
    if config.LIMIT_OBSERVATION:
        if args.observation_bin_size is None:
            config.OBSERVATION_BIN_SIZE = min(
                config.OBSERVATION_BIN_SIZE,
                config.FFT_SIZE
            )
        if args.observation_center_count is None:
            config.OBSERVATION_CENTER_COUNT = max(
                1, config.OBSERVATION_CENTER_COUNT
            )
    else:
        config.OBSERVATION_BIN_SIZE = config.FFT_SIZE
        config.OBSERVATION_CENTER_COUNT = 1

    # Refresh derived spectrum parameters
    config.BIN_SIZE = config.CHANNEL_BANDWIDTH / config.FFT_SIZE

    # Resolve the selected spectrum file
    config.SPECTRUM_FILE = config.SPECTRUM_FILES[config.DATA_CHOICE]
    config.STORED_STATE_FILE = config.STORED_STATE_MAP[config.SPECTRUM_FILE]
    config.STARTING_FREQUENCY = config.STARTING_FREQUENCY_MAP[
        config.STORED_STATE_FILE
    ]


def build_experiment_filename():
    """Build a descriptive output filename from the active configuration."""

    # Dataset names
    data_choices = getattr(config, "DATA_CHOICES", None)

    if not data_choices:
        data_choices = [config.DATA_CHOICE]

    data_label = "-".join(str(choice) for choice in data_choices)

    # Collect all enabled agents and their counts.
    selected_agents = []

    for group, agents in config.AGENTS.items():
        # Nested groups, such as static agents.
        if isinstance(agents, dict):
            for agent_name, count in agents.items():
                if count is not None and count > 0:
                    selected_agents.append(
                        f"{group}-{agent_name}{count}"
                    )

        # Top-level agents, such as PPO, DDRQN, and EVO_PPO.
        elif agents is not None and agents > 0:
            selected_agents.append(f"{group}{agents}")

    agent_label = "-".join(selected_agents) or "no-agents"

    # Execution mode
    execution_mode = ("multi" if config.MULTI_AGENT else "solo")

    # Spectrum source
    source = "sim" if config.SIM_MODE else "real"

    return (
        f"{execution_mode}_"
        f"{agent_label}_{data_label}_{source}.xlsx"
    )


def main():
    args = parse_args()

    apply_overrides(args)

    if args.output_file is None:
        config.EXPERIMENT_NAME = build_experiment_filename()
        config.OUTPUT_FILE = os.path.join(
            config.OUTPUT_DIR,
            config.EXPERIMENT_NAME
        )
        config.EXPERIMENT_NAME = config.EXPERIMENT_NAME.removesuffix(".xlsx")
    else:
        expName = os.path.basename(args.output_file)
        expName = expName.removesuffix(".xlsx")
        config.EXPERIMENT_NAME = expName
    # Configure Matplotlib BEFORE importing Environment
    if config.HEADLESS:
        matplotlib.use("Agg")

    from environment import Environment
    print("\n========== RUN CONFIGURATION ==========")

    for name in [
        "SIM_MODE",
        "MULTI_AGENT",
        "EVAL_MODE",
        "DEVICE",
        "SEED",
        "DATA_CHOICE",
        "FFT_SIZE",
        "CHANNEL_BANDWIDTH",
        "OBSERVATION_BIN_SIZE",
        "OBSERVATION_CENTER_COUNT",
        "ITERATIONS",
        "PULSES_PER_ACTION",
    ]:
        print(f"{name:<28}: {getattr(config, name)}")

    print(f"{'AGENTS':<28}: {config.AGENTS}")
    print(f"{'PPO':<28}: {config.PPO}")
    print(f"{'MAPPO':<28}: {config.MAPPO}")
    print(f"{'REWARD':<28}: {config.REWARD}")

    print("=======================================\n")

    env = Environment(config)

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    if args.successive_halving:
        env.successiveHalving()
    else:
        env.run()


if __name__ == "__main__":
    main()
