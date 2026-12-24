import time
import copy
import numpy as np
import torch

from Agents.EvoPPO.EvoPPOAgent import EvoPPOAgent


def make_benchmark_agent(seed=1234):
    """
    Construct an EvoPPOAgent with a completed, dummy-validated
    population ready for evolve().
    """

    agent = EvoPPOAgent(
        population_size=5,
        seed=seed,
        device="cpu",
        fftSize=1024,
        observationSize=300,
        cpiLen=256,
        iterationsPerPulse=20,
        observationCenterCount=3,
        fullObservation=False,
        horizon=1024,
        bptt_chunk=20,
        num_epochs=10,
        batch_size=64,
    )

    # Use the initial policy weights as the starting point.
    base_weights = agent._snapshot_policy()

    # Populate every individual with dummy fitness and policy weights.
    for i, individual in enumerate(agent.population):

        # Give each individual an independent copy of the weights.
        # Small perturbations simulate distinct trained policies.
        individual.policy_state_dict = {
            key: value.detach().clone()
            for key, value in base_weights.items()
        }

        # Dummy fitness values; only ranking matters.
        individual.fitness = float(i + 1)

        # Dummy reward history (not used by evolve).
        individual.reward_history = [float(i + 1)] * 100

    # Mark the generation as fully trained.
    agent.current_index = agent.population_size

    # Ensure validation is inactive.
    agent.validation_mode = False
    agent.validation_index = None

    return agent


def benchmark_evolve(repetitions=40, warmup=2):

    print("Initializing benchmark agent...")

    # Create the reference agent once.
    reference_agent = make_benchmark_agent()

    # Snapshot its complete starting state.
    initial_population = copy.deepcopy(reference_agent.population)
    initial_generation_start = reference_agent._snapshot_state_dict(
        reference_agent.generation_start_state
    )
    initial_rng_state = copy.deepcopy(
        reference_agent.np_rng.bit_generator.state
    )

    timings = []

    total_runs = warmup + repetitions

    for i in range(total_runs):

        # Reinitialize from identical starting conditions.
        agent = make_benchmark_agent(seed=1234)

        # Restore identical population and RNG state.
        agent.population = copy.deepcopy(initial_population)
        agent.generation_start_state = {
            key: value.detach().clone()
            for key, value in initial_generation_start.items()
        }
        agent.np_rng.bit_generator.state = copy.deepcopy(initial_rng_state)

        agent.current_index = agent.population_size
        agent.validation_mode = False
        agent.validation_index = None

        # Benchmark only evolve().
        start = time.perf_counter()

        agent.evolve()

        elapsed = time.perf_counter() - start

        if i < warmup:
            print(f"Warm-up {i + 1}/{warmup}: {elapsed:.6f} s")
        else:
            timings.append(elapsed)
            print(
                f"Run {i - warmup + 1:02d}/{repetitions}: "
                f"{elapsed:.6f} s"
            )

    timings = np.asarray(timings)

    print("\n========== EvoPPO Evolution Timing ==========")
    print(f"Runs:       {len(timings)}")
    print(f"Mean:       {timings.mean():.6f} s")
    print(f"Std:        {timings.std(ddof=1):.6f} s")
    print(f"Median:     {np.median(timings):.6f} s")
    print(f"Minimum:    {timings.min():.6f} s")
    print(f"Maximum:    {timings.max():.6f} s")
    print("=============================================")

    return timings


if __name__ == "__main__":
    timings = benchmark_evolve(
        repetitions=40,
        warmup=2
    )

    np.savetxt(
        "evoppo_evolution_timings.csv",
        timings,
        delimiter=",",
        header="evolution_time_seconds",
        comments=""
    )
