import os
import numpy as np
import random
from Agents.Control.StaticAgent import StaticAgent, StaticType


# USER CONFIGURATION
FFT_SIZE = 1024
NUM_ITERATIONS = 500_000
SEED = 42069

OUTPUT_DIR = "./Data/SimulationData"
OUTPUT_FILE = "simData_4_6_6_0_500kIterations.npz"

# Frequency range represented by the 1024 bins (MHz).
STARTING_FREQUENCY = 2400.0
TOTAL_BANDWIDTH = 100.0

BIN_SIZE = TOTAL_BANDWIDTH / FFT_SIZE

AGENTS = {
    "static": {
        "fat": 4,
        "skinny": 6,
        "pulsed": 6,
        "rectangular": 0
    }
}

def initializeStaticAgents():
        rng = np.random.default_rng(SEED)

        staticAgents = []
        for staticAgent in range(AGENTS['static']['fat']): # pw .1 - .25K, interval 10K, 150-175 bins wide
            staticAgents.append(StaticAgent(rng=rng, staticType=StaticType.Fat, agentTypeIndex=staticAgent))
        for staticAgent in range(AGENTS['static']['skinny']): # pw .25K, interval 2K, 20 bins wide
            staticAgents.append(StaticAgent(rng=rng, staticType=StaticType.Skinny, agentTypeIndex=staticAgent))
        for staticAgent in range(AGENTS['static']['pulsed']): # pw .1K, interval = 4K, 30-40 bins wide on/off
            staticAgents.append(StaticAgent(rng=rng, staticType=StaticType.Pulsed, agentTypeIndex=staticAgent))
        for staticAgent in range(AGENTS['static']['rectangular']): # pw = 50, interval = 10 -250,  60-680 bins
            staticAgents.append(StaticAgent(rng=rng, staticType=StaticType.Rectangular, agentTypeIndex=staticAgent))

        return staticAgents

# ============================================================
# SIMULATION GENERATION
# ============================================================

def generate_simulation_data():

    random.seed(SEED)
    np.random.seed(SEED)

    staticAgents = initializeStaticAgents()

    print("=" * 60)
    print("STATIC SPECTRUM SIMULATION")
    print("=" * 60)
    print(f"FFT size:       {FFT_SIZE}")
    print(f"Iterations:     {NUM_ITERATIONS:,}")
    print(f"Bandwidth:      {TOTAL_BANDWIDTH} MHz")
    print(f"Bin size:       {BIN_SIZE:.6f} MHz")
    print(f"Static agents:  {len(staticAgents)}")
    print(f"Random seed:    {SEED}")
    print("=" * 60)

    # Each row represents one 1024-bin environmental snapshot.
    states = np.zeros((NUM_ITERATIONS, FFT_SIZE), dtype=bool)

    for i in range(NUM_ITERATIONS):
        if i % 100_000 == 0:
            print(f"Generated {i:,}/{NUM_ITERATIONS:,} snapshots")

        state = np.zeros(FFT_SIZE, dtype=bool)

        for agent in staticAgents:
            agent.iterateCurrentAction()

            if agent.currentAction is None:
                continue

            lower_bin, upper_bin = agent.currentAction

            state[lower_bin:upper_bin] = True

        states[i] = state

    return states


# ============================================================
# SAVE DATA
# ============================================================

def main():

    states = generate_simulation_data()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    output_path = os.path.join(
        OUTPUT_DIR,
        OUTPUT_FILE
    )

    np.savez_compressed(
        output_path,
        states=states,
        fft_size=FFT_SIZE,
        iterations=NUM_ITERATIONS,
        starting_frequency=STARTING_FREQUENCY,
        total_bandwidth=TOTAL_BANDWIDTH,
        bin_size=BIN_SIZE,
        seed=SEED
    )

    print("\nSimulation complete.")
    print(f"Output: {output_path}")
    print(f"Shape: {states.shape}")
    print(f"Data type: {states.dtype}")
    print(f"Occupied-bin percentage: {100 * states.mean():.2f}%")
    print(
        f"File size: "
        f"{os.path.getsize(output_path) / (1024**2):.2f} MB"
    )


if __name__ == "__main__":
    main()