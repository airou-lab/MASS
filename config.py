# GENERAL EXECUTION SETTINGS
SIM_MODE = False          # True = synthetic, False = live spectrum
MULTI_AGENT = True
EVAL_MODE = False
RANDOM_START_INDICES = True

DEVICE = "cpu" # "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42069

CHECKPOINT_DIR = "Agents/Checkpoints"
LOAD_CHECKPOINTS = False

AUTO_SAVE_LATEST = False
SAVE_LOAD_OUTER_POLICY_ONLY = True

OUTPUT_DIR = "./Output/"

DATA_CHOICE = "245"
# DATA_CHOICE = "u245"
# DATA_CHOICE = "264"
# DATA_CHOICE = "u264"
# DATA
DATA_CHOICES = ["sim_empty_10M", "sim_1_2_3_10M", "sim_3_4_5_10M"] #Long Training
DATA_CHOICES = ["sim_500k", "sim_1M", "245", "u245", "264", "u264"]

USE_RELATIVE_FREQUENCY_ACTIONS = True

TRAIN_SPLIT = 0.78
VALIDATION_SPLIT = 0.02
EVAL_SPLIT = 0.2

TRAIN_BLOCK_SIZE = 205_000
SHUFFLE_TRAIN_BLOCKS = True

# Set this to True only if the policy's frequency/action representation
# is relative to the recording's own frequency range.
USE_RELATIVE_FREQUENCY_ACTIONS = True

EXPERIMENT_NAME = "test" + "_" + DATA_CHOICE
OUTPUT_FILE = "./Output/agent_eval_summary_" + EXPERIMENT_NAME + ".xlsx"

SPECTRUM_FILES = {
    "245": "./Data/spectrum_245ghz.dat",
    "u245": "./Data/union_spectrum_245ghz.dat",
    "264": "./Data/spectrum_264ghz.dat",
    "u264": "./Data/union_spectrum_264ghz.dat",
    "sim_500k": "./Data/SimulationData/simData_4_6_6_0_500kIterations.dat",
    "sim_1M": "./Data/SimulationData/simData_3_4_5_0_1MIterations.dat",
    "empty_1M": "./Data/SimulationData/simData_empty_1MIterations.dat",
    "sim_empty_10M": "./Data/SimulationData/simData_empty_10MIterations.dat", 
    "sim_1_2_3_10M": "./Data/SimulationData/simData_1_2_3_0_10MIterations.dat", 
    "sim_3_4_5_10M": "./Data/SimulationData/simData_3_4_5_0_10MIterations.dat"
}

STORED_STATE_MAP = {
    "./Data/spectrum_245ghz.dat": "./Data/spectrum_245ghz.npz",
    "./Data/union_spectrum_245ghz.dat": "./Data/union_spectrum_245ghz.npz",
    "./Data/spectrum_264ghz.dat": "./Data/spectrum_264ghz.npz",
    "./Data/union_spectrum_264ghz.dat": "./Data/union_spectrum_264ghz.npz",
    "./Data/SimulationData/simData_4_6_6_0_500kIterations.dat": "./Data/SimulationData/simData_4_6_6_0_500kIterations.npz",
    "./Data/SimulationData/simData_3_4_5_0_1MIterations.dat": "./Data/SimulationData/simData_3_4_5_0_1MIterations.npz",
    "./Data/SimulationData/simData_empty_1MIterations.dat": "./Data/SimulationData/simData_empty_1MIterations.npz",
    "./Data/SimulationData/simData_empty_10MIterations.dat": "./Data/SimulationData/simData_empty_10MIterations.npz", 
    "./Data/SimulationData/simData_1_2_3_0_10MIterations.dat": "./Data/SimulationData/simData_1_2_3_0_10MIterations.npz", 
    "./Data/SimulationData/simData_3_4_5_0_10MIterations.dat": "./Data/SimulationData/simData_3_4_5_0_10MIterations.npz"
}

# SPECTRUM / SIGNAL PROCESSING
FFT_SIZE = 1024
CHANNEL_BANDWIDTH = 100  # MHz
BIN_SIZE = CHANNEL_BANDWIDTH / FFT_SIZE

PRI = 204.8
CPI_LEN = 256
TIMESTEP_US = 10.24
ITERATIONS_PER_PULSE = int(PRI / TIMESTEP_US)

STARTING_FREQUENCY_MAP = {
    "./Data/spectrum_245ghz.npz": 2400,
    "./Data/union_spectrum_245ghz.npz": 2400,
    "./Data/spectrum_264ghz.npz": 2590,
    "./Data/union_spectrum_264ghz.npz": 2590,
    "./Data/SimulationData/simData_4_6_6_0_500kIterations.npz": 2400,
    "./Data/SimulationData/simData_3_4_5_0_1MIterations.npz": 2400,
    "./Data/SimulationData/simData_empty_1MIterations.npz": 2400,
    "./Data/SimulationData/simData_empty_10MIterations.npz": 2400, 
    "./Data/SimulationData/simData_1_2_3_0_10MIterations.npz": 2400, 
    "./Data/SimulationData/simData_3_4_5_0_10MIterations.npz": 2400
}

HOCAE_WINDOW_SIZE = 32
HOCAE_ORDER_SELECTION = 5
HOCAE_PFA = 1e-2

# AGENT COUNTS
AGENTS = {
    "static": {
        "fat": 0,
        "skinny": 0,
        "pulsed": 0,
        "rectangular": 0
    },
    "random_start": 0,
    "hasaa": 0,
    "ppo": 0,
    "ddrqn": 0,
    "evo_ppo": 0,
    "meta_ppo": 0,
    "ablated_evo_ppo": 0,
    "mappo": 0
}

# PPO
PPO = {
    "time_horizon": 1024,
    "num_actors": 16,
    "gamma": 0.8,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "epochs": 10,
    "lr": 2.5e-4
}
# PPO
MAPPO = {"agent_count": 3}

# DDRQN
DDRQN = {
    "memory_size": 2000,
    "batch_size": 32,
    "gamma": 0.9,
    "lr": 1e-3,
    "target_update": 250,
    "hidden_layers": [256, 128, 84]
}

# EvoPPO
EVO_PPO = {
    "population_size": 5,
    "mutation_scale": 0.05,
    "elite_fraction": 0.4,
    "fresh_fraction": 0.2
}

# REWARD FUNCTION PARAMETERS

# collisionTransmissionTolRatio = 0.0125 # for pulsed aversions
# collisionTransmissionTolRatio = 0.33 # for constant aversions Use worst reward for pulses, not effective in 2.4-2.5GHz live data
# collisionTransmissionTolRatio = 0.08 # effective in 2.4-2.5GHz live data,  Use worst reward for pulses
# collisionTransmissionTolRatio = 0.04 # effective in 2.59-2.69GHz live data,  Use worst reward for pulses
# collisionTransmissionTolRatio = 0.033 # Shane's recommendation 30 * collision
# collisionTransmissionTolRatio = 0.0355
# collisionWeight = 29
# collisionTransmissionTolRatio = .0275
# collisionTransmissionTolRatio = 0.033

REWARD = {
    "collision_ratio": 0.025,
    "beta": 1,
    "transmission_weight": 1.0,
    "collision_weight": None,  # computed dynamically if needed
    "bandwidth_distortion": .4,
    "center_distortion": .4,
    "deadspace_penalty_scale": 15.0
}

REWARD["collision_weight"] = (
    REWARD["transmission_weight"] / REWARD["collision_ratio"]
)

LIMIT_OBSERVATION = False
OBSERVATION_BIN_SIZE = 307
OBSERVATION_CENTER_COUNT = 4
if not LIMIT_OBSERVATION:
    OBSERVATION_BIN_SIZE = FFT_SIZE
    OBSERVATION_CENTER_COUNT = 1


# RUNTIME CONTROL
ITERATIONS = 300_000
SPECTRUM_SAMPLE_SIZE = 30_000
PULSES_PER_ACTION = 1 # Every X pulses, choose new action

HEADLESS = False  # True = save plots; False = display plots

PRINT_INTERVAL = 100_000
