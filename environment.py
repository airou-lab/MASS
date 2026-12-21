import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# NUM_THREADS = 2

# os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
# os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)
# os.environ["OPENBLAS_NUM_THREADS"] = str(NUM_THREADS)
# os.environ["NUMEXPR_NUM_THREADS"] = str(NUM_THREADS)

import colorsys
import torch
# torch.set_num_threads(NUM_THREADS)
# torch.set_num_interop_threads(1)

# print("PyTorch threads:", torch.get_num_threads())
# print("PyTorch inter-op threads:", torch.get_num_interop_threads())

import numpy as np
import pandas as pd
import itertools
from Agents.Control.StaticAgent import StaticAgent
from Agents.Control.StaticAgent import StaticType
from Agents.Control.HASAAAgent import HASAAAgent
from Agents.PPO.PPOAgent import PPOAgent
from Agents.PPO.MAPPOAgent2 import MAPPOAgent, MAPPOCoordinator
from Agents.DDRQN.DDRQNAgent import DDRQNAgent
from Agents.Control.FixedStartAgent import FixedStartAgent
from Agents.EvoPPO.EvoPPOAgent2 import AblatedEvoPPOAgent
from Agents.EvoPPO.EvoPPOAgent2 import EvoPPOAgent
from rewards import Rewards
from signal_processing import SignalProcessor
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from Agents.Checkpoints.checkpoint_utils import load_agents, save_agents
from collections import defaultdict
import time

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

hoCaeWindowSize = 64 # n  the Hardware-Optimized Cell Averaging Estimation (HO-CAE)
hoCaeOrderSelection = 5 # k
hoCaeScalar = 16 # alpha

class Environment:
    def __init__(self, config):
        self.cfg = config

    def initState(self):
        return np.zeros(self.cfg.FFT_SIZE, dtype=bool)

    def updateStateInterval(self, previousState, interval):
        if interval == None:
            return previousState
        start, stop = interval
        exec_start = max(0, start)
        exec_stop = min(self.cfg.FFT_SIZE, stop)
        
        if exec_start < exec_stop:
            previousState[exec_start:exec_stop] = True
            
        return previousState
    
    def get_observation_window(self, state, agent, offset_idx):
        """
        Returns a fixed-size observation window centered on center_bin.

        Parameters
        ----------
        state : np.ndarray
            Full occupancy state.
        center_bin : int
            Center of the observation.
        observation_size : int
            Number of bins in the observation.

        Returns
        -------
        np.ndarray
            Observation window of length observation_size.
        """

        fftSize = len(state)
        
        center_norm = agent.currentObservationCenters[offset_idx]
        center_bin = agent.normalizedToBin(normalizedVal=center_norm, bwBins=self.cfg.OBSERVATION_BIN_SIZE)

        half = self.cfg.OBSERVATION_BIN_SIZE // 2

        start = center_bin - half
        stop = start + self.cfg.OBSERVATION_BIN_SIZE

        # Shift window if it extends below 0
        if start < 0:
            stop -= start
            start = 0

        # Shift window if it extends beyond the FFT
        if stop > fftSize:
            start -= (stop - fftSize)
            stop = fftSize

        return state[start:stop].copy()

    # Returns action corresponding to longest deadspace of previous state bandwidth
    def getLargestDeadSpaceInterval(self, prevState):
        if prevState.dtype != bool:
            raise TypeError("Expected a boolean numpy array")

        is_false = ~prevState
        padded = np.concatenate(([0], is_false.view(np.int8), [0]))
        diffs = np.diff(padded)

        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]

        if len(starts) == 0:
            return None  # no available space

        lengths = ends - starts
        idx = np.argmax(lengths)

        return int(starts[idx]), int(ends[idx])

    def build_observation_state(
        self,
        staticState,
        listOfAgents,
        iteration,
        staticDataPresent=True
    ):
        fftSize = self.cfg.FFT_SIZE

        # Label map (0 = nothing)
        state = np.zeros(fftSize, dtype=np.int16)
        alpha_mask = np.zeros(fftSize, dtype=float)

        state[staticState] = 1
        alpha_mask[staticState] = 1.0

        for idx, agent in enumerate(listOfAgents):

            if agent.currentAction is None or isinstance(agent, (FixedStartAgent, HASAAAgent)):
                continue

            agent_label = idx + (2 if staticDataPresent else 1)

            # Observation window
            if (
                self.cfg.LIMIT_OBSERVATION
                and hasattr(agent, "currentObservationCenters")
            ):

                snapshot_idx = (
                    iteration - agent.startIndex
                ) % self.cfg.ITERATIONS_PER_PULSE

                offset_idx = min(
                    snapshot_idx * agent.observationCenterCount
                    // self.cfg.ITERATIONS_PER_PULSE,
                    agent.observationCenterCount - 1
                )

                obs_center_norm = agent.currentObservationCenters[offset_idx]
                obs_center_bin = agent.normalizedToBin(normalizedVal=obs_center_norm, bwBins=self.cfg.OBSERVATION_BIN_SIZE)
                half = self.cfg.OBSERVATION_BIN_SIZE // 2

                left = obs_center_bin - half
                right = left + self.cfg.OBSERVATION_BIN_SIZE
                
                if left < 0:
                    right -= left
                    left = 0

                # Shift window if it extends beyond the FFT
                if right > fftSize:
                    left -= (right - fftSize)
                    right = fftSize

                # Don't overwrite transmissions already drawn
                observe = alpha_mask[left:right] < 1.0

                tmp = state[left:right]
                tmp[observe] = agent_label
                state[left:right] = tmp

                tmp = alpha_mask[left:right]
                tmp[observe] = 0.30
                alpha_mask[left:right] = tmp

            # -------------------------------------------------
            # Transmission
            # -------------------------------------------------
            if agent.isTransmitting:

                s, e = agent.currentAction

                s = max(0, s)
                e = min(fftSize, e)

                state[s:e] = agent_label
                alpha_mask[s:e] = 1.0

        return state, alpha_mask

    def build_labeled_state(
        self,
        staticState,
        listOfAgents,
        binOwnership,
        staticDataPresent=True
    ):
        fftSize = self.cfg.FFT_SIZE
        # State is just ownership
        state = binOwnership.copy()

        # Alpha mask (visibility)
        alpha_mask = np.zeros(fftSize, dtype=float)

        # Static always visible
        alpha_mask[staticState] = 1.0

        # Collision mask
        collision_mask = np.zeros(fftSize, dtype=bool)

        # Process agents
        for idx, agent in enumerate(listOfAgents):

            if agent.currentAction is None:
                continue

            s, e = agent.currentAction
            s = max(0, s)
            e = min(fftSize, e)

            if s >= e:
                continue

            agent_id = idx + (2 if staticDataPresent else 1)

            if agent.isTransmitting:
                ownership_slice = binOwnership[s:e]

                # collision = transmitting where not owner
                if self.cfg.MULTI_AGENT:
                    local_collision = (ownership_slice != agent_id)
                else:
                    local_collision = (ownership_slice == 1)

                collision_mask[s:e] |= local_collision

                # transmitting always visible
                alpha_mask[s:e] = 1.0

            else:
                # listening: semi-transparent, but don't override TX
                listen_mask = (alpha_mask[s:e] < 1.0)
                alpha_mask[s:e][listen_mask] = 0.3

        # Collision override
        collision_label = len(listOfAgents) + (3 if staticDataPresent else 2)

        state[collision_mask] = collision_label
        alpha_mask[collision_mask] = 1.0

        return state, alpha_mask

    def build_agent_colormap(self, n_colors):
        """
        n_colors includes:
        - index 0: Free (white)
        - last index: Collision (red)
        - everything in between: agent colors
        """

        colors = []

        # 0: Free (neutral background)
        colors.append("#f7f7f7")  # softer than pure white

        # Middle colors: evenly spaced hues, avoid red (0°)
        n_middle = n_colors - 2
        for i in range(n_middle):
            hue = (i + 1) / (n_middle + 1)   # spreads across spectrum
            sat = 0.75                       # strong color
            val = 0.85                       # not too bright (avoid white)
            r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
            colors.append(f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}")

        # Last: Collision (red)
        colors.append("#d62728")

        return ListedColormap(colors)

    def updateBinOwnership(self, binOwnership, staticState, cognitiveAgents, staticDataPresent=True):
        """
        Simultaneous ownership update with:
        - Static priority
        - Single-claim wins
        - Multi-claim resolved via previous ownership
        - Release of bins when agents leave

        Parameters
        ----------
        binOwnership : np.ndarray[int]
            Ownership map (modified in-place)
        staticState : np.ndarray[bool]
            Static occupancy (True = owned by static)
        cognitiveAgents : list
            Each agent must have:
                - currentAction: (start, stop) or None
        """

        # Step 0: copy previous ownership
        prevOwnership = binOwnership.copy()

        # Step 1: reset to static baseline
        binOwnership[:] = 0
        binOwnership[staticState] = 1  # static always wins

        # Step 2: build claim map
        fftSize = self.cfg.FFT_SIZE
        claim_counts = np.zeros(fftSize, dtype=np.int32)
        claimants = [[] for _ in range(fftSize)]
        transmitters = [[] for _ in range(fftSize)]  # NEW

        for idx, agent in enumerate(cognitiveAgents):
            if agent.currentAction is None:
                continue

            start, stop = agent.currentAction
            start = max(0, start)
            stop = min(fftSize, stop)

            if start >= stop:
                continue

            agent_id = idx + (2 if staticDataPresent else 1)

            for i in range(start, stop):
                claim_counts[i] += 1
                claimants[i].append(agent_id)

                if agent.isTransmitting:
                    transmitters[i].append(agent_id)  # NEW

        # Step 3: resolve ownership
        for i in range(fftSize):

            # Static always dominates
            if staticState[i]:
                continue

            if claim_counts[i] == 1:
                binOwnership[i] = claimants[i][0]

            elif claim_counts[i] > 1:
                prev_owner = prevOwnership[i]

                # Case 1: previous owner keeps it
                if prev_owner >= 2 and prev_owner in claimants[i]:
                    binOwnership[i] = prev_owner

                # Case 2: no previous owner → NEW RULE
                elif prev_owner == 0:
                    tx_list = transmitters[i]

                    if len(tx_list) == 1:
                        # exactly one transmitter → wins
                        binOwnership[i] = tx_list[0]
                    else:
                        # 0 or multiple transmitters → no owner
                        binOwnership[i] = 0

                # Case 3: previous owner lost claim
                else:
                    binOwnership[i] = 0

    def enumerate_agents_by_class(self, cognitiveAgents):
        counters = defaultdict(int)

        for agent in cognitiveAgents:
            class_name = agent.__class__.__name__
            counters[class_name] += 1
            yield agent, class_name, counters[class_name]

    def mean_std_every_n(self, rewards, n=4096):
        rewards = np.asarray(rewards)

        usable_len = (len(rewards) // n) * n

        if usable_len == 0:
            return np.array([]), np.array([]), np.array([])

        blocks = rewards[:usable_len].reshape(-1, n)

        mean = blocks.mean(axis=1)
        std = blocks.std(axis=1)

        x = np.arange(len(mean)) * n

        return x, mean, std


    def get_stat(self, stat_list, agent_type, idx, key):
        for s in stat_list:
            if s["agent_type"] == agent_type and s["agent_idx"] == idx:
                return s.get(key, None)
        return None
    

    def generate_range_doppler_map(
        self,
        agent,
        target_range_m=1500,
        target_velocity_mps=25,
        cpi_start=0,
        noise_power=0.001
    ):

        CPI = self.cfg.CPI_LEN
        FFT_SIZE = self.cfg.FFT_SIZE

        PW = 10.24e-6
        PRI = 204.8e-6

        c = 299792458.0

        Fs = FFT_SIZE / PW
        Ts = 1.0 / Fs

        PRI_samples = int(np.round(PRI * Fs))

        actions = agent.allActions[cpi_start:cpi_start + CPI]

        if len(actions) < CPI:
            raise ValueError("Need one full CPI")

        start_freq = (
            self.cfg.STARTING_FREQUENCY_MAP[
                self.cfg.STORED_STATE_MAP[self.cfg.SPECTRUM_FILES[self.cfg.DATA_CHOICE]]
            ]
        )

        waveform_matrix = np.zeros((CPI, FFT_SIZE), dtype=np.complex64)

        # Build agile spectra
        for m,(cf,bw) in enumerate(actions):
            bw_bins = max(1, int(np.round(bw / self.cfg.BIN_SIZE)))
            center_bin = int(np.round( (cf-start_freq) / self.cfg.BIN_SIZE ))
            lo = max(0, center_bin-bw_bins // 2)
            hi = min(FFT_SIZE, lo+bw_bins)
            waveform_matrix[m, lo:hi] = 1.0

        # Time-domain pulse
        tx = np.fft.ifft(waveform_matrix, axis=1)
        fc = np.mean([a[0] * 1e6 for a in actions])

        wavelength = c / fc
        fd = (2 * target_velocity_mps / wavelength)
        delay_sec = (2 * target_range_m / c)
        delay_samples = int(np.round(delay_sec * Fs))

        if delay_samples >= PRI_samples:
            raise ValueError("Target beyond PRI")

        rx = np.zeros((CPI, PRI_samples), dtype=np.complex64)

        # Build echoes
        for p in range(CPI):
            phase = np.exp(1j * 2 * np.pi * fd * p * PRI)
            usable = min(FFT_SIZE, PRI_samples - delay_samples)
            rx[p, delay_samples: delay_samples+usable] += (tx[p,:usable] * phase)

        # Noise
        # noise = (np.random.randn(*rx.shape) + 1j * np.random.randn(*rx.shape))

        # noise *= np.sqrt(noise_power / 2)

        # rx += noise

        # Matched filter
        range_profiles = np.zeros((CPI, PRI_samples), dtype=np.complex64)
        for p in range(CPI):
            mf = np.conj(tx[p][::-1])
            range_profiles[p] = np.convolve(rx[p], mf, mode='same')

        # Remove MF centering offset
        mf_delay = FFT_SIZE // 2
        range_profiles = np.roll(range_profiles, -mf_delay, axis=1)

        # Doppler FFT
        rdm = np.fft.fftshift(np.fft.fft(range_profiles, axis=0), axes=0)
        mag = np.abs(rdm)
        mag /= (np.max(mag) + 1e-12)
        rdm_db = 20 * np.log10(mag + 1e-12)
        rdm_db = np.clip(rdm_db, -40, 0)

        # Axes
        range_axis = (np.arange(PRI_samples) * Ts * c / 2)
        doppler_hz = np.fft.fftshift(np.fft.fftfreq(CPI, PRI))
        velocity_axis = (doppler_hz * wavelength / 2)

        plt.figure(figsize=(10,7))
        plt.imshow(
            rdm_db.T,
            extent=[
                velocity_axis[0],
                velocity_axis[-1],
                range_axis[0],
                range_axis[-1]
            ],
            aspect='auto',
            origin='lower',
            cmap='jet'
        )

        plt.xlabel("Velocity (m/s)")
        plt.ylabel("Range (m)")
        plt.colorbar(label="dB")
        plt.title(f"{agent.__class__.__name__}")
        plt.xlim(-20, 20)      # velocity axis (m/s)
        plt.ylim(900, 1100)   # range axis (m)
        plt.tight_layout()

    def save_plot(self, filename):
        filepath = os.path.join(
            self.cfg.OUTPUT_DIR,
            filename
        )

        plt.savefig(
            filepath,
            dpi=200,
            bbox_inches="tight"
        )

        print(f"Saved plot: {filepath}")
        if self.cfg.HEADLESS:
            plt.close()

    def initializeCognitiveAgents(self, startingFrequency):
        randomStartAgentRNG = np.random.default_rng(self.cfg.SEED)
        self.cfg.SEED += 1
        ddrqnSeed = self.cfg.SEED
        self.cfg.SEED += 1
        ppoSeed=self.cfg.SEED
        self.cfg.SEED += 1
        evoPpoSeed=self.cfg.SEED
        self.cfg.SEED += 1
        ablatedEvoPpoSeed=self.cfg.SEED
        self.cfg.SEED += 1
        mappoSeed=self.cfg.SEED
        self.cfg.SEED += 1

        cognitiveAgents = []

        # Random Single Action Agent
        for _ in range(self.cfg.AGENTS['random_start']):
            startIndex = torch.randint(0, self.cfg.ITERATIONS_PER_PULSE, (1,)).item() if self.cfg.RANDOM_START_INDICES else 0
            randAgent = FixedStartAgent(currentAction=(160,250),
                                        rng=randomStartAgentRNG, 
                                        startIndex=startIndex, 
                                        binSize=self.cfg.BIN_SIZE, 
                                        startingFrequency=startingFrequency, 
                                        pulsesPerAction=self.cfg.PULSES_PER_ACTION,
                                        fullObservation=(not self.cfg.LIMIT_OBSERVATION))
            randAgent.storeAction(randAgent.curActionAsCenterFreqBW())
            cognitiveAgents.append(randAgent)
            
        # HASAA Agent Parameters
        for _ in range(self.cfg.AGENTS['hasaa']):
            startIndex = torch.randint(0, self.cfg.ITERATIONS_PER_PULSE, (1,)).item() if self.cfg.RANDOM_START_INDICES else 0
            hasaaAgent = HASAAAgent(startIndex=startIndex, 
                                binSize=self.cfg.BIN_SIZE, 
                                startingFrequency=startingFrequency, 
                                pulsesPerAction=self.cfg.PULSES_PER_ACTION,
                                fullObservation=(not self.cfg.LIMIT_OBSERVATION))
            cognitiveAgents.append(hasaaAgent)
            
        # PPO Agent Parameters
        for ppoAgentI in range(self.cfg.AGENTS['ppo']):
            bestConfig = {
                "lr": 3.62e-4,   # log-uniform
                "gamma": 0.9514,                        # uniform
                "lam": 0.9033,
                "clip": 0.277,
                "entropy_coef": 0.04019,
                "batch_size": 64,
                "bptt_chunk": 16
            }

            startIndex = torch.randint(0, self.cfg.ITERATIONS_PER_PULSE, (1,)).item() if self.cfg.RANDOM_START_INDICES else 0
            ppoAgent = PPOAgent(fftSize=self.cfg.FFT_SIZE,
                                observationSize=self.cfg.OBSERVATION_BIN_SIZE,
                                cpiLen=self.cfg.CPI_LEN, 
                                iterationsPerPulse=self.cfg.ITERATIONS_PER_PULSE,
                                observationCenterCount=self.cfg.OBSERVATION_CENTER_COUNT,
                                device=self.cfg.DEVICE,
                                gamma=bestConfig.get("gamma"),
                                lam=bestConfig.get("lam"),
                                clip_eps=bestConfig.get("clip"),
                                lr=bestConfig.get("lr"),
                                batch_size=bestConfig.get("batch_size"),
                                bptt_chunk=bestConfig.get("bptt_chunk"),
                                entropy_coef=bestConfig.get("entropy_coef"),
                                horizon=int(1024 / self.cfg.PULSES_PER_ACTION),
                                seed=ppoSeed+ppoAgentI,
                                startIndex=startIndex, 
                                binSize=self.cfg.BIN_SIZE, 
                                startingFrequency=startingFrequency, 
                                pulsesPerAction=self.cfg.PULSES_PER_ACTION,
                                fullObservation=(not self.cfg.LIMIT_OBSERVATION))
            cognitiveAgents.append(ppoAgent)

        # DDRQN Agent Parameters
        numDdrqnAgents = self.cfg.AGENTS['ddrqn']
        if numDdrqnAgents > 0:
            BANDWIDTHS = [96, 128, 160] #[32, 64, 96]
            CENTERS = np.linspace(0, self.cfg.FFT_SIZE-1, 32, dtype=int)
            observationCenterCount = (self.cfg.FFT_SIZE + self.cfg.OBSERVATION_BIN_SIZE - 1) // self.cfg.OBSERVATION_BIN_SIZE
            OBSERVATION_CENTERS = np.linspace(
                self.cfg.OBSERVATION_BIN_SIZE // 2,
                self.cfg.FFT_SIZE - self.cfg.OBSERVATION_BIN_SIZE // 2,
                observationCenterCount,
                dtype=int
            )
            DDRQN_ACTIONS = []
            for bw in BANDWIDTHS:
                for tx_center in CENTERS:

                    start = max(0, tx_center - bw // 2)
                    stop = min(self.cfg.FFT_SIZE, start + bw)

                    if stop - start != bw:
                        continue
                    if self.cfg.LIMIT_OBSERVATION:
                        for obs_centers in itertools.combinations_with_replacement(OBSERVATION_CENTERS, self.cfg.OBSERVATION_CENTER_COUNT):
                            DDRQN_ACTIONS.append((start, stop, obs_centers))
                    else:
                        DDRQN_ACTIONS.append((start, stop))
            for ddrqnI in range(numDdrqnAgents):
                bestConfig = {
                    "lr": 4.42e-5,   # log-uniform
                    "gamma": 0.9281,                        # uniform
                    "epsilon": 0.8175,
                    "batch_size": 32            
                }
                
                startIndex = torch.randint(0, self.cfg.ITERATIONS_PER_PULSE, (1,)).item() if self.cfg.RANDOM_START_INDICES else 0
                ddrqnAgent = DDRQNAgent(actionList=DDRQN_ACTIONS,
                                    fftSize=self.cfg.FFT_SIZE,
                                    observationSize=self.cfg.OBSERVATION_BIN_SIZE,
                                    seed=ddrqnSeed+ddrqnI,
                                    cpiLen=self.cfg.CPI_LEN, 
                                    iterationsPerPulse=self.cfg.ITERATIONS_PER_PULSE, 
                                    observationCenterCount=self.cfg.OBSERVATION_CENTER_COUNT, 
                                    device=self.cfg.DEVICE,
                                    epsilon=bestConfig.get("epsilon"),
                                    gamma=bestConfig.get("gamma"),
                                    lr=bestConfig.get("lr"), 
                                    batch_size=bestConfig.get("batch_size"),
                                    startIndex=startIndex, 
                                    binSize=self.cfg.BIN_SIZE, 
                                    startingFrequency=startingFrequency, 
                                    pulsesPerAction=self.cfg.PULSES_PER_ACTION,
                                    fullObservation=(not self.cfg.LIMIT_OBSERVATION))
                cognitiveAgents.append(ddrqnAgent)
        # EvoPPO Agent Initialization
        for evoPpoAgentI in range(self.cfg.AGENTS['evo_ppo']):
            base_genome = {
                "lr": 2.82e-4,
                "gamma": 0.975,
                "lam": 0.95,
                "clip_eps": 0.2,
                "entropy_coef_tx": 0.005,
                "entropy_coef_obs": 0.005
            }
            # base_genome = None # Random Genomes
            startIndex = torch.randint(0, self.cfg.ITERATIONS_PER_PULSE, (1,)).item() if self.cfg.RANDOM_START_INDICES else 0
            evoPpoAgent = EvoPPOAgent(
                population_size=5,
                base_genome=base_genome,
                mutation_scale=0.05,
                elite_fraction=.4,
                fresh_fraction=0.2,
                seed=evoPpoSeed + evoPpoAgentI, #42075 is good for random genomes and weights?
                device=self.cfg.DEVICE,
                fftSize=self.cfg.FFT_SIZE,
                observationSize=self.cfg.OBSERVATION_BIN_SIZE,
                cpiLen=self.cfg.CPI_LEN, 
                iterationsPerPulse=self.cfg.ITERATIONS_PER_PULSE,
                observationCenterCount=self.cfg.OBSERVATION_CENTER_COUNT,
                startIndex=startIndex, 
                binSize=self.cfg.BIN_SIZE, 
                startingFrequency=startingFrequency, 
                pulsesPerAction=self.cfg.PULSES_PER_ACTION,
                fullObservation=(not self.cfg.LIMIT_OBSERVATION)
            )
            cognitiveAgents.append(evoPpoAgent)

        # Ablated EvoPPO Agent Initialization
        for evoPpoAgentI in range(self.cfg.AGENTS['ablated_evo_ppo']):
            base_genome = {
                "lr": 2.82e-4,
                "gamma": 0.975,
                "lam": 0.95,
                "clip_eps": 0.2,
                "entropy_coef_tx": 0.005,
                "entropy_coef_obs": 0.005
            }
            startIndex = torch.randint(0, self.cfg.ITERATIONS_PER_PULSE, (1,)).item() if self.cfg.RANDOM_START_INDICES else 0
            ablatedEvoPpoAgent = AblatedEvoPPOAgent(
                fftSize=self.cfg.FFT_SIZE,
                observationSize=self.cfg.OBSERVATION_BIN_SIZE,
                cpiLen=self.cfg.CPI_LEN, 
                iterationsPerPulse=self.cfg.ITERATIONS_PER_PULSE,
                observationCenterCount=self.cfg.OBSERVATION_CENTER_COUNT,
                device=self.cfg.DEVICE,
                genome=base_genome,
                seed=ablatedEvoPpoSeed + evoPpoAgentI, #42075 is good for random genomes and weights?
                startIndex=startIndex, 
                binSize=self.cfg.BIN_SIZE, 
                horizon=1024,
                startingFrequency=startingFrequency, 
                pulsesPerAction=self.cfg.PULSES_PER_ACTION,
                fullObservation=(not self.cfg.LIMIT_OBSERVATION)
            )
            cognitiveAgents.append(ablatedEvoPpoAgent)

        for _ in range(self.cfg.AGENTS['mappo']):
            bestConfig = {
                "lr": 1.0e-4,   # log-uniform
                "gamma": 0.9514,                        # uniform
                "lam": 0.9033,
                "clip": 0.277,
                "entropy_coef": 0.004019,
                "batch_size": 64,
                "bptt_chunk": 16
            }

            startIndex = torch.randint(0, self.cfg.ITERATIONS_PER_PULSE, (1,)).item() if self.cfg.RANDOM_START_INDICES else 0
            
            
            mappoCoordinator = MAPPOCoordinator(
                num_agents=self.cfg.MAPPO["agent_count"],
                device=self.cfg.DEVICE,
                hidden_dim=64,
                critic_hidden=256,
                lr=bestConfig.get("lr"),
                horizon=1024,
                gamma=bestConfig.get("gamma"),
                lam=bestConfig.get("lam"),
                num_epochs=10,
                batch_size=16,
                bptt_chunk=32,
                clip_eps=bestConfig.get("clip"),
                value_coef=0.5,
                max_grad_norm=0.5,
                seed=mappoSeed

                # observationSize=self.cfg.OBSERVATION_BIN_SIZE, 
                # spectrum_dim=26,
                # action_dim = (
                #     2 + self.cfg.OBSERVATION_CENTER_COUNT if self.cfg.LIMIT_OBSERVATION
                #     else 2
                # ),
                # num_heads=3,
                # num_snapshots=self.cfg.ITERATIONS_PER_PULSE,
                # fullObservation=(not self.cfg.LIMIT_OBSERVATION),
                # device=self.cfg.DEVICE,
                # clip=bestConfig.get("clip"),
                # entropy_coef=bestConfig.get("entropy_coef"), 
                # batch_size=bestConfig.get("batch_size"), 
                # bptt_chunk=bestConfig.get("bptt_chunk"),
                # rollout_length=1024, 
                # epochs=10, 
                # hidden_dim=64,
                # max_grad_norm=0.5,
                # seed=mappoSeed
            )
            startIndex = torch.randint(0, self.cfg.ITERATIONS_PER_PULSE, (1,)).item() if self.cfg.RANDOM_START_INDICES else 0
            for ppoAgentI in range(self.cfg.MAPPO["agent_count"]):
                mappoAgent = MAPPOAgent(
                    currentAction=None, 
                    fftSize=self.cfg.FFT_SIZE, 
                    observationSize=self.cfg.OBSERVATION_BIN_SIZE,
                    cpiLen=self.cfg.CPI_LEN, 
                    iterationsPerPulse=self.cfg.ITERATIONS_PER_PULSE, 
                    observationCenterCount=self.cfg.OBSERVATION_CENTER_COUNT,
                    coordinator=mappoCoordinator, 
                    device=self.cfg.DEVICE,
                    gamma=bestConfig.get("gamma"),
                    lam=bestConfig.get("lam"),
                    clip_eps=bestConfig.get("clip"),
                    lr=bestConfig.get("lr"),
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
                    seed=mappoSeed + ppoAgentI + 1,
                    startIndex=startIndex,
                    binSize=self.cfg.BIN_SIZE, 
                    startingFrequency=startingFrequency, 
                    pulsesPerAction=self.cfg.PULSES_PER_ACTION,
                    fullObservation=(not self.cfg.LIMIT_OBSERVATION)
                )
                cognitiveAgents.append(mappoAgent)
                

        if self.cfg.LOAD_CHECKPOINTS:
            load_agents(cognitiveAgents, self.cfg.CHECKPOINT_DIR, self.cfg.DEVICE)


        return cognitiveAgents

    def initializeStaticAgents(self, seed=None):
        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng(self.cfg.SEED)
            self.cfg.SEED += 1

        staticAgents = []
        for staticAgent in range(self.cfg.AGENTS['static']['fat']): # pw .1 - .25K, interval 10K, 150-175 bins wide
            staticAgents.append(StaticAgent(rng=rng, staticType=StaticType.Fat, agentTypeIndex=staticAgent))
        for staticAgent in range(self.cfg.AGENTS['static']['skinny']): # pw .25K, interval 2K, 20 bins wide
            staticAgents.append(StaticAgent(rng=rng, staticType=StaticType.Skinny, agentTypeIndex=staticAgent))
        for staticAgent in range(self.cfg.AGENTS['static']['pulsed']): # pw .1K, interval = 4K, 30-40 bins wide on/off
            staticAgents.append(StaticAgent(rng=rng, staticType=StaticType.Pulsed, agentTypeIndex=staticAgent))
        for staticAgent in range(self.cfg.AGENTS['static']['rectangular']): # pw = 50, interval = 10 -250,  60-680 bins
            staticAgents.append(StaticAgent(rng=rng, staticType=StaticType.Rectangular, agentTypeIndex=staticAgent))

        return staticAgents

    def load_recording(self, data_choice):
        realDataFilename = self.cfg.SPECTRUM_FILES[data_choice]
        storedStateFile = self.cfg.STORED_STATE_MAP[realDataFilename]
        startingFrequency = self.cfg.STARTING_FREQUENCY_MAP[storedStateFile]

        if os.path.exists(storedStateFile):
            with np.load(storedStateFile) as npz:
                states = npz["states"]
        else:
            if not os.path.exists(realDataFilename):
                raise FileNotFoundError(realDataFilename)

            sp = SignalProcessor(self.cfg)
            states = []

            with open(realDataFilename, "rb") as f:
                while True:
                    state = sp.compute_state_from_file(f)
                    if state is None:
                        break
                    states.append(state)

            states = np.stack(states)

            np.savez_compressed(storedStateFile, states=states)

        return {
            "name": data_choice,
            "states": states,
            "startingFrequency": startingFrequency,
        }

    def load_all_recordings(self):
        datasets = {}

        train_split = self.cfg.TRAIN_SPLIT
        validation_split = self.cfg.VALIDATION_SPLIT
        eval_split = self.cfg.EVAL_SPLIT

        self.totalTrainSnapshots = 0

        for choice in self.cfg.DATA_CHOICES:
            recording = self.load_recording(choice)
            states = recording["states"]

            n = len(states)

            train_end = int(n * train_split)
            self.totalTrainSnapshots += train_end
            validation_end = train_end + int(n * validation_split)
            eval_end = min(validation_end + int(n * eval_split), n)

            train = states[:train_end]
            validation = states[train_end:validation_end]
            eval = states[validation_end:eval_end]

            datasets[choice] = {
                "name": choice,
                "startingFrequency": recording["startingFrequency"],
                "train": train,
                "validation": validation,
                "test": eval,
            }

            print(
                f"\n{choice}: {n:,} total snapshots"
                f"\n  Training:   {len(train):,}"
                f"\n  Validation: {len(validation):,}"
                f"\n  Test:       {len(eval):,}"
            )

        return datasets

    def make_training_schedule(self, datasets):
        block_size = self.cfg.TRAIN_BLOCK_SIZE
        blocks = []

        for name, dataset in datasets.items():
            states = dataset["train"]

            for start in range(0, len(states), block_size):
                end = min(start + block_size, len(states))

                blocks.append({
                    "name": name,
                    "states": states[start:end],
                    "startingFrequency": dataset["startingFrequency"],
                })

        if self.cfg.SHUFFLE_TRAIN_BLOCKS:
            rng = np.random.default_rng(self.cfg.SEED)
            rng.shuffle(blocks)

        print(f"\nCreated {len(blocks)} training blocks.")

        return blocks

    def _prepare_agents_for_segment(self, cognitiveAgents, eval_mode):
        for agent in cognitiveAgents:
            if eval_mode:
                agent.setEvalMode()
            else:
                agent.setTrainMode()

            agent.beginEpisode()

    def run_agent_validation(self, datasets, pending_agents):
        if not pending_agents:
            return

        original_multi_agent = self.cfg.MULTI_AGENT
        original_eval_mode = self.cfg.EVAL_MODE

        history_lengths = self._save_validation_history_lengths(pending_agents)

        try:
            self.cfg.MULTI_AGENT = False
            self.cfg.EVAL_MODE = True

            # Start validation for each pending population.
            for agent in pending_agents:
                agent.beginValidation()

            active_agents = list(pending_agents)
            validation_round = 0

            # Each round evaluates one individual from every active agent.
            while active_agents:
                validation_round += 1

                print("\n" + "-" * 70)
                print(f"VALIDATION ROUND {validation_round}")
                print("-" * 70)

                # Evaluate the current individual on every validation recording.
                for recording_idx, (name, dataset) in enumerate(datasets.items()):
                    validation_data = dataset["validation"]

                    if len(validation_data) == 0:
                        raise ValueError(f"Empty validation dataset for recording {name}.")

                    self._run_validation_recording(
                        realData=validation_data,
                        recordingName=name,
                        startingFrequency=dataset["startingFrequency"],
                        agents=active_agents,
                        staticSeed=42069 + recording_idx,
                    )

                # All recordings have now been evaluated for this round.
                # Finalize each agent's current individual independently.
                finished_agents = []

                for agent in active_agents:
                    population_finished = agent.finishValidationIndividual()

                    if population_finished:
                        print(f"\nAgent {agent.get_name()} completed its population.")
                        fitnesses = agent.endValidation()
                        print("Validation fitness:", fitnesses)
                        finished_agents.append(agent)

                # Remove agents that have completed their populations.
                active_agents = [agent for agent in active_agents if agent not in finished_agents]

        finally:
            # Remove temporary validation entries from persistent histories.
            self._restore_validation_history_lengths(pending_agents, history_lengths)

            self.cfg.MULTI_AGENT = original_multi_agent
            self.cfg.EVAL_MODE = original_eval_mode

    def _run_validation_recording(
        self,
        realData,
        recordingName,
        startingFrequency,
        agents,
        staticSeed,
    ):
        iterations = len(realData)

        if iterations == 0:
            raise ValueError(f"Empty validation dataset: {recordingName}")

        print(
            f"\nValidating {recordingName} "
            f"({iterations:,} snapshots) "
            f"| Agents: {len(agents)}"
        )

        # Each recording starts from the same static environment for every
        # validation round. This prevents the GA from selecting individuals
        # based on different randomly generated interference.
        staticAgents = self.initializeStaticAgents(seed=staticSeed)

        staticDataPresent = (
            len(staticAgents) > 0 or not self.cfg.SIM_MODE
        )

        # Configure each agent for this recording.
        self._configure_recording_frequency(
            agents,
            startingFrequency
        )

        for agent in agents:
            agent.beginEpisode()

        binOwnership = np.zeros(
            self.cfg.FFT_SIZE,
            dtype=np.int8
        )

        for i in range(iterations):

            if i % 100_000 == 0:
                print(
                    f"{recordingName}: "
                    f"{int(i / 1000)} K validation iterations completed."
                )

            # Generate actions for each active agent.
            for agent in agents:
                if len(agent.lastPulseStates) != agent.iterationsPerPulse:
                    continue

                if i % agent.iterationsPerAction == agent.startIndex:
                    agent.selectAction(eval_mode=True, obs_only=False)
                    agent.storeAction(agent.curActionAsCenterFreqBW())

                elif (
                    i % agent.iterationsPerPulse == agent.startIndex
                    and agent.currentAction is not None
                ):
                    agent.selectAction(eval_mode=True, obs_only=True)
                    agent.storeAction(agent.curActionAsCenterFreqBW())

                elif (
                    i % agent.iterationsPerPulse
                    == (
                        agent.startIndex + 1
                    ) % agent.iterationsPerPulse
                ):
                    agent.isTransmitting = False

            # Construct the static environment.
            currentState = self.initState()

            for staticAgent in staticAgents:
                staticAgent.iterateCurrentAction()

                currentState = self.updateStateInterval(
                    currentState,
                    staticAgent.currentAction
                )

            # Insert recorded spectrum activity.
            if not self.cfg.SIM_MODE:
                currentState = currentState | realData[i]

            staticState = currentState.copy()

            # MULTI_AGENT=False means no cognitive agent transmissions are
            # inserted into the environment or another agent's observation.
            # Each agent is evaluated against the same static/recorded activity.

            # Update ownership and calculate rewards for all active agents.
            self.updateBinOwnership(
                binOwnership=binOwnership,
                staticState=staticState,
                cognitiveAgents=agents,
                staticDataPresent=staticDataPresent
            )

            Rewards.computeRewardsForAgents(
                cognitiveAgents=agents,
                binOwnership=binOwnership,
                config=self.cfg,
                staticDataPresent=staticDataPresent
            )

            # Give each agent its next observation.
            # Since MULTI_AGENT=False, every agent receives only the static
            # and recorded spectrum state.
            for agent in agents:
                observation_state = staticState.copy()

                if (
                    self.cfg.LIMIT_OBSERVATION
                    and not isinstance(agent, HASAAAgent)
                ):
                    snapshot_idx = (
                        i - agent.startIndex
                    ) % self.cfg.ITERATIONS_PER_PULSE

                    offset_idx = min(
                        snapshot_idx * agent.observationCenterCount
                        // self.cfg.ITERATIONS_PER_PULSE,
                        agent.observationCenterCount - 1
                    )

                    observation = self.get_observation_window(
                        observation_state,
                        agent,
                        offset_idx
                    )

                    agent.lastPulseStates.append(observation)

                else:
                    agent.lastPulseStates.append(observation_state)

        # Finish the recording episode for each agent.
        for agent in agents:
            agent.endEpisode()

    def _save_validation_history_lengths(self, agents):
        histories = {}
        for agent in agents:
            histories[id(agent)] = {
                "allActions": len(agent.allActions),
                "allRewards": len(agent.allRewards),
                "collisions": len(agent.collisions),
            }
        return histories

    def _restore_validation_history_lengths(self, agents, histories):
        for agent in agents:
            saved = histories[id(agent)]
            del agent.allActions[saved["allActions"]:]
            del agent.allRewards[saved["allRewards"]:]
            del agent.collisions[saved["collisions"]:]

    def run_recording_segment(
        self,
        realData,
        recordingName,
        startingFrequency,
        cognitiveAgents,
        eval_mode,
        segment_type,
        allStates,
        observationStates
    ):
        iterations = len(realData)

        if iterations == 0:
            raise ValueError(f"Empty dataset for {recordingName}")

        self.cfg.EVAL_MODE = eval_mode

        currentState = staticState = cognitiveState = self.initState()

        occupiedBwPerIteration = []
        deadspace = []

        # Fresh static environment for this segment.
        staticAgents = self.initializeStaticAgents()

        binOwnership = np.zeros(self.cfg.FFT_SIZE, dtype=np.int8)

        staticDataPresent = len(staticAgents) > 0 or not self.cfg.SIM_MODE

        print(
            f"\nRunning {segment_type}: {recordingName} "
            f"({iterations:,} snapshots)"
        )

        # Main environment loop
        for i in range(iterations):

            if i % 100_000 == 0:
                print(f"{recordingName}: {int(i / 1000)} K iterations completed.")

            # Generate actions for cognitive agents
            for agent in cognitiveAgents:
                if len(agent.lastPulseStates) == agent.iterationsPerPulse:
                    if i % agent.iterationsPerAction == agent.startIndex:
                        agent.selectAction(eval_mode=eval_mode, obs_only=False)
                        agent.storeAction(agent.curActionAsCenterFreqBW())
                    elif (
                        i % agent.iterationsPerPulse == agent.startIndex
                        and agent.currentAction is not None
                    ):
                        agent.selectAction(eval_mode=eval_mode, obs_only=True)
                        agent.storeAction(agent.curActionAsCenterFreqBW())
                    elif (
                        i % agent.iterationsPerPulse
                        == ((agent.startIndex + 1) % agent.iterationsPerPulse)
                    ):
                        agent.isTransmitting = False

            # Generate static-agent activity
            currentState = self.initState()

            for staticAgent in staticAgents:
                staticAgent.iterateCurrentAction()

                currentState = self.updateStateInterval(
                    currentState,
                    staticAgent.currentAction
                )

            # Insert recorded spectrum data
            if not self.cfg.SIM_MODE:
                currentState = currentState | realData[i]

            environmentalState = currentState.copy()
            staticState = currentState.copy()

            # Add cognitive-agent transmissions
            cognitiveState = self.initState()

            if self.cfg.MULTI_AGENT:
                for agent in cognitiveAgents:
                    if agent.isTransmitting:
                        cognitiveState = self.updateStateInterval(
                            cognitiveState,
                            agent.currentAction
                        )

            currentState = currentState | cognitiveState

            occupiedBwPerIteration.append(np.sum(currentState) * self.cfg.BIN_SIZE)

            # Update bin ownership
            self.updateBinOwnership(
                binOwnership=binOwnership,
                staticState=staticState,
                cognitiveAgents=cognitiveAgents,
                staticDataPresent=staticDataPresent
            )

            # Collect labeled/observation states for visualization
            if (eval_mode and i >= iterations-self.cfg.SPECTRUM_SAMPLE_SIZE):
                allStates.append(
                    self.build_labeled_state(
                        staticState=environmentalState,
                        listOfAgents=cognitiveAgents,
                        binOwnership=binOwnership,
                        staticDataPresent=staticDataPresent
                    )
                )

                observationStates.append(
                    self.build_observation_state(
                        staticState=environmentalState,
                        listOfAgents=cognitiveAgents,
                        iteration=i,
                        staticDataPresent=staticDataPresent
                    )
                )

            # Measure largest available spectrum gap
            deadSpaceInterval = self.getLargestDeadSpaceInterval(currentState)

            if deadSpaceInterval is None:
                deadspace.append(0)
            else:
                deadspace.append(
                    (deadSpaceInterval[1] - deadSpaceInterval[0])
                    * self.cfg.BIN_SIZE
                )

            # Calculate rewards
            Rewards.computeRewardsForAgents(
                cognitiveAgents=cognitiveAgents,
                binOwnership=binOwnership,
                config=self.cfg,
                staticDataPresent=staticDataPresent
            )

            # Store next observation for each cognitive agent
            for agent in cognitiveAgents:
                prevStateWithoutAgent = staticState.copy()

                if self.cfg.MULTI_AGENT:
                    for agent2 in cognitiveAgents:
                        if agent != agent2 and agent2.isTransmitting:
                            prevStateWithoutAgent = self.updateStateInterval(
                                prevStateWithoutAgent,
                                agent2.currentAction
                            )
                if self.cfg.LIMIT_OBSERVATION and not isinstance(agent, HASAAAgent):
                    snapshot_idx = (
                        i - agent.startIndex
                    ) % self.cfg.ITERATIONS_PER_PULSE
                    offset_idx = min(
                        snapshot_idx * agent.observationCenterCount
                        // self.cfg.ITERATIONS_PER_PULSE,
                        agent.observationCenterCount - 1
                    )
                    observation = self.get_observation_window(
                        prevStateWithoutAgent,
                        agent,
                        offset_idx
                    )
                    agent.lastPulseStates.append(observation)
                else:
                    agent.lastPulseStates.append(prevStateWithoutAgent)

            # Update agents only during training
            if not eval_mode:
                for agent in cognitiveAgents:
                    agent.storeAndUpdate()

        # End of segment
        for agent in cognitiveAgents:
            if hasattr(agent, "endEpisode"):
                agent.endEpisode()

        return {
            "recording": recordingName,
            "segment_type": segment_type,
            "startingFrequency": startingFrequency,
            "iterations": iterations,
            "occupiedBandwidth": np.asarray(occupiedBwPerIteration),
            "deadspace": np.asarray(deadspace),
            "allStates": allStates,
            "observationStates": observationStates,
        }

    def combine_evaluation_results(self, individual_results):
        names = list(individual_results.keys())

        occupied = [individual_results[name]["occupiedBandwidth"] for name in names]
        deadspace = [individual_results[name]["deadspace"] for name in names]

        # Equal importance for each recording.
        macro_occupied = np.mean([np.mean(x) for x in occupied])
        macro_deadspace = np.mean([np.mean(x) for x in deadspace])

        # Each snapshot contributes equally.
        combined_occupied = np.concatenate(occupied)
        combined_deadspace = np.concatenate(deadspace)

        return {
            "recordings": names,
            "macro": {
                "meanOccupiedBandwidth": macro_occupied,
                "meanDeadspace": macro_deadspace,
            },
            "sampleWeighted": {
                "meanOccupiedBandwidth": np.mean(combined_occupied),
                "meanDeadspace": np.mean(combined_deadspace),
            },
            "timeSeries": {
                "occupiedBandwidth": combined_occupied,
                "deadspace": combined_deadspace,
            },
        }

    def save_multi_recording_results(
        self,
        individual_results,
        combined_results
    ):
        rows = []

        # Individual evaluation results.
        for name, result in individual_results.items():
            rows.append({
                "Recording": name,
                "Evaluation Snapshots": result["iterations"],
                "Mean Occupied BW": np.mean(result["occupiedBandwidth"]),
                "Mean Deadspace": np.mean(result["deadspace"]),
                "Result Type": "Individual",
            })

        # Macro average.
        rows.append({
            "Recording": "Combined (Macro)",
            "Evaluation Snapshots": sum(
                result["iterations"]
                for result in individual_results.values()
            ),
            "Mean Occupied BW":
                combined_results["macro"]["meanOccupiedBandwidth"],
            "Mean Deadspace":
                combined_results["macro"]["meanDeadspace"],
            "Result Type": "Equal-weight average",
        })

        # Sample-weighted average.
        rows.append({
            "Recording": "Combined (Sample Weighted)",
            "Evaluation Snapshots": sum(
                result["iterations"]
                for result in individual_results.values()
            ),
            "Mean Occupied BW":
                combined_results["sampleWeighted"]["meanOccupiedBandwidth"],
            "Mean Deadspace":
                combined_results["sampleWeighted"]["meanDeadspace"],
            "Result Type": "Sample-weighted average",
        })

        dfs = []
        dfs.append((pd.DataFrame(rows), "Multi-Recording Results"))

        # Save the individual time-series data as well.
        # time_series_rows = []

        # for name, result in individual_results.items():
        #     for i, (occupied, deadspace) in enumerate(zip(
        #         result["occupiedBandwidth"],
        #         result["deadspace"]
        #     )):
        #         time_series_rows.append({
        #             "Recording": name,
        #             "Iteration": i,
        #             "Occupied BW": occupied,
        #             "Deadspace": deadspace,
        #         })

        #     dfs.append((pd.DataFrame(time_series_rows), "Evaluation Time Series"))
        self.saveToExcelFile(dfs, self.cfg.OUTPUT_DIR, self.cfg.OUTPUT_FILE)
        
    def saveToExcelFile(self, dfs, output_dir, output_file):
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        base, ext = os.path.splitext(output_file)
        i = 1
        while True:
            try:
                file_exists = os.path.exists(output_file)
                writer_kwargs = {
                    "engine": "openpyxl",
                    "mode": "a" if file_exists else "w",
                }
                if file_exists:
                    writer_kwargs["if_sheet_exists"] = "replace"
                with pd.ExcelWriter(output_file, **writer_kwargs) as writer:
                    for df, sheetName in dfs:
                        df.to_excel(
                            writer,
                            sheet_name=sheetName,
                            index=False
                        )
                print(f"\nSaved to {output_file}")
                break
            except PermissionError:
                output_file = f"{base}_{i}{ext}"
                i += 1

    def _configure_recording_frequency(self, cognitiveAgents, startingFreq):
        for agent in cognitiveAgents:
            agent.startingFrequency = startingFreq

    def run(self):
        # 1. Load and split all recordings.
        datasets = self.load_all_recordings()
        allStates = []
        observationStates = []

        if not datasets:
            raise RuntimeError("No recordings were loaded.")

        first_dataset = next(iter(datasets.values()))

        # 2. Initialize cognitive agents once.
        self.cfg.EVAL_MODE = False

        cognitiveAgents = self.initializeCognitiveAgents(first_dataset["startingFrequency"])

        # 3. Create shuffled temporal training blocks.
        training_schedule = self.make_training_schedule(datasets)
        block_timings = []

        print("\n" + "=" * 70)
        print("TRAINING ACROSS RECORDINGS")
        print("=" * 70)

        for block_idx, block in enumerate(training_schedule):
            print(
                f"\nTraining block {block_idx + 1}/{len(training_schedule)} "
                f"| Recording: {block['name']} "
                f"| Samples: {len(block['states']):,}"
            )

            # Start timing this block.
            block_start = time.perf_counter()

            self._prepare_agents_for_segment(
                cognitiveAgents,
                eval_mode=False
            )

            self._configure_recording_frequency(
                cognitiveAgents,
                block["startingFrequency"]
            )

            self.run_recording_segment(
                realData=block["states"],
                recordingName=block["name"],
                startingFrequency=block["startingFrequency"],
                cognitiveAgents=cognitiveAgents,
                eval_mode=False,
                segment_type="train",
                allStates=allStates,
                observationStates=observationStates
            )

            training_time = time.perf_counter() - block_start
            validation_time = 0.0

           # Check for populations requiring validation.
            pending_agents = [agent for agent in cognitiveAgents if agent.has_pending_validation()]

            if pending_agents:
                print("\n" + "=" * 70)
                print("EvoPPO POPULATION VALIDATION")
                print("=" * 70)

                validation_start = time.perf_counter()

                self.run_agent_validation(datasets=datasets, pending_agents=pending_agents)

                validation_time = time.perf_counter() - validation_start

            total_time = time.perf_counter() - block_start

            block_timings.append({
                "block": block_idx + 1,
                "recording": block["name"],
                "training_time": training_time,
                "validation_time": validation_time,
                "total_time": total_time
            })

            print(
                f"\nBlock timing:"
                f"\n  Training:   {training_time:.2f} s"
                f"\n  Validation: {validation_time:.2f} s"
                f"\n  Total:      {total_time:.2f} s"
            )

        print("\n" + "=" * 70)
        print("TRAINING COMPUTATIONAL COST SUMMARY")
        print("=" * 70)
        total_training = sum(x["training_time"] for x in block_timings)
        total_validation = sum(x["validation_time"] for x in block_timings)
        total_runtime = sum(x["total_time"] for x in block_timings)
        print(f"{'Block':<10} {'Training (s)':>15} {'Validation (s)':>17} {'Total (s)':>13}")
        for result in block_timings:
            print(
                f"{result['block']:<10} "
                f"{result['training_time']:>15.2f} "
                f"{result['validation_time']:>17.2f} "
                f"{result['total_time']:>13.2f}"
            )

        print("-" * 60)
        print(f"{'TOTAL':<10} {total_training:>15.2f} {total_validation:>17.2f} {total_runtime:>13.2f}")

        # 4. Finish training.
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)

        for agent in cognitiveAgents:
            if hasattr(agent, "finishTraining"):
                agent.finishTraining()

            agent.setEvalMode()

        self.cfg.EVAL_MODE = True

        # 5. Evaluate each held-out recording independently.
        individual_results = {}

        print("\n" + "=" * 70)
        print("INDIVIDUAL EVALUATION")
        print("=" * 70)

        test_set_results = []

        for name, dataset in datasets.items():
            print(f"\nEvaluating recording: {name}")
            test_set_results.append((name, len(dataset["test"])))
            self._prepare_agents_for_segment(cognitiveAgents, eval_mode=True)
            self._configure_recording_frequency(cognitiveAgents, dataset["startingFrequency"])

            result = self.run_recording_segment(
                realData=dataset["test"],
                recordingName=name,
                startingFrequency=dataset["startingFrequency"],
                cognitiveAgents=cognitiveAgents,
                eval_mode=True,
                segment_type="test",
                allStates=allStates,
                observationStates=observationStates
            )

            individual_results[name] = result

        # 6. Aggregate results.
        combined_results = self.combine_evaluation_results(individual_results)

        # 7. Save results.
        self.save_multi_recording_results(
            individual_results=individual_results,
            combined_results=combined_results
        )

        print("\nMulti-recording experiment complete.")

        self.producePlots(cognitiveAgents, allStates, observationStates, test_set_results)

        return individual_results, combined_results

    # def run(self):
    #     currentState = staticState = cognitiveState = self.initState()
    #     occupiedBwPerIteration = []
    #     spectrumSampleSize=self.cfg.SPECTRUM_SAMPLE_SIZE
    #     allStates = []
    #     observationStates = []
    #     deadspace = [] # MHz
    #     torch.Generator(device=self.cfg.DEVICE).manual_seed(self.cfg.SEED)
    #     self.cfg.SEED += 1
        
    #     realDataFilename = self.cfg.SPECTRUM_FILES[self.cfg.DATA_CHOICE]
    #     storedStateFile = self.cfg.STORED_STATE_MAP[realDataFilename]
    #     startingFrequency = self.cfg.STARTING_FREQUENCY_MAP[storedStateFile]

    #     if not self.cfg.SIM_MODE and not os.path.exists(storedStateFile) and not os.path.exists(realDataFilename):
    #         print(f"Warning: files not found -> {storedStateFile} -> {realDataFilename}")
    #         self.cfg.SIM_MODE = True
        
    #     # If precomputed file exists, just load it
    #     if not self.cfg.SIM_MODE:
    #         if os.path.exists(storedStateFile):
    #             npz = np.load(storedStateFile)
    #             realData = npz["states"]  # shape (num_samples, fftSize), dtype=bool
    #             print("Loaded precomputed states:", realData.shape)
    #         else:
    #             realData = []
    #             sp = SignalProcessor(self.cfg)
    #             with open(realDataFilename, "rb") as f:
    #                 while True:
    #                     state = sp.compute_state_from_file(f)
    #                     if state is None:
    #                         break
    #                     realData.append(state)
                
    #             realData = np.stack(realData)  # (num_samples, fftSize)
                
    #             # Save for future reuse
    #             np.savez_compressed(storedStateFile, states=realData)
    #             print("Saved precomputed states:", realData.shape)

    #     iterations = self.cfg.ITERATIONS if self.cfg.SIM_MODE else realData.shape[0]
    #     timestep = pulseWidth = 10.24
    #     iterationsInPulse = int(self.cfg.PRI / timestep)

    #     staticAgents = self.initializeStaticAgents() # Static Agents For Simulating Environment
    #     cognitiveAgents = self.initializeCognitiveAgents(iterationsInPulse, startingFrequency)
        
    #     binOwnership = np.zeros(self.cfg.FFT_SIZE, dtype=np.int8) # 0=unowned, 1=staticOwner, 2+=cogUser

    #     spectrumSampleStartWindow = self.cfg.SPECTRUM_SAMPLE_SIZE
    #     spectrumSampleMiddleStart = (iterations // 2) - (self.cfg.SPECTRUM_SAMPLE_SIZE // 2)
    #     spectrumSampleMiddleEnd = (iterations // 2) + (self.cfg.SPECTRUM_SAMPLE_SIZE // 2)
    #     spectrumSampleEndStart = iterations - self.cfg.SPECTRUM_SAMPLE_SIZE

    #     staticDataPresent = len(staticAgents) > 0 or not self.cfg.SIM_MODE

    #     # main loop
    #     for i in range(iterations): # 1 = 12.8 microseconds
    #         if not self.cfg.EVAL_MODE and i == int(iterations * self.cfg.EVAL_SPLIT):
    #             self.cfg.EVAL_MODE = True
    #             for agent in cognitiveAgents:
    #                 agent.setEvalMode()
                    
    #         if i % 100_000 == 0:
    #             print(int(i/1000), "K iterations completed.")
            

    #         # Generate actions for agents
    #         for agent in cognitiveAgents:
    #             if len(agent.lastPulseStates) == agent.iterationsPerPulse:
    #                 if i % agent.iterationsPerAction == agent.startIndex: # every 204.8 usec
    #                     agent.selectAction(eval_mode=self.cfg.EVAL_MODE, obs_only=False)
    #                     agent.storeAction(agent.curActionAsCenterFreqBW())
    #                 elif i % agent.iterationsPerPulse == agent.startIndex and not agent.currentAction == None:
    #                     agent.selectAction(eval_mode=self.cfg.EVAL_MODE, obs_only=True)
    #                     agent.storeAction(agent.curActionAsCenterFreqBW())
    #                 elif i % agent.iterationsPerPulse == ((agent.startIndex+1) % agent.iterationsPerPulse): # Pulse lasts one iteration, then listens for PRI duration
    #                     agent.isTransmitting = False


    #         # Static Agent Actions. Simulate frequency changes
    #         currentState = self.initState()
    #         for staticAgent in staticAgents:
    #             staticAgent.iterateCurrentAction()
    #             currentState = self.updateStateInterval(currentState, staticAgent.currentAction)
            
    #         if self.cfg.SIM_MODE == False: # Use real Data
    #             currentState = currentState | realData[i%len(realData)]

    #         environmentalState = currentState.copy()
                        
    #         staticState = currentState.copy()

    #         cognitiveState = self.initState()
    #         # Update state
    #         if self.cfg.MULTI_AGENT:
    #             for agent in cognitiveAgents:
    #                 if agent.isTransmitting:
    #                     cognitiveState = self.updateStateInterval(cognitiveState, agent.currentAction)
    #         currentState = currentState | cognitiveState
    #         occupiedBwPerIteration.append(np.sum(currentState) * self.cfg.BIN_SIZE)
            
    #         self.updateBinOwnership(
    #             binOwnership=binOwnership, 
    #             staticState=staticState, 
    #             cognitiveAgents=cognitiveAgents,
    #             staticDataPresent=staticDataPresent
    #         )
    #         # Only build labeled state during sampling period
    #         if (
    #             i < spectrumSampleStartWindow 
    #             or (spectrumSampleMiddleStart <= i < spectrumSampleMiddleEnd)
    #             or i >= spectrumSampleEndStart
    #         ): 
    #             allStates.append(self.build_labeled_state(
    #                 staticState=environmentalState,
    #                 listOfAgents=cognitiveAgents,
    #                 binOwnership=binOwnership,
    #                 staticDataPresent=staticDataPresent
    #             ))
    #             observationStates.append(self.build_observation_state(
    #                 staticState=environmentalState,
    #                 listOfAgents=cognitiveAgents,
    #                 iteration=i,
    #                 iterationsInPulse=iterationsInPulse,
    #                 staticDataPresent=staticDataPresent
    #             ))
    #         deadSpaceInterval = self.getLargestDeadSpaceInterval(currentState)
    #         if deadSpaceInterval == None:
    #             deadspace.append(0)
    #         else: 
    #             deadspace.append((deadSpaceInterval[1] - deadSpaceInterval[0]) * self.cfg.BIN_SIZE)
            

    #         # Compute reward for cognitive agents
    #         Rewards.computeRewardsForAgents(
    #             cognitiveAgents=cognitiveAgents,
    #             binOwnership=binOwnership,
    #             config=self.cfg,
    #             staticDataPresent=staticDataPresent
    #         )

            
    #         # store new state space without the active agents action
    #         for agent in cognitiveAgents:
    #             prevStateWithoutAgent = staticState.copy()
    #             if self.cfg.MULTI_AGENT:
    #                 for agent2 in cognitiveAgents:
    #                     if agent != agent2 and agent2.isTransmitting:
    #                         prevStateWithoutAgent = self.updateStateInterval(prevStateWithoutAgent, agent2.currentAction)
    #             if self.cfg.LIMIT_OBSERVATION and not isinstance(agent, SAAAgent):
    #                 snapshot_idx = (i - agent.startIndex) % iterationsInPulse
    #                 offset_idx = min(
    #                     snapshot_idx * agent.observationCenterCount // iterationsInPulse,
    #                     agent.observationCenterCount-1
    #                 )
    #                 observation = self.get_observation_window(prevStateWithoutAgent, agent, offset_idx)
    #                 agent.lastPulseStates.append(observation)
    #             else:
    #                 agent.lastPulseStates.append(prevStateWithoutAgent)

    #         # Update agents
    #         if not self.cfg.EVAL_MODE: # every 204.8 usec
    #             for agent in cognitiveAgents:
    #                 agent.storeAndUpdate()

    #     realData = None
    def producePlots(self, cognitiveAgents, allStates, observationStates, test_set_results):
        staticDataPresent = not self.cfg.SIM_MODE or any(self.cfg.AGENTS["static"].values())
        for agentI, agent in enumerate(cognitiveAgents):
            self.generate_range_doppler_map(
                agent=agent,
                target_range_m=1040,
                target_velocity_mps=10,
                cpi_start=int(self.totalTrainSnapshots // 20 )
            )
            self.save_plot(self.cfg.EXPERIMENT_NAME + "_range_doppler_" + agent.__class__.__name__ + str(agentI) + ".png")

        if self.cfg.AUTO_SAVE_LATEST:
            save_agents(cognitiveAgents, self.cfg.CHECKPOINT_DIR)

        # Print Cumulative Rewards
        cumulativeRewardString = "Cumulative Evaluation Reward:"
        for agent, class_name, class_index in self.enumerate_agents_by_class(cognitiveAgents):

            eval_start = int(len(agent.allRewards) * self.cfg.TRAIN_SPLIT)
            rewards = agent.allRewards[eval_start:]

            print(
                f"{class_name} {class_index}"
                f"{cumulativeRewardString} {sum(rewards)}"
            )

        prevDatasetsActionCount = 0
        datasetActionCounts = []
        for loopCount, (datasetname, datasetLen) in enumerate(test_set_results):
            datasetActionCount = int(datasetLen // self.cfg.ITERATIONS_PER_PULSE)
            datasetActionCounts.append((datasetname, datasetActionCount))
            self.outputResults(cognitiveAgents, allStates, observationStates, staticDataPresent,
                               loopCount, datasetname, datasetActionCount, prevDatasetsActionCount, 
                               False)
            prevDatasetsActionCount += datasetActionCount
        self.outputResults(cognitiveAgents, allStates, observationStates, staticDataPresent,
                           -1, "Combined Datasets", prevDatasetsActionCount, 0, True, datasetActionCounts)
        # # Spectrum Usage and collisions per agent over time 
        # states_list, alphas_list = zip(*allStates)
        # stateMatrix = np.stack(states_list)
        # alphaMatrix = np.stack(alphas_list)

        # colorCount = len(cognitiveAgents) + 2 # Free + Collision
        # if staticDataPresent:
        #     colorCount += 1
        # cmap = self.build_agent_colormap(colorCount)

        # bounds = [i - 0.5 for i in range(colorCount + 1)]
        # norm = BoundaryNorm(bounds, cmap.N)

        # plt.figure(figsize=(14,14))
        # im = plt.imshow(
        #     stateMatrix,
        #     aspect="auto",
        #     origin="lower",
        #     cmap=cmap,
        #     norm=norm,
        #     alpha=alphaMatrix,
        #     interpolation="nearest"
        # )
        # im.format_cursor_data = lambda _: ""
        # if self.cfg.SIM_MODE:
        #     plt.xlabel("Frequency Bin (Simulated 2.4-2.5 GHz)")
        # else:
        #     plt.xlabel("Frequency Bin (" + ("2.4-2.5" if self.cfg.SPECTRUM_FILES[self.cfg.DATA_CHOICE] == './Data/spectrum_245ghz.dat' or self.cfg.SPECTRUM_FILES[self.cfg.DATA_CHOICE] == './Data/union_spectrum_245ghz.dat' else "2.59-2.69") + "GHz)")
        # plt.ylabel(f"Time Step (1 time step = {self.cfg.TIMESTEP_US} usec)")
        # sample = self.cfg.SPECTRUM_SAMPLE_SIZE

        # iterations=len(agent.allActions)*20
        # spectrumSampleMiddleStart = (iterations // 2) - (self.cfg.SPECTRUM_SAMPLE_SIZE // 2)
        # spectrumSampleEndStart = iterations - self.cfg.SPECTRUM_SAMPLE_SIZE

        # def y_formatter(y, pos):
        #     if y < 0:
        #         return ""

        #     if y < sample:
        #         return f"{int(y):,}"
        #     elif y < 2 * sample:
        #         return f"{int(spectrumSampleMiddleStart + (y - sample)):,}"
        #     elif y < 3 * sample:
        #         return f"{int(spectrumSampleEndStart + (y - 2 * sample)):,}"
        #     else:
        #         return ""
        # ax = plt.gca()
        # ax.yaxis.set_major_formatter(FuncFormatter(y_formatter))

        # # Divider lines
        # ax.axhline(sample - 0.5, color="black", linewidth=2)
        # ax.axhline(2 * sample - 0.5, color="black", linewidth=2)

        
        # plt.title(f"Spectrum Occupancy Over Time (First, Middle, and Last {self.cfg.SPECTRUM_SAMPLE_SIZE} time steps)")
        # cbar = plt.colorbar(im)
        # cbar.set_ticks(range(colorCount))
        # tickLabels = []
        # tickLabels.append("Free")
        # # One color for all static agents
        
        # if staticDataPresent:
        #     tickLabels.append("Static Agents")
        # for agent, class_name, class_index in self.enumerate_agents_by_class(cognitiveAgents):
        #     tickLabels.append(f"{class_name} {class_index}")
        # tickLabels.append("Collision")

        # cbar.ax.set_yticklabels(tickLabels)
        # plt.tight_layout()
        # self.save_plot(self.cfg.EXPERIMENT_NAME + "_spectrum_occupancy.png")


        # # Agent Observation / Transmission Map
        # if self.cfg.LIMIT_OBSERVATION:
        #     obs_states_list, obs_alphas_list = zip(*observationStates)

        #     observationMatrix = np.stack(obs_states_list)
        #     observationAlphaMatrix = np.stack(obs_alphas_list)

        #     colorCount = (
        #         len(cognitiveAgents)
        #         + 1 # Free
        #     )
        #     if staticDataPresent:
        #         colorCount += 1

        #     cmap = self.build_agent_colormap(colorCount)

        #     bounds = [i - 0.5 for i in range(colorCount + 1)]
        #     norm = BoundaryNorm(bounds, cmap.N)

        #     plt.figure(figsize=(14, 14))

        #     im = plt.imshow(
        #         observationMatrix,
        #         aspect="auto",
        #         origin="lower",
        #         cmap=cmap,
        #         norm=norm,
        #         alpha=observationAlphaMatrix,
        #         interpolation="nearest"
        #     )

        #     im.format_cursor_data = lambda _: ""

        #     if self.cfg.SIM_MODE:
        #         plt.xlabel("Frequency Bin (Simulated 2.4-2.5 GHz)")
        #     else:
        #         plt.xlabel(
        #             "Frequency Bin (" + ("2.4-2.5"
        #                 if self.cfg.SPECTRUM_FILES[self.cfg.DATA_CHOICE] in (
        #                     "./Data/spectrum_245ghz.dat",
        #                     "./Data/union_spectrum_245ghz.dat"
        #                 )
        #                 else "2.59-2.69"
        #             ) + " GHz)"
        #         )

        #     plt.ylabel(f"Time Step (1 time step = {self.cfg.TIMESTEP_US} usec)")
        #     plt.title(
        #         f"Agent Observation Windows and Transmissions "
        #         f"(First, Middle, and Last {self.cfg.SPECTRUM_SAMPLE_SIZE} time steps)"
        #     )
        #     ax = plt.gca()
        #     ax.yaxis.set_major_formatter(FuncFormatter(y_formatter))

        #     # Divider lines
        #     ax.axhline(sample - 0.5, color="black", linewidth=2)
        #     ax.axhline(2 * sample - 0.5, color="black", linewidth=2)

        #     cbar = plt.colorbar(im)
        #     cbar.set_ticks(range(colorCount))

        #     tickLabels = ["Empty"]
            
        #     if staticDataPresent:
        #         tickLabels.append("Static Agents")
        #     for agent, class_name, class_index in self.enumerate_agents_by_class(cognitiveAgents):
        #         tickLabels.append(f"{class_name} {class_index}")

        #     cbar.ax.set_yticklabels(tickLabels)

        #     plt.tight_layout()
        #     self.save_plot(self.cfg.EXPERIMENT_NAME + "_spectrum_observations.png")

    def addDatasetMarkers(self, ax, datasetActionCounts, trainLength):
        if not datasetActionCounts:
            return

        # Training/evaluation boundary
        ax.axvline(
            x=trainLength,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label="Training / Evaluation",
            zorder=5
        )

        currentPosition = trainLength

        for datasetName, actionCount in datasetActionCounts:
            datasetStart = currentPosition
            datasetEnd = datasetStart + actionCount

            midpoint = (datasetStart + datasetEnd) / 2

            ax.text(
                midpoint,
                1.025,
                datasetName,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.85,
                    pad=2
                ),
                clip_on=False
            )

            currentPosition = datasetEnd

            ax.axvline(
                x=currentPosition,
                color="dimgray",
                linestyle=":",
                linewidth=2.0,
                alpha=0.9,
                zorder=5
            )

    def outputResults(self, cognitiveAgents, allStates, observationStates, staticDataPresent,
                      datasetIndex, datasetName, datasetActionCount, prevDatasetsActionCount,
                      generatePlots, datasetActionCounts=None):
        if datasetIndex > -1:
            # Spectrum usage and collisions over evaluation samples
            state_start = datasetIndex * self.cfg.SPECTRUM_SAMPLE_SIZE
            state_end = (datasetIndex + 1) * self.cfg.SPECTRUM_SAMPLE_SIZE
            if allStates[state_start:state_end]:
                states_list, alphas_list = zip(*allStates[state_start:state_end])

                stateMatrix = np.stack(states_list)
                alphaMatrix = np.stack(alphas_list)

                colorCount = len(cognitiveAgents) + 2  # Free + Collision

                if staticDataPresent:
                    colorCount += 1

                cmap = self.build_agent_colormap(colorCount)

                bounds = [i - 0.5 for i in range(colorCount + 1)]
                norm = BoundaryNorm(bounds, cmap.N)

                plt.figure(figsize=(14, 14))

                im = plt.imshow(
                    stateMatrix,
                    aspect="auto",
                    origin="lower",
                    cmap=cmap,
                    norm=norm,
                    alpha=alphaMatrix,
                    interpolation="nearest"
                )

                im.format_cursor_data = lambda _: ""

                if self.cfg.SIM_MODE:
                    plt.xlabel("Frequency Bin (Simulated 2.4-2.5 GHz)")
                else:
                    plt.xlabel(
                        "Frequency Bin (" + (
                            "2.4-2.5"
                            if self.cfg.SPECTRUM_FILES[self.cfg.DATA_CHOICE] in (
                                "./Data/spectrum_245ghz.dat",
                                "./Data/union_spectrum_245ghz.dat"
                            )
                            else "2.59-2.69"
                        ) + " GHz)"
                    )

                plt.ylabel(f"Evaluation Time Step (1 time step = {self.cfg.TIMESTEP_US} usec)")
                plt.title(f"Spectrum Occupancy Over Time ({self.cfg.SPECTRUM_SAMPLE_SIZE:,} Evaluation Samples)")

                cbar = plt.colorbar(im)
                cbar.set_ticks(range(colorCount))

                tickLabels = ["Free"]

                if staticDataPresent:
                    tickLabels.append("Static Agents")

                for agent, class_name, class_index in self.enumerate_agents_by_class(cognitiveAgents):
                    tickLabels.append(f"{class_name} {class_index}")

                tickLabels.append("Collision")
                cbar.ax.set_yticklabels(tickLabels)

                plt.tight_layout()
                self.save_plot(self.cfg.EXPERIMENT_NAME + "_spectrum_occupancy_" + datasetName + ".png")

            # Agent observation / transmission map
            if self.cfg.LIMIT_OBSERVATION and observationStates and observationStates[state_start:state_end]:
                obs_states_list, obs_alphas_list = zip(*observationStates[state_start:state_end])

                observationMatrix = np.stack(obs_states_list)
                observationAlphaMatrix = np.stack(obs_alphas_list)

                colorCount = len(cognitiveAgents) + 1  # Free

                if staticDataPresent:
                    colorCount += 1

                cmap = self.build_agent_colormap(colorCount)

                bounds = [i - 0.5 for i in range(colorCount + 1)]
                norm = BoundaryNorm(bounds, cmap.N)

                plt.figure(figsize=(14, 14))

                im = plt.imshow(
                    observationMatrix,
                    aspect="auto",
                    origin="lower",
                    cmap=cmap,
                    norm=norm,
                    alpha=observationAlphaMatrix,
                    interpolation="nearest"
                )

                im.format_cursor_data = lambda _: ""

                if self.cfg.SIM_MODE:
                    plt.xlabel("Frequency Bin (Simulated 2.4-2.5 GHz)")
                else:
                    plt.xlabel(
                        "Frequency Bin (" + (
                            "2.4-2.5"
                            if self.cfg.SPECTRUM_FILES[self.cfg.DATA_CHOICE] in (
                                "./Data/spectrum_245ghz.dat",
                                "./Data/union_spectrum_245ghz.dat"
                            )
                            else "2.59-2.69"
                        ) + " GHz)"
                    )

                plt.ylabel(f"Evaluation Time Step (1 time step = {self.cfg.TIMESTEP_US} usec)")
                plt.title(
                    f"Agent Observation Windows and Transmissions "
                    f"({len(observationStates):,} Evaluation Samples)"
                )

                cbar = plt.colorbar(im)
                cbar.set_ticks(range(colorCount))

                tickLabels = ["Empty"]

                if staticDataPresent:
                    tickLabels.append("Static Agents")

                for agent, class_name, class_index in self.enumerate_agents_by_class(cognitiveAgents):
                    tickLabels.append(f"{class_name} {class_index}")

                cbar.ax.set_yticklabels(tickLabels)

                plt.tight_layout()
                self.save_plot(self.cfg.EXPERIMENT_NAME + "_spectrum_observations_" + datasetName + ".png")



        # Initialize summary containers
        reward_summary, bw_summary, coll_summary, delta_bw_summary, delta_cf_summary = [], [], [], [], []

        # Agent Reward Mean over time plot
        if generatePlots:
            fig, ax = plt.subplots(figsize=(12, 8))
        block = int(self.cfg.CPI_LEN / self.cfg.PULSES_PER_ACTION)
        trainLength = self.totalTrainSnapshots // self.cfg.ITERATIONS_PER_PULSE

        for agent, agent_type, class_index in self.enumerate_agents_by_class(cognitiveAgents):
            allRewards = np.array(agent.allRewards)
            x, mean, std = self.mean_std_every_n(allRewards, block)
            label = f"{agent_type} {class_index}"
            if generatePlots:
                ax.plot(x, mean, label=label)
                ax.fill_between(x, mean - std, mean + std, alpha=0.25)

            # Collect last 20% stats
            start_idx = int(len(agent.allRewards) * self.cfg.TRAIN_SPLIT) + prevDatasetsActionCount
            last_idx = start_idx + datasetActionCount
            eval_rewards = allRewards[start_idx:last_idx]

            reward_summary.append({
                "agent_type": agent_type,
                "agent_idx": class_index,
                "avg_reward": float(np.mean(eval_rewards)),
                "std_reward": float(np.std(eval_rewards)),
            })
        if generatePlots:
            self.addDatasetMarkers(
                ax,
                datasetActionCounts,
                trainLength=trainLength
            )
            ax.set_xlabel("Time Step (1=52,428.8 usec = 1 CPI)")
            ax.set_ylabel("Mean Reward")
            ax.set_title("Mean Reward Over Time")
            ax.legend()
            ax.grid(True)
            fig.tight_layout()
            ax.margins(x=0, y=0)
            self.save_plot(self.cfg.EXPERIMENT_NAME + "_mean_reward.png")

        # Average BW usage per agent over time plot
        if generatePlots:
            fig, ax = plt.subplots(figsize=(12, 8))
        block = self.cfg.CPI_LEN

        for agent, agent_type, class_index in self.enumerate_agents_by_class(cognitiveAgents):
            allActions = np.array(agent.allActions)

            x, mean, std = self.mean_std_every_n(allActions[:, 1], block)
            label = f"{agent_type} {class_index}"
            if generatePlots:
                ax.plot(x, mean, label=label)
                ax.fill_between(x, mean - std, mean + std, alpha=0.25)

            # Last 20% bandwidth
            start_idx = int(len(agent.allActions) * self.cfg.TRAIN_SPLIT) + prevDatasetsActionCount
            last_idx = start_idx + datasetActionCount
            eval_Actions = allActions[start_idx:last_idx]
            bandwidth = eval_Actions[:, 1]

            bw_summary.append({
                "agent_type": agent_type,
                "agent_idx": class_index,
                "avg_bw": float(np.mean(bandwidth)),
                "std_bw": float(np.std(bandwidth)),
            })
            
            
        if generatePlots:
            self.addDatasetMarkers(
                ax,
                datasetActionCounts,
                trainLength=trainLength
            )
            ax.set_xlabel("Time Step (1 = 52,428.8 usec)")
            ax.set_ylabel("Mean Bandwidth (MHz)")
            ax.set_title("Mean Bandwidth Over Time")
            ax.legend()
            ax.grid(True)
            fig.tight_layout()
            ax.margins(x=0, y=0)
            self.save_plot(self.cfg.EXPERIMENT_NAME + "_mean_bandwidth.png")

        # Average Collisions per agent over time plot
        if generatePlots:
            fig, ax = plt.subplots(figsize=(12, 8))
        block = self.cfg.CPI_LEN

        for agent, agent_type, class_index in self.enumerate_agents_by_class(cognitiveAgents):
            collisions = np.array(agent.collisions)

            x, mean, std = self.mean_std_every_n(collisions, block)
            label = f"{agent_type} {class_index}"
            if generatePlots:
                ax.plot(x, mean, label=label)
                ax.fill_between(x, mean - std, mean + std, alpha=0.25)

            start_idx = int(len(agent.collisions) * self.cfg.TRAIN_SPLIT) + prevDatasetsActionCount
            last_idx = start_idx + datasetActionCount
            eval_collisions = collisions[start_idx:last_idx]
            coll_summary.append({
                "agent_type": agent_type,
                "agent_idx": class_index,
                "avg_coll": float(np.mean(eval_collisions)),
                "std_coll": float(np.std(eval_collisions)),
            })

        if generatePlots:
            self.addDatasetMarkers(
                ax,
                datasetActionCounts,
                trainLength=trainLength
            )
            ax.set_xlabel("Time Step (1 = 52,428.8 usec = 1 CPI)")
            ax.set_ylabel("Mean Collision Bandwidth (MHz)")
            ax.set_title("Mean Collision Bandwidth Over Time")
            ax.legend()
            ax.grid(True)
            fig.tight_layout()
            ax.margins(x=0, y=0)
            self.save_plot(self.cfg.EXPERIMENT_NAME + "_mean_collision_bandwidth.png")

        # Delta BW Per Agent Plot
        if generatePlots:
            fig, ax = plt.subplots(figsize=(12, 8))
        block = self.cfg.CPI_LEN

        for agent, agent_type, class_index in self.enumerate_agents_by_class(cognitiveAgents):
            allActions = np.array(agent.allActions)
            
            diffs = np.abs(np.diff(allActions[:, 1]))  # bandwidth diffs

            x, mean, std = self.mean_std_every_n(diffs, block)
            label = f"{agent_type} {class_index}"
            if generatePlots:
                ax.plot(x, mean, label=label)
                ax.fill_between(x, mean - std, mean + std, alpha=0.25)

            start_idx = int(len(agent.allActions) * self.cfg.TRAIN_SPLIT) + prevDatasetsActionCount
            last_idx = start_idx + datasetActionCount
            eval_mean = diffs[start_idx:last_idx-1]

            delta_bw_summary.append({
                "agent_type": agent_type,
                "agent_idx": class_index,
                "avg_delta_bw": float(np.mean(eval_mean)),
                "std_delta_bw": float(np.std(eval_mean)),
            })

        if generatePlots:
            self.addDatasetMarkers(
                ax,
                datasetActionCounts,
                trainLength=trainLength
            )
            ax.set_xlabel("Time Step (1 = 52,428.8 usec = 1 CPI)")
            ax.set_ylabel("Mean |Δ Bandwidth| (MHz)")
            ax.set_title("Average Bandwidth Change Over Time")
            ax.legend()
            ax.grid(True)
            fig.tight_layout()
            ax.margins(x=0, y=0)
            self.save_plot(self.cfg.EXPERIMENT_NAME + "_delta_bandwidth.png")

        # Delta Center Frequency Per Agent Plot
        if generatePlots:
            fig, ax = plt.subplots(figsize=(12, 8))
        block = self.cfg.CPI_LEN
        for agent, agent_type, class_index in self.enumerate_agents_by_class(cognitiveAgents):
            allActions = np.array(agent.allActions)

            diffs = np.abs(np.diff(allActions[:, 0])) # center freq diffs

            x, mean, std = self.mean_std_every_n(diffs, block)
            label = f"{agent_type} {class_index}"
            if generatePlots:
                ax.plot(x, mean, label=label)
                ax.fill_between(x, mean - std, mean + std, alpha=0.25)
                
            start_idx = int(len(agent.allActions) * self.cfg.TRAIN_SPLIT) + prevDatasetsActionCount
            last_idx = start_idx + datasetActionCount
            eval_mean = diffs[start_idx:last_idx-1]

            delta_cf_summary.append({
                "agent_type": agent_type,
                "agent_idx": class_index,
                "avg_delta_cf": float(np.mean(eval_mean)),
                "std_delta_cf": float(np.std(eval_mean)),
            })

        if generatePlots:
            self.addDatasetMarkers(
                ax,
                datasetActionCounts,
                trainLength=trainLength
            )
            ax.set_xlabel("Time Step (1 = 52,428.8 usec = 1 CPI)")
            ax.set_ylabel("Mean |Δ Center Frequency| (MHz)")
            ax.set_title("Average Center Frequency Change Over Time")
            ax.legend()
            ax.grid(True)
            fig.tight_layout()
            ax.margins(x=0, y=0)
            self.save_plot(self.cfg.EXPERIMENT_NAME + "_delta_center_frequency.png")
        rows = []

        for agent, class_name, class_index in self.enumerate_agents_by_class(cognitiveAgents):
            row = {
                "Agent": f"{class_name}_{class_index}",
                "AvgReward": self.get_stat(reward_summary, class_name, class_index, "avg_reward"),
                "StdReward": self.get_stat(reward_summary, class_name, class_index, "std_reward"),
                "AvgCollision": self.get_stat(coll_summary, class_name, class_index, "avg_coll"),
                "StdCollision": self.get_stat(coll_summary, class_name, class_index, "std_coll"),
                "AvgBW": self.get_stat(bw_summary, class_name, class_index, "avg_bw"),
                "StdBW": self.get_stat(bw_summary, class_name, class_index, "std_bw"),
                "AvgDeltaBW": self.get_stat(delta_bw_summary, class_name, class_index, "avg_delta_bw"),
                "StdDeltaBW": self.get_stat(delta_bw_summary, class_name, class_index, "std_delta_bw"),
                "AvgDeltaCF": self.get_stat(delta_cf_summary, class_name, class_index, "avg_delta_cf"),
                "StdDeltaCF": self.get_stat(delta_cf_summary, class_name, class_index, "std_delta_cf")
            }

            rows.append(row)

        # Save to Excel
        df = pd.DataFrame(rows)
        df.round(4)
        dfs = []
        dfs.append((df, (datasetName + " Evaluation Summary")))

        # Ensure output directory exists
        self.saveToExcelFile(dfs, self.cfg.OUTPUT_DIR, self.cfg.OUTPUT_FILE)

        print("\n=== Evaluation Summary ===")
        print(df)

        if not self.cfg.HEADLESS:
            if generatePlots:
                        
                plt.show()

                input("Press Enter to close all plots and exit...")


    def successiveHalving(self):
        self.cfg.MULTI_AGENT = False
        currentState = staticState = self.initState() # S
        occupiedBwPerIteration = []
        staticAgentRNG = np.random.default_rng(self.cfg.SEED)
        self.cfg.SEED += 1
        ddrqnSeed = self.cfg.SEED
        self.cfg.SEED += 1
        ppoSeed=self.cfg.SEED
        self.cfg.SEED += 1
        evoPpoSeed=self.cfg.SEED
        self.cfg.SEED += 1
        torch.Generator(device=self.cfg.DEVICE).manual_seed(self.cfg.SEED)

        realDataFilename = self.cfg.SPECTRUM_FILES[self.cfg.DATA_CHOICE]
        storedStateFile = self.cfg.STORED_STATE_MAP[realDataFilename]
        startingFrequency = self.cfg.STARTING_FREQUENCY_MAP[storedStateFile]

        if not self.cfg.SIM_MODE and not os.path.exists(storedStateFile) and not os.path.exists(realDataFilename):
            print(f"Warning: files not found -> {storedStateFile} -> {realDataFilename}")
            self.cfg.SIM_MODE = True

        # If precomputed file exists, just load it
        if not self.cfg.SIM_MODE:
            if os.path.exists(storedStateFile):
                npz = np.load(storedStateFile)
                realData = npz["states"]  # shape (num_samples, fftSize), dtype=bool
                print("Loaded precomputed states:", realData.shape)
            else:
                realData = []
                sp = SignalProcessor(self.cfg)
                with open(realDataFilename, "rb") as f:
                    while True:
                        state = sp.compute_state_from_file(f)
                        if state is None:
                            break
                        realData.append(state)
                
                realData = np.stack(realData)  # (num_samples, fftSize)
                
                # Save for future reuse
                np.savez_compressed(storedStateFile, states=realData)
                print("Saved precomputed states:", realData.shape)

        iterations = self.cfg.ITERATIONS if self.cfg.SIM_MODE else realData.shape[0]


        # Static Agents For Simulating Environment
        staticAgents = []
        numLargeAgents = self.cfg.AGENTS['static']['fat'] # pw .1 - .25K, interval 10K, 150-175 bins wide
        numSkinnyAgents = self.cfg.AGENTS['static']['skinny'] # pw .25K, interval 2K, 20 bins wide
        numPulsedAgents = self.cfg.AGENTS['static']['pulsed'] # pw .1K, interval = 4K, 30-40 bins wide on/off
        numRectangleAgents = self.cfg.AGENTS['static']['rectangular'] # pw = 50, interval = 10 -250,  60-680 bins
        numStaticAgents = numLargeAgents + numSkinnyAgents + numPulsedAgents + numRectangleAgents
        for staticAgent in range(numLargeAgents):
            staticAgents.append(StaticAgent(rng=staticAgentRNG, staticType=StaticType.Fat, agentTypeIndex=staticAgent))
        for staticAgent in range(numSkinnyAgents):
            staticAgents.append(StaticAgent(rng=staticAgentRNG, staticType=StaticType.Skinny, agentTypeIndex=staticAgent))
        for staticAgent in range(numPulsedAgents):
            staticAgents.append(StaticAgent(rng=staticAgentRNG, staticType=StaticType.Pulsed, agentTypeIndex=staticAgent))
        for staticAgent in range(numRectangleAgents):
            staticAgents.append(StaticAgent(rng=staticAgentRNG, staticType=StaticType.Rectangular, agentTypeIndex=staticAgent))

        cognitiveAgents = []
        # PPO Agent Parameters
        numPpoAgents = 0 #self.cfg.AGENTS['ppo'] # Proximal Policy Optimization
        ppoTrials = []
        ppoAgentRNG = np.random.default_rng(ppoSeed)
        for ppoAgentI in range(numPpoAgents):
            config = {
                "lr": np.exp(ppoAgentRNG.uniform(np.log(1e-5), np.log(1e-3))),   # log-uniform
                "gamma": ppoAgentRNG.uniform(0.95, 0.999),                        # uniform
                "lam": ppoAgentRNG.uniform(0.90, 0.99),
                "clip": ppoAgentRNG.uniform(0.1, 0.3),
                "entropy_coef": ppoAgentRNG.uniform(0.0, 0.05),
                "batch_size": ppoAgentRNG.choice([4,8,16,32,64]),
                "bptt_chunk": ppoAgentRNG.choice([8,16,32,64,128])
            }
            agent = PPOAgent(fftSize=self.cfg.FFT_SIZE, 
                             observationSize=self.cfg.OBSERVATION_BIN_SIZE,
                             cpiLen=self.cfg.CPI_LEN, 
                             iterationsPerPulse=self.cfg.ITERATIONS_PER_PULSE, 
                             device=self.cfg.DEVICE,
                             gamma=config.get("gamma"),
                             lam=config.get("lam"),
                             clip_eps=config.get("clip"),
                             lr=config.get("lr"),
                             batch_size=config.get("batch_size"),
                             bptt_chunk=config.get("bptt_chunk"),
                             entropy_coef=config.get("entropy_coef"),
                             seed=ppoSeed+ppoAgentI, 
                             binSize=self.cfg.BIN_SIZE, 
                             startingFrequency=startingFrequency,
                             fullObservation=True)
            cognitiveAgents.append(agent)
            ppoTrials.append({
                "agent": agent,
                "config": config
            })

        # DDRQN Agent Parameters
        BANDWIDTHS = [96, 128, 160] #[32, 64, 96]
        CENTERS = np.linspace(0, self.cfg.FFT_SIZE-1, 32, dtype=int)
        DDRQN_ACTIONS = []
        for bw in BANDWIDTHS:
            for c in CENTERS:
                start = max(0, c - bw // 2)
                stop  = min(self.cfg.FFT_SIZE, start + bw)
                if stop - start == bw:
                    DDRQN_ACTIONS.append((start, stop))
        numDdrqnAgents = 135
        ddrqnTrials = []
        ddrqnAgentRNG = np.random.default_rng(ddrqnSeed)
        for ddrqnAgentI in range(numDdrqnAgents):
            config = {
                "lr": np.exp(ddrqnAgentRNG.uniform(np.log(1e-5), np.log(1e-3))),   # log-uniform
                "gamma": ddrqnAgentRNG.uniform(0.9, 0.999),                        # uniform
                "epsilon": ddrqnAgentRNG.uniform(0.8, 1),
                "batch_size": ddrqnAgentRNG.choice([32, 64, 128])            
            }
            agent = DDRQNAgent(actionList=DDRQN_ACTIONS,
                            fftSize=self.cfg.FFT_SIZE,
                            observationSize=self.cfg.OBSERVATION_BIN_SIZE,
                            seed=ddrqnSeed+ddrqnAgentI,
                            cpiLen=self.cfg.CPI_LEN, 
                            iterationsPerPulse=self.cfg.ITERATIONS_PER_PULSE, 
                            device=self.cfg.DEVICE,
                            epsilon=config.get("epsilon"),
                            gamma=config.get("gamma"),
                            lr=config.get("lr"), 
                            batch_size=config.get("batch_size"), 
                            binSize=self.cfg.BIN_SIZE, 
                            startingFrequency=startingFrequency,
                            fullObservation=True)
            cognitiveAgents.append(agent)
            ddrqnTrials.append({
                "agent": agent,
                "config": config
            })

        # Ablated EvoPPO Agent Initialization
        numAblatedEvoPPOAgents = 0
        ablatedEvoPPOTrials = []
        evoPpoRNG = np.random.default_rng(evoPpoSeed)
        for evoPpoAgentI in range(numAblatedEvoPPOAgents):
            config = {
                "lr": 10 ** evoPpoRNG.uniform(-5, -3),
                "gamma": evoPpoRNG.uniform(0.9, 0.999),                        # uniform
                "exploration_center": evoPpoRNG.uniform(0.01, 0.9),
                "exploration_bw": evoPpoRNG.uniform(0.02, 0.15),
                "exploration_obs": evoPpoRNG.uniform(0.05, 0.3),
                "entropy_coef_tx": 10 ** evoPpoRNG.uniform(-4, -2),
                "entropy_coef_obs": 10 ** evoPpoRNG.uniform(-4, -2)
            }
            agent = AblatedEvoPPOAgent(
                fftSize=self.cfg.FFT_SIZE,
                observationSize=self.cfg.OBSERVATION_BIN_SIZE,
                cpiLen=self.cfg.CPI_LEN, 
                iterationsPerPulse=self.cfg.ITERATIONS_PER_PULSE,
                device=self.cfg.DEVICE,
                genome=config,
                seed=evoPpoSeed + evoPpoAgentI, #42075 is good for random genomes and weights?
                binSize=self.cfg.BIN_SIZE, 
                startingFrequency=startingFrequency
            )
            cognitiveAgents.append(agent)
            ablatedEvoPPOTrials.append({
                "agent": agent,
                "config": config
            })
    
        binOwnership = np.zeros(self.cfg.FFT_SIZE, dtype=np.int16) # 0=unowned, 1=staticOwner, 2+=cogUser

        CHECKPOINTS = [
            12500 * self.cfg.ITERATIONS_PER_PULSE,
            25000 * self.cfg.ITERATIONS_PER_PULSE,
            37500 * self.cfg.ITERATIONS_PER_PULSE,
            iterations
        ]

        # main loop
        for i in range(iterations): # 1 = 12.8 microseconds
            if i in CHECKPOINTS:
                scores = []
                for trial in ppoTrials:
                    reward = np.mean(
                        trial["agent"].allRewards[-12500:]
                    )
                    scores.append((reward, trial))
                scores.sort(
                    key=lambda x: x[0],
                    reverse=True
                )
                keep = len(scores) // 3
                ppoTrials = [
                    trial
                    for _, trial in scores[:keep]
                ]

                scores = []
                for trial in ddrqnTrials:
                    reward = np.mean(
                        trial["agent"].allRewards[-12500:]
                    )
                    scores.append((reward, trial))
                scores.sort(
                    key=lambda x: x[0],
                    reverse=True
                )
                keep = len(scores) // 3
                ddrqnTrials = [
                    trial
                    for _, trial in scores[:keep]
                ]

                scores = []
                for trial in ablatedEvoPPOTrials:
                    reward = np.mean(
                        trial["agent"].allRewards[-12500:]
                    )
                    scores.append((reward, trial))
                scores.sort(
                    key=lambda x: x[0],
                    reverse=True
                )
                keep = len(scores) // 3
                ablatedEvoPPOTrials = [
                    trial
                    for _, trial in scores[:keep]
                ]
                
                activeAgents = (
                    [trial["agent"] for trial in ppoTrials]
                    + [trial["agent"] for trial in ddrqnTrials]
                    + [trial["agent"] for trial in ablatedEvoPPOTrials]
                )

                activeAgentIDs = {id(agent) for agent in activeAgents}

                cognitiveAgents = [
                    agent for agent in cognitiveAgents
                    if id(agent) in activeAgentIDs
                ]

            if i % 100_000 == 0:
                print(int(i/1000), "K iterations completed.")
            
            
            # Generate actions for agents
            for agent in cognitiveAgents:
                if len(agent.lastPulseStates) == agent.iterationsPerPulse:
                    if i % agent.iterationsPerAction == agent.startIndex: # every 204.8 usec
                        agent.selectAction(eval_mode=self.cfg.EVAL_MODE, obs_only=False)
                        agent.storeAction(agent.curActionAsCenterFreqBW())
                    elif i % agent.iterationsPerPulse == agent.startIndex and not agent.currentAction == None:
                        agent.selectAction(eval_mode=self.cfg.EVAL_MODE, obs_only=True)
                        agent.storeAction(agent.curActionAsCenterFreqBW())
                    elif i % agent.iterationsPerPulse == ((agent.startIndex+1) % agent.iterationsPerPulse): # Pulse lasts one iteration, then listens for PRI duration
                        agent.isTransmitting = False
           

            # Static Agent Actions. Simulate frequency changes
            currentState = self.initState()
            for staticAgent in staticAgents:
                staticAgent.iterateCurrentAction()
                currentState = self.updateStateInterval(currentState, staticAgent.currentAction)

            if self.cfg.SIM_MODE == False: # Use real Data
                currentState = currentState | realData[i%len(realData)]
                
            staticState = currentState.copy()
            
            # Update state
            occupiedBwPerIteration.append(np.sum(currentState) * self.cfg.BIN_SIZE)
            
            self.updateBinOwnership(
                binOwnership=binOwnership, 
                staticState=staticState, 
                cognitiveAgents=cognitiveAgents
            )

            # Compute reward for cognitive agents
            Rewards.computeRewardsForAgents(
                cognitiveAgents=cognitiveAgents,
                binOwnership=binOwnership,
                config=self.cfg
            )
            
            # store new state space without the active agents action
            for agent in cognitiveAgents:
                prevStateWithoutAgent = staticState.copy()
                if self.cfg.MULTI_AGENT:
                    for agent2 in cognitiveAgents:
                        if agent != agent2 and agent2.isTransmitting:
                            prevStateWithoutAgent = self.updateStateInterval(prevStateWithoutAgent, agent2.currentAction)
                if self.cfg.LIMIT_OBSERVATION and not isinstance(agent, HASAAAgent):
                    snapshot_idx = (i - agent.startIndex) % self.cfg.ITERATIONS_PER_PULSE
                    offset_idx = min(
                        snapshot_idx * agent.observationCenterCount // self.cfg.ITERATIONS_PER_PULSE,
                        agent.observationCenterCount-1
                    )
                    observation = self.get_observation_window(prevStateWithoutAgent, agent, offset_idx)
                    agent.lastPulseStates.append(observation)
                else:
                    agent.lastPulseStates.append(prevStateWithoutAgent)
            
            # Update agents
            if not self.cfg.EVAL_MODE: # every 204.8 usec
                for agent in cognitiveAgents:
                    agent.storeAndUpdate()
                

        realData = None

        scores = []

        for trial in ppoTrials:
            agent = trial["agent"]
            reward = np.mean(agent.allRewards)
            scores.append((reward, trial))

        scores.sort(key=lambda x: x[0], reverse=True)

        print("\n==============================")
        print("Top 5 PPO Hyperparameter Trials")
        print("==============================")

        print("\nRank | Reward | Learning Rate | Gamma | Lambda | Clip | Entropy | Batch Size | BPTT Chunk")
        print("-" * 80)

        for rank, (reward, trial) in enumerate(scores, start=1):
            cfg = trial["config"]
            print(
                f"{rank:4d} | "
                f"{reward:7.3f} | "
                f"{cfg['lr']:.2e} | "
                f"{cfg['gamma']:.4f} | "
                f"{cfg['lam']:.4f} | "
                f"{cfg['clip']:.3f} | "
                f"{cfg['entropy_coef']:.5f} | "
                f"{cfg['batch_size']:.5f} | "
                f"{cfg['bptt_chunk']:.5f}"
            )

        scores = []

        for trial in ddrqnTrials:
            agent = trial["agent"]
            reward = np.mean(agent.allRewards)
            scores.append((reward, trial))

        scores.sort(key=lambda x: x[0], reverse=True)

        print("\n==============================")
        print("Top 5 DDRQN Hyperparameter Trials")
        print("==============================")

        print("\nRank | Reward | Learning Rate | Gamma | Epsilon | Batch Size")
        print("-" * 80)

        for rank, (reward, trial) in enumerate(scores, start=1):
            cfg = trial["config"]
            print(
                f"{rank:4d} | "
                f"{reward:7.3f} | "
                f"{cfg['lr']:.2e} | "
                f"{cfg['gamma']:.4f} | "
                f"{cfg['epsilon']:.4f} | "
                f"{cfg['batch_size']:.5f}"
            )

        scores = []

        for trial in ablatedEvoPPOTrials:
            agent = trial["agent"]
            reward = np.mean(agent.allRewards)
            scores.append((reward, trial))

        scores.sort(key=lambda x: x[0], reverse=True)

        print("\n==============================")
        print("Top 5 Ablated Evo-PPO Hyperparameter Trials")
        print("==============================")

        print("\nRank | Reward | Learning Rate | Gamma | Exploration Center | Exploration BW | Exploration Obs | entropy Tx | Entropy Obs")
        print("-" * 80)

        for rank, (reward, trial) in enumerate(scores, start=1):
            cfg = trial["config"]
            print(
                f"{rank:4d} | "
                f"{reward:7.3f} | "
                f"{cfg['lr']:.2e} | "
                f"{cfg['gamma']:.4f} | "
                f"{cfg['exploration_center']:.4f} | "
                f"{cfg['exploration_bw']:.5f} | "
                f"{cfg['exploration_obs']:.5f} | "
                f"{cfg['entropy_coef_tx']:.5f} | "
                f"{cfg['entropy_coef_obs']:.5f}"
            )