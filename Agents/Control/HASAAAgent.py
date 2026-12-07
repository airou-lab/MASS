from Agents.CognitiveAgent import CognitiveAgent
import numpy as np

class HASAAAgent(CognitiveAgent):
    def __init__(self, currentAction=None, fftSize=1024, cpiLen=256, startIndex=0, 
                 binSize=10.24, startingFrequency=2400, pulsesPerAction=1, fullObservation=False):

        super().__init__(currentAction, fftSize, cpiLen, startIndex=startIndex, binSize=binSize, 
                         startingFrequency=startingFrequency, pulsesPerAction=pulsesPerAction, 
                         fullObservation=fullObservation)
        
    def selectAction(self, eval_mode, obs_only=False):
        # Combine all pulse states: a bin is occupied if ANY state marks it occupied.
        combinedState = np.zeros(1024, dtype=bool)
        for state in self.lastPulseStates:
            combinedState |= np.asarray(state, dtype=bool)

        is_false = ~combinedState
        padded = np.concatenate(([0], is_false.view(np.int8), [0]))
        diffs = np.diff(padded)

        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]

        if len(starts) == 0:
            return None  # no available space

        lengths = ends - starts
        idx = np.argmax(lengths)

        self.currentAction = int(starts[idx]), int(ends[idx])
    
    def storeAndUpdate(self, done=False):
        pass

    def setEvalMode(self):
        pass

    def setTrainMode(self):
        pass
    
    def save(self, path):
        pass

    def load(self, path, map_location=None):
        pass
    
    def beginEpisode(self):
        super().beginEpisode()

    def endEpisode(self):
        pass