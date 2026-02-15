"""
Audio Frame - Pure transport container.
NO FFT results, NO features - just raw data.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class AudioFrame:
    """
    Audio Frame - Transport container only.
    
    Contains:
        - raw_samples: The audio data
        - timestamp: Sample-accurate timestamp (seconds)
        - frame_index: Monotonic frame counter
    
    NO processed data - that belongs in DSP modules.
    """
    
    raw_samples: np.ndarray
    timestamp: float  # Seconds from start
    frame_index: int  # Monotonic counter
    
    sample_rate: int = 44100
    
    @property
    def duration(self) -> float:
        """Frame duration in seconds."""
        return len(self.raw_samples) / self.sample_rate if self.sample_rate > 0 else 0
    
    @property
    def num_samples(self) -> int:
        """Number of samples in frame."""
        return len(self.raw_samples)
    
    def __repr__(self) -> str:
        return f"Frame(idx={self.frame_index}, t={self.timestamp:.3f}s, samples={self.num_samples})"