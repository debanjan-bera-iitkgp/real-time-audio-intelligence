"""
Lock-free ring buffer for audio storage.
Used for maintaining history without allocations.
"""

import numpy as np
from typing import Optional, Tuple
from config import cfg


class AudioRingBuffer:
    """
    Lock-free ring buffer for audio samples.
    Pre-allocated, no allocations during operation.
    """
    
    def __init__(self, max_samples: int = cfg.RINGBUFFER_SIZE):
        """
        Initialize ring buffer.
        
        Args:
            max_samples: Maximum number of samples to store
        """
        self.buffer = np.zeros(max_samples, dtype=np.float32)
        self.max_samples = max_samples
        self.write_pos = 0
        self.available = 0
        
    def write(self, samples: np.ndarray):
        """
        Write samples to ring buffer (circular).
        
        Args:
            samples: Audio samples to write
        """
        n = len(samples)
        if n > self.max_samples:
            # Can't write more than buffer size
            samples = samples[-self.max_samples:]
            n = self.max_samples
        
        # Circular write
        end_pos = self.write_pos + n
        if end_pos <= self.max_samples:
            self.buffer[self.write_pos:end_pos] = samples
        else:
            # Wrap around
            first_part = self.max_samples - self.write_pos
            self.buffer[self.write_pos:] = samples[:first_part]
            self.buffer[:end_pos - self.max_samples] = samples[first_part:]
        
        self.write_pos = end_pos % self.max_samples
        self.available = min(self.available + n, self.max_samples)
    
    def read(self, n_samples: int, offset: int = 0) -> np.ndarray:
        """
        Read samples from buffer.
        
        Args:
            n_samples: Number of samples to read
            offset: Offset from write position (negative = past)
            
        Returns:
            Array of samples
        """
        if n_samples > self.available:
            n_samples = self.available
        
        if n_samples <= 0:
            return np.array([])
        
        # Calculate read position
        read_pos = (self.write_pos - offset - n_samples) % self.max_samples
        
        # Read circularly
        if read_pos + n_samples <= self.max_samples:
            return self.buffer[read_pos:read_pos + n_samples].copy()
        else:
            first_part = self.max_samples - read_pos
            return np.concatenate([
                self.buffer[read_pos:],
                self.buffer[:n_samples - first_part]
            ])
    
    def get_recent(self, n_samples: int) -> np.ndarray:
        """Get most recent n_samples."""
        return self.read(n_samples, offset=0)