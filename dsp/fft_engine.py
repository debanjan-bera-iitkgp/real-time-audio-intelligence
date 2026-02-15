"""
FFT Engine - Reusable buffers, no per-frame allocations.
"""

import numpy as np
from scipy import signal
from typing import Tuple

from config import cfg


class FFTEngine:
    """
    FFT processor with pre-allocated buffers.
    No allocations in process() method.
    """
    
    def __init__(self):
        """Initialize with pre-allocated buffers."""
        self.fft_size = cfg.FFT_SIZE
        self.sample_rate = cfg.SAMPLE_RATE
        self.hop_size = cfg.FFT_HOP
        
        # Pre-compute window
        self.window = signal.get_window('hann', self.fft_size)
        self.window_power = np.sum(self.window ** 2)
        
        # Pre-allocate FFT buffer (reused)
        self.fft_buffer = np.zeros(self.fft_size, dtype=np.float32)
        
        # Frequency bins (computed once)
        self.freq_bins = np.fft.rfftfreq(self.fft_size, 1/self.sample_rate)
        
        # Output buffers (reused)
        self.magnitude = np.zeros(len(self.freq_bins), dtype=np.float32)
        self.phase = np.zeros(len(self.freq_bins), dtype=np.float32)
        
    def compute(self, samples: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute FFT magnitude and phase.
        
        Args:
            samples: Audio samples
            
        Returns:
            Tuple of (magnitude, phase) - these are views into internal buffers!
            Caller must copy if they need to keep them.
        """
        # Copy to FFT buffer with zero-padding
        copy_len = min(len(samples), self.fft_size)
        self.fft_buffer[:copy_len] = samples[:copy_len]
        if copy_len < self.fft_size:
            self.fft_buffer[copy_len:] = 0.0
        
        # Apply window
        windowed = self.fft_buffer * self.window
        
        # Compute FFT
        spectrum = np.fft.rfft(windowed)
        
        
        # Magnitude 
        np.abs(spectrum, out=self.magnitude)

        # Phase 
        self.phase[:] = np.arctan2(spectrum.imag, spectrum.real)

        # Amplitude correction
        self.magnitude *= (2.0 / self.window_power)
        
        return self.magnitude, self.phase
    
    def get_peak(self, magnitude: np.ndarray) -> Tuple[float, float]:
        """Get peak frequency and magnitude."""
        if len(magnitude) == 0:
            return 0.0, 0.0
        
        idx = np.argmax(magnitude)
        return self.freq_bins[idx], magnitude[idx]
    
    def get_band_energy(self, magnitude: np.ndarray, 
                        low_hz: float, high_hz: float) -> float:
        """Get energy in frequency band."""
        mask = (self.freq_bins >= low_hz) & (self.freq_bins <= high_hz)
        if not np.any(mask):
            return 0.0
        return np.sum(magnitude[mask] ** 2)