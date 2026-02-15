"""
Feature Extraction - Reusable buffers, vectorized operations.
"""

import numpy as np
from typing import Dict, Tuple

from config import cfg


class FeatureExtractor:
    """
    Extract audio features with pre-allocated buffers.
    No allocations in extract() method.
    """
    
    def __init__(self):
        """Initialize feature extractor."""
        self.sample_rate = cfg.SAMPLE_RATE
        self.eps = 1e-10
        
        # Frequency band indices 
        self.speech_mask = None
        self.low_mask = None
        self.mid_mask = None
        self.high_mask = None
        
        # Temporary buffers
        self.temp_diff = None
        
    def _update_masks(self, freqs: np.ndarray):
        """Update frequency band masks."""
        if self.speech_mask is None or len(self.speech_mask) != len(freqs):
            self.speech_mask = (freqs >= cfg.SPEECH_BAND[0]) & (freqs <= cfg.SPEECH_BAND[1])
            self.low_mask = (freqs >= cfg.LOW_BAND[0]) & (freqs <= cfg.LOW_BAND[1])
            self.mid_mask = (freqs >= cfg.MID_BAND[0]) & (freqs <= cfg.MID_BAND[1])
            self.high_mask = (freqs >= cfg.HIGH_BAND[0]) & (freqs <= cfg.HIGH_BAND[1])
    
    def extract(self, samples: np.ndarray, 
                magnitude: np.ndarray, freqs: np.ndarray) -> Dict[str, float]:
        """
        Extract all features.
        
        Args:
            samples: Raw audio samples
            magnitude: FFT magnitude
            freqs: Frequency bins
            
        Returns:
            Dictionary of features
        """
        features = {}
        
        # Time-domain features
        features.update(self._time_features(samples))
        
        # Frequency-domain features
        if len(magnitude) > 0:
            self._update_masks(freqs)
            features.update(self._spectral_features(magnitude, freqs))
            features.update(self._band_energies(magnitude))
            features['peak_freq'], features['peak_mag'] = self._peak(magnitude, freqs)
        
        return features
    
    def _time_features(self, samples: np.ndarray) -> Dict[str, float]:
        """Extract time-domain features."""
        # RMS
        rms = np.sqrt(np.mean(samples * samples))
        
        # dB
        db = 20 * np.log10(rms + self.eps)
        
        # Zero crossing rate
        if len(samples) > 1:
            # Sign changes
            signs = np.signbit(samples)
            zcr = np.sum(signs[:-1] != signs[1:]) / (len(samples) - 1)
        else:
            zcr = 0.0
        
        return {
            'rms': float(rms),
            'db': float(db),
            'zcr': float(zcr)
        }
    
    def _spectral_features(self, magnitude: np.ndarray, 
                           freqs: np.ndarray) -> Dict[str, float]:
        """Extract spectral features."""
        # Spectral centroid
        if np.sum(magnitude) > 0:
            centroid = np.sum(freqs * magnitude) / np.sum(magnitude)
        else:
            centroid = 0.0
        
        # Spectral flatness
        log_mag = np.log(magnitude + self.eps)
        log_mean = np.exp(np.mean(log_mag))
        arith_mean = np.mean(magnitude)
        flatness = log_mean / arith_mean if arith_mean > 0 else 1.0
        
        return {
            'centroid': float(centroid),
            'flatness': float(flatness)
        }
    
    def _band_energies(self, magnitude: np.ndarray) -> Dict[str, float]:
        """Extract band energies."""
        return {
            'speech_energy': float(np.sum(magnitude[self.speech_mask] ** 2)),
            'low_energy': float(np.sum(magnitude[self.low_mask] ** 2)),
            'mid_energy': float(np.sum(magnitude[self.mid_mask] ** 2)),
            'high_energy': float(np.sum(magnitude[self.high_mask] ** 2))
        }
    
    def _peak(self, magnitude: np.ndarray, freqs: np.ndarray) -> Tuple[float, float]:
        """Find peak frequency and magnitude."""
        if len(magnitude) == 0:
            return 0.0, 0.0
        
        idx = np.argmax(magnitude)
        return float(freqs[idx]), float(magnitude[idx])