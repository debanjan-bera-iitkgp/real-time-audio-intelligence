"""
Event Detector - Temporal logic for sound events.
No majority vote smoothing - preserves transients.
"""

import numpy as np
from typing import Dict, Optional, List
from collections import deque

from config import cfg


class EventDetector:
    """
    Detects acoustic events using temporal logic.
    
    Events:
        - clap: Short, broadband impulse
        - speech: Sustained mid-band energy with low flatness
        - noise: High flatness, sustained
    """
    
    def __init__(self):
        """Initialize event detector with state."""
        # Sample counter for cooldowns
        self.last_clap_sample = -cfg.CLAP_COOLDOWN_SAMPLES
        self.last_speech_sample = -cfg.SPEECH_COOLDOWN_SAMPLES
        
        # History for temporal detection
        self.db_history = deque(maxlen=10)
        self.flatness_history = deque(maxlen=10)
        self.speech_energy_history = deque(maxlen=10)
        
        # State for sustained events
        self.speech_frames = 0
        self.noise_frames = 0
        
        # For clap detection
        self.impulse_start = None
        self.impulse_peak_db = -100
        
    def detect(self, features: Dict, sample_idx: int) -> Optional[str]:
        """
        Detect events from features.
        
        Args:
            features: Feature dictionary from DSP
            sample_idx: Current sample index
            
        Returns:
            Event type or None
        """
        # Update histories
        self.db_history.append(features.get('db', -100))
        self.flatness_history.append(features.get('flatness', 1.0))
        self.speech_energy_history.append(features.get('speech_energy', 0))
        
        # Check each event type
        event = None
        
        # 1. Clap detection 
        event = self._detect_clap(features, sample_idx) or event
        
        # 2. Speech detection 
        event = self._detect_speech(features, sample_idx) or event
        
        # 3. Noise detection 
        event = self._detect_noise(features) or event
        
        return event
    
    def _detect_clap(self, features: Dict, sample_idx: int) -> Optional[str]:
        """Detect clap events (short impulse)."""
        # Check cooldown
        if sample_idx - self.last_clap_sample < cfg.CLAP_COOLDOWN_SAMPLES:
            return None
        
        db = features.get('db', -100)
        flatness = features.get('flatness', 1.0)
        
        # Start of impulse
        if db > cfg.SPEECH_MIN_DB and flatness > cfg.NOISE_FLATNESS_THRESH:
            if self.impulse_start is None:
                self.impulse_start = sample_idx
                self.impulse_peak_db = db
            else:
                # Update peak
                self.impulse_peak_db = max(self.impulse_peak_db, db)
        else:
            # End of impulse - check if it was a clap
            if self.impulse_start is not None:
                duration = sample_idx - self.impulse_start
                if (cfg.CLAP_MIN_DURATION_SAMPLES <= duration <= cfg.CLAP_MAX_DURATION_SAMPLES):
                    # Check dB rise from background
                    if len(self.db_history) >= 5:
                        bg_db = np.mean(list(self.db_history)[:-2])
                        if self.impulse_peak_db - bg_db > cfg.CLAP_DB_RISE:
                            self.last_clap_sample = sample_idx
                            self.impulse_start = None
                            return 'clap'
                
                self.impulse_start = None
        
        return None
    
    def _detect_speech(self, features: Dict, sample_idx: int) -> Optional[str]:
        """Detect speech events (sustained mid-band energy)."""
        # Check cooldown
        if sample_idx - self.last_speech_sample < cfg.SPEECH_COOLDOWN_SAMPLES:
            return None
        
        db = features.get('db', -100)
        zcr = features.get('zcr', 0)
        flatness = features.get('flatness', 1.0)
        speech_energy = features.get('speech_energy', 0)
        
        # Speech conditions
        is_speech = (db > cfg.SPEECH_MIN_DB and 
                     cfg.SPEECH_MIN_ZCR < zcr < cfg.SPEECH_MAX_ZCR and
                     flatness < cfg.NOISE_FLATNESS_THRESH and
                     speech_energy > 0)
        
        if is_speech:
            self.speech_frames += 1
            if self.speech_frames >= 3:  
                self.last_speech_sample = sample_idx
                self.speech_frames = 0
                return 'speaking'
        else:
            self.speech_frames = 0
        
        return None
    
    def _detect_noise(self, features: Dict) -> Optional[str]:
        """Detect background noise events."""
        db = features.get('db', -100)
        flatness = features.get('flatness', 1.0)
        
        is_noise = (db > cfg.SILENCE_DB and 
                    flatness > cfg.NOISE_FLATNESS_THRESH)
        
        if is_noise:
            self.noise_frames += 1
            if self.noise_frames >= 5:  
                self.noise_frames = 0
                return 'background_noise'
        else:
            self.noise_frames = 0
        
        return None