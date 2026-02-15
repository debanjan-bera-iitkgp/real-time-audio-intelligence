"""
Temporal Rules Engine - State management for event detection.
"""

from typing import Dict, Optional
from collections import deque

from analysis.event_detector import EventDetector


class TemporalRulesEngine:
    """
    Manages temporal state for event detection.
    Separate from detector to keep detector stateless.
    """
    
    def __init__(self):
        """Initialize rules engine."""
        self.detector = EventDetector()
        
        # Frame buffer for temporal analysis
        self.frame_buffer = deque(maxlen=30)  
        
        # Current sample index 
        self.sample_idx = 0
        
    def process_frame(self, features: Dict, samples_in_frame: int) -> Optional[Dict]:
        """
        Process a frame through temporal rules.
        
        Args:
            features: Feature dictionary
            samples_in_frame: Number of samples in this frame
            
        Returns:
            Event dictionary or None
        """
        # Update sample index
        self.sample_idx += samples_in_frame
        
        # Add to buffer
        self.frame_buffer.append(features)
        
        # Detect event
        event_type = self.detector.detect(features, self.sample_idx)
        
        if event_type:
            return {
                'type': event_type,
                'timestamp': features.get('timestamp', 0),
                'sample_idx': self.sample_idx,
                'features': {
                    'db': features.get('db', -100),
                    'peak_freq': features.get('peak_freq', 0),
                    'label': self._classify_from_features(features)
                }
            }
        
        return None
    
    def _classify_from_features(self, features: Dict) -> str:
        """Simple rule-based classification."""
        db = features.get('db', -100)
        
        if db < -50:
            return 'silence'
        
        flatness = features.get('flatness', 1.0)
        zcr = features.get('zcr', 0)
        
        if flatness < 0.5 and 0.02 < zcr < 0.2:
            return 'speech'
        elif flatness > 0.7:
            return 'noise'
        else:
            return 'tonal'