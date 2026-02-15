"""
Processing Pipeline - Runs in DSP thread.
"""

import numpy as np
import time
from typing import Dict, Optional

from core.frame import AudioFrame
from core.queues import QueueManager
from dsp.fft_engine import FFTEngine
from dsp.features import FeatureExtractor
from config import cfg


class DSPProcessor:
    """
    DSP processing pipeline.
    Runs in its own thread, processes frames sequentially.
    """
    
    def __init__(self, queues: QueueManager):
        """
        Initialize DSP processor.
        
        Args:
            queues: Queue manager for input/output
        """
        self.queues = queues
        self.fft = FFTEngine()
        self.features = FeatureExtractor()
        
        # Frame counter
        self.frame_index = 0
        
        # Performance stats
        self.processing_times = []
        self.max_stats = 100
        
    def process_next(self) -> Optional[Dict]:
        """
        Process next frame from queue.
        
        Returns:
            Feature dictionary or None if no frame
        """
        # Get raw audio
        packet = self.queues.pop_raw()
        if packet is None:
            return None
        
        samples, start_sample = packet
        
        # Create frame 
        frame = AudioFrame(
            raw_samples=samples,
            timestamp=start_sample / cfg.SAMPLE_RATE,
            frame_index=self.frame_index
        )
        self.frame_index += 1
        
        # Start timing
        start_time = time.perf_counter()
        
        # 1. Compute FFT
        magnitude, phase = self.fft.compute(samples)
        
        # 2. Extract features
        features = self.features.extract(samples, magnitude, self.fft.freq_bins)
        
        # Add frame metadata
        features['timestamp'] = frame.timestamp
        features['frame_index'] = frame.frame_index
        
        # Record processing time
        proc_time = (time.perf_counter() - start_time) * 1000  # ms
        self.processing_times.append(proc_time)
        if len(self.processing_times) > self.max_stats:
            self.processing_times.pop(0)
        features['proc_time_ms'] = proc_time
        
        return features