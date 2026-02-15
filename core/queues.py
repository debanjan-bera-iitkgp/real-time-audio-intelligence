"""
Queue Manager - All bounded queues in one place.
"""

import queue
from typing import Optional, Tuple
import numpy as np

from core.frame import AudioFrame
from config import cfg


class QueueManager:
    """
    Manages all system queues.
    All queues are bounded to prevent memory growth.
    """
    
    def __init__(self):
        """Initialize all queues."""
        # Raw audio queue
        self.raw_queue = queue.Queue(maxsize=cfg.RAW_QUEUE_SIZE)
        
        # Processed data for visualization
        self.viz_queue = queue.Queue(maxsize=cfg.PROCESSED_QUEUE_SIZE)
        
        # Event queue for logging
        self.event_queue = queue.Queue(maxsize=16)
        
        # Drop counters
        self.raw_dropped = 0
        self.viz_dropped = 0
        self.event_dropped = 0
        
    # Raw queue operations
    def push_raw(self, samples: np.ndarray, start_sample: int) -> bool:
        """Push raw audio to queue (non-blocking)."""
        try:
            self.raw_queue.put_nowait((samples, start_sample))
            return True
        except queue.Full:
            self.raw_dropped += 1
            return False
    
    def pop_raw(self, timeout: float = 0.001) -> Optional[Tuple[np.ndarray, int]]:
        """Pop raw audio from queue."""
        try:
            return self.raw_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    # Visualization queue operations
    def push_viz(self, data: dict) -> bool:
        """Push visualization data (non-blocking)."""
        try:
            self.viz_queue.put_nowait(data)
            return True
        except queue.Full:
            self.viz_dropped += 1
            return False
    
    def pop_viz(self, timeout: float = 0.001) -> Optional[dict]:
        """Pop visualization data."""
        try:
            return self.viz_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    # Event queue operations
    def push_event(self, event: dict) -> bool:
        """Push event (non-blocking)."""
        try:
            self.event_queue.put_nowait(event)
            return True
        except queue.Full:
            self.event_dropped += 1
            return False
    
    def pop_event(self, timeout: float = 0.001) -> Optional[dict]:
        """Pop event."""
        try:
            return self.event_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def get_stats(self) -> dict:
        """Get queue statistics."""
        return {
            'raw_size': self.raw_queue.qsize(),
            'viz_size': self.viz_queue.qsize(),
            'event_size': self.event_queue.qsize(),
            'raw_dropped': self.raw_dropped,
            'viz_dropped': self.viz_dropped,
            'event_dropped': self.event_dropped
        }