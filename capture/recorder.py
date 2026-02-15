"""
Audio Recorder 
"""

import sounddevice as sd
import queue
import numpy as np
from typing import Optional
import time

from config import cfg


class AudioRecorder:
    """
    Audio capture with zero-allocation callback.
    
    Callback operations only:
        1. Copy raw buffer
        2. Increment sample counter
        3. Push to queue (non-blocking)
        4. Return
    
    """
    
    def __init__(self, raw_queue: queue.Queue):
        """
        Initialize recorder.
        
        Args:
            raw_queue: Bounded queue for raw audio packets
        """
        self.raw_queue = raw_queue
        self.sample_rate = cfg.SAMPLE_RATE
        self.channels = cfg.CHANNELS
        self.blocksize = cfg.BLOCK_SIZE
        self.device = cfg.DEVICE_ID
        
        # Sample counter 
        self.sample_counter = 0
        
        # Stream object
        self.stream: Optional[sd.InputStream] = None
        
        # Statistics 
        self.frames_captured = 0
        self.frames_dropped = 0
        self.start_time = 0
        
    def _audio_callback(self, indata, frames, time_info, status):
        """
        ZERO-ALLOCATION CALLBACK.
        
        Allowed operations:
        - Copy memory
        - Integer arithmetic
        - Queue put (non-blocking)
        """
        if status:
            # We can't print here - would block! Just set flag
            pass
        
        # Get current sample index 
        start_idx = self.sample_counter
        self.sample_counter += frames
        
        
        packet = (indata[:, 0].copy() if self.channels > 1 else indata[:, 0].copy(), 
                  start_idx)
        
        # Try to queue - non-blocking
        try:
            self.raw_queue.put_nowait(packet)
        except queue.Full:
            # Queue full - silently drop frame
           
            pass
    
    def start(self):
        """Start the audio stream."""
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            device=self.device,
            blocksize=self.blocksize,
            callback=self._audio_callback,
            dtype=np.float32,
            latency='low'
        )
        self.stream.start()
        self.start_time = time.time()
        print(f" Audio capture started: {self.sample_rate}Hz, {self.blocksize} blocksize")
    
    def stop(self):
        """Stop the audio stream."""
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        print(" Audio capture stopped")
    
    def get_stats(self):
        """Get capture statistics (called from main thread)."""
        return {
            'captured': self.frames_captured,
            'dropped': self.frames_dropped,
            'queue_size': self.raw_queue.qsize()
        }