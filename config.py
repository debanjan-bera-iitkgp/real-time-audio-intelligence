"""
Central configuration 
"""

import os
from typing import Tuple


class Config:
    """System configuration - all tuning in one place."""
    
    # ===== Audio Hardware =====
    SAMPLE_RATE: int = 44100  # Hz
    CHANNELS: int = 1  # Mono only for processing
    BLOCK_SIZE: int = 512  # Samples per callback
    DEVICE_ID: int = None  
    
    # ===== Buffer Management =====
    RAW_QUEUE_SIZE: int = 8  # Maximum raw frames in queue
    PROCESSED_QUEUE_SIZE: int = 4  # Processed frames for visualization
    RINGBUFFER_SIZE: int = SAMPLE_RATE * 10  # 10 seconds for safety
    
    # ===== FFT Configuration =====
    FFT_SIZE: int = 2048  # Zero-padded FFT
    FFT_HOP: int = 512  # Hop size 
    
    # ===== Detection Thresholds =====
    SILENCE_DB: float = -50.0
    SPEECH_MIN_DB: float = -35.0
    SPEECH_MIN_ZCR: float = 0.02
    SPEECH_MAX_ZCR: float = 0.2
    NOISE_FLATNESS_THRESH: float = 0.7
    CLAP_DB_RISE: float = 20.0  # dB increase to detect clap
    CLAP_MIN_DURATION_SAMPLES: int = int(SAMPLE_RATE * 0.01)  # 10ms
    CLAP_MAX_DURATION_SAMPLES: int = int(SAMPLE_RATE * 0.1)   # 100ms
    
    # ===== Event Cooldowns =====
    CLAP_COOLDOWN_SAMPLES: int = SAMPLE_RATE  # 1 second
    SPEECH_COOLDOWN_SAMPLES: int = SAMPLE_RATE // 2  # 0.5 seconds
    
    # ===== Frequency Bands =====
    SPEECH_BAND: Tuple[int, int] = (200, 4000)  # Hz
    LOW_BAND: Tuple[int, int] = (20, 200)  # Hz
    MID_BAND: Tuple[int, int] = (200, 2000)  # Hz
    HIGH_BAND: Tuple[int, int] = (2000, 8000)  # Hz
    
    # ===== Output =====
    LOG_FILE: str = os.path.join(os.path.dirname(__file__), "audio_events.log")
    PLOT_UPDATE_MS: int = 50  
    
    # ===== Performance =====
    PROFILE: bool = False  # Enable performance logging
    PRINT_STATS: bool = True  # Print periodic stats


# Global config instance
cfg = Config()