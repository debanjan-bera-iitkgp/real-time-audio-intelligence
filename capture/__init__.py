"""
Audio capture module with zero-allocation callback.
Provides high-performance, real-time audio capture components.
"""

from capture.recorder import AudioRecorder
from capture.ringbuffer import AudioRingBuffer

__all__ = ['AudioRecorder', 'AudioRingBuffer']