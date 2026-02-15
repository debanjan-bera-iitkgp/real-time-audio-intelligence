"""
Output modules for visualization and logging.
Runs in separate threads to avoid blocking the processing pipeline.
"""

from output.logger import EventLogger
from output.visualizer import AudioVisualizer

__all__ = ['EventLogger', 'AudioVisualizer']