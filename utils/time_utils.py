"""
Time utilities for sample-accurate timing.
"""

def samples_to_seconds(samples: int, sample_rate: int) -> float:
    """Convert samples to seconds."""
    return samples / sample_rate

def seconds_to_samples(seconds: float, sample_rate: int) -> int:
    """Convert seconds to samples."""
    return int(seconds * sample_rate)