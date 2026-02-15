## Real-Time Audio Intelligence System

A modular, real-time audio analysis system built in Python using a multi-threaded streaming architecture.

The system captures live microphone input, performs FFT-based spectral analysis, extracts acoustic features, and applies temporal logic to detect sound events such as speech and claps.

This project was built to explore real-time Digital Signal Processing (DSP), streaming system design, and thread-safe architectures in Python.

# Features

* Real-time microphone capture
* Frame-based FFT spectrum analysis
* RMS and dB loudness computation
* Peak frequency estimation
* Basic Voice Activity Detection (VAD-style logic)
* Temporal rule-based event detection (speech, clap, noise)
* Multi-threaded streaming pipeline
* Bounded queues to protect the audio thread
* Optional live visualization
* Persistent event logging

# System Architecture

The system follows a strict streaming pipeline model:

* * Audio Thread  →  Processing Thread  →  Output Layer

# 1. Audio Thread (High Priority)

* Captures raw audio blocks
* Pushes frames into a bounded queue
* Never blocks (frames are dropped if queue is full)

# 2. Processing Thread

* Performs FFT computation
* Extracts spectral and energy features
* Applies temporal detection rules
* Tracks runtime statistics

# 3. Output Layer

* Console statistics
* Event logging
* Optional real-time visualization

This architecture ensures that audio capture remains stable even under processing load.

# Signal Processing Pipeline

Each audio frame goes through:

* Windowing
* FFT computation
* Magnitude and phase extraction
* RMS and dB calculation
* Peak frequency detection
* Temporal smoothing

Event classification

## Installation
# Clone repository
git clone https://github.com/yourusername/real-time-audio-intelligence.git
cd real-time-audio-intelligence

# Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

## Usage
python main.py


Press Ctrl + C to stop the system.

## Example Output
 REAL-TIME AUDIO INTELLIGENCE SYSTEM

EVENT: speaking at t=12.31s (db=-28.4)
STATS - Frames: 4000 | Rate: 86 fps | Events: 3


Processing rate matches real-time audio input (~86 frames per second at 44.1 kHz with 512 block size).

# Tech Stack

* Python 3.10+
* NumPy
* SoundDevice
* Matplotlib
* Multi-threading

Lock-safe queue management

# Concepts Demonstrated

* Real-time Digital Signal Processing (DSP)
* Fourier Transform in streaming systems
* Frame-based spectral analysis
* Thread lifecycle management
* Bounded queue backpressure control
* Temporal event detection logic
* Performance-aware architecture design

# Project Purpose

This project was built as a hands-on exploration of:

* Bridging time-domain and frequency-domain analysis
* Designing non-blocking audio pipelines
* Implementing basic acoustic intelligence logic
* Understanding real-time system constraints in Python

# Future Improvements

* Improved speech detection accuracy
* Spectrogram visualization
* Adaptive noise floor modeling
* Configurable CLI interface
* Unit testing for DSP modules

### Author
Debanjan Bera.