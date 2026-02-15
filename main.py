"""
Real-Time Audio Analysis System - Main Entry Point
Zero-allocation callback architecture with temporal event detection.
"""

import time
import threading
import signal
import sys
import numpy as np
from config import cfg
from capture.recorder import AudioRecorder
from core.queues import QueueManager
from dsp.processors import DSPProcessor
from analysis.temporal_rules import TemporalRulesEngine
from output.visualizer import AudioVisualizer
from output.logger import EventLogger


class AudioIntelligenceSystem:
    """
    Main system orchestrator.
    
    Threads:
        1. Audio capture (callback thread - highest priority)
        2. DSP processing (main thread)
        3. Visualization (separate thread)
        4. Logging (separate thread)
    """
    
    def __init__(self):
        """Initialize the system."""
        print("\n" + "="*60)
        print(" REAL-TIME AUDIO INTELLIGENCE SYSTEM")
        print("="*60)
        print(f"Sample Rate: {cfg.SAMPLE_RATE} Hz")
        print(f"Block Size: {cfg.BLOCK_SIZE} samples")
        print(f"FFT Size: {cfg.FFT_SIZE}")
        print("="*60 + "\n")
        
        # Create queues 
        self.queues = QueueManager()
        
        # Audio capture 
        self.recorder = AudioRecorder(self.queues.raw_queue)
        
        # DSP processor 
        self.dsp = DSPProcessor(self.queues)
        
        # Analysis engine
        self.rules = TemporalRulesEngine()
        
        # Output modules 
        self.visualizer = None
        self.logger = None
        
        # Statistics
        self.frame_count = 0
        self.event_count = 0
        self.start_time = 0
        self.running = False
        
        # Signal handler
        signal.signal(signal.SIGINT, self._signal_handler)
        
    def start(self):
        """Start the system."""
        print(" Starting system...")
        
        # Start audio capture
        self.recorder.start()
        
        # Start output threads
        self.visualizer = AudioVisualizer(self.queues.viz_queue)
        self.logger = EventLogger(self.queues.event_queue)
        
        self.running = True
        self.start_time = time.time()
        
        print(" System running. Press Ctrl+C to stop.\n")
        
        # Run processing loop in main thread
        self._processing_loop()
        
    def _processing_loop(self):
        """
        Main processing loop 
        Sequential: Get frame → DSP → Analyze → Queue outputs
        """
        print(" Processing thread started\n")
        
        stats_time = time.time()
        
        while self.running:
            # Process next frame 
            features = self.dsp.process_next()
            
            if features is None:
                time.sleep(0.0001)  # Tiny sleep to prevent CPU spin
                continue
            
            # Run temporal analysis
            event = self.rules.process_frame(features, cfg.BLOCK_SIZE)
            
            # Queue for visualization
            viz_data = {
                'timestamp': features.get('timestamp', 0),
                'db': features.get('db', -100),
                'centroid': features.get('centroid', 0),
                'flatness': features.get('flatness', 1.0),
                'zcr': features.get('zcr', 0),
                'magnitude': features.get('magnitude', np.array([])),
                'freqs': self.dsp.fft.freq_bins if hasattr(self.dsp.fft, 'freq_bins') else np.array([]),
                'proc_time_ms': features.get('proc_time_ms', 0)
            }
            
            if event:
                viz_data['event'] = event['type']
                self.event_count += 1
                
                # Queue for logging
                self.queues.push_event(event)
                
                # Print event
                print(f"\n EVENT: {event['type']} at t={event['timestamp']:.2f}s "
                      f"(db={event['features']['db']:.1f}, "
                      f"freq={event['features']['peak_freq']:.0f}Hz)")
            
            self.queues.push_viz(viz_data)
            self.frame_count += 1
            
            # Print stats periodically
            if cfg.PRINT_STATS and time.time() - stats_time > 2.0:
                self._print_stats()
                stats_time = time.time()
    
    def _print_stats(self):
        """Print system statistics."""
        elapsed = time.time() - self.start_time
        queue_stats = self.queues.get_stats()
        
        print(f"\n STATS - Frames: {self.frame_count} | "
              f"Rate: {self.frame_count/elapsed:.1f}fps | "
              f"Events: {self.event_count} | "
              f"Queue: {queue_stats['raw_size']}/{cfg.RAW_QUEUE_SIZE}")
    
    def _signal_handler(self, signum, frame):
        """Handle Ctrl+C gracefully."""
        print("\n\n Shutting down...")
        self.stop()
        
    def stop(self):
        """Stop the system."""
        self.running = False
        
        # Stop audio capture
        self.recorder.stop()
        
        # Stop output threads
        if self.visualizer:
            self.visualizer.stop()
        if self.logger:
            self.logger.stop()
        
        # Print final stats
        elapsed = time.time() - self.start_time
        print(f"\n FINAL STATS:")
        print(f"   Runtime: {elapsed:.1f} seconds")
        print(f"   Frames processed: {self.frame_count}")
        print(f"   Events detected: {self.event_count}")
        print(f"   Processing rate: {self.frame_count/elapsed:.1f} fps")
        
        # Print queue stats
        queue_stats = self.queues.get_stats()
        print(f"   Dropped frames: raw={queue_stats['raw_dropped']}, "
              f"viz={queue_stats['viz_dropped']}")
        
        print("\n System shutdown complete.")


def main():
    """Main entry point."""
    system = AudioIntelligenceSystem()
    
    try:
        system.start()
    except KeyboardInterrupt:
        print("\n\n Interrupted by user")
    except Exception as e:
        print(f"\n Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        system.stop()
        sys.exit(0)


if __name__ == "__main__":
    main()