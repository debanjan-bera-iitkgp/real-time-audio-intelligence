"""
Visualization Module - Runs in separate thread, drops frames if needed.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import threading
import queue
import time
from typing import Optional, Dict

from config import cfg


class AudioVisualizer:
    """
    Real-time visualization in separate thread.
    Never blocks processing - drops frames if queue fills.
    """
    
    def __init__(self, viz_queue: queue.Queue):
        """
        Initialize visualizer.
        
        Args:
            viz_queue: Queue for visualization data
        """
        self.viz_queue = viz_queue
        self.running = True
        
        # Plot data
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 6))
        self.ax1.set_title('Spectrum')
        self.ax1.set_xlabel('Frequency (Hz)')
        self.ax1.set_ylabel('Magnitude (dB)')
        self.ax1.grid(True, alpha=0.3)
        self.ax1.set_xlim(0, 5000)
        self.ax1.set_ylim(-80, 20)
        
        self.ax2.set_title('Features')
        self.ax2.set_xlabel('Time')
        self.ax2.set_ylabel('Value')
        self.ax2.grid(True, alpha=0.3)
        
        self.spectrum_line, = self.ax1.plot([], [], 'b-', linewidth=1)
        
        # Feature history
        self.max_history = 100
        self.db_history = []
        self.time_history = []
        
        # Start thread
        self.thread = threading.Thread(target=self._run)
        self.thread.daemon = True
        self.thread.start()
        
    def _run(self):
        """Main visualization loop."""
        plt.ion()
        self.fig.show()
        
        last_update = 0
        
        while self.running:
            try:
                # Get data from queue 
                data = self.viz_queue.get(timeout=0.05)
                
                if data:
                    # Update plots
                    self._update_plots(data)
                    
                    # Throttle updates
                    now = time.time()
                    if now - last_update > cfg.PLOT_UPDATE_MS / 1000:
                        self.fig.canvas.draw_idle()
                        self.fig.canvas.flush_events()
                        last_update = now
                        
            except queue.Empty:
                pass
            except Exception as e:
                print(f"Visualization error: {e}")
        
        plt.close(self.fig)
    
    def _update_plots(self, data: Dict):
        """Update plots with new data."""
        # Spectrum plot
        if 'magnitude' in data and 'freqs' in data:
            mag_db = 20 * np.log10(data['magnitude'] + 1e-10)
            mask = data['freqs'] <= 5000
            self.spectrum_line.set_data(
                data['freqs'][mask], 
                mag_db[mask]
            )
        
        # Feature history
        self.db_history.append(data.get('db', -100))
        self.time_history.append(data.get('timestamp', 0))
        
        if len(self.db_history) > self.max_history:
            self.db_history.pop(0)
            self.time_history.pop(0)
        
        # Clear and replot features
        self.ax2.clear()
        self.ax2.plot(self.time_history, self.db_history, 'r-', label='dB', alpha=0.7)
        self.ax2.set_xlabel('Time (s)')
        self.ax2.set_ylabel('dB')
        self.ax2.grid(True, alpha=0.3)
        self.ax2.legend(loc='upper right')
        
        # Add event text
        if 'event' in data:
            self.ax2.set_title(f"Event: {data['event']} at {data.get('timestamp', 0):.2f}s")
    
    def stop(self):
        """Stop the visualizer."""
        self.running = False