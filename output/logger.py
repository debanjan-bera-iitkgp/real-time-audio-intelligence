"""
Event Logger - Persistent file logging, never reopens.
"""

import os
import queue
import threading
import time
from datetime import datetime
from typing import Dict, Optional

from config import cfg


class EventLogger:
    """
    Logs events to file.
    File opened once at startup, kept open forever.
    """
    
    def __init__(self, event_queue: queue.Queue):
        """
        Initialize logger.
        
        Args:
            event_queue: Queue for events
        """
        self.event_queue = event_queue
        self.running = True
        
        # Open log file once (keep open)
        self.log_file = open(cfg.LOG_FILE, 'a', buffering=1)  # Line buffered
        
        # Write header
        self._write_header()
        
        # Start thread
        self.thread = threading.Thread(target=self._run)
        self.thread.daemon = True
        self.thread.start()
        
    def _write_header(self):
        """Write log file header."""
        self.log_file.write(f"\n--- Audio Event Log Started {datetime.now().isoformat()} ---\n")
        self.log_file.write("timestamp,event,db,peak_freq,label\n")
        self.log_file.flush()
        
    def _run(self):
        """Main logging loop."""
        while self.running:
            try:
                # Get event from queue
                event = self.event_queue.get(timeout=0.5)
                
                if event:
                    self._write_event(event)
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Logger error: {e}")
    
    def _write_event(self, event: Dict):
        """Write event to log file."""
        try:
            self.log_file.write(
                f"{event.get('timestamp', 0):.3f},"
                f"{event.get('type', 'unknown')},"
                f"{event.get('features', {}).get('db', -100):.1f},"
                f"{event.get('features', {}).get('peak_freq', 0):.1f},"
                f"{event.get('features', {}).get('label', 'unknown')}\n"
            )
            self.log_file.flush()
        except Exception as e:
            print(f"Error writing to log: {e}")
    
    def stop(self):
        """Stop the logger and close file."""
        self.running = False
        self.thread.join(timeout=1.0)
        self.log_file.close()