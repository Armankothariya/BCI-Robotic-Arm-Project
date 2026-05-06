"""
Convenience entrypoint for Phase-2.

This keeps Phase-2 runnable in the same way as typical repo scripts:
  python run_phase2_pipeline.py

It does not modify or replace Phase-1 (`src/pipeline/run_pipeline.py`).
"""

import os
import sys

# Ensure project root is on sys.path so `import src...` works without installation.
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.pipeline.run_phase2_pipeline import main


if __name__ == "__main__":
    main()

