"""Portable launcher for the TPGN implementation."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproducibility.cli import main

if __name__ == "__main__":
    main('TPGN', allowed_models=['TPGN', 'ModernTCN'])
