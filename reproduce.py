"""Reproduce the Better-SABR TXO hedging benchmarks from a source checkout."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "study"))
    from replication import main

    raise SystemExit(main())
