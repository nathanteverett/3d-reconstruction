"""Data preparation is inherited, unchanged, from E08.

This attempt reuses the verified E08 data and E04 occlusion caches.
There is no new detector extraction, data split, or calibration step.
"""
if __name__ == "__main__":
    raise SystemExit("Data is already prepared. Use verify.py and train.py --benchmark-only, then train.py.")
