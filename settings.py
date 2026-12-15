"""Paths and the study's fixed numbers, shared by every step. Each script imports this first."""
import os

# One maths thread per process, as in the original run, so results do not depend on the machine's core count.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
DATA = os.environ.get("DRIFT_DATA", os.path.join(ROOT, "data"))    # the raw files (see README)
WORK = os.environ.get("DRIFT_WORK", os.path.join(ROOT, "work"))    # everything the steps write
RESULTS = os.path.join(ROOT, "results")

CHECK_SIZES = [10, 20, 50, 250, 1000]    # samples per weekly check
N_REF = 2000                             # samples in a stream's reference
N_CHECKS = 12                            # weekly checks after the drift date
N_TUNE_WEEKS = 24                        # weeks in a drift-free tuning stream
FALSE_ALARM = 1 / 12                     # thresholds: one check in twelve alarms on drift-free streams
RIDGE = 0.1                              # ridge penalty of the classifier test
DETECTORS = ["KS", "MMD", "C2ST"]        # C2ST = the classifier test

# 3,000 streams per dataset, check size and stream type (and 3,000 tuning streams); 2,000 bootstrap replicates.
# Smaller numbers make a quick trial run (DRIFT_STREAMS must be divisible by 6).
N_STREAMS = int(os.environ.get("DRIFT_STREAMS", 3000))
N_BOOT = int(os.environ.get("DRIFT_BOOT", 2000))
JOBS = int(os.environ.get("DRIFT_JOBS", 2))         # simulations run side by side
