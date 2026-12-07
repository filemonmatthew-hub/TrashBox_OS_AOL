"""Konfigurasi dan pengecekan hardware."""
# ===== 1. Konfigurasi, import, dan pengecekan hardware =====
import os, sys, gc, time, json, random, threading, queue, subprocess, statistics, platform, itertools, datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch


HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"
QUICK = os.environ.get("OS_AOL_QUICK") == "1" or not HAS_CUDA   # mode cepat: uji coba / tanpa GPU
SEED, IMG, NUM_TASKS, CPU_EPOCHS = 42, 128, 3, 1
if QUICK:
    N_TOTAL, EPOCHS, REPEATS, BATCH, CPU_SAMPLES = 70, 1, 1, 16, 48
else:
    N_TOTAL, EPOCHS, REPEATS, BATCH, CPU_SAMPLES = 1200, 2, 3, 32, 128
VERIFY_FULL_DATASET = False      # True = periksa SEMUA ~14k gambar (butuh ~1-2 menit)

WORKDIR = Path(os.environ.get("OS_AOL_WORKDIR") or Path(__file__).resolve().parent / "os_aol_run")
WORKDIR.mkdir(parents=True, exist_ok=True)
os.chdir(WORKDIR)
if str(WORKDIR) not in sys.path:
    sys.path.insert(0, str(WORKDIR))

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

ENV = dict(python=platform.python_version(), torch=torch.__version__, os=platform.platform(),
           cpu_cores=os.cpu_count(), device=DEVICE, gpu="-", vram_gb=0.0, cuda=torch.version.cuda or "-")
if HAS_CUDA:
    ENV.update(gpu=torch.cuda.get_device_name(0),
               vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2))
if mp.current_process().name == "MainProcess":
    print("Environment:", json.dumps(ENV, indent=2))
if QUICK and mp.current_process().name == "MainProcess":
    print("\n>> MODE CEPAT aktif (tanpa GPU / OS_AOL_QUICK=1): data & epoch dikecilkan. Jalankan di GPU untuk hasil final.")
