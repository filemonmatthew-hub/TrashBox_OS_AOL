# os_worker.py -- modul worker eksperimen OS AoL.
# Dipakai oleh THREAD (di proses utama) dan oleh PROSES hasil spawn (multiprocessing),
# sehingga harus berupa modul yang bisa di-import (bukan fungsi di dalam sel notebook).
import contextlib
import gc
import os
import subprocess
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models

MB = 1024 ** 2
_CACHE, _CACHE_LOCK = {}, threading.Lock()


class InvalidDataError(Exception):
    """Dilempar jika batch input tidak valid (NaN/Inf, shape salah, label di luar range)."""


def nvidia_used_mb():
    """Total VRAM terpakai (MB) menurut nvidia-smi (termasuk CUDA context semua proses). None jika tidak ada GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def load_cache(x_path, y_path):
    """Dataset ter-cache di disk (.npy). mmap_mode='r' -> halaman file dibagi lewat OS page cache
    antar proses (tidak ada salinan RAM per proses)."""
    key = (x_path, y_path)
    with _CACHE_LOCK:
        if key not in _CACHE:
            _CACHE[key] = (np.load(x_path, mmap_mode="r"), np.load(y_path))
        return _CACHE[key]


def make_model(num_classes):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def validate_batch(x, y, num_classes):
    """Validasi input sebelum masuk GPU/model -> deteksi data korup / tidak valid."""
    if x.ndim != 4 or x.shape[0] != y.shape[0]:
        raise InvalidDataError("bad shape")
    if not bool(torch.isfinite(x).all()):
        raise InvalidDataError("NaN/Inf in input")
    if int(y.min()) < 0 or int(y.max()) >= num_classes:
        raise InvalidDataError("label out of range")


def apply_nice(value):
    """Set nice value proses (0 = normal, makin besar = prioritas CPU makin rendah)."""
    if value is None:
        return None
    try:
        os.setpriority(os.PRIO_PROCESS, 0, int(value))
        return os.getpriority(os.PRIO_PROCESS, 0)
    except (AttributeError, OSError):
        return None


def _train_once(spec, attempt):
    dev = torch.device(spec["device"])
    use_cuda = dev.type == "cuda"
    if dev.type == "cpu" and spec.get("cpu_threads"):
        torch.set_num_threads(int(spec["cpu_threads"]))
    x_all, y_all = load_cache(spec["x_path"], spec["y_path"])
    n = min(spec.get("n_samples") or len(y_all), len(y_all))
    bs, epochs, nc = int(spec["batch_size"]), int(spec["epochs"]), int(spec["num_classes"])
    fault = spec.get("inject_fault")
    use_amp = bool(spec.get("amp")) and use_cuda
    # Referensi tensor diinisialisasi agar dapat dilepas sebelum cache dibersihkan.
    hog = model = opt = crit = scaler = None
    xb = yb = loss = last_loss = stream = task_stream = None
    try:
        # --- injeksi kegagalan (untuk demo failure handling) ---
        if use_cuda and ((fault == "oom" and attempt == 1) or fault == "oom_persistent"):
            total = torch.cuda.get_device_properties(dev).total_memory
            hog = torch.empty(int(total * 1.2), dtype=torch.uint8, device=dev)  # -> CUDA OOM sungguhan

        model = make_model(nc).to(dev)
        if spec.get("channels_last"):
            model = model.to(memory_format=torch.channels_last)
        crit = nn.CrossEntropyLoss()
        opt = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
        stream = None
        if use_cuda and spec.get("stream_priority") is not None:
            stream = torch.cuda.Stream(device=dev, priority=int(spec["stream_priority"]))
        # Sinkronisasi hanya pada stream milik task ini. torch.cuda.synchronize()
        # bersifat device-wide dan dapat membuat latency antar-thread saling tercampur.
        task_stream = (stream if stream is not None else torch.cuda.current_stream(dev)) if use_cuda else None
        rng = np.random.default_rng(int(spec["seed"]))
        steps = skipped = seen = 0
        last_loss = None
        model.train()

        with (torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()):
            for _ in range(epochs):
                order = rng.permutation(n)
                for i in range(0, n, bs):
                    idx = np.sort(order[i:i + bs])
                    xb = torch.from_numpy(np.ascontiguousarray(x_all[idx])).to(dev).float().div_(255.0)
                    yb = torch.from_numpy(np.ascontiguousarray(y_all[idx])).long().to(dev)
                    seen += 1
                    if fault == "corrupt" and seen % 3 == 0:
                        xb[0, 0, 0, 0] = float("nan")          # simulasi input korup
                    if fault == "invalid_all":
                        xb.fill_(float("nan"))                 # semua input rusak
                    try:
                        validate_batch(xb, yb, nc)
                    except InvalidDataError:
                        skipped += 1                           # fallback path: lewati batch rusak
                        continue
                    if spec.get("channels_last"):
                        xb = xb.contiguous(memory_format=torch.channels_last)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                        loss = crit(model(xb), yb)
                    if not bool(torch.isfinite(loss)):
                        skipped += 1
                        continue
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        opt.step()
                    steps += 1
                    last_loss = loss.detach()
            if use_cuda:
                task_stream.synchronize()

        return dict(
            steps=steps, skipped_batches=skipped,
            final_loss=float(last_loss) if last_loss is not None else None,
            device_used=dev.type, batch_size_used=bs,
            peak_alloc_mb=(torch.cuda.max_memory_allocated(dev) / MB if use_cuda else 0.0))
    finally:
        # Pastikan pekerjaan pada stream task selesai sebelum tensor dilepas.
        if use_cuda and task_stream is not None:
            try:
                task_stream.synchronize()
            except Exception:
                pass
        # Lepaskan juga tensor batch/loss; jika tidak, empty_cache() tidak dapat
        # mengembalikan blok allocator yang masih direferensikan variabel lokal.
        hog = model = opt = crit = scaler = None
        xb = yb = loss = last_loss = stream = task_stream = None
        gc.collect()
        if use_cuda and spec.get("cleanup", True):
            torch.cuda.empty_cache()


def run_task_safe(spec):
    """Jalankan satu task AI dengan failure handling:
    attempt 1 = sesuai spec -> (OOM) attempt 2 = batch/2 -> (OOM) attempt 3 = fallback CPU (data dikurangi).
    Data tidak valid TIDAK di-retry (retry tidak membantu) -> status FAILED_INVALID.
    Hasil selalu dict dengan status + error_flag; task yang gagal tidak mematikan task lain."""
    t0, started = time.perf_counter(), time.time()
    dev0 = spec["device"]
    plans = [dict()]
    if dev0 == "cuda":
        plans.append(dict(batch_size=max(1, int(spec["batch_size"]) // 2)))
        if spec.get("allow_cpu_fallback", True):
            plans.append(dict(device="cpu", batch_size=min(16, int(spec["batch_size"])),
                              n_samples=min(spec.get("n_samples") or 10 ** 9, 96), epochs=1, amp=False,
                              channels_last=False, stream_priority=None, inject_fault=None, cpu_threads=None))
    res = dict(task_id=spec["task_id"], tag=spec.get("tag", ""), pid=os.getpid(), status="FAILED_EXCEPTION",
               error_flag=True, error_msg="", attempts=0, steps=0, skipped_batches=0, final_loss=None,
               device_used=dev0, batch_size_used=spec["batch_size"], peak_alloc_mb=0.0)
    for attempt, override in enumerate(plans, start=1):
        res["attempts"] = attempt
        s = {**spec, **override}
        oom = False
        try:
            out = _train_once(s, attempt)
            res.update(out)
            if out["steps"] == 0:
                res["status"], res["error_msg"] = "FAILED_INVALID", "no valid batch (all input rejected)"
            elif attempt == 1:
                res["status"] = "OK" if out["skipped_batches"] == 0 else "OK_WITH_SKIPS"
            elif s["device"] == "cpu" and dev0 == "cuda":
                res["status"] = "FALLBACK_CPU"
            else:
                res["status"] = "RECOVERED_RETRY"
            break
        except Exception as e:                      # noqa: BLE001 - sengaja menangkap semua agar worker tidak crash
            if is_oom(e):
                oom = True
                res["status"], res["error_msg"] = "FAILED_OOM", "CUDA OOM (attempt %d)" % attempt
            else:
                res["status"], res["error_msg"] = "FAILED_EXCEPTION", "%s: %s" % (type(e).__name__, str(e)[:120])
                break
        if oom:                                      # bersihkan di LUAR blok except supaya traceback (dan tensor) dilepas
            gc.collect()
            torch.cuda.empty_cache()
    res["degraded"] = res["status"] in ("FALLBACK_CPU", "RECOVERED_RETRY", "OK_WITH_SKIPS")
    res["error_flag"] = res["status"].startswith("FAILED")
    res["started"], res["finished"] = started, time.time()
    res["duration_s"] = time.perf_counter() - t0
    return res


def proc_worker(spec):
    """Entry point untuk proses hasil spawn: set prioritas CPU (nice) lalu jalankan task."""
    entry = time.time()  # dicatat setelah proses worker selesai spawn/import modul
    applied = apply_nice(spec.get("nice"))
    res = run_task_safe(spec)
    res["nice"] = applied
    res["worker_entry"] = entry
    return res
