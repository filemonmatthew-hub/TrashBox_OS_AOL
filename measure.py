"""Harness pengukuran dan skenario concurrent / parallel."""
from common import *
import os_worker as W
from dataset import NUM_CLASSES, XP, YP

# ===== 5. Harness pengukuran & skenario =====
MB = 1024 ** 2


def cleanup_gpu():
    gc.collect()
    if HAS_CUDA:
        torch.cuda.empty_cache(); torch.cuda.synchronize()


def reset_peak():
    if HAS_CUDA:
        torch.cuda.reset_peak_memory_stats()


class NvidiaSampler(threading.Thread):
    """Sampler latar belakang: polling nvidia-smi -> puncak VRAM total (semua proses + CUDA context)."""
    def __init__(self, interval=0.2):
        super().__init__(daemon=True)
        self.interval, self.stop_evt, self.peak = interval, threading.Event(), None

    def run(self):
        while not self.stop_evt.is_set():
            v = W.nvidia_used_mb()
            if v is not None and (self.peak is None or v > self.peak):
                self.peak = v
            self.stop_evt.wait(self.interval)

    def stop(self):
        self.stop_evt.set(); self.join(timeout=3)


def cpu_seconds():
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def make_specs(n=NUM_TASKS, device=DEVICE, **over):
    base = dict(device=device, batch_size=BATCH, epochs=EPOCHS, num_classes=NUM_CLASSES, n_samples=None,
                x_path=str(XP), y_path=str(YP), amp=False, channels_last=False,
                # Jangan kosongkan cache di akhir SETIAP thread: cache allocator
                # dipertahankan selama satu skenario agar overhead cleanup tidak
                # membiasakan hasil concurrent. Bersihkan di batas antar-skenario.
                cleanup=False)
    return [{**base, "task_id": i, "tag": f"task{i}", "seed": SEED + i, **over} for i in range(n)]


def warm_up():
    """Inisialisasi CUDA context / cuDNN / allocator sekali, supaya skenario pertama tidak 'dihukum'."""
    W.run_task_safe({**make_specs(1)[0], "epochs": 1, "n_samples": 32})
    cleanup_gpu()


def bench(name, category, fn, mode="thread", repeats=REPEATS):
    runs, last = [], None
    for _ in range(repeats):
        cleanup_gpu(); reset_peak()
        base = W.nvidia_used_mb() if HAS_CUDA else None
        smp = NvidiaSampler() if HAS_CUDA else None
        if smp:
            smp.start()
        c0, t0 = cpu_seconds(), time.perf_counter()
        res = fn()
        if HAS_CUDA:
            torch.cuda.synchronize()
        wall, cpu = time.perf_counter() - t0, cpu_seconds() - c0
        if smp:
            smp.stop()
        if mode == "process":                      # tiap proses punya allocator sendiri -> jumlahkan
            per_pid = {}
            for r in res:
                per_pid[r["pid"]] = max(per_pid.get(r["pid"], 0.0), r["peak_alloc_mb"])
            alloc = sum(per_pid.values())
        else:                                      # thread berbagi satu allocator -> peak satu proses
            alloc = torch.cuda.max_memory_allocated() / MB if HAS_CUDA else 0.0
        smi = (smp.peak - base) if (smp and smp.peak is not None and base is not None) else float("nan")
        runs.append(dict(time=wall, alloc=alloc, smi=smi, cpu=cpu / wall * 100, lat=float(np.mean([r["duration_s"] for r in res]))))
        last = res
    d = pd.DataFrame(runs)
    row = {"Scenario": name, "Category": category, "Device": DEVICE,
           "Time (s)": d.time.mean(), "Time std (s)": d.time.std(ddof=0),
           "Peak allocated (MB)": d.alloc.mean(), "GPU mem delta peak (MB)": d.smi.mean(),
           "CPU load (% of 1 core)": d.cpu.mean(), "Mean task latency (s)": d.lat.mean(),
           "Tasks OK": sum(r["status"] in ("OK", "OK_WITH_SKIPS") for r in last), "Tasks": len(last),
           "Mean startup (s)": float(np.mean([r.get("startup_s", 0.0) for r in last]))}
    return row, last


def sc_sequential(specs):
    # baseline: task dijalankan satu per satu
    return [W.run_task_safe(s) for s in specs]


def sc_threads(specs, workers):
    # CONCURRENT: beberapa thread berbagi satu GPU, TANPA sinkronisasi (CPU scheduler + GPU time-slicing)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(W.run_task_safe, specs))


def sc_threads_lock(specs):
    gpu_lock = threading.Lock()              # mutual exclusion: hanya 1 task di GPU pada satu waktu

    def job(s):
        with gpu_lock:                       # critical section
            return W.run_task_safe(s)

    with ThreadPoolExecutor(max_workers=len(specs)) as ex:
        return list(ex.map(job, specs))


def sc_threads_semaphore(specs, permits=2):
    sem = threading.BoundedSemaphore(permits)   # counting semaphore: maksimum `permits` task bersamaan (admission control)

    def job(s):
        with sem:
            return W.run_task_safe(s)

    with ThreadPoolExecutor(max_workers=len(specs)) as ex:
        return list(ex.map(job, specs))


def sc_queue_pool(specs, workers=2, priorities=None):
    # PRODUCER-CONSUMER: producer memasukkan task ke PriorityQueue, consumer = worker thread
    pq, done = queue.PriorityQueue(), queue.Queue()
    order_lock, counter = threading.Lock(), itertools.count()
    prios = priorities or [0] * len(specs)          # 0 = prioritas tertinggi
    for seq, (s, p) in enumerate(zip(specs, prios)):
        pq.put((p, seq, s))                          # (prioritas, FIFO tie-breaker, task)
    for i in range(workers):
        pq.put((10 ** 9, 10 ** 9 + i, None))         # sentinel / poison pill -> worker berhenti

    def consumer():
        while True:
            p, seq, s = pq.get()
            if s is None:
                break
            with order_lock:
                pop_order = next(counter)            # urutan task diambil dari antrian
            r = W.run_task_safe(s)
            r.update(queue_priority=p, pop_order=pop_order)
            done.put(r)

    threads = [threading.Thread(target=consumer) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out = []
    while not done.empty():
        out.append(done.get())
    return sorted(out, key=lambda r: r["task_id"])


def sc_processes(specs):
    # PARALLEL: proses terpisah (spawn) -> masing-masing punya CUDA context + address space sendiri.
    # 'fork' tidak aman setelah CUDA diinisialisasi, jadi pakai 'spawn'.
    ctx = mp.get_context("spawn")
    t_sub = time.time()
    with ProcessPoolExecutor(max_workers=len(specs), mp_context=ctx) as ex:
        res = list(ex.map(W.proc_worker, specs))
    # Startup mencakup spawn + import worker hingga entry point mulai berjalan.
    for r in res:
        r["startup_s"] = max(0.0, r.get("worker_entry", t_sub) - t_sub)
    return res
