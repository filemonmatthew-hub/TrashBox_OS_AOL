"""Jalankan semua eksperimen: python main.py"""
from common import *


def main():
    import os_worker as W
    from dataset import N_SAMPLES, NUM_CLASSES, XP, YP, CORRUPT, allp, load_image, decode_seq, timed
    from measure import (MB, cleanup_gpu, reset_peak, make_specs, warm_up, bench, sc_sequential, sc_threads,
                         sc_threads_lock, sc_threads_semaphore, sc_queue_pool, sc_processes)

    # ===== 6. Jalankan skenario concurrent vs parallel =====
    warm_up()
    SCENARIOS = [
        ("Sequential (baseline)",       "baseline",   lambda: sc_sequential(make_specs()),            "thread"),
        ("Threads x3 (no sync)",        "concurrent", lambda: sc_threads(make_specs(), NUM_TASKS),    "thread"),
        ("Threads x3 + Lock",           "concurrent", lambda: sc_threads_lock(make_specs()),          "thread"),
        ("Threads x3 + Semaphore(2)",   "concurrent", lambda: sc_threads_semaphore(make_specs(), 2),  "thread"),
        ("Queue pool (2 workers)",      "concurrent", lambda: sc_queue_pool(make_specs(), 2),         "thread"),
        ("Processes x3 (spawn)",        "parallel",   lambda: sc_processes(make_specs()),             "process"),
    ]
    ROWS, DETAIL = [], {}
    for name, cat, fn, mode in SCENARIOS:
        row, res = bench(name, cat, fn, mode)
        ROWS.append(row); DETAIL[name] = res
        print(f"{name:30s} {row['Time (s)']:7.2f}s +-{row['Time std (s)']:.2f} | alloc {row['Peak allocated (MB)']:7.0f} MB | "
              f"GPU delta {row['GPU mem delta peak (MB)']:7.0f} MB | CPU {row['CPU load (% of 1 core)']:5.0f}% | OK {row['Tasks OK']}/{row['Tasks']}")

    # Cek 'tanpa interferensi': tiap task punya model/optimizer sendiri -> semua harus selesai OK dengan loss finite
    bad = [(n, r["tag"], r["status"]) for n, rs in DETAIL.items() for r in rs if r["status"] != "OK" or not np.isfinite(r["final_loss"] or np.nan)]
    print("\nTask bermasalah:", bad if bad else "tidak ada -> semua task selesai OK di semua skenario (tidak ada interferensi hasil)")


    # ===== 7. Prioritas =====
    # (a) PriorityQueue: task dikirim urutan 0..5, tapi harus diproses menurut prioritas (0 = tertinggi)
    n_s = min(N_SAMPLES, 256)
    prio_specs = make_specs(6, epochs=1, n_samples=n_s)
    prios = [2, 2, 1, 1, 0, 0]
    names = {0: "HIGH", 1: "MID", 2: "LOW"}
    for s, p in zip(prio_specs, prios):
        s["tag"] = f"{names[p]}-{s['task_id']}"
    res = sc_queue_pool(prio_specs, workers=1, priorities=prios)
    qdf = pd.DataFrame([dict(task=r["tag"], priority=r["queue_priority"], pop_order=r["pop_order"], status=r["status"]) for r in res]).sort_values("pop_order")
    QUEUE_OK = [int(t.split("-")[1]) for t in qdf.task] == [4, 5, 2, 3, 0, 1]
    print("(a) Urutan eksekusi PriorityQueue (1 worker):\n", qdf.to_string(index=False))
    print("    Urutan sesuai prioritas:", QUEUE_OK)

    # (b) nice (CPU scheduler OS): proses nice=0 vs nice=15. Efek nyata hanya jika proses > core CPU.
    n_proc = min((os.cpu_count() or 2) + 2, 8)
    nice_specs = make_specs(n_proc, device="cpu", cpu_threads=1, epochs=CPU_EPOCHS, n_samples=max(16, CPU_SAMPLES // 2), batch_size=16)
    for i, s in enumerate(nice_specs):
        s["nice"] = 0 if i < n_proc - 2 else 15
    t_wall = time.time()
    nres = sc_processes(nice_specs)
    ndf = pd.DataFrame([dict(task=r["task_id"], nice_applied=r.get("nice"), run_time_s=round(r["duration_s"], 2),
                             finish_offset_s=round(r["finished"] - t_wall, 2)) for r in nres]).sort_values("finish_offset_s")
    NICE_CONTENTION = n_proc > (os.cpu_count() or 1)
    print(f"\n(b) {n_proc} proses CPU-bound di {os.cpu_count()} core (kontensi={NICE_CONTENTION}); nice 15 = prioritas rendah:\n", ndf.to_string(index=False))

    # (c) CUDA stream priority (best-effort)
    STREAM_DF = None
    if HAS_CUDA:
        sp_t = {"high-priority stream": [], "normal stream": []}
        sp_status = {"high-priority stream": [], "normal stream": []}
        for _ in range(3):  # ulangi agar hasil tidak bergantung pada satu run
            sp = make_specs(2, epochs=EPOCHS)
            sp[0]["stream_priority"], sp[0]["tag"] = -1, "high-priority stream"
            sp[1]["stream_priority"], sp[1]["tag"] = 0, "normal stream"
            with ThreadPoolExecutor(2) as ex:
                for r in ex.map(W.run_task_safe, sp):
                    sp_t[r["tag"]].append(r["duration_s"])
                    sp_status[r["tag"]].append(r["status"])
        STREAM_DF = pd.DataFrame([
            dict(task=k, duration_s=round(float(np.mean(v)), 2),
                 std_s=round(float(np.std(v)), 2), runs=len(v),
                 status="; ".join(sp_status[k]))
            for k, v in sp_t.items()
        ])
        print("\n(c) CUDA stream priority, 2 task bersamaan (3 runs):\n", STREAM_DF.to_string(index=False))
    PRIO = dict(queue_ok=QUEUE_OK, queue_df=qdf, nice_df=ndf, nice_contention=NICE_CONTENTION, stream_df=STREAM_DF)


    # ===== 8. Failure handling =====
    n_f = min(N_SAMPLES, 320)
    fspecs = make_specs(5, n_samples=n_f)
    for s, (tag, fault) in zip(fspecs, [("healthy", None), ("oom_transient", "oom"), ("oom_persistent", "oom_persistent"),
                                        ("corrupt_input", "corrupt"), ("invalid_all", "invalid_all")]):
        s["tag"], s["inject_fault"] = tag, fault
    fres = sc_threads_semaphore(fspecs, 2)
    FAIL_DF = pd.DataFrame([dict(task=r["tag"], status=r["status"], error_flag=r["error_flag"], degraded=r["degraded"], attempts=r["attempts"],
                                 device_used=r["device_used"], batch_used=r["batch_size_used"], skipped_batches=r["skipped_batches"],
                                 loss=None if r["final_loss"] is None else round(r["final_loss"], 3), note=r["error_msg"]) for r in fres])
    print(FAIL_DF.to_string(index=False))
    ISOLATION_OK = FAIL_DF.loc[FAIL_DF.task == "healthy", "status"].iloc[0] == "OK"
    print("\nTask sehat tetap OK walau task lain gagal (isolasi):", ISOLATION_OK)
    if not HAS_CUDA:
        print("(Tanpa GPU: injeksi OOM tidak berlaku; jalankan di GPU untuk melihat retry & fallback CPU.)")

    # Input korup di level FILE (bukan hanya NaN): file jpg palsu harus ditolak dengan error flag, bukan crash
    bad = WORKDIR / "corrupt_demo.jpg"; bad.write_bytes(b"this is not a jpeg file")
    arr, err = load_image(bad)
    FILE_FAIL = dict(rejected=arr is None, message=err)
    print("File korup sintetis ->", FILE_FAIL)
    bad.unlink()


    # ===== 9. Optimasi =====
    def solo(batch=BATCH, amp=False, cl=False, cleanup=True, repeats=REPEATS):
        ts, pk, rs = [], [], []
        for _ in range(repeats):
            cleanup_gpu(); reset_peak()
            s = make_specs(1, batch_size=batch, amp=amp, channels_last=cl, cleanup=cleanup)[0]
            t0 = time.perf_counter(); r = W.run_task_safe(s)
            if HAS_CUDA:
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
            pk.append(torch.cuda.max_memory_allocated() / MB if HAS_CUDA else 0.0)
            rs.append(torch.cuda.memory_reserved() / MB if HAS_CUDA else 0.0)
            assert r["status"] == "OK", r
        return dict(time=float(np.median(ts)), peak=float(np.median(pk)), reserved_after=float(np.median(rs)))


    warm_up()
    batches = [8, 16, 32] if QUICK else [8, 16, 32, 64, 128]
    OPT_BATCH = pd.DataFrame([{"Batch size": b, **solo(b)} for b in batches]).rename(columns={"time": "Time (s)", "peak": "Peak allocated (MB)", "reserved_after": "Reserved after (MB)"})
    OPT_BATCH["Time vs batch 32"] = OPT_BATCH["Time (s)"] / OPT_BATCH.loc[OPT_BATCH["Batch size"] == 32, "Time (s)"].iloc[0]
    print("--- Batch size sweep (1 task) ---\n", OPT_BATCH.round(2).to_string(index=False))

    pb = 32 if QUICK else 64
    prec = {"FP32": solo(pb), "AMP (fp16)": solo(pb, amp=True), "AMP + channels_last": solo(pb, amp=True, cl=True)}
    OPT_PREC = pd.DataFrame([{"Config": k, "Batch": pb, "Time (s)": v["time"], "Peak allocated (MB)": v["peak"]} for k, v in prec.items()])
    OPT_PREC["VRAM vs FP32"] = OPT_PREC["Peak allocated (MB)"] / OPT_PREC.loc[0, "Peak allocated (MB)"] if OPT_PREC.loc[0, "Peak allocated (MB)"] else np.nan
    OPT_PREC["Time vs FP32"] = OPT_PREC["Time (s)"] / OPT_PREC.loc[0, "Time (s)"]
    print("\n--- Precision (1 task) ---\n", OPT_PREC.round(2).to_string(index=False))

    # Melepas cache: reserved setelah task, tanpa vs dengan empty_cache()
    no_free = solo(BATCH, cleanup=False, repeats=1)["reserved_after"]
    with_free = solo(BATCH, cleanup=True, repeats=1)["reserved_after"]
    OPT_MEM = dict(reserved_without_empty_cache=no_free, reserved_with_empty_cache=with_free)
    print(f"\n--- Caching allocator: VRAM reserved setelah task: tanpa empty_cache={no_free:.0f} MB | dengan empty_cache={with_free:.0f} MB")

    # Menghindari komputasi berulang: decode sekali (cache) vs decode ulang tiap epoch
    _sub = [allp[i] for i in np.random.default_rng(SEED + 1).permutation(len(allp))[:N_SAMPLES]]
    decode_pass, _ = timed(decode_seq, _sub)  # pengukuran langsung decode ulang subset (1 epoch)
    cached_epoch = float(OPT_BATCH.loc[OPT_BATCH["Batch size"] == BATCH, "Time (s)"].iloc[0]) / EPOCHS if (OPT_BATCH["Batch size"] == BATCH).any() else float("nan")
    OPT_REDUNDANT = dict(decode_per_epoch_s=decode_pass, train_epoch_cached_s=cached_epoch)
    print(f"--- Redundant compute: re-decode tiap epoch = +{decode_pass:.1f}s/epoch (sequential); training satu epoch dari cache = {cached_epoch:.1f}s")


    # ===== 10. CPU parallelism (beban AI nyata) =====
    def cpu_specs(**kw):
        return make_specs(NUM_TASKS, device="cpu", epochs=CPU_EPOCHS, n_samples=CPU_SAMPLES, batch_size=16, **kw)


    def sc_cpu_seq(specs):
        old = torch.get_num_threads()
        try:
            return [W.run_task_safe(s) for s in specs]
        finally:
            torch.set_num_threads(old)


    cores = os.cpu_count() or 1


    def sc_processes_cpu(specs):
        # data-parallel di CPU: maksimum 1 proses per core
        t_sub = time.time()
        with ProcessPoolExecutor(max_workers=min(len(specs), cores), mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(W.proc_worker, specs))
        for r in res:
            r["startup_s"] = max(0.0, r.get("worker_entry", t_sub) - t_sub)
        return res


    CPU_ROWS = []
    for name, cat, fn, mode in [
        ("CPU sequential (1 thread/task)",       "cpu", lambda: sc_cpu_seq(cpu_specs(cpu_threads=1)),      "thread"),
        ("CPU sequential (all cores, intra-op)", "cpu", lambda: sc_cpu_seq(cpu_specs(cpu_threads=cores)),  "thread"),
        ("CPU multiprocessing (1 thread/proc)",  "cpu", lambda: sc_processes_cpu(cpu_specs(cpu_threads=1)), "process"),
    ]:
        row, res = bench(name, cat, fn, mode, repeats=1 if QUICK else 2)
        row["Device"] = "cpu"
        CPU_ROWS.append(row); ROWS.append(row); DETAIL[name] = res
        print(f"{name:40s} {row['Time (s)']:7.2f}s | CPU load {row['CPU load (% of 1 core)']:5.0f}% | OK {row['Tasks OK']}/{row['Tasks']}")


    # ===== 11. Tabel hasil + grafik + temuan =====
    RESULTS_DF = pd.DataFrame(ROWS)
    gpu_cat = RESULTS_DF.Category.isin(["baseline", "concurrent", "parallel"])
    b0 = RESULTS_DF.loc[RESULTS_DF.Scenario == "Sequential (baseline)"].iloc[0]
    c0 = RESULTS_DF.loc[RESULTS_DF.Scenario == "CPU sequential (1 thread/task)"].iloc[0]
    ref_t = np.where(gpu_cat, b0["Time (s)"], c0["Time (s)"])
    ref_l = np.where(gpu_cat, b0["Mean task latency (s)"], c0["Mean task latency (s)"])
    RESULTS_DF["Speedup"] = ref_t / RESULTS_DF["Time (s)"]
    RESULTS_DF["Latency vs solo"] = RESULTS_DF["Mean task latency (s)"] / ref_l
    RESULTS_FILE = WORKDIR / "trashbox_os_results.csv"
    RESULTS_DF.to_csv(RESULTS_FILE, index=False)
    OPT_BATCH.to_csv(WORKDIR / "trashbox_os_opt_batch.csv", index=False)
    OPT_PREC.to_csv(WORKDIR / "trashbox_os_opt_precision.csv", index=False)
    print(RESULTS_DF.round(2).to_string())

    # ---------- grafik ----------
    BLUE, GRAY, ORANGE, GREEN = "#2F6DB5", "#8C8C8C", "#D9822B", "#4C9A5B"
    COL = {"baseline": GRAY, "concurrent": BLUE, "parallel": ORANGE, "cpu": GREEN}


    def clean(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", alpha=0.25)


    g = RESULTS_DF[gpu_cat].reset_index(drop=True)
    FIG_TIME = WORKDIR / "fig_time.png"
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.barh(g.Scenario, g["Time (s)"], xerr=g["Time std (s)"], color=[COL[c] for c in g.Category], capsize=3)
    for i, v in enumerate(g["Time (s)"]):
        ax.text(v, i, f"  {v:.1f}s  ({g.Speedup[i]:.2f}x)", va="center", fontsize=8.5)
    ax.invert_yaxis(); ax.set_xlabel("seconds (mean +- std), same total work = 3 training tasks")
    ax.set_title(f"Execution time on {DEVICE.upper()} (lower is better; speed-up vs sequential)"); clean(ax)
    ax.set_xlim(0, g["Time (s)"].max() * 1.3); fig.tight_layout(); fig.savefig(FIG_TIME, dpi=150); plt.show()

    FIG_VRAM = None
    if HAS_CUDA:
        FIG_VRAM = WORKDIR / "fig_vram.png"
        fig, ax = plt.subplots(figsize=(9, 4.2))
        h = 0.38; yy = np.arange(len(g))
        ax.barh(yy - h / 2, g["Peak allocated (MB)"], h, color=BLUE, label="torch peak allocated (tensors)")
        ax.barh(yy + h / 2, g["GPU mem delta peak (MB)"], h, color=ORANGE, label="nvidia-smi delta (incl. CUDA contexts + cache)")
        ax.set_yticks(yy); ax.set_yticklabels(g.Scenario); ax.invert_yaxis(); ax.set_xlabel("MB")
        ax.set_title("Peak VRAM per strategy"); ax.legend(fontsize=8, loc="lower right"); clean(ax)
        fig.tight_layout(); fig.savefig(FIG_VRAM, dpi=150); plt.show()

    FIG_BATCH = WORKDIR / "fig_batch.png"
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(OPT_BATCH["Batch size"], OPT_BATCH["Time (s)"], "o-", color=BLUE, label="time (s)")
    ax.set_xscale("log", base=2); ax.set_xlabel("batch size"); ax.set_ylabel("time (s)", color=BLUE)
    if HAS_CUDA:
        ax2 = ax.twinx(); ax2.plot(OPT_BATCH["Batch size"], OPT_BATCH["Peak allocated (MB)"], "s--", color=ORANGE)
        ax2.set_ylabel("peak allocated (MB)", color=ORANGE)
    ax.set_title("Batch size: time vs VRAM (one task)"); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG_BATCH, dpi=150); plt.show()

    FIG_PREC = None
    if HAS_CUDA:
        FIG_PREC = WORKDIR / "fig_precision.png"
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
        axs[0].bar(OPT_PREC.Config, OPT_PREC["Time (s)"], color=[GRAY, BLUE, GREEN]); axs[0].set_title("Time (s)")
        axs[1].bar(OPT_PREC.Config, OPT_PREC["Peak allocated (MB)"], color=[GRAY, BLUE, GREEN]); axs[1].set_title("Peak allocated (MB)")
        for a in axs:
            a.tick_params(axis="x", rotation=15); a.grid(axis="y", alpha=0.25)
        fig.tight_layout(); fig.savefig(FIG_PREC, dpi=150); plt.show()

    FIG_CPU = WORKDIR / "fig_cpu.png"
    cdf = RESULTS_DF[RESULTS_DF.Category == "cpu"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.barh(cdf.Scenario, cdf["Time (s)"], color=GREEN)
    for i, v in enumerate(cdf["Time (s)"]):
        ax.text(v, i, f"  {v:.1f}s ({cdf.Speedup[i]:.2f}x)", va="center", fontsize=8.5)
    ax.invert_yaxis(); ax.set_xlabel("seconds"); ax.set_title(f"CPU parallelism, real AI workload ({os.cpu_count()} cores)"); clean(ax)
    ax.set_xlim(0, cdf["Time (s)"].max() * 1.3); fig.tight_layout(); fig.savefig(FIG_CPU, dpi=150); plt.show()


if __name__ == "__main__":   # wajib untuk multiprocessing spawn
    main()
