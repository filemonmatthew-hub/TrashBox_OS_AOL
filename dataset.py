"""Download TrashBox, benchmark I/O, dan cache subset."""
from common import *
# ===== 3. Dataset =====
import os_worker as W
from PIL import Image

REPO_DIR = WORKDIR / "TrashBox"
DATA_DIR = Path(os.environ["TRASHBOX_DIR"]) if os.environ.get("TRASHBOX_DIR") else REPO_DIR / "TrashBox_train_set"
if not DATA_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/nikhilvenkatkumsetty/TrashBox.git", str(REPO_DIR)], check=True)
if not DATA_DIR.exists():
    raise FileNotFoundError(f"Folder dataset {DATA_DIR} tidak ditemukan. Cek struktur repo TrashBox.")

EXT = {".jpg", ".jpeg", ".png", ".webp"}
CLASSES = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
NUM_CLASSES = len(CLASSES)
FILES = {c: sorted(p for p in (DATA_DIR / c).iterdir() if p.suffix.lower() in EXT) for c in CLASSES}
print("Kelas:", CLASSES)
print("Jumlah gambar per kelas:", {c: len(v) for c, v in FILES.items()}, "| total:", sum(len(v) for v in FILES.values()))


def load_image(path):
    """Decode + resize satu gambar. Mengembalikan (array CHW uint8, None) atau (None, pesan_error) jika korup."""
    try:
        with Image.open(path) as im:
            im.verify()                                   # cek integritas file
        with Image.open(path) as im:
            im = im.convert("RGB").resize((IMG, IMG))
            return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy(), None
    except Exception as e:                                # file rusak -> jangan crash
        return None, f"{type(e).__name__}: {str(e)[:60]}"


def decode_seq(paths):
    return [load_image(p) for p in paths]


def decode_threads(paths, workers=8):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(load_image, paths))


def timed(fn, *a):
    t0 = time.perf_counter(); r = fn(*a)
    return time.perf_counter() - t0, r


# --- (opsional) verifikasi seluruh dataset ---
FULL_CORRUPT = None
if VERIFY_FULL_DATASET:
    allp = [p for c in CLASSES for p in FILES[c]]
    _, out = timed(decode_threads, allp)
    FULL_CORRUPT = [str(p) for p, (a, e) in zip(allp, out) if a is None]
    print("File korup di seluruh dataset:", len(FULL_CORRUPT), FULL_CORRUPT)

# --- Benchmark I/O: sequential vs thread vs warm page cache ---
rng = np.random.default_rng(SEED)
allp = [p for c in CLASSES for p in FILES[c]]
IO_N = min(60 if QUICK else 150, len(allp) // 2)
perm = rng.permutation(len(allp))
set_a = [allp[i] for i in perm[:IO_N]]
set_b = [allp[i] for i in perm[IO_N:2 * IO_N]]
t_thr, _ = timed(decode_threads, set_a)     # thread, cache dingin (perkiraan)
t_seq, _ = timed(decode_seq, set_b)         # sequential, cache dingin (perkiraan)
t_warm, _ = timed(decode_seq, set_a)        # sequential, file sudah di OS page cache
IO_STATS = dict(n=IO_N, seq_s=t_seq, threads_s=t_thr, warm_seq_s=t_warm,
                thread_speedup=t_seq / t_thr, per_image_ms=t_seq / IO_N * 1000)
print(f"I/O decode {IO_N} gambar: sequential={t_seq:.2f}s | 8 thread={t_thr:.2f}s (x{IO_STATS['thread_speedup']:.2f}) | sequential+page-cache hangat={t_warm:.2f}s")

# --- Bangun subset STRATIFIED & acak, decode paralel (thread), buang file korup ---
per_class = max(1, N_TOTAL // NUM_CLASSES)
cands = {c: [FILES[c][i] for i in rng.permutation(len(FILES[c]))[:per_class + 15]] for c in CLASSES}
flat = [(c, p) for c in CLASSES for p in cands[c]]
t_build, decoded = timed(decode_threads, [p for _, p in flat])
CORRUPT, per = [], {c: [] for c in CLASSES}
for (c, p), (arr, err) in zip(flat, decoded):
    if arr is None:
        CORRUPT.append((str(p), err))                     # flag + log, tidak di-crash
    elif len(per[c]) < per_class:
        per[c].append(arr)
X = np.stack([a for c in CLASSES for a in per[c]])
y = np.array([i for i, c in enumerate(CLASSES) for _ in per[c]], dtype=np.int64)
perm_all = rng.permutation(len(y))  # acak urutan agar subset kecil tetap mencakup kelas secara representatif
X, y = X[perm_all], y[perm_all]
XP, YP = WORKDIR / "trashbox_x.npy", WORKDIR / "trashbox_y.npy"
np.save(XP, X); np.save(YP, y)
print(f"Subset: X={X.shape} ({X.nbytes / 1024**2:.0f} MB uint8), per kelas={dict(zip(CLASSES, np.bincount(y)))}, decode={t_build:.1f}s")
print("File korup yang dilewati:", CORRUPT if CORRUPT else "tidak ada")
N_SAMPLES = len(y)
