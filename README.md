# Concurrent vs Parallel Execution of AI Workloads on a GPU

Tugas AoL Operating Systems, BINUS University @Bandung. Topik: Concurrency.

Membandingkan eksekusi sequential, concurrent (threading) dan parallel (multiprocessing)
untuk 3 task training ResNet-18 pada dataset [TrashBox](https://github.com/nikhilvenkatkumsetty/TrashBox),
diukur dari waktu eksekusi dan VRAM.

## Hasil (Google Colab, Tesla T4, 2 core CPU)

| Skenario | Waktu (s) | Speedup | Peak VRAM allocated (MB) |
|---|---|---|---|
| Sequential (baseline) | 9.97 | 1.00x | 393 |
| Threads x3 (tanpa sinkronisasi) | 8.98 | 1.11x | 1090 |
| Threads x3 + Lock | 9.37 | 1.06x | 420 |
| Threads x3 + Semaphore(2) | 9.40 | 1.06x | 764 |
| Queue pool (2 worker) | 9.64 | 1.03x | 758 |
| Processes x3 (spawn) | 21.67 | 0.46x | 1177 |

![Waktu eksekusi](results/fig_time.png)
![VRAM](results/fig_vram.png)

## Struktur

| File | Isi |
|---|---|
| `main.py` | Menjalankan semua eksperimen dan membuat grafik |
| `common.py` | Konfigurasi dan cek hardware |
| `dataset.py` | Download dan cache dataset |
| `os_worker.py` | Task training, failure handling, prioritas |
| `measure.py` | Pengukuran dan skenario concurrent/parallel |
| `TrashBox_OS_AOL.ipynb` | Notebook asli beserta output (termasuk generator laporan) |
| `results/` | Hasil run di Tesla T4 |

## Cara menjalankan

Butuh GPU NVIDIA untuk hasil penuh (misalnya Colab T4). Dataset di-clone otomatis.

```bash
pip install -r requirements.txt
python main.py
```

Output run baru tersimpan di `os_aol_run/`. Tanpa GPU program berjalan dalam mode cepat
dan tidak menghasilkan angka VRAM.
