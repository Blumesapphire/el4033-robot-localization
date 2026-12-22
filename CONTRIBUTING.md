# Alur kerja tim

## Aturan utama

1. **Setiap orang hanya mengubah folder miliknya** (lihat tabel di README). Dengan begitu hampir tidak ada konflik git.
2. **`common/` dibekukan setelah kickoff.** Kalau perlu diubah, umumkan dulu di grup dan sepakati bersama, karena semua modul bergantung padanya.
3. **Jangan menunggu orang lain.** Pakai pengganti sementara:
   - belum ada data dari simulator: `python -m common.mock_data --out data/mock`
   - belum ada estimator untuk diuji di `eval/`: `dead_reckoning`
4. **Format data tidak boleh berubah** antar rilis simulator. Cek dengan
   `DATA_DIR=data/S0 pytest tests/test_sim_format.py`.

## Git

```bash
git checkout -b <peran>/<fitur>        # contoh: b/ekf, c/kalmannet-masking, a/occlusion
# ... kerja, commit kecil-kecil ...
pytest                                  # wajib lulus sebelum push
git push -u origin <peran>/<fitur>
```

Lalu buka Pull Request ke `main`. Minimal satu anggota lain melihat sekilas sebelum merge.
Jangan commit `data/`, `checkpoints/`, atau `results/` (sudah di `.gitignore`).

## Jadwal

| Tanggal | Target |
|---|---|
| 1 Des | Kickoff selesai (sudah: `common/`, struktur repo, template laporan) |
| 4 Des | Simulator v1 (S0-S5) dari A |
| **7 Des** | **Integrasi #1**: semua estimator berjalan di simulator v1 lewat `eval/` (hasil boleh jelek) |
| 10 Des | Simulator v2 (+ obstacle, occlusion, NLOS) |
| **14 Des** | **Integrasi #2**: semua skenario S0-S7 berjalan, hasil awal |
| **20 Des** | **Code freeze**: eksperimen final selesai |
| 21-22 Des | Discussion, review laporan, video, README final |
| 23 Des 23:59 | Submit ke Edunex. Commit setelah ini tidak dihitung |

## Laporan

Setiap pemilik bagian menulis di `report/sections/<nn>_<bagian>.tex` miliknya sendiri.
E menyatukan di `main.tex`. Batas **10 halaman termasuk referensi**.

## Penggunaan AI

Penggunaan ChatGPT, Claude, Copilot, dan sejenisnya dideklarasikan di laporan, pada bagian *Declaration of Generative AI Use*.
Deklarasi yang tidak lengkap membuat skor dipotong 50%.
