# PACT-GBM

**Privileged Alignment via Constrained Transport (PACT)** mempelajari klasifikasi biner GBM dari MRI. Saat pelatihan, RNA pasien berpasangan membantu menentukan hubungan antarcontoh. Saat inferensi, model hanya memerlukan fitur MRI.

Untuk mengevaluasi PACT 3D dua cabang dengan pembobotan manfaat RNA (`pact_gain`) dengan metode yang sama pada TCGA dan UCSF, jalankan `python external_data/unified.py`. Hasil UCSF bersifat eksploratif.

Protokol PACT-Kernel awal memakai kernel RBF dengan pembobotan pasien dari prediksi MRI di luar fold latih. Ranking berbobot transport merupakan satu-satunya jalur transfer RNA. Kontrol MRI memakai estimator identik tanpa ranking. Model kernel memakai maksimal 200 iterasi, pembanding neural memakai 200 epoch. Basis kernel berisi fitur MRI individual dan harus tetap lokal.

Laporkan PACT-Kernel dan PACT 3D pada baris terpisah. Hasil validasi acak dan validasi lintas lokasi juga harus dibedakan.

## Mulai dari terminal

Jalankan dari root proyek dengan Python ≥3.10. Untuk instalasi baru, sediakan dependensi sesuai `pyproject.toml` dan build backend setuptools. Versi lingkungan pengembangan dicatat di `requirements.txt`. Contoh berikut memakai paket yang sudah terpasang di sistem.

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python run.py pact --dry-run
```

## Kandidat PACT berbasis Adapted MM-MoE

```bash
python run.py routing --dry-run
python run.py routing
```

Kandidat `pact_hybrid` menggabungkan PACT-Kernel dan `pact_route` dengan bobot dari tiga fold internal. Bandingkan dengan `pact` dan `kernel_moe` pada sheet performance dan periksa bobot pada sheet blend. Model `pact_route` memakai transport MRI ke RNA sekelas untuk membimbing pemilihan expert. Bandingkan dengan `moe` pada `routing/routing.xlsx`. Lokasi hasil tersimpan di `results/pact/latest_routing.json`. PACT-Kernel λ = 4 tetap tersedia melalui `python run.py pact`.

## Evaluasi lengkap

Untuk cache internal yang sudah siap, aktifkan environment lalu jalankan dari root proyek.

```bash
python run.py smoke
python run.py evaluate-all --dry-run
python run.py evaluate-all
```

Tabel 2 memakai baseline regresi logistik untuk MRI dan RNA. Baca juga `S_unimodal_paired` untuk SVM-RBF, random forest dan kontrol adaptif. Tabel 3–5 mempertahankan kontrol MRI adaptif untuk mengukur kontribusi RNA. `S_inference_gap` membandingkan performa model fusion yang sama dengan dan tanpa RNA saat inferensi. Adapted Rank Transfer menguji alternatif transfer berbasis margin. Kolom selisih pada Tabel 5 dihitung dari Full PACT dikurangi setiap varian.

Saat proses berhenti, ulangi perintah terakhir untuk memeriksa dan memakai kembali fold yang lengkap. Untuk penjelasan prediksi dan validasi independen, gunakan model dari run lengkap terakhir.

```bash
python run.py explain
python run.py external-audit
python run.py external-evaluate
```

`external-evaluate` melakukan QC dan ekstraksi MRI UCSF untuk seluruh kandidat, dilanjutkan dengan inferensi tanpa training ulang. Dataset, checkpoint, cache, dan prediksi pasien disimpan lokal. Tidak ada unduhan otomatis.

## Hasil penelitian

Hasil akan dibuat di `results/pact/<hash>/` setelah perintah pelatihan dijalankan. Baca `summary.json` dan `comparison.csv` bersama `figures/`. Tanpa laporan lengkap, belum ada angka kinerja untuk dikutip. Folder `reports/audit/` berisi pemeriksaan data dan `artifacts/` menyimpan cache.

Laporan lengkap tersedia di `publication/internal.xlsx`. Lihat `results/pact/completed.json` untuk ID run lengkap terakhir. Validasi eksternal terpisah di `external/<hash>/T08_external.csv`. Untuk uji terbatas, `python run.py pact` membandingkan PACT dengan kontrol MRI dan `python run.py pact --ablation` menambahkan ablasi dan kontrol. Kedua perintah terbatas ini tidak diperlukan untuk evaluasi lengkap.

## Struktur kode

| Lokasi | Fungsi |
| --- | --- |
| [model.py](src/pact_transfer/model.py) | API Python dan pemilihan pasangan |
| [kernel.py](src/pact_transfer/kernel.py) | Regresi logistik RBF, bobot MRI dan ranking PACT |
| [journal.py](src/pact_transfer/journal.py) | Laporan T02–T08 dan gambar |
| [substudies.py](src/pact_transfer/substudies.py) | Pelatihan ulang pada pasangan, proporsi dan pengacakan RNA |
| [targets.py](src/pact_transfer/targets.py) | Residual RNA, reliabilitas, dan transport |
| [context.py](src/pact_transfer/context.py) | Konteks spasial dan prediksi dari MRI yang sudah diproses |
| [experiment.py](src/pact_transfer/experiment.py) | Evaluasi internal dan ekspor per fold |
| [pact.yaml](configs/pact.yaml) | Konfigurasi utama |
| [pact_gbm](src/pact_gbm/) | Pembacaan data, ekstraksi fitur, solver, metrik, dan pembanding historis |
| [tests](tests/) | Uji sintetis, isolasi pasien dan reproduksibilitas |

## Penggunaan pada fitur lain

```python
from pact_transfer import PACTClassifier

model = PACTClassifier(random_state=17)
model.fit(X_train, y_train, privileged=Z_train)
p = model.predict_proba(X_test)[:, 1]
print(model.transfer_active_)
```

Setiap baris X dan Z harus mewakili individu yang sama, dengan label 0 atau 1. Gunakan NaN untuk nilai Z yang hilang. Siapkan setidaknya enam pasangan per kelas jika menggunakan transfer. Pisahkan individu sebelum mempelajari transformasi. API ini menerima matriks fitur yang sudah diekstrak. Validitas pada modalitas lain memerlukan pengujian terpisah.

## Verifikasi

Gunakan `python run.py smoke` untuk menguji PACT di memori tanpa menyimpan hasil penelitian. Tes regresi pembanding, data, dan evaluasi dikelompokkan dalam subfolder `tests/`.

```bash
.venv/bin/ruff check .
PACT_FULL_SMOKE=1 .venv/bin/python -m pytest -q
```
