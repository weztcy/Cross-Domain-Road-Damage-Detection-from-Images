# Cross-Domain Road Damage Detection from Images

Latih detektor empat jenis kerusakan jalan untuk penyaringan foto inspeksi. Bandingkan hasil pada foto dari domain pelatihan dan pada domain drone yang disisihkan. Keluaran utama berupa box, kategori kerusakan, dan confidence per foto.

## 1. Persiapan dan keluaran

Jadikan folder tempat `TASK.md` berada sebagai root proyek. Kerjakan tahap 1–10 dan jalankan pipeline pada dataset lokal. Simpan `dataset/raw/` dan `dataset/manifests/` sebagai sumber baca-saja. Tulis data turunan, prediksi, dan catatan eksekusi pada jalur keluaran di bawah. Pakai path relatif, termasuk pada perintah, konfigurasi, dan laporan.

1. Inventarisasi versi Python, perangkat CPU/GPU, RAM/VRAM, dan ruang kosong. Gunakan **TorchVision** (`torchvision` beserta `torch`) sebagai tech stack utama proyek ini (`torchvision.models.detection`, `torchvision.transforms.v2`, dan `torchvision.ops`), pilih lingkungan Python yang kompatibel dengan paket CPU/GPU yang dipakai, dan buat virtual environment. Simpan versi dependensi yang benar-benar dipakai di `requirements.txt`. Catat perangkat, versi framework, sumber bobot awal, dan seed. Gunakan seed 42 sebagai titik awal yang dapat diganti lewat konfigurasi.
2. Catat lisensi atau ketentuan sumber yang tersedia dan asal bobot pretrained di laporan. Kerjakan eksperimen lokal dan gunakan gambar lokal untuk uji serta visualisasi.

### Urutan eksekusi

Dari root proyek, pilih interpreter Python yang kompatibel dengan paket CPU atau GPU yang dipakai. Buat lingkungan virtual, pasang dependensi, lalu jalankan perintah berikut satu per satu. Lanjutkan setelah artefak tahap sebelumnya memenuhi pemeriksaan pada bagian terkait. Jadikan `run.py` dan `configs/project.yaml` jalur standar. Simpan path input, seed, parameter eksperimen, dan aturan evaluasi di konfigurasi agar dapat diperiksa ulang.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py audit --config configs/project.yaml
.\.venv\Scripts\python.exe run.py prepare --config configs/project.yaml
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id smoke-01 --smoke-test
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id baseline-01
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment variant --run-id variant-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase validation --runs baseline-01 variant-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase holdout --protocol artifacts/evaluation/protocol.json
$gambarUji = 'dataset/raw/RDD2022_United_States/United_States/train/images/United_States_000000.jpg'
.\.venv\Scripts\python.exe run.py predict --protocol artifacts/evaluation/protocol.json --input $gambarUji --output artifacts/predictions/sample
.\.venv\Scripts\python.exe run.py visualize --protocol artifacts/evaluation/protocol.json
```

Perintah `evaluate --phase validation` menjalankan pembandingan di validation dan menghasilkan artefak pemilihan. Periksa hasilnya dan bekukan `protocol.json` sebelum menjalankan tahap holdout. Perintah holdout menggunakan checkpoint dan konfigurasi evaluasi dari protokol tersebut. Simpan perintah yang benar-benar dijalankan, termasuk versi interpreter dan perubahan perangkat atau parameter dari contoh di atas.

### Artefak per tahap

| Tahap | Artefak minimum dan isi |
| --- | --- |
| Persiapan | `run.py`, `configs/project.yaml`, dan `requirements.txt`. Konfigurasi mencakup path relatif, seed, split, preprocessing, eksperimen, evaluator, dan kriteria pemilihan. |
| Audit | `artifacts/data/audit.json` berisi jumlah sumber dan hasil validasi. `artifacts/data/issues.csv` memuat ID sampel, sumber, jenis masalah, keputusan, dan alasan. Simpan juga kasus yang diperbaiki dan kandidat duplikat yang ditinjau. |
| Persiapan data | `artifacts/data/splits.csv` berisi ID unik, path gambar dan anotasi, split, ID kelompok, metadata proyek yang tersedia, dan jumlah unit label valid. Simpan indeks atau anotasi hasil konversi di `artifacts/data/prepared/`. |
| Pelatihan | Dalam `artifacts/runs/<run_id>/`, simpan konfigurasi efektif, log, tabel metrik per epoch, checkpoint terbaik, dan checkpoint terakhir yang dapat dipakai untuk melanjutkan training. Simpan bukti smoke test pada run tersendiri. |
| Evaluasi | Simpan `artifacts/evaluation/protocol.json` dan keluaran di `artifacts/evaluation/<phase>/<split>/<experiment>/`. Setiap hasil mencantumkan ID run, identitas checkpoint, metrik ringkas pada `metrics.json`, tabel metrik per kelas atau irisan, dan prediksi yang bisa dirujuk melalui ID gambar. |
| Inferensi dan visualisasi | Simpan keluaran inferensi dan catatan pengujiannya di `artifacts/predictions/`. Simpan semua PNG yang disebut di bagian 8 di `visualizations/`. |
| Penyerahan | Simpan laporan hasil aktual di `final_report.md`. Sertakan kode sumber aplikasi Streamlit di `app/` dan satu PNG full-page untuk setiap halaman di `screenshots/`. |

## 2. Sumber data dan audit anotasi

- Baca tujuh paket `dataset/raw/RDD2022_*` dari enam negara. Domain China terbagi menjadi `China_MotorBike` dan `China_Drone`. Untuk setiap paket, cari direktori `train/images/`, `train/annotations/xmls/`, dan `test/images/` jika tersedia. Terdapat 38.385 gambar train dengan XML dan 9.035 gambar test bawaan tanpa XML lokal. [Publikasi RDD2022](https://arxiv.org/abs/2209.08538)
- Pasangkan JPG dengan XML Pascal VOC dalam domain yang sama. Ambil nama kelas, ukuran gambar, dan `xmin/ymin/xmax/ymax`. Verifikasi konvensi koordinat pada contoh sebelum konversi. Bandingkan dimensi XML dengan gambar, lalu audit box kosong, box di tepi, file rusak, dan nama yang tidak cocok.
- Petakan `D00` ke retak memanjang, `D10` ke retak melintang, `D20` ke retak kulit buaya, dan `D40` ke lubang. Inventarisasi label tambahan seperti `Repair`, `D01`, dan `D44` per domain. Simpan anotasi di luar taksonomi untuk audit. Tentukan aturan ignore jika didukung evaluator dan trainer, atau pisahkan contoh ambigu dengan catatan eksplisit. Pertahankan negatif yang benar-benar terverifikasi.
- Hitung jumlah gambar, box, negatif, label tambahan, dan luas box per domain. Buat overlay untuk empat target, periksa beberapa foto drone dan permukaan yang menyerupai kerusakan, lalu simpan audit dan data hasil konversi.

## 3. Pembagian data

1. Kunci seluruh domain `China_Drone` sebagai holdout lintas domain. Gunakan enam paket berlabel lain untuk train, validation, dan holdout dalam domain. Mulai dari rasio sekitar 80/10/10 per domain. Sesuaikan bila pengelompokan rute, urutan, atau duplikat membuat rasio tepat sulit dicapai.
2. Bentuk split berdasarkan kelompok visual atau rangkaian pengambilan bila dapat ditelusuri. Periksa dukungan kelas langka per split dan catat domain yang tidak memiliki contoh kelas tertentu. Gunakan ID domain pada indeks agar dua holdout dapat dibangun ulang.
3. Gunakan validation untuk memilih checkpoint dan parameter. Jalankan metrik kuantitatif pada dua holdout berlabel. Gunakan gambar test bawaan tanpa XML sebagai contoh inferensi kualitatif.

## 4. Pemeriksaan pipeline sebelum pelatihan

1. Gunakan aturan validasi yang sama untuk audit dan konversi. Pertahankan ID gambar yang stabil dan tautkan setiap koreksi atau eksklusi ke sumbernya. Periksa hash file lintas split dan nilai kemiripan kandidat dari metadata, urutan pengambilan, atau gambar. Masukkan gambar berkaitan ke kelompok yang sama saat membuat split internal. Jika kelompok menyentuh holdout yang keanggotaannya dikunci, pertahankan keanggotaan holdout dan keluarkan anggota terkait dari train dan validation.
2. Terapkan augmentasi hanya pada train. Gunakan transformasi deterministik pada validation dan holdout. Gunakan kembali preprocessing model pada CLI inferensi dan dokumentasikan resize, padding, normalisasi, dan pemetaan balik ke dimensi asli.

### Syarat sebelum pelatihan utama

1. Cocokkan ID pada indeks, label hasil konversi, dan `splits.csv`. Setiap gambar valid yang digunakan mempunyai satu ID dan satu split. Hitung ulang jumlah gambar, anotasi valid, negatif valid, dan sampel yang dikeluarkan. Jelaskan selisih terhadap inventaris awal dari daftar masalah.
2. Simpan kriteria pengelompokan, seed, dan hasil pemeriksaan duplikat lintas split. Ulangi `prepare` dengan konfigurasi yang sama dan periksa bahwa keanggotaan serta ID kelompok identik. Simpan SHA-256 `splits.csv` bersama konfigurasi run.
3. Jalankan smoke test pada sampel dari train dan validation. Lakukan minimal satu update optimizer, satu forward validation, pemuatan checkpoint dari proses baru, serta pembuatan satu keluaran inferensi. Periksa nilai loss, ID label, bentuk tensor, dan overlay pada ukuran asli. Lanjutkan pelatihan utama setelah pengecekan lulus.

### Uji khusus proyek

- Uji konversi XML untuk empat kelas target dengan overlay. Sertakan contoh retak tipis, koordinat menyentuh tepi, satu gambar negatif tervalidasi, dan satu contoh berlabel tambahan. Catat aturan untuk contoh berlabel tambahan, termasuk perlakuan terhadap ground truth target yang berada dekat area ambigu. Pakai aturan yang konsisten pada kedua holdout.

## 5. Training dan perbandingan model

1. Fine-tune detektor pretrained ringan dari **TorchVision** (`torchvision.models.detection`, misalnya Faster R-CNN, RetinaNet, atau FCOS dengan bobot pretrained resmi TorchVision) dengan sampling train sesuai distribusi alami sebagai baseline. Gunakan `torchvision.transforms.v2` dan `torchvision.ops.nms`, pastikan ukuran input awal cukup untuk melihat retak tipis, dan catat proses resize atau letterbox.
2. Uji varian dengan sampling yang memperbesar peluang contoh dari domain train yang lebih kecil. Lakukan penyeimbangan hanya pada indeks train. Pertahankan bobot awal, resolusi, augmentasi, total update optimizer, dan validation yang sama. Catat proporsi sampel per domain yang benar-benar digunakan.
3. Pilih model berdasarkan mAP50–95 pada validation gabungan. Gunakan validation untuk menetapkan threshold confidence pada operating point dan aturan NMS. Bekukan parameter yang sama ketika menjalankan dua holdout.

### Pelaksanaan dan pencatatan

- Rekam arsitektur, bobot awal, ukuran input, optimizer, learning rate, batch size, jumlah epoch atau update, aturan penghentian, augmentasi, seed, dan cara pemilihan checkpoint. Simpan checkpoint terbaik berdasarkan validation dan checkpoint terakhir yang dapat dilanjutkan, beserta log train dan validation per epoch.
- Jika perangkat kehabisan memori atau training terputus, lanjutkan dari checkpoint yang cocok atau sesuaikan batch size dan kapasitas model. Bila subset train diperlukan, pilih subset ber-seed yang mewakili irisan utama, rekam cakupannya, lalu jalankan ulang pembanding pada subset yang sama. Catat batasan perangkat dan eksperimen yang benar-benar selesai.

### Penguncian konfigurasi evaluasi

- Simpan anggaran eksperimen dan aturan pemilihan di konfigurasi sebelum pelatihan. Bandingkan eksperimen dengan split, evaluator, dan dukungan kelas yang sama. Untuk varian yang hanya mengubah inferensi, gunakan checkpoint yang sama dengan baseline.
- Gunakan validation untuk menyimpan tabel kandidat model atau pascaproses, metrik pemilihan, aturan jika skor seri, serta konfigurasi terpilih. Isi `artifacts/evaluation/protocol.json` dengan hash split, ID run, jalur dan SHA-256 checkpoint, split evaluasi, versi atau konfigurasi evaluator, parameter preprocessing dan pascaproses, serta konfigurasi untuk setiap pembanding akhir.
- Simpan satu hasil evaluasi per kombinasi fase, split, dan eksperimen. Jalankan ulang dengan protokol yang sama untuk memverifikasi hasil jika diperlukan. Catat kegagalan dan pemulihan pada log. Saat melanjutkan training, gunakan checkpoint terakhir yang cocok dengan konfigurasi dan split. Beri ID baru pada run dengan konfigurasi berbeda dan catat hubungan antar-run.

### Pemilihan model dan pascaproses

- Jalankan baseline dengan peluang alami per gambar. Pada pembanding, sampling domain secara seragam lalu sampling gambar di dalam domain terpilih. Pertahankan jumlah update optimizer dan rekam distribusi sampling aktual per epoch untuk kedua run.
- Pilih run menurut mAP50–95 pada validation gabungan. Gunakan macro F1 kelas target yang memiliki ground truth untuk memandu pilihan confidence tiap run pada IoU 0,50. Catat kandidat confidence dan NMS yang dievaluasi serta aturan jika seri. Gunakan operating point tiap run yang sama pada kedua holdout.

## 6. Evaluasi kedua holdout dan analisis kesalahan

1. Laporkan mAP50–95, AP50, serta AP, precision, dan recall per kelas untuk holdout dalam domain dan holdout drone. Sertakan jumlah gambar dan instance valid, termasuk jumlah contoh yang dikeluarkan karena anotasi ambigu.
2. Tampilkan hasil per domain yang punya dukungan cukup. Hitung perbandingan AP agregat tambahan menggunakan himpunan kelas yang memiliki ground truth di kedua holdout. Jelaskan efek perbedaan skala, sudut pengambilan foto, dan campuran kelas dengan merujuk hasil dan gambar.
3. Telusuri kasus retak tipis yang terlewat, lubang kecil, gambar drone dengan objek kecil, dan false positive pada marka jalan, sambungan, bayangan, atau perbaikan jalan. Tulis penyebab yang terlihat sebagai interpretasi dan cantumkan file contoh.

### Rincian metrik dan pemeriksaan

- Simpan hasil kedua strategi sampling pada masing-masing holdout. Sajikan hasil gabungan berbasis seluruh gambar per holdout dan AP per domain yang dapat dihitung. Untuk perbandingan kelas bersama, gunakan rata-rata AP tanpa bobot pada himpunan kelas yang memiliki ground truth di kedua holdout. Cantumkan nama kelas serta dukungan per kelas pada kedua holdout.

## 7. Inferensi dan verifikasi keluaran

Jalankan CLI dari proses baru dengan protokol yang memuat checkpoint dan konfigurasi terpilih. Uji satu gambar valid, satu folder, path yang tidak ditemukan, dan file rusak atau format yang tidak didukung. Pada folder dengan campuran input valid dan rusak, simpan hasil input valid serta status per file. Jaga file sumber dan beri nama keluaran yang unik untuk input yang berpotensi memiliki nama sama.

Catat tiap pengujian di `artifacts/predictions/verification.csv` dengan perintah, status, pesan kesalahan bila ada, dan jalur keluaran. Uji prediksi kosong dengan input yang sesuai atau threshold dari salinan protokol khusus pengujian. Gunakan protokol terpilih untuk menghasilkan contoh final. Hasil yang diharapkan untuk prediksi tanpa deteksi adalah daftar box kosong dan hitungan nol bila proyek menghasilkan hitungan.

Ekspor JSON berisi koordinat box dalam piksel gambar asli, kode dan nama kelas, serta confidence. Ekspor overlay per foto, dan simpan domain asal untuk contoh uji dari dataset. Sertakan beberapa test bawaan tanpa label lokal sebagai galeri kualitatif.

## 8. Visualisasi PNG wajib

Simpan semua file berikut di `visualizations/`.

| File PNG | Isi |
| --- | --- |
| `01_domain_and_split_coverage.png` | Jumlah gambar per domain dan split, termasuk coverage holdout drone. |
| `02_damage_class_distribution.png` | Jumlah box empat kelas target per domain serta dukungan kelas di tiap holdout. |
| `03_training_curves.png` | Loss dan mAP validation baseline serta sampling seimbang. |
| `04_in_domain_vs_drone.png` | AP per kelas kedua holdout dan perubahan pada kelas yang sama-sama terwakili. |
| `05_error_examples.png` | Ground truth dan prediksi pada retak tipis, false positive permukaan jalan, serta contoh drone. |

Buat ulang visualisasi lewat CLI dari metrik dan prediksi yang tersimpan. Ekspor PNG dengan judul, label sumbu, satuan, legenda, dan nama split yang jelas. Gunakan warna dan skala yang konsisten. Sertakan contoh berhasil dan gagal beserta ID gambar dan alasan pemilihannya. Buka semua PNG setelah ekspor dan cocokkan angka, dukungan sampel, dan judul panel dengan data pendukung. Catat temuan tiap PNG di `final_report.md`.

## 9. Aplikasi Streamlit wajib

Buat aplikasi Streamlit agar peninjau dapat mengunggah foto, memfilter kelas, dan membandingkan hasil per domain secara interaktif. Tampilkan overlay, confidence, dan domain contoh yang diketahui. Ikuti langkah berikut.

1. Simpan sumber aplikasi di `app/`, atur dark mode pada semua halaman, dan gunakan checkpoint serta preprocessing CLI yang sudah lolos verifikasi.
2. Uji navigasi dan fitur utama dengan input valid, input tidak valid, hasil kosong, serta perubahan kontrol yang tersedia. Pastikan model dan hasil contoh dapat dimuat saat aplikasi dijalankan dari petunjuk dalam laporan.
3. Buat inventaris halaman. Buka setiap halaman secara bergantian, tampilkan data atau hasil yang representatif, lalu tunggu font, gambar, grafik, dan prediksi selesai dimuat. Ambil satu **screenshot PNG full-page untuk setiap halaman**, dari bagian paling atas sampai bagian paling bawah. Jika ada panel dengan scroll internal, perluas tampilan yang relevan supaya kontennya ikut tertangkap. Simpan dengan nama halaman yang jelas di `screenshots/`.
4. Buka setiap PNG dan cocokkan dengan inventaris halaman. Pastikan dark mode terlihat, seluruh bagian tercakup, serta teks, gambar, dan grafik utuh dan rapi. Ulangi tangkapan yang terpotong, menampilkan area kosong saat loading, atau berisi elemen tumpang tindih. Tautkan seluruh screenshot dan perintah untuk menjalankan aplikasi di laporan.

## 10. Laporan akhir dan verifikasi

Tulis `final_report.md` di folder ini dalam Bahasa Indonesia dengan H1 yang sama dengan judul proyek di atas. Susun isinya dalam urutan berikut.

1. **Ringkasan hasil.** Nyatakan tujuan, model terpilih, hasil utama pada split akhir, dan keterbatasan yang memengaruhi interpretasi.
2. **Data dan kualitas.** Jelaskan format, sumber, aturan label, unit prediksi, jumlah gambar dan anotasi per split, kebijakan eksklusi atau perbaikan, serta hasil pemeriksaan kebocoran.
3. **Metode dan eksperimen.** Jelaskan baseline, perubahan yang diuji, konfigurasi penting, kriteria pemilihan pada validation, perangkat, dan bukti eksekusi.
4. **Hasil dan analisis kesalahan.** Sajikan tabel validation dan test yang berlabel jelas, metrik per kelas atau irisan yang relevan beserta dukungannya, contoh kegagalan, dan batas generalisasi. Tandai metrik tak terdefinisi sebagai `N/A` dengan alasan.
5. **Reproduksi dan artefak.** Sertakan perintah aktual untuk instalasi, audit, persiapan data, train, evaluasi, inferensi, dan ekspor grafik. Tautkan file konfigurasi, manifest split, checkpoint, metrik, prediksi, dan PNG menggunakan jalur relatif. Sertakan petunjuk menjalankan aplikasi Streamlit dan tautan ke screenshot setiap halaman.

Sebelum menyatakan pekerjaan selesai, periksa setiap butir berikut menggunakan artefak yang disebutkan.

- [ ] Dependensi tercatat, konfigurasi dapat dibaca, dan perintah dari root proyek telah dijalankan dengan input yang didokumentasikan.
- [ ] Audit merekonsiliasi jumlah gambar dan anotasi. Manifest split dapat dibuat ulang, pemeriksaan kebocoran tercatat, dan hash split sama dengan yang dipakai run serta evaluator.
- [ ] Smoke test lulus. Baseline dan pembanding sesuai rancangan proyek telah dijalankan. Log, metrik per epoch, checkpoint terbaik, serta checkpoint terakhir tersedia untuk setiap model yang dilatih.
- [ ] Protokol berdasarkan validation tersedia. Checkpoint dan pengaturan yang tercatat dapat dimuat ulang. Semua holdout dan irisan wajib memiliki metrik, jumlah sampel, serta prediksi pada ruang koordinat asli.
- [ ] Uji CLI mencakup input tunggal, folder, kesalahan input, dan keluaran kosong yang dapat diuji. Hasil tertulis cocok dengan overlay atau mask.
- [ ] Semua PNG wajib dibuat ulang dari artefak tersimpan, telah dibuka, dan cocok dengan tabel, split, serta contoh yang dirujuk.
- [ ] Aplikasi Streamlit dapat dijalankan, dark mode berfungsi, dan setiap halaman memiliki PNG full-page yang sudah diperiksa.
- [ ] `final_report.md` melaporkan hasil aktual, batasan, log kegagalan yang berpengaruh, perintah reproduksi, dan tautan relatif yang telah diuji.

Jika suatu tahap gagal, simpan log, perbaiki penyebabnya, dan lanjutkan dari artefak terakhir yang valid. Untuk kendala yang masih menghalangi hasil wajib, tulis tahap, penyebab, upaya pemulihan, dan bukti yang sudah tersedia. Tandai butir yang terdampak sebagai belum selesai.
