# Cross-Domain Road Damage Detection from Images

## 1. Ringkasan hasil

Proyek ini melatih dan mengevaluasi detektor empat kategori kerusakan jalan (`D00` retak memanjang, `D10` retak melintang, `D20` retak kulit buaya, dan `D40` lubang) menggunakan ekosistem **TorchVision** (`torchvision.models.detection`, `torchvision.transforms.v2`, `torchvision.ops`), sekaligus mengukur generalisasi lintas domain dari foto jalan raya kendaraan/motor/street-view (6 negara) ke domain foto udara drone (`China_Drone`) yang disisihkan seluruhnya sebagai holdout lintas domain.

* **Model terpilih:** `variant-01` (arsitektur `fasterrcnn_mobilenet_v3_large_fpn` dengan bobot awal `FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT`, dilatih dengan strategi **domain-uniform sampling** selama 8 epoch × 800 update/epoch, total 6.400 update optimizer, *operating point* beku pada validation `conf ≥ 0.25`, `NMS IoU = 0.40`).
* **Perbandingan hasil pada split akhir (vs baseline `baseline-01` dengan *natural sampling* pada `conf ≥ 0.30`, `NMS IoU = 0.40`):**
  * **Validation gabungan (`n = 3.359` gambar, `4.832` box):** `variant-01` mencapai `mAP50-95 = 0.1689` (`AP50 = 0.3977`, `Macro F1@0.50 = 0.4619`), mengungguli `baseline-01` (`mAP50-95 = 0.1592`, `AP50 = 0.3787`, `Macro F1@0.50 = 0.4519`).
  * **Holdout in-domain (`n = 3.359` gambar, `5.114` box):** `variant-01` mencapai `mAP50-95 = 0.1544` (`AP50 = 0.3715`, `Macro F1@0.50 = 0.4471`), lebih tinggi `+0.0092` mAP50-95 dibanding `baseline-01` (`mAP50-95 = 0.1452`, `AP50 = 0.3688`, `Macro F1@0.50 = 0.4443`).
  * **Holdout lintas domain drone (`China_Drone`, `n = 1.924` gambar valid, `3.068` box):** `variant-01` mencapai `mAP50-95 = 0.1385` (`AP50 = 0.3159`, `Macro F1@0.50 = 0.3747`), lebih tinggi `+0.0051` mAP50-95 dan `+0.0225` Macro F1 dibanding `baseline-01` (`mAP50-95 = 0.1334`, `AP50 = 0.3066`, `Macro F1@0.50 = 0.3522`).
* **Keterbatasan utama yang memengaruhi interpretasi:**
  1. Anggaran komputasi GPU 8 GB (`RTX 2070 SUPER`) membatasi pelatihan pada arsitektur ringan `fasterrcnn_mobilenet_v3_large_fpn` dengan batas `800` langkah/epoch (`6.400` sampel/epoch dari `26.848` sampel train, total `51.200` penarikan sampel per run) pada resolusi `[640, 1024]`; baik `baseline-01` maupun `variant-01` masih menunjukkan tren naik hingga epoch ke-8, sehingga konvergensi penuh belum jenuh.
  2. Pergeseran sudut pandang (*nadir* drone vs perspektif horizontal jalan) dan konfunder permukaan seperti tambalan aspal (`Repair`) atau bayangan pepohonan menurunkan skor `D20` secara tajam di `China_Drone` (`AP50-95` turun `-0.1534` dibanding in-domain), sedangkan `D40` di drone hanya memiliki `86` instance GT sehingga varians estimasi AP-nya lebih tinggi.
  3. Sebanyak `2.895` gambar berlabel khusus di luar taksonomi (`extra_only_ambiguous`, misalnya `Repair` atau `D44` tanpa box target) dieksklusi secara konsisten pada train, validation, dan kedua holdout agar area perbaikan jalan tidak diperlakukan sebagai negatif bersih.

---

## 2. Data dan kualitas

### Sumber data, lisensi, dan asal bobot pretrained

* **Sumber dataset:** Tujuh paket lokal RDD2022 (`dataset/raw/RDD2022_*`) beserta manifes SHA-256 baca-saja di `dataset/manifests/RDD2022_*.json` dari publikasi *Crowdsensing-based Road Damage Detection Challenge (RDD2022)* ([arXiv:2209.08538](https://arxiv.org/abs/2209.08538)). Paket lokal tidak menyertakan file `LICENSE` terpisah di direktori `dataset/`; merujuk publikasi RDD2022, dataset tersedia untuk penggunaan riset dan evaluasi non-komersial dengan atribusi sumber.
* **Asal bobot pretrained:** Bobot awal `FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT` (`COCO_V1`, diunduh dari `https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth`, dilatih pada MS COCO 2017 oleh tim PyTorch/TorchVision di bawah lisensi BSD-3-Clause).
* **Format dan unit prediksi:** Gambar `.jpg` RGB berpasangan dengan anotasi Pascal VOC `.xml` (`<bndbox>` dengan koordinat piksel `[xmin, ymin, xmax, ymax]`). Unit prediksi adalah *instance* kotak pembatas kerusakan jalan per foto dalam ruang koordinat piksel gambar asli beserta kode kelas (`D00`, `D10`, `D20`, `D40`) dan nilai *confidence*.
* **Verifikasi konvensi koordinat:** Dari `55.004` box target valid, ditemukan `5.013` box yang dimulai pada koordinat `1` (konvensi Pascal VOC 1-indexed) dan `13.699` box menyentuh tepi gambar (`xmin <= 1`, `ymin <= 1`, `xmax >= width`, atau `ymax >= height`), dengan `0` box keluar batas gambar (`oob`). Inspeksi visual pada [target_D00.png](outputs/artifacts/data/audit_overlays/target_D00.png) dan [edge_touching.png](outputs/artifacts/data/audit_overlays/edge_touching.png) memastikan koordinat sesuai langsung dengan piksel gambar.

### Aturan label, inventaris label tambahan, dan kebijakan pembersihan

* **Pemetaan empat kelas target:**
  * `D00` → `Retak Memanjang (D00)` (`class_id = 1`)
  * `D10` → `Retak Melintang (D10)` (`class_id = 2`)
  * `D20` → `Retak Kulit Buaya (D20)` (`class_id = 3`)
  * `D40` → `Lubang (D40)` (`class_id = 4`)
* **Inventaris label di luar taksonomi:** Audit mencatat label non-target yang disimpan untuk audit: `Repair` (`China_Drone`: `769`, `China_MotorBike`: `277`), `Block crack` (`China_Drone`: `3`), `D44` (*white line blur*; `Japan`: `3.995`, `India`: `1.062`), `D50` (*manhole cover*; `Japan`: `3.553`, `India`: `28`), `D43` (*crosswalk blur*; `Japan`: `736`, `India`: `57`), `D01` (`India`: `179`), `D11` (`India`: `45`), dan typo `D0w0` (`India`: `1`, pada `India_006389.xml`).
* **Kebijakan eksklusi & perbaikan (konsisten pada train, val, dan kedua holdout):**
  1. **Negatif terverifikasi (`11.724` gambar):** Gambar dengan `0` `<object>` di XML (`China_Drone`: `5`, `Czech`: `1.757`, `India`: `3.921`, `Japan`: `794`, `Norway`: `5.247`) dipertahankan sebagai negatif valid.
  2. **Eksklusi gambar `extra_only` (`2.895` gambar):** Gambar tanpa box target yang hanya berisi label tambahan (`China_Drone`: `477`, `China_MotorBike`: `43`, `India`: `563` termasuk 1 gambar akibat overlap ambigu, `Japan`: `1.812`) dieksklusi dan dicatat di [issues.csv](outputs/artifacts/data/issues.csv). Pada gambar `mixed` (`4.546` gambar yang memiliki box target sekaligus label tambahan), box target dipertahankan sedangkan label non-target dibuang dari daftar target.
  3. **Box rusak / overlap ambigu:** `1` box berluas nol pada `Japan_001265.xml` (`D20` dengan `xmin = xmax = 198.0`) dihapus (`non_positive_area_box`), dan `2` box target di `India` yang bertumpuk dengan label ambigu (`Repair`/`D01`/`D11`/`Block crack`/`D0w0`) pada `IoU ≥ 0.50` dihapus (`ambiguous_extra_overlap`). Seluruh `3` perbaikan ini tercatat pada [issues.csv](outputs/artifacts/data/issues.csv) dan direkonsiliasi penuh di [audit.json](outputs/artifacts/data/audit.json).

### Jumlah gambar, anotasi, dan pemeriksaan kebocoran

Dari total `38.385` gambar train berpasangan XML (`+ 9.035` gambar `test/images/` bawaan tanpa XML), `35.490` gambar dinyatakan valid (`23.766` positif, `11.724` negatif) dengan `55.004` box target valid, dan `2.895` gambar dieksklusi (`35.490 + 2.895 = 38.385`, `reconciled_match = true`).

| Domain | Raw Train | Valid Pos | Valid Neg | Eksklusi (`extra_only`) | Total Valid | Box D00 | Box D10 | Box D20 | Box D40 | Total Box Valid | Unlabeled Test |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `China_Drone` | 2.401 | 1.919 | 5 | 477 | 1.924 | 1.426 | 1.263 | 293 | 86 | 3.068 | 0 |
| `China_MotorBike` | 1.977 | 1.934 | 0 | 43 | 1.934 | 2.678 | 1.096 | 641 | 235 | 4.650 | 500 |
| `Czech` | 2.829 | 1.072 | 1.757 | 0 | 2.829 | 988 | 399 | 161 | 197 | 1.745 | 709 |
| `India` | 7.706 | 3.222 | 3.921 | 563 | 7.143 | 1.555 | 68 | 2.021 | 3.185 | 6.829 | 1.959 |
| `Japan` | 10.506 | 7.900 | 794 | 1.812 | 8.694 | 4.049 | 3.979 | 6.198 | 2.243 | 16.469 | 2.627 |
| `Norway` | 8.161 | 2.914 | 5.247 | 0 | 8.161 | 8.570 | 1.730 | 468 | 461 | 11.229 | 2.040 |
| `United_States` | 4.805 | 4.805 | 0 | 0 | 4.805 | 6.750 | 3.295 | 834 | 135 | 11.014 | 1.200 |
| **Total** | **38.385** | **23.766** | **11.724** | **2.895** | **35.490** | **26.016** | **11.830** | **10.616** | **6.542** | **55.004** | **9.035** |

Pembagian split menggunakan pengelompokan visual (*Disjoint-Set* dari kesamaan SHA-256 eksak dan kemiripan perseptual `dHash` dengan jarak Hamming `≤ 4` dalam jendela sekuensial `≤ 5` frame), menghasilkan `32.599` kelompok (`867` kelompok multi-gambar, ukuran maksimum `282`). Seluruh `China_Drone` dikunci sebagai `holdout_drone`, dan 6 domain lainnya dibagi ~80/10/10 per domain dengan seed `42`:

| Split | Gambar | Positif | Negatif | Total Box | D00 | D10 | D20 | D40 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 26.848 | 17.505 | 9.343 | 41.990 | 19.934 | 8.496 | 8.335 | 5.225 |
| `val` | 3.359 | 2.167 | 1.192 | 4.832 | 2.300 | 1.042 | 995 | 495 |
| `holdout_in_domain` | 3.359 | 2.175 | 1.184 | 5.114 | 2.356 | 1.029 | 993 | 736 |
| `holdout_drone` (`China_Drone`) | 1.924 | 1.919 | 5 | 3.068 | 1.426 | 1.263 | 293 | 86 |

* **Pemeriksaan kebocoran dan reproduksibilitas:** Ditemukan 1 pasang duplikat eksak SHA-256 (`United_States_001623` & `United_States_003917`, `sha256: 1dbf9599919d...`) yang disatukan dalam kelompok yang sama. Pemeriksaan lintas split mencatat `0` kebocoran SHA-256 dan `0` kebocoran `group_id`. Eksekusi ulang `prepare` dua kali berturut-turut menghasilkan SHA-256 [splits.csv](outputs/artifacts/data/splits.csv) yang identik: `eca06cfc85f5886e328310c300a6130fec6db377544689968fee89fe4f352923`.

![Cakupan Domain dan Split](outputs/visualizations/01_domain_and_split_coverage.png)
*Temuan `01_domain_and_split_coverage.png`: Dominasi volume sampel pada `Japan` (`8.694` valid), `Norway` (`8.161`), dan `India` (`7.143`) terlihat jelas dibanding `China_MotorBike` (`1.934`) dan `Czech` (`2.829`), sementara `China_Drone` (`1.924` valid, `477` dieksklusi karena `extra_only`) terisolasi 100% sebagai `holdout_drone`.*

![Distribusi Kelas Kerusakan](outputs/visualizations/02_damage_class_distribution.png)
*Temuan `02_damage_class_distribution.png`: `D00` mendominasi `Norway` (`8.570`) dan `United_States` (`6.750`), sedangkan `D20` paling banyak di `Japan` (`6.198`) dan `D40` terbanyak di `India` (`3.185`). Pada kedua holdout, seluruh 4 kelas memiliki dukungan GT positif (`D40` paling langka di `holdout_drone` dengan `86` instance).*

---

## 3. Metode dan eksperimen

* **Arsitektur & bobot awal:** `fasterrcnn_mobilenet_v3_large_fpn` (`trainable_backbone_layers = 5`, `box_detections_per_img = 100`, `box_nms_thresh_model = 0.50`) dengan head `FastRCNNPredictor` 5 kelas (4 kelas kerusakan + background) diinisialisasi dari `FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT`.
* **Preprocessing & pemetaan balik koordinat (`torchvision.transforms.v2`):**
  * Gambar beresolusi >1.600 px (`Norway` 4K hingga `4040×2035`) didekode efisien dengan `PIL.Image.draft("RGB", (1600, 1600))` dengan penskalaan kotak proporsional, lalu diubah ukurannya secara proporsional oleh `v2.Resize(size=640, max_size=1024, antialias=True)` menjadi `torch.float32` rentang `[0.0, 1.0]`.
  * Augmentasi **hanya pada train**: `v2.RandomHorizontalFlip(p=0.5)` dan `v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03)` diikuti `v2.SanitizeBoundingBoxes(min_size=1.0)`.
  * Di dalam model, `GeneralizedRCNNTransform` menerapkan normalisasi ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) dan *zero-padding* batch kelipatan 32. Pada validation, holdout, dan CLI `predict`, fungsi `map_boxes_to_original` memetakan kotak prediksi dari dimensi tensor hasil resize kembali ke dimensi piksel asli `(orig_W, orig_H)` dan mengklipnya ke `[0, orig_W] × [0, orig_H]`.
* **Perbandingan eksperimen terkontrol (seed `42`, `AdamW`, `lr = 3e-4`, cosine decay + 300 warmup step, `AMP fp16`, `batch_size = 8`, `8 epoch × 800 step/epoch = 6.400 update`):**
  1. **Baseline (`baseline-01`, *natural sampling*):** Sampling acak seragam per gambar pada `train`. Proporsi domain aktual per epoch mengikuti distribusi alami dataset: `Japan ~25.8%`, `Norway ~24.5%`, `India ~21.0%`, `United_States ~14.3%`, `Czech ~8.6%`, `China_MotorBike ~5.7%`.
  2. **Variant (`variant-01`, *domain-uniform sampling*):** Menggunakan `DomainUniformSampler` yang memilih 1 dari 6 domain train secara seragam (`~16.7%` per domain per epoch: `China_MotorBike 16.0–17.3%`, `Czech 16.0–17.2%`, `India 16.0–16.8%`, `Japan 16.3–17.4%`, `Norway 15.6–17.1%`, `United_States 16.1–17.6%`), lalu menarik gambar secara seragam di dalam domain terpilih tanpa mengubah bobot awal, resolusi, augmentasi, total update (`6.400`), maupun set validation.
* **Perangkat & catatan lingkungan:** Intel Core i9-9900K (8 core / 16 thread), RAM 16 GB (`17.1 GB`), GPU `NVIDIA GeForce RTX 2070 SUPER` (8 GB VRAM, driver CUDA 13.3). Saat penyiapan awal, interpreter sistem `Python 3.15.1` mengalami galat *access violation* (`0xC0000005`) saat teardown proses setelah operasi CUDA cuDNN/RoIAlign; lingkungan virtual `.venv` kemudian dibangun ulang dengan **Python 3.12.10** + `torch==2.14.1+cu126` + `torchvision==0.29.1+cu126` dan terverifikasi keluar bersih (`EXIT=0`).
* **Bukti eksekusi & kriteria pemilihan:** Smoke test [smoke-01](outputs/artifacts/runs/smoke-01/smoke_test_report.json) lulus pada 2 step optimizer (`loss: 3.0595 → 2.7449`), memuat seluruh ID label `[1, 2, 3, 4]`, memuat ulang checkpoint dari disk, dan menghasilkan overlay pada ukuran asli (`512×512`). Pemilihan model utama menggunakan `mAP50-95` (`pycocotools 2.0.11`) pada `val` gabungan, sedangkan *operating point* per run (`conf_thresh`, `nms_iou`) dipilih lewat *sweep* yang memaksimalkan `Macro F1` pada `IoU = 0.50` dan dibekukan pada [protocol.json](outputs/artifacts/evaluation/protocol.json).

![Kurva Pelatihan dan Validasi](outputs/visualizations/03_training_curves.png)
*Temuan `03_training_curves.png`: Baik `baseline-01` maupun `variant-01` menunjukkan kenaikan monoton pada `val mAP50-95` dan `AP50` dari epoch 1 hingga 8, dengan `variant-01` konsisten lebih tinggi sejak epoch 1 hingga mencapai puncak `mAP50-95 = 0.1729` (vs `0.1642` pada baseline sebelum penyetelan NMS 0.40).*

---

## 4. Hasil dan analisis kesalahan

### Perbandingan validation dan kedua holdout

| Eksperimen (Run ID) | Operating Point | Val mAP50-95 | Val AP50 | Val Macro F1 | Holdout In-Domain mAP50-95 | Holdout In-Domain AP50 | Holdout In-Domain Macro F1 | Holdout Drone mAP50-95 | Holdout Drone AP50 | Holdout Drone Macro F1 | Delta Shared Macro AP (Drone − In) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` (`baseline-01`) | `conf ≥ 0.30, nms=0.40` | 0.1592 | 0.3787 | 0.4519 | 0.1452 | 0.3688 | 0.4443 | 0.1334 | 0.3066 | 0.3522 | -0.0118 |
| **`variant` (`variant-01`)** | `conf ≥ 0.25, nms=0.40` | **0.1689** | **0.3977** | **0.4619** | **0.1544** | **0.3715** | **0.4471** | **0.1385** | **0.3159** | **0.3747** | **-0.0159** |

*Semua 4 kelas target (`D00`, `D10`, `D20`, `D40`) memiliki dukungan GT > 0 pada kedua holdout sehingga himpunan kelas bersama adalah `{D00, D10, D20, D40}` dan tidak ada metrik kelas yang bernilai `N/A` pada tabel agregat.*

### Metrik per kelas pada kedua holdout (Model terpilih `variant-01`)

| Kelas | Holdout In-Domain GT | In-Dom AP50-95 | In-Dom AP50 | In-Dom Prec | In-Dom Rec | In-Dom F1 | Holdout Drone GT | Drone AP50-95 | Drone AP50 | Drone Prec | Drone Rec | Drone F1 | Delta AP50-95 (Drone − In) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `D00` (Retak Memanjang) | 2.356 | 0.1962 | 0.4123 | 0.5086 | 0.4529 | 0.4791 | 1.426 | 0.1601 | 0.3703 | 0.4574 | 0.4481 | 0.4527 | -0.0361 |
| `D10` (Retak Melintang) | 1.029 | 0.1437 | 0.3685 | 0.4553 | 0.4257 | 0.4400 | 1.263 | 0.2166 | 0.4855 | 0.5833 | 0.5487 | 0.5655 | +0.0729 |
| `D20` (Retak Kulit Buaya) | 993 | 0.2090 | 0.4933 | 0.6005 | 0.5206 | 0.5577 | 293 | 0.0556 | 0.1126 | 0.2033 | 0.2116 | 0.2074 | -0.1534 |
| `D40` (Lubang) | 736 | 0.0690 | 0.2119 | 0.3236 | 0.3003 | 0.3115 | 86 | 0.1218 | 0.2950 | 0.1979 | 0.4419 | 0.2734 | +0.0528 |

### Metrik per domain (`holdout_in_domain` vs `holdout_drone`, `variant-01` vs `baseline-01`)

| Domain (Holdout) | Gambar | GT Box | Eksklusi Ambigu | Baseline mAP50-95 | Baseline AP50 | Baseline F1 | Variant mAP50-95 | Variant AP50 | Variant F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `China_MotorBike` (`in-domain`) | 194 | 464 | 43 | 0.2791 | 0.5483 | 0.5701 | **0.4005** | **0.7338** | **0.7087** |
| `United_States` (`in-domain`) | 481 | 1.085 | 0 | 0.1698 | 0.4004 | 0.4179 | **0.1718** | 0.3836 | **0.4410** |
| `Japan` (`in-domain`) | 870 | 1.641 | 1.812 | 0.1300 | 0.3590 | 0.4248 | 0.1249 | 0.3385 | 0.4110 |
| `India` (`in-domain`) | 715 | 720 | 563 | 0.0874 | 0.2435 | 0.3367 | 0.0840 | 0.2151 | 0.3104 |
| `Czech` (`in-domain`) | 283 | 175 | 0 | 0.0698 | 0.1994 | 0.2308 | **0.0814** | **0.2441** | **0.3118** |
| `Norway` (`in-domain`) | 816 | 1.029 | 0 | 0.0631 | 0.1884 | 0.2530 | **0.0710** | **0.1935** | **0.2677** |
| `China_Drone` (`holdout_drone`) | 1.924 | 3.068 | 477 | 0.1334 | 0.3066 | 0.3522 | **0.1385** | **0.3159** | **0.3747** |

![Perbandingan In-Domain vs Drone](outputs/visualizations/04_in_domain_vs_drone.png)
*Temuan `04_in_domain_vs_drone.png`: Penyeimbangan domain melonjakkan AP `China_MotorBike` (`0.2791 → 0.4005`) yang memiliki sudut pandang aspal jarak dekat paling mirip dengan drone, sehingga turut mengangkat performa lintas domain `China_Drone` (`0.1334 → 0.1385`).*

### Analisis pergeseran domain dan contoh kegagalan

![Contoh Keberhasilan dan Kesalahan](outputs/visualizations/05_error_examples.png)
*Temuan `05_error_examples.png`: Menampilkan enam kasus nyata dari prediksi `variant-01` yang tersimpan di ruang piksel asli.*

1. **Perbedaan sudut pandang & skala objek:**
   * Pada `Norway` (resolusi `4040×2035`, rasio luas box median hanya `0.25%` dari frame) dan `Czech` (`62%` negatif), kerusakan jauh dari kamera dashboard sehingga banyak retak tipis gagal tertangkap (`mAP50-95 = 0.0710` dan `0.0814`, `AP_small` global hanya `0.0215` di in-domain dan `0.0140` di drone). Contoh kegagalan: `Czech__Czech_000148` (`GT=1 D10`, `Pred=0`) di mana retak melintang tipis di area bayangan terlewat.
   * Sebaliknya, dari sudut tegak lurus (*nadir*) di `China_Drone`, retak melintang `D10` tidak mengalami pemendekan perspektif (*foreshortening*), sehingga `AP50-95` kelas `D10` di drone justru naik `+0.0729` (`0.1437 → 0.2166`, misalnya keberhasilan `China_Drone__China_Drone_000005` dengan `TP=2, FP=0, FN=0`).
2. **Keruntuhan `D20` pada domain drone & objek kecil:**
   * Pola jaring `D20` pada perspektif jalan tampak padat dan memanjang, sedangkan dari atas di `China_Drone` polanya sangat halus dan mudah rancu dengan tekstur aspal kasar, bayangan dahan pohon, atau tambalan jalan (`Repair`). Contohnya pada `China_Drone__China_Drone_000000` (`TP=0, FP=1, FN=1`), model memprediksi `D20` pada bayangan ranting pohon di atas jalan dan melewatkan retak halus `D10`.
   * Pada `China_Drone__China_Drone_000009` (`GT=4 D00`, `TP=0, FN=4`), empat retak memanjang tipis di bawah bayangan tepi jalan tidak terdeteksi karena kontras rendah.
3. **False positive pada marka, sambungan jalan, dan latar negatif:**
   * Pada `Czech__Czech_000057` (`GT=0` negatif terverifikasi), model menghasilkan `FP` `D10 (0.45)` tepat pada garis sambungan perkerasan (*pavement joint*) melintang jalan tol.
4. **Batas generalisasi:**
   * Model belum pernah melihat latar foto udara (atap bangunan, pepohonan, marka parkir) selama pelatihan sehingga masih rentan terhadap *false positive* di luar jalur aspal. Pada pengujian kualitatif galeri 6 gambar `test/images/` tanpa XML (`outputs/artifacts/predictions/unlabeled_test_gallery/predictions.json`), model mendeteksi kerusakan yang terlokalisasi tepat pada `China_MotorBike_001977.jpg` (`D10`, conf `0.9712`), `Norway_008161.jpg` (`D00`, conf `0.5997`), dan `United_States_004805.jpg` (`D10`, conf `0.4809`), serta menghasilkan `0` deteksi pada sampel jalan mulus `Czech_000003.jpg`, `India_000004.jpg`, dan `Japan_000007.jpg`.

---

## 5. Reproduksi dan artefak

### Perintah aktual dari root proyek

```powershell
# 1. Buat virtual environment dengan Python 3.12 yang kompatibel CUDA dan pasang dependensi
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Audit dan persiapan data (ulangi prepare untuk memverifikasi kesamaan SHA-256 splits.csv)
.\.venv\Scripts\python.exe run.py audit --config configs/project.yaml
.\.venv\Scripts\python.exe run.py prepare --config configs/project.yaml

# 3. Smoke test, pelatihan baseline, dan pelatihan pembanding
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id smoke-01 --smoke-test
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id baseline-01
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment variant --run-id variant-01

# 4. Evaluasi validation, pembekuan protocol.json, dan evaluasi kedua holdout
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase validation --runs baseline-01 variant-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase holdout --protocol outputs/artifacts/evaluation/protocol.json

# 5. Inferensi CLI contoh dan ekspor seluruh PNG wajib
$gambarUji = 'dataset/raw/RDD2022_United_States/United_States/train/images/United_States_000000.jpg'
.\.venv\Scripts\python.exe run.py predict --protocol outputs/artifacts/evaluation/protocol.json --input $gambarUji --output outputs/artifacts/predictions/sample
.\.venv\Scripts\python.exe run.py visualize --protocol outputs/artifacts/evaluation/protocol.json
```

### Tautan artefak proyek

* **Konfigurasi & dependensi:** [configs/project.yaml](configs/project.yaml), [requirements.txt](requirements.txt), [run.py](run.py)
* **Audit & data siap pakai:** [audit.json](outputs/artifacts/data/audit.json), [issues.csv](outputs/artifacts/data/issues.csv), [splits.csv](outputs/artifacts/data/splits.csv), [prepare_summary.json](outputs/artifacts/data/prepared/prepare_summary.json)
* **Artefak pelatihan (`smoke-01`, `baseline-01`, `variant-01`):**
  * Smoke test: [smoke_test_report.json](outputs/artifacts/runs/smoke-01/smoke_test_report.json), [smoke_overlay.png](outputs/artifacts/runs/smoke-01/smoke_overlay.png)
  * Baseline: [train_summary.json](outputs/artifacts/runs/baseline-01/train_summary.json), [metrics_per_epoch.csv](outputs/artifacts/runs/baseline-01/metrics_per_epoch.csv), [best.pt](outputs/artifacts/runs/baseline-01/best.pt), [last.pt](outputs/artifacts/runs/baseline-01/last.pt)
  * Variant: [train_summary.json](outputs/artifacts/runs/variant-01/train_summary.json), [metrics_per_epoch.csv](outputs/artifacts/runs/variant-01/metrics_per_epoch.csv), [best.pt](outputs/artifacts/runs/variant-01/best.pt), [last.pt](outputs/artifacts/runs/variant-01/last.pt)
* **Evaluasi & protokol:** [protocol.json](outputs/artifacts/evaluation/protocol.json), [cross_domain_comparison.json](outputs/artifacts/evaluation/holdout/cross_domain_comparison.json), [holdout_in_domain/variant/metrics.json](outputs/artifacts/evaluation/holdout/holdout_in_domain/variant/metrics.json), [holdout_drone/variant/metrics.json](outputs/artifacts/evaluation/holdout/holdout_drone/variant/metrics.json)
* **Inferensi & verifikasi CLI:** [verification.csv](outputs/artifacts/predictions/verification.csv), [sample/predictions.json](outputs/artifacts/predictions/sample/predictions.json), [unlabeled_test_gallery/predictions.json](outputs/artifacts/predictions/unlabeled_test_gallery/predictions.json)
* **Visualisasi PNG wajib:**
  * [01_domain_and_split_coverage.png](outputs/visualizations/01_domain_and_split_coverage.png)
  * [02_damage_class_distribution.png](outputs/visualizations/02_damage_class_distribution.png)
  * [03_training_curves.png](outputs/visualizations/03_training_curves.png)
  * [04_in_domain_vs_drone.png](outputs/visualizations/04_in_domain_vs_drone.png)
  * [05_error_examples.png](outputs/visualizations/05_error_examples.png)

### Aplikasi Streamlit dan screenshot full-page

Menjalankan aplikasi Streamlit dari root proyek (dark mode diaktifkan otomatis melalui [app/.streamlit/config.toml](app/.streamlit/config.toml)):

```powershell
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py --server.port 8501
```

Sumber kode aplikasi berada di [app/streamlit_app.py](app/streamlit_app.py) dan [app/utils.py](app/utils.py). Keempat halaman telah diverifikasi untuk dark mode, navigasi, filter kelas, perubahan threshold hingga hasil kosong, serta penanganan gambar rusak, dan ditangkap dalam screenshot PNG full-page berikut:

1. **Overview & Cross-Domain Benchmark:** [01_overview_and_cross_domain.png](outputs/screenshots/01_overview_and_cross_domain.png)
2. **Interactive Inspection & Upload:** [02_interactive_inspection.png](outputs/screenshots/02_interactive_inspection.png)
3. **Per-Domain & Error Explorer:** [03_domain_and_error_explorer.png](outputs/screenshots/03_domain_and_error_explorer.png)
4. **Data Audit & Visualizations:** [04_audit_and_visualizations.png](outputs/screenshots/04_audit_and_visualizations.png)
