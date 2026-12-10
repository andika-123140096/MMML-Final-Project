# Multimodal Machine Learning Final Project — Kelompok 02 (Electra)

Repositori ini berisi implementasi, protokol evaluasi, audit *data leakage*, artefak eksperimen, serta berkas pengajuan *test set* privat untuk proyek akhir **Multimodal Machine Learning** pada tugas *cross-modal retrieval* arah **`teks_ID -> gambar`**.

- **Direktori utama (root)** berisi skrip reproduksi beku, hasil evaluasi, visualisasi, audit *leakage*, dan berkas pengajuan **Milestone 04 (M4)**.
- **Folder [`exploration/`](exploration/)** berisi *notebook* eksplorasi dan eksperimen dari milestone sebelumnya (**M1, M2, dan M3**).

---

## Ringkasan Model Final & Pengajuan Test Privat

Model final dipilih secara otomatis berdasarkan peringkat **Grouped Split** (metrik utama `R@10`, dengan `mAP@10` sebagai pemecah seri) pada pool `train + val`, **tanpa menyentuh data `test`**.

| Komponen | Konfigurasi Terkunci |
| :--- | :--- |
| **Kelompok** | Kelompok 02 (Electra) |
| **Backbone Final (M2)** | `F4: MetaCLIP 2 B/16 + EVA02-B-16 + Helsinki` ($\alpha = 0{,}70$) |
| **Metode Penyejajaran (M3)** | `Centering + Dual Softmax` ($T = 0{,}03$, sifat: **Transduktif**) |
| **Berkas Pengajuan** | [`hasil_test_kelompok_02.csv`](hasil_test_kelompok_02.csv) |
| **Cakupan Prediksi** | 181 kueri $\times$ Top-10 = 1.810 baris prediksi (galeri uji: 416 gambar) |
| **MD5 Checksum** | `bf1bf51ed35d5faa3298bd56a1e90f45` |

---

## Struktur Repositori

```text
.
├── README.md
├── hasil_test_kelompok_02.csv                        # Berkas pengajuan resmi test privat (181 query x top-10)
├── m4-evaluasi-allmodel-m2-m3-kelompok-02-2.ipynb    # Notebook reproduksi beku M4 (M2 x M3, audit leakage, inferensi test)
├── M4_Analisis_Kualitatif_Test_F4_Kelompok_02.ipynb  # Inspeksi visual kualitatif Top-3 prediksi model F4 pada test set
├── m4_config_run.json                                # Konfigurasi lengkap, seed, versi pustaka, dan MD5 pengajuan
├── m4_output.zip                                     # Arsip keluaran lengkap M4
│
├── m4_tabel_A0_val_resmi.csv                         # Hasil lengkap 6 backbone x 5 metode M3 pada split resmi (val, N=275)
├── m4_tabel_A_ringkas.csv                            # Ringkasan perbandingan Val 275, Random Split, dan Grouped Split
├── m4_tabel_A_split_lengkap.csv                      # Hasil lengkap semua kombinasi pada Random Split & Grouped Split
├── m4_tabel_B_selisih.csv                            # Selisih metrik (Grouped - Random) untuk seluruh kombinasi
├── m4_tabel_C_gain.csv                               # Kenaikan metrik (gain) metode M3 terhadap Zero-shot
├── m4_tabel_D_diagnostik.csv                         # Diagnostik kemiripan gambar/teks (leakage) Random vs Grouped
├── m4_tabel_E_kategori_zeroshot.csv                  # Evaluasi per kategori (Zero-shot)
├── m4_tabel_F_kategori_final.csv                     # Evaluasi per kategori (Model Final F4 + Centering & Dual Softmax)
├── m4_hasil_per_run.csv                              # Metrik mentah per run (10 run, seed 42..51)
├── m4_diagnostik_per_run.csv                         # Diagnostik kemiripan mentah per run
├── m4_leakage_caption_identik.csv                    # Audit: pasangan caption identik antara train & val (21 pasang)
├── m4_leakage_near_dup_caption.csv                   # Audit: pasangan caption near-duplicate (8 pasang)
├── m4_leakage_near_dup_gambar.csv                    # Audit: pasangan gambar near-duplicate cos >= 0,95 (8 pasang)
├── m4_test_agreement_top1.csv                        # Kesepakatan Top-1 antar kandidat model pada test set
├── m4_test_overlap_top10.csv                         # Irisan Top-10 antar kandidat model pada test set
├── m4_timing_pool.csv & m4_timing_test.csv           # Catatan waktu pemuatan/ekstraksi embedding
├── m4_perbandingan_backbone_m2_m3.png                # Grafik perbandingan backbone M2 x M3
├── m4_metode_m3_top_backbones.png                    # Grafik efek metode M3 pada backbone teratas
│
├── cache_emb/                                        # Cache embedding (.npz) & terjemahan Helsinki (.json) untuk reproduksi cepat
├── perbandingan_test/                                # Prediksi komparatif kandidat M2 x M3 pada test (arsip internal)
└── exploration/                                      # Notebook eksplorasi M1, M2, dan M3
    ├── m1_baseline.ipynb
    ├── M2_Kode_Benchmarking_Model_Pembanding.ipynb
    ├── M2_Kode_Waktu_CPU_Biaya_dan_Audit_Leakage.ipynb
    ├── m2_metaclip2_b16_late_fusion.ipynb
    ├── M3_Uji_Kasus_Sulit_MC2_B16_Kelompok_02.ipynb
    ├── MC2_B16_Before_After_Postprocessing_Biaya.ipynb
    └── MC2_B16_Inductive_QBNorm_vs_CSLS_Run.ipynb
```

---

## Protokol Evaluasi (M4)

### 1. Pembagian Data & Jumlah Run
Seluruh evaluasi model dilakukan hanya pada pool `train.csv` (2.072 sampel) + `val.csv` (275 sampel) = **2.347 pasangan gambar–caption**, menggunakan 3 skema:
1. **Split Resmi (`val.csv`, $N=275$):** `fit` = `train.csv` (2.072), `eval` = `val.csv` (275). Digunakan untuk menjaga kesinambungan angka dengan laporan M1 dan M2.
2. **Random Split (10 run, seed `42..51`):** Setiap *run* menyampel acak **416 gambar galeri** dan **181 kueri** (menyamai skala *test set* privat); sisanya digunakan sebagai `fit` (rata-rata 1.931 sampel).
3. **Grouped Split menurut `category` (10 run, seed `42..51`):** Kategori utuh dipisahkan ke sisi `eval` (416 galeri, 181 kueri) sehingga kategori yang dievaluasi tidak muncul di `fit` (rata-rata 1.674,6 sampel, 3,3 kategori eval per run).

### 2. Metrik, Masking, dan Penanganan Kelas Jarang
- **Metrik:** `R@1`, `R@5`, `R@10`, dan `mAP@10` pada arah `teks_ID -> gambar`, dilaporkan sebagai `mean ± std` lintas 10 *run*.
- **Deduplikasi Pengecoh (`DEDUP_CAPTION_MASK = True`):** Gambar lain di galeri yang memiliki `caption_id` identik dengan kueri tidak dihitung sebagai pengecoh (*false negative*).
- **Penanganan Kelas Jarang:** Pada evaluasi per kategori ([`m4_tabel_F_kategori_final.csv`](m4_tabel_F_kategori_final.csv)), kategori dengan jumlah kueri $n < 30$ (yaitu `alat musik`, `upacara/ritual`, serta `transportasi` pada *random split*) diberi tanda **`n<30: jangan disimpulkan`** agar tidak menghasilkan kesimpulan statistik yang bias.

### 3. Kandidat Model & Hyperparameter Terkunci
Seluruh *hyperparameter* dikunci dari eksperimen M2 dan M3 (`train_dev`) tanpa penyetelan ulang di M4:
- **Backbone M2 (4 model dasar + 2 *late fusion*):**
  - `Baseline M1`: `sentence-transformers/clip-ViT-B-32` + `clip-ViT-B-32-multilingual-v1`
  - `MetaCLIP 2 B/32`: `facebook/metaclip-2-worldwide-b32`
  - `MetaCLIP 2 B/16`: `facebook/metaclip-2-worldwide-b16`
  - `EVA02-B-16 + Helsinki`: `Helsinki-NLP/opus-mt-id-en` + `open_clip` `EVA02-B-16` (`merged2b_s8b_b131k`)
  - `F3`: Late fusion `MetaCLIP 2 B/32 + EVA02` ($\alpha = 0{,}70$)
  - `F4`: Late fusion `MetaCLIP 2 B/16 + EVA02` ($\alpha = 0{,}70$)
- **Metode M3 (5 variasi):** `Zero-shot`, `Centering`, `QB-Norm (Mult)` ($\beta=5{,}0$, $k=50$), `Dual Softmax` ($T=0{,}01$), dan `Centering + Dual Softmax` ($T=0{,}03$).

---

## Ringkasan Hasil Evaluasi & Perbandingan Split

Tabel berikut merangkum perbandingan performa `Zero-shot` vs metode M3 terbaik untuk setiap backbone (sumber: [`m4_tabel_A_ringkas.csv`](m4_tabel_A_ringkas.csv)):

| Backbone | Metode M3 | Sifat | Val 275 R@10 | Random R@10 | Grouped R@10 | $\Delta$ R@10 (Grp − Rnd) | Grouped mAP@10 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline M1 | Zero-shot | Induktif | 50,55 | 44,92 ± 2,99 | 39,28 ± 11,95 | -5,64 | 21,59 ± 7,22 |
| Baseline M1 | Centering + Dual Softmax | Transduktif | 55,27 | 48,95 ± 2,59 | 43,87 ± 11,67 | -5,08 | 26,10 ± 8,19 |
| EVA02-B-16 + Helsinki | Zero-shot | Induktif | 76,00 | 67,24 ± 2,63 | 58,73 ± 10,69 | -8,51 | 36,35 ± 7,81 |
| EVA02-B-16 + Helsinki | Centering + Dual Softmax | Transduktif | 82,18 | 72,76 ± 2,46 | 62,98 ± 10,43 | -9,78 | 40,21 ± 9,49 |
| MetaCLIP 2 B/32 | Zero-shot | Induktif | 87,64 | 76,19 ± 4,15 | 67,90 ± 9,39 | -8,29 | 42,22 ± 9,50 |
| MetaCLIP 2 B/32 | Centering + Dual Softmax | Transduktif | 93,45 | 89,39 ± 3,01 | 78,40 ± 10,38 | -10,99 | 51,68 ± 9,62 |
| MetaCLIP 2 B/16 | Zero-shot | Induktif | 89,09 | 82,76 ± 2,43 | 71,99 ± 11,74 | -10,77 | 47,90 ± 10,96 |
| MetaCLIP 2 B/16 | Centering + Dual Softmax | Transduktif | 97,09 | 91,16 ± 3,00 | 82,10 ± 11,02 | -9,06 | 57,80 ± 11,40 |
| F3: MC2 B/32 + EVA02 ($\alpha=0{,}70$) | Zero-shot | Induktif | 90,55 | 79,89 ± 4,04 | 70,94 ± 9,27 | -8,95 | 45,57 ± 8,75 |
| F3: MC2 B/32 + EVA02 ($\alpha=0{,}70$) | Dual Softmax | Transduktif | 95,64 | 90,00 ± 2,72 | 81,33 ± 9,31 | -8,67 | 55,46 ± 9,69 |
| F4: MC2 B/16 + EVA02 ($\alpha=0{,}70$) | Zero-shot | Induktif | 91,27 | 83,76 ± 2,18 | 73,26 ± 11,53 | -10,50 | 50,52 ± 10,07 |
| **F4: MC2 B/16 + EVA02 ($\alpha=0{,}70$)** | **Centering + Dual Softmax** | **Transduktif** | **96,36** | **91,88 ± 2,90** | **83,59 ± 10,52** | **-8,29** | **58,88 ± 11,06** |

![Perbandingan Backbone M2 x M3](m4_perbandingan_backbone_m2_m3.png)

![Efek Metode M3 pada Top Backbones](m4_metode_m3_top_backbones.png)

### Mengapa Grouped Split Lebih Rendah daripada Random Split?
Selisih performa sebesar **-8,29 hingga -11,39 poin** pada model terkuat disebabkan oleh dua faktor yang dikonfirmasi dalam diagnostik [`m4_tabel_D_diagnostik.csv`](m4_tabel_D_diagnostik.csv):
1. ***Leakage* kemiripan lintas split pada *Random Split*:** Pada *random split*, gambar dan *caption* dari objek/kategori yang sama dapat jatuh ke sisi `fit` dan `eval` sekaligus. Rata-rata kemiripan *nearest-neighbor* gambar lebih tinggi (`0,796` vs `0,752`), dan proporsi teks *near-duplicate* ($\cos \ge 0{,}95$) mencapai **8,62%** pada *random split* dibandingkan hanya **0,11%** pada *grouped split*.
2. **Pergeseran distribusi kategori & variansi antar-kategori:** Pada *grouped split*, seluruh sampel dari kategori yang dievaluasi berada di sisi `eval` (rata-rata 3,3 kategori per run vs 10,3 pada *random split*), sehingga pengecoh dari kategori yang sama menjadi lebih padat (misalnya kategori `tarian` memiliki `R@10 = 53,09%` pada *grouped* vs `75,00%` pada *random*). Oleh karena itu, *grouped split* memberikan estimasi generalisasi yang lebih jujur.

---

## Ringkasan Audit Leakage

Pemeriksaan *leakage* akhir pada pool `train + val` menemukan:
- **21 pasangan *caption* identik** antara `train` dan `val` ([`m4_leakage_caption_identik.csv`](m4_leakage_caption_identik.csv)), misalnya foto berbeda dari objek yang sama (*Kompleks Candi Prambanan*, *Pantai Wohkudu*, *Mie Gacoan*).
- **8 pasangan *caption near-duplicate*** ([`m4_leakage_near_dup_caption.csv`](m4_leakage_near_dup_caption.csv)).
- **8 pasangan gambar *near-duplicate*** dengan cosine similarity $\ge 0{,}95$ ([`m4_leakage_near_dup_gambar.csv`](m4_leakage_near_dup_gambar.csv)), seperti sudut pengambilan berdekatan pada *Relief Candi Prambanan* ($\cos = 0{,}9635$) dan *Tarian Barong* ($\cos = 0{,}9831$).

**Daftar periksa integritas penyetelan:**
- [x] Bobot *late fusion* M2 ($\alpha$) dikunci murni dari `train_dev` tanpa melihat `val` resmi atau `test`.
- [x] Parameter M3 (`QBNORM_BETA`, `QBNORM_K`, `DS_TEMP_PLAIN`, `DS_TEMP_CENTER`) dikunci dari M3 tanpa optimasi ulang di M4.
- [x] Pemilihan model final ditentukan murni dari peringkat *grouped split* pada pool `train + val`.
- [x] Data `test` hanya di-*encode* pada tahap inferensi akhir untuk menghasilkan `hasil_test_kelompok_02.csv`.

---

## Cara Reproduksi

### Lingkungan Referensi
Dicatat otomatis dalam [`m4_config_run.json`](m4_config_run.json):
- **Python:** `3.13.16`
- **PyTorch:** `2.11.0+cu130` (CUDA GPU direkomendasikan bila mengekstrak ulang embedding)
- **Transformers:** `5.20.2`
- **NumPy / Pandas:** `2.1.3` / `2.3.3`

### Menjalankan Skrip Reproduksi Beku
1. Buka [`m4-evaluasi-allmodel-m2-m3-kelompok-02-2.ipynb`](m4-evaluasi-allmodel-m2-m3-kelompok-02-2.ipynb) (Google Colab atau Jupyter lokal).
2. **Mode Cepat / Cache-Only (direkomendasikan):** Pastikan folder [`cache_emb/`](cache_emb/) tersedia di direktori kerja dan setel `CACHE_ONLY_MODE = True` pada sel konfigurasi `[1]`. Dengan mode ini, *notebook* langsung memuat embedding `.npz` dan hasil terjemahan `.json` tanpa mengunduh ulang bobot model dari Hugging Face (waktu muat $< 0{,}1$ detik per model).
3. **Mode Ekstraksi Penuh:** Setel `CACHE_ONLY_MODE = False` dan `FORCE_REEXTRACT = True` jika ingin mengekstrak ulang seluruh embedding dari awal.
4. Jalankan seluruh sel secara berurutan (*Run All*). Skrip akan mereproduksi seluruh tabel `m4_tabel_*.csv`, grafik `.png`, berkas audit *leakage*, dan `hasil_test_kelompok_02.csv`.
5. Untuk inspeksi visual kualitatif Top-3 pada *test set*, jalankan [`M4_Analisis_Kualitatif_Test_F4_Kelompok_02.ipynb`](M4_Analisis_Kualitatif_Test_F4_Kelompok_02.ipynb).

### Format Berkas Pengajuan
Berkas [`hasil_test_kelompok_02.csv`](hasil_test_kelompok_02.csv) mengikuti format resmi:

```csv
arah,query_id,rank,hasil_id
teks_ID->gambar,q001,1,t0018
teks_ID->gambar,q001,2,t0096
...
```

---

## Atribusi Data dan Lisensi

### 1. Dataset
- **Dataset:** SEA-VL Indonesian subset (`KORIKA-AI/sea-vl_crowdsourcing_id`), diturunkan dari `SEACrowd/sea-vl_crowdsourcing`.
- **Lisensi Data:** Creative Commons Attribution-ShareAlike 4.0 International (**CC BY-SA 4.0**, https://creativecommons.org/licenses/by-sa/4.0/).
- **Sitasi:** Cahyawijaya et al. (2025), *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*, ACL.
- **Catatan Artefak Turunan:** Berkas *cache* embedding (`cache_emb/*.npz`), hasil terjemahan (`cache_emb/*_helsinki_id_en.json`), serta tabel audit yang memuat kutipan *caption* merupakan turunan dari dataset SEA-VL dan tunduk pada lisensi **CC BY-SA 4.0** serta atribusi pada `ATTRIBUTION.md` dalam bundel resmi.

### 2. Model Pretrained
Seluruh bobot model *pretrained* tetap tunduk pada lisensi masing-masing penyedia:

| Model / Checkpoint | Lisensi |
| :--- | :--- |
| `facebook/metaclip-2-worldwide-b16` & `facebook/metaclip-2-worldwide-b32` | **CC BY-NC 4.0** (hanya untuk riset/akademik non-komersial) |
| `EVA02-B-16` (`merged2b_s8b_b131k`, `open_clip` / BAAI EVA) | **MIT License** |
| `Helsinki-NLP/opus-mt-id-en` | **Apache-2.0** |
| `sentence-transformers/clip-ViT-B-32` & `clip-ViT-B-32-multilingual-v1` | **Apache-2.0** |

