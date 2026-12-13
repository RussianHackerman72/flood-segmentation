# Konteks proyek: Pemetaan Banjir dari Citra Satelit (COMP6826 Deep Learning, BINUS)

_Ringkasan untuk anggota tim, per 7 Desember 2026. Angka di sini diambil dari `docs/findings.md`. Kalau ada perbedaan, `docs/findings.md` yang benar._

---

## 1. Inti proyek dalam satu paragraf

Kami melatih jaringan segmentasi (deep learning) untuk **memetakan air banjir per piksel** dari citra satelit:
- **Sentinel-1 (radar/SAR):** bisa menembus awan.
- **Sentinel-2 (optik):** tidak bisa menembus awan.

Model dilatih dan diuji pada dataset global **Sen1Floods11**, lalu dipakai pada **empat banjir nyata di Indonesia**: Demak 2024, serta Kalimantan Selatan, Tengah dan Barat 2021. Sebagai perluasan, kami juga membuat model **kerentanan banjir** (*flood susceptibility*), yaitu model yang memprediksi *di mana* banjir kemungkinan terjadi hanya dari bentang alam. Semua hasil ditampilkan di **website lokal** yang bisa menjalankan model secara langsung saat presentasi.

> **Penting untuk presentasi:** proyek ini **mendeteksi/memetakan** banjir yang sedang terjadi, bukan meramalkan *kapan* banjir datang. Bagian kerentanan memprediksi **di mana** banjir cenderung terjadi, bukan kapan. Judul kerjanya: *Cloud-Robust Flood Segmentation for Indonesia*.

---

## 2. Pertanyaan riset (RQ)

| ID | Pertanyaan | Status |
|---|---|---|
| RQ1 | Input mana yang terbaik: S1 saja, S2 saja, atau S1+S2? | Selesai |
| RQ2 | Arsitektur mana yang terbaik: U-Net, DeepLabV3+, atau SegFormer? | Selesai |
| RQ3 | Apakah *weak labels* membantu? | Opsional, tidak dikerjakan |

---

## 3. Data dan model

- **Sen1Floods11, subset "working tier":** 100 chip latih, 30 validasi dan 30 uji (512×512 piksel, 10 m). Daftar chip ada di `configs/tiers/work_chips.json`.
- **Label:** 1 = air, 0 = kering, −1 = NoData (misalnya di bawah awan, sehingga tidak dinilai).
- **Metrik utama:** IoU kelas air. TP/FP/FN dijumlahkan dulu untuk semua chip, baru dihitung IoU-nya (tidak dirata-rata per chip).
- **Eksperimen** (setiap eksperimen dilatih dengan 3 seed: 42, 0, 1; model dipilih berdasarkan validasi, test hanya dilaporkan):
  - **E1:** U-Net (ResNet-34), input S1
  - **E2:** U-Net, input S2
  - **E3:** U-Net, input S1+S2
  - **E4:** DeepLabV3+, input S1+S2
  - **E5:** SegFormer-B0, input S1+S2
- **Pelatihan:** dilakukan di Google Colab (T4). Inferensi sekarang bisa jalan di laptop (RTX 3060).

---

## 4. Hasil utama (test set, rata-rata ± std dari 3 seed)

| Eksperimen | Test IoU |
|---|---|
| Baseline Otsu (thresholding) | 0.486–0.495 |
| E1 U-Net · S1 (radar) | 0.519 ± 0.008 |
| **E2 U-Net · S2 (optik)** | **0.774 ± 0.013** |
| E3 U-Net · S1+S2 | 0.769 ± 0.015 |
| E4 DeepLabV3+ · S1+S2 | 0.744 ± 0.016 |
| E5 SegFormer-B0 · S1+S2 | 0.769 ± 0.001 |

- **RQ1:** optik jauh lebih baik daripada radar (+0.255 IoU di test). Menggabungkan S1 dengan S2 tidak menambah apa-apa secara terukur.
  - **Catatan penting:** label Sen1Floods11 adalah NoData di bawah awan, jadi area berawan (tempat optik gagal) tidak pernah dinilai. Ini menguntungkan optik.
  - Di Indonesia saat musim hujan, optik sering tidak punya citra sama sekali. Karena itu studi kasus memakai **radar (E1)**.
- **RQ2:** U-Net dan SegFormer **seri**. SegFormer jauh lebih kecil (3,7 juta vs 24,4 juta parameter) dan paling stabil antar-seed. DeepLabV3+ sedikit lebih buruk (sekitar −0,025).
- **Uji statistik:** paired bootstrap atas chip uji (5.000 resample). Dengan hanya 30 chip, selisih di bawah sekitar 0,02 tidak boleh diklaim.

---

## 5. Studi kasus Indonesia (model radar E1)

Semua citra diambil dari **Google Earth Engine**: Sentinel-1 GRD, satu *track* orbit per event, grid 10 m yang sama untuk semua lapisan. Air permanen (JRC) dikeluarkan dari hitungan "air baru".

| Event | Tanggal radar | Air banjir baru saat puncak | Kesesuaian radar vs optik (IoU, daratan) |
|---|---|---|---|
| **Demak 2024**: tanggul Sungai Wulan jebol (8 Feb dan 17 Mar) | 6 | gelombang 1: **87,9 km²** | 0,40–0,54 |
| **Kalimantan Selatan, Jan 2021**: Banjarmasin, Martapura, Banjarbaru | 4 | **265 km²** (21 Jan) | 0,46 |
| **Kalimantan Tengah, Nov 2021**: Sungai Kahayan | 5 | **106 km²** (22 Nov) | 0,50 |
| **Kalimantan Barat, Okt–Nov 2021**: Sintang (kasus sulit) | 5 | **53–56 km²** | 0,37 |

- **Demak, gelombang 2:** sebelum tanggul jebol kedua, dataran sudah terendam hujan (sekitar 186 mm dalam seminggu). Jadi breach-nya sendiri hanya menambah 74 km².
- **Kesesuaian dengan optik:** IoU radar vs optik setara dengan skor uji E1 (0,52). **Luas total air jauh lebih cocok daripada bentuk persisnya** (misalnya 8,8% vs 8,8% di Demak pada April). Artinya angka km² lebih bisa dipercaya daripada garis batas banjirnya.
- **Awan:** di setiap event, optik tidak punya citra yang bisa dipakai pada sebagian besar tanggal, sedangkan radar melihat seluruh area di semua tanggal.
- **Kalimantan Barat adalah "kasus sulit":** air di bawah hutan, di antara bangunan dan di lembah sempit tidak tampak gelap bagi radar. Jadi peta hanya menangkap potongan-potongan banjir, dan angkanya adalah batas bawah.
- **Verifikasi tanggal:**
  - Demak sudah diverifikasi dengan laporan Kompas.
  - Kalimantan Selatan sudah diverifikasi (Wikipedia, ReliefWeb, makalah IOP).
  - **Kalimantan Tengah dan Barat belum**: tanggalnya ditemukan dari data radar dan masih perlu dicek dengan berita/BNPB.

---

## 6. Perluasan: kerentanan banjir (prediksi "di mana")

- **Fitur**, semuanya ada sebelum banjir, pada grid 30 m:
  - elevasi dan kemiringan (Copernicus DEM);
  - tinggi di atas sungai terdekat (HAND) dan luas daerah aliran (MERIT Hydro);
  - jarak ke sungai;
  - tutupan lahan (ESA WorldCover);
  - riwayat genangan 1984–2021 (JRC).
- **Label:** sel yang terlihat banjir baru oleh model radar.
- **Model:** regresi logistik (baseline) dan U-Net kecil (CNN, 3 seed).
- **Uji 1, di Demak:** latih hanya pada gelombang 1, lalu prediksi gelombang 2. Penilaian memakai *spatial cross-validation* 3-fold dengan jarak penyangga 480 m.
  - AUC sekitar **0,83–0,84**.
  - 20% lahan yang dinilai paling berisiko mencakup sekitar **44%** banjir gelombang 2 (peta acak: 20%).
  - CNN dan regresi logistik **seri**.
- **Uji 2, transfer ke tempat baru:** model yang dilatih hanya di Demak dipakai tanpa dilatih ulang di tiga event Kalimantan.

| Event | AUC regresi logistik | AUC CNN |
|---|---|---|
| Kalimantan Selatan | 0,83 | 0,77 |
| Kalimantan Tengah | **0,96** | 0,89 |
| Kalimantan Barat (sulit) | 0,90 | 0,87 |

- **Kesimpulan jujur:** model sederhana berhasil dipindahkan ke pulau lain, sedangkan **CNN kalah di ketiganya**. Dengan hanya satu event latih, CNN mempelajari pola khas Demak (bentuk sungai, garis pantai). Aturan sederhana "dataran rendah dekat sungai cenderung banjir" berlaku di mana-mana. CNN butuh lebih banyak event latih.
- **Riwayat genangan (JRC) hampir tidak berpengaruh:** model tanpa fitur itu sama baiknya. Jadi model tidak sekadar "menghafal" tempat yang pernah tergenang.

---

## 7. Website presentasi

Website ini lokal, tanpa internet, dan bisa menjalankan model langsung di GPU. Kodenya di folder `app/`, dengan penjelasan lengkap di `app/README.md`.

Bagian-bagiannya:
1. **Try the model:** pilih salah satu dari 30 chip uji dan salah satu model E1–E5. Website menampilkan peta probabilitas, prediksi di atas citra radar, peta kesalahan terhadap label, serta IoU dan km². Tombol "Compare all" menjalankan semua model pada chip yang sama.
2. **Your own image:** unggah GeoTIFF (2 band S1 VV/VH dalam dB, atau 13 band S2). Website mengembalikan luas air dalam km² dan masker yang bisa diunduh. Contoh siap pakai:
   - sampel Demak (tombol di halaman);
   - `outputs/bogor/bogor_2026-12-03_s1.tif` (Bogor, 3 Des 2026).
3. **Results:** grafik IoU per eksperimen, baseline, dan kesimpulan RQ1/RQ2.
4. **Case studies:** satu tab per event, berisi garis waktu air vs curah hujan, peta interaktif (geser untuk membandingkan, zoom), kartu perubahan dan tabel awan.
5. **Flood risk:** hasil kerentanan banjir dan tabel "Does it work somewhere else?".

**Cara menjalankan** (PowerShell, dari folder proyek):

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
python -m app.server --warm e1_unet_s1 e2_unet_s2 e5_segformer
```

Lalu buka http://127.0.0.1:8000.
- `python -m app.build_assets` hanya perlu dijalankan ulang kalau hasil atau event berubah.
- Kalau port 8000 sudah terpakai, tambahkan `--port 8080`.

---

## 8. Peta folder (yang penting saja)

| Lokasi | Isi |
|---|---|
| `src/data/`, `src/models/`, `src/train.py`, `src/evaluate.py` | Pipeline data, model, pelatihan, evaluasi |
| `src/predict.py` | Prediksi ber-tile untuk citra besar dan perhitungan km² |
| `src/gee/` | Ekspor dari Earth Engine: `export_indonesia.py` (citra; `--local` langsung ke laptop), `terrain.py` (fitur kerentanan), `rainfall.py` (CHIRPS) |
| `src/case_study.py`, `scripts/run_case_study.py` | Studi kasus untuk event mana pun: `python scripts/run_case_study.py --event <nama>` |
| `src/susceptibility.py` | Model kerentanan: `python -m src.susceptibility` (CV Demak), `--transfer-to <event>` (uji transfer) |
| `configs/indonesia_events.yaml` | Definisi keempat event (kotak wilayah, tanggal, orbit, catatan) |
| `notebooks/` | EDA, baseline, figur hasil (03) dan studi kasus Demak (04), dijalankan di Colab |
| `app/` | Website presentasi |
| `docs/findings.md` | **Semua hasil dan angka**, termasuk keterbatasan |
| `ROADMAP.md`, `CODE_ROADMAP.md` | Rencana riset dan rencana kode per fase |
| `HANDOFF.md` | Catatan serah-terima lama (5 Des), sebagian sudah usang |
| `tests/` | 165 tes, semuanya lulus (`pytest`) |
| `data/`, `outputs/` | Data mentah, checkpoint model dan hasil. **Tidak ikut git** (terlalu besar) |

**Setup lingkungan:** Python 3.11 dengan venv di `.venv`.
- Paket inti ada di `requirements.txt`. Torch dipasang terpisah sesuai mesin.
- Paket opsional (Earth Engine, FastAPI) ada di `requirements-optional.txt`.
- Earth Engine memakai proyek Google Cloud noncommercial lewat variabel lingkungan `EE_PROJECT`.

---

## 9. Status pekerjaan

| Fase | Isi | Status |
|---|---|---|
| 0–5 | Setup, data, pipeline, metrik, pelatihan, eksperimen E1–E5 | Selesai dan sudah di-commit |
| 6 | Evaluasi, analisis kesalahan, figur | Selesai, **belum di-commit** |
| 7 | Studi kasus Indonesia + kerentanan + 3 event Kalimantan | Selesai, **belum di-commit** |
| 8 | Website (pengganti demo Gradio), README akhir, skrip reproduksi | Website selesai, **belum di-commit**; README dan skrip reproduksi belum |

---

## 10. Keterbatasan yang harus disebut

- **Data uji kecil:** hanya 30 chip uji, jadi selisih di bawah sekitar 0,02 IoU tidak bermakna.
- **Bias awan pada label:** menguntungkan optik dalam RQ1.
- **Tidak ada ground truth di Indonesia:** model optik dan NDWI hanya pembanding, bukan kebenaran, dan diambil beberapa hari berbeda dari radar.
- **Sawah tergenang dan genangan hujan terbaca sebagai banjir** oleh radar.
- **Kunjungan ulang radar 12 hari:** puncak banjir sering terjadi di antara dua lintasan, jadi luas puncaknya terhitung lebih kecil.
- **Kota dan hutan:** radar sulit melihat air di antara bangunan dan di bawah hutan (lihat Kalimantan Barat).
- **Kerentanan banjir:** label berasal dari model radar (ada noise), menjawab "di mana" bukan "kapan", dan baru diuji pada empat event.

---

## 11. Langkah berikutnya

1. Verifikasi tanggal Kalimantan Tengah dan Barat dengan berita/BNPB.
2. Commit Fase 6, Fase 7 (beserta perluasannya) dan website sebagai commit-commit terpisah.
3. Fase 8: README akhir, skrip reproduksi (`scripts/reproduce.ps1`), merapikan kode, dan figur laporan di `outputs/figures/`.
4. Opsional:
   - Jakarta 2020;
   - SegFormer dengan input S1;
   - beberapa chip Demak dilabeli tangan di QGIS sebagai ground truth.

---

## 12. Istilah singkat

| Istilah | Arti |
|---|---|
| **SAR / radar (S1)** | Citra Sentinel-1; air tenang tampak gelap; bisa menembus awan |
| **Optik (S2)** | Citra Sentinel-2; seperti foto berwarna; terhalang awan |
| **IoU** | Irisan dibagi gabungan antara prediksi air dan label (0 = buruk, 1 = sempurna) |
| **AUC** | Seberapa baik model mengurutkan sel banjir di atas sel kering (0,5 = tebakan acak, 1 = sempurna) |
| **"Top 20%"** | Bagian banjir yang jatuh di 20% lahan yang dinilai paling berisiko (peta acak: 20%) |
| **JRC permanent water** | Air yang ada 12 bulan dalam setahun (laut, sungai besar); tidak dihitung sebagai banjir |
| **HAND** | *Height Above Nearest Drainage*: tinggi tanah di atas sungai terdekat |
| **Seed** | Angka acak awal pelatihan; 3 seed dipakai untuk melihat kestabilan hasil |
